"""Genuine Consumer Edge Deployment Benchmark on Local RTX 4060 Laptop GPU (8 GB VRAM).

Measures:
  1. Single-model BF16 Qwen3.5-2B resident VRAM, load time, and bs=1 decode throughput.
  2. Dual-model BF16 co-residency (Qwen3.5-2B Policy + Qwen3.5-0.8B LoRA PRM simultaneously on 8 GB VRAM).
  3. PRM single-trajectory scoring latency (ms) with logits_to_keep=1.
  4. End-to-end live Adaptive System-1 -> System-2 (Hybrid Macro-A*) execution on RTX 4060 8 GB,
     plus Budget-GRPO LoRA merged-adapter verification (zero VRAM overhead).
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import torch

from tts_edge.eval.math_verifier import verify_math_response
from tts_edge.models.prm_model import HybridPRMLogProbScorer, Qwen35PRMScorer
from tts_edge.search import LogProbHeuristicScorer
from tts_edge.search.batch_engines import solve_batch_astar
from tts_edge.search.step_generator import HFStepGenerator
from tts_edge.utils.logging_utils import get_hardware_metadata, read_jsonl, set_seed


def _vram_stats() -> dict[str, float]:
    if not torch.cuda.is_available():
        return {"alloc_mib": 0.0, "reserved_mib": 0.0, "peak_alloc_mib": 0.0}
    return {
        "alloc_mib": round(torch.cuda.memory_allocated() / (1024**2), 1),
        "reserved_mib": round(torch.cuda.memory_reserved() / (1024**2), 1),
        "peak_alloc_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 1),
    }


def main() -> None:
    set_seed(42)
    out_dir = Path("results/edge_4060")
    out_dir.mkdir(parents=True, exist_ok=True)

    policy_src = ".hf_cache/Qwen3.5-2B" if Path(".hf_cache/Qwen3.5-2B").exists() else "Qwen/Qwen3.5-2B"
    prm_base = "Qwen/Qwen3.5-0.8B"
    prm_adapter = Path("checkpoints/prm_qwen35_0.8b/best_adapter")
    grpo_adapter = Path("checkpoints/grpo_qwen35_2b_budget/final_adapter")

    pilot = read_jsonl("data/math500_pilot50.jsonl")
    # Pick 2 easy/medium problems (L1, L2) for System-1 fast path and 1 hard problem (L4) for System-2 A* live test
    easy_items = [x for x in pilot if int(x["level"]) in (1, 2)][:3]
    hard_item = [x for x in pilot if int(x["level"]) == 4][0]

    report: dict[str, Any] = {
        "hardware": get_hardware_metadata(),
        "policy_source": "Qwen/Qwen3.5-2B",
        "prm_base": prm_base,
        "prm_adapter": prm_adapter.as_posix() if prm_adapter.exists() else None,
        "grpo_adapter": grpo_adapter.as_posix() if grpo_adapter.exists() else None,
        "stages": {},
    }

    print("=== [Stage 1] Loading Qwen3.5-2B Policy in Native BF16 on Local GPU ===", flush=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    generator = HFStepGenerator(model_id=policy_src, dtype="bfloat16", device="cuda")
    t_load_2b = round(time.perf_counter() - t0, 2)
    vram_2b = _vram_stats()
    print(f"  2B Loaded in {t_load_2b}s | VRAM={vram_2b}", flush=True)

    # Single-stream bs=1 System-1 benchmark on 3 problems
    s1_latencies, s1_tps, s1_tokens = [], [], []
    for item in easy_items:
        torch.cuda.synchronize()
        ts = time.perf_counter()
        cand = generator.generate_full_multi(
            [(item["problem"], "")],
            num_return_sequences=1,
            max_new_tokens=512,
            temperature=0.0,
            do_sample=False,
            enable_thinking=False,
        )[0][0]
        torch.cuda.synchronize()
        dt = time.perf_counter() - ts
        s1_latencies.append(round(dt, 2))
        s1_tokens.append(cand.num_tokens)
        s1_tps.append(round(cand.num_tokens / max(dt, 1e-6), 2))
    vram_2b_after_gen = _vram_stats()
    report["stages"]["policy_2b_bf16"] = {
        "load_time_s": t_load_2b,
        "resident_vram": vram_2b,
        "after_s1_gen_vram": vram_2b_after_gen,
        "bs1_tokens": s1_tokens,
        "bs1_latencies_s": s1_latencies,
        "bs1_tps": s1_tps,
        "avg_bs1_tps": round(sum(s1_tps) / len(s1_tps), 2),
    }
    print(f"  2B bs=1 avg speed: {report['stages']['policy_2b_bf16']['avg_bs1_tps']} tok/s | PeakVRAM={vram_2b_after_gen['peak_alloc_mib']} MiB", flush=True)

    print("\n=== [Stage 2] Co-Loading Qwen3.5-0.8B LoRA PRM Simultaneously in Native BF16 ===", flush=True)
    t1 = time.perf_counter()
    prm = Qwen35PRMScorer(
        base_model_id=prm_base,
        adapter_path=prm_adapter if prm_adapter.exists() else None,
        dtype="bfloat16",
        device="cuda",
        aggregation="last",
    )
    t_load_prm = round(time.perf_counter() - t1, 2)
    vram_dual = _vram_stats()
    print(f"  0.8B PRM Co-Loaded in {t_load_prm}s | Combined Dual-Model VRAM={vram_dual}", flush=True)

    # Warmup + measure single-trajectory (short step & realistic ~768-tok S1 trace) and batch=4 PRM latency (ms)
    sample_traj = "Step 1: Set up the equation.\n\nStep 2: Simplify both sides to obtain x = 4.\n\nTherefore, the final answer is \\boxed{4}."
    realistic_traj = (
        "Step 1: Analyze the given algebraic relation and identify the domain constraints.\n"
        + "Let $x$ satisfy the quadratic equation and rearrange terms carefully to isolate the invariant expression. " * 26
        + "\nTherefore, the final answer is \\boxed{4}."
    )
    _ = prm.score_batch(easy_items[0]["problem"], [sample_traj])
    torch.cuda.synchronize()
    prm_ms_bs1 = []
    for _ in range(5):
        ts = time.perf_counter()
        sc = prm.score_batch(easy_items[0]["problem"], [sample_traj])
        torch.cuda.synchronize()
        prm_ms_bs1.append(round((time.perf_counter() - ts) * 1000.0, 2))

    prm_ms_long = []
    for _ in range(5):
        ts = time.perf_counter()
        _ = prm.score_batch(easy_items[0]["problem"], [realistic_traj])
        torch.cuda.synchronize()
        prm_ms_long.append(round((time.perf_counter() - ts) * 1000.0, 2))

    ts = time.perf_counter()
    _ = prm.score_batch(easy_items[0]["problem"], [sample_traj] * 4)
    torch.cuda.synchronize()
    prm_ms_bs4 = round((time.perf_counter() - ts) * 1000.0, 2)
    vram_after_prm = _vram_stats()
    report["stages"]["dual_model_co_residency"] = {
        "prm_load_time_s": t_load_prm,
        "combined_resident_vram": vram_dual,
        "after_prm_scoring_vram": vram_after_prm,
        "prm_latency_bs1_ms_runs": prm_ms_bs1,
        "prm_latency_bs1_avg_ms": round(sum(prm_ms_bs1) / len(prm_ms_bs1), 2),
        "prm_latency_long_bs1_ms_runs": prm_ms_long,
        "prm_latency_long_bs1_avg_ms": round(sum(prm_ms_long) / len(prm_ms_long), 2),
        "prm_latency_long_approx_tokens": len(prm.tokenizer.encode(realistic_traj)),
        "prm_latency_bs4_ms": prm_ms_bs4,
        "prm_sample_score": sc[0],
    }
    print(
        f"  PRM latency: short bs=1 avg={report['stages']['dual_model_co_residency']['prm_latency_bs1_avg_ms']} ms | "
        f"long (~{report['stages']['dual_model_co_residency']['prm_latency_long_approx_tokens']}t) bs=1 avg="
        f"{report['stages']['dual_model_co_residency']['prm_latency_long_bs1_avg_ms']} ms | "
        f"bs=4={prm_ms_bs4} ms | PeakVRAM={vram_after_prm['peak_alloc_mib']} MiB",
        flush=True,
    )

    print("\n=== [Stage 3] Live End-to-End Hybrid Macro-A* Search on Hard L4 Problem (Dual-Model on RTX 4060 8GB) ===", flush=True)
    hybrid = HybridPRMLogProbScorer(prm, LogProbHeuristicScorer(), prm_weight=0.5)
    torch.cuda.synchronize()
    t_s2 = time.perf_counter()
    res = solve_batch_astar(
        generator,
        hybrid,
        [hard_item],
        expand_k=2,
        max_expansions=8,
        max_depth=6,
        max_step_tokens=280,
        token_budget=3072,
        cost_norm=2500.0,
        lambda_h=2.5,
        target_terminals=3,
    )[0]
    torch.cuda.synchronize()
    dt_s2 = round(time.perf_counter() - t_s2, 2)
    ver = verify_math_response(
        f"\\boxed{{{res.extracted_answer}}}" if res.extracted_answer else res.final_response,
        hard_item["answer"],
    )
    vram_after_astar = _vram_stats()
    report["stages"]["live_dual_model_astar_l4"] = {
        "problem_id": hard_item["id"],
        "level": hard_item["level"],
        "gold_answer": hard_item["answer"],
        "extracted_answer": res.extracted_answer,
        "is_correct": ver.is_correct,
        "total_completion_tokens": res.total_completion_tokens,
        "num_nodes": len(res.nodes),
        "wall_time_s": dt_s2,
        "effective_tps": round(res.total_completion_tokens / max(dt_s2, 1e-6), 2),
        "vram": vram_after_astar,
    }
    print(
        f"  Live Macro-A* on RTX 4060: id={hard_item['id']} | correct={ver.is_correct} | "
        f"tok={res.total_completion_tokens} | nodes={len(res.nodes)} | wall={dt_s2}s | "
        f"PeakVRAM={vram_after_astar['peak_alloc_mib']} MiB / 8188 MiB",
        flush=True,
    )

    # Stage 4: Verify Budget-GRPO LoRA merged adapter zero-overhead standalone residency
    if grpo_adapter.exists():
        print("\n=== [Stage 4] Budget-GRPO LoRA Merged Adapter Zero-Overhead Check on RTX 4060 ===", flush=True)
        del hybrid, prm, generator
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        from peft import PeftModel

        gen_grpo = HFStepGenerator(model_id=policy_src, dtype="bfloat16", device="cuda")
        gen_grpo.model = PeftModel.from_pretrained(gen_grpo.model, str(grpo_adapter)).merge_and_unload()
        gen_grpo.model.eval()
        vram_grpo = _vram_stats()
        ts = time.perf_counter()
        cand_g = gen_grpo.generate_full_multi(
            [(easy_items[0]["problem"], "")],
            num_return_sequences=1,
            max_new_tokens=512,
            temperature=0.6,
            do_sample=True,
            enable_thinking=True,
        )[0][0]
        torch.cuda.synchronize()
        dt_g = round(time.perf_counter() - ts, 2)
        report["stages"]["grpo_merged_bf16"] = {
            "resident_vram": vram_grpo,
            "peak_vram": _vram_stats(),
            "sample_tokens": cand_g.num_tokens,
            "sample_wall_s": dt_g,
            "sample_tps": round(cand_g.num_tokens / max(dt_g, 1e-6), 2),
        }
        print(
            f"  Merged Budget-GRPO: resident={vram_grpo['alloc_mib']} MiB | "
            f"peak={report['stages']['grpo_merged_bf16']['peak_vram']['peak_alloc_mib']} MiB | "
            f"speed={report['stages']['grpo_merged_bf16']['sample_tps']} tok/s",
            flush=True,
        )

    out_path = out_dir / "rtx4060_benchmark.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== SAVED RTX 4060 BENCHMARK -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
