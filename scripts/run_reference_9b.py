"""Run same-family large-model reference baseline (Qwen/Qwen3.5-9B) on MATH-500 and AMC23."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from tts_edge.eval.math_verifier import analyze_thinking_loops, verify_math_response
from tts_edge.models.qwen35_runner import Qwen35Runner
from tts_edge.utils.logging_utils import append_jsonl, get_hardware_metadata, read_jsonl, set_seed


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_lvl: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_lvl[int(r["level"])].append(r)

    def _agg(items: list[dict[str, Any]]) -> dict[str, Any]:
        m = len(items)
        return {
            "n": m,
            "accuracy": round(sum(1 for x in items if x["is_correct"]) / m, 4),
            "boxed_rate": round(sum(1 for x in items if x["has_boxed"]) / m, 4),
            "truncated_rate": round(sum(1 for x in items if x["truncated"]) / m, 4),
            "unclosed_think_rate": round(sum(1 for x in items if x["unclosed_think"]) / m, 4),
            "loop_rate": round(sum(1 for x in items if x["is_looping"]) / m, 4),
            "avg_self_doubt": round(sum(x["self_doubt_count"] for x in items) / m, 2),
            "avg_completion_tokens": round(sum(x["completion_tokens"] for x in items) / m, 1),
            "avg_latency_s": round(sum(x["latency_s"] for x in items) / m, 2),
        }

    return {
        "overall": _agg(records),
        "by_level": {f"L{k}": _agg(by_lvl[k]) for k in sorted(by_lvl.keys())},
    }


def eval_mode(
    runner: Qwen35Runner,
    dataset: list[dict[str, Any]],
    mode_name: str,
    enable_thinking: bool,
    max_new_tokens: int,
    do_sample: bool,
    batch_size: int,
    out_dir: Path,
    seed: int = 42,
) -> dict[str, Any]:
    set_seed(seed)
    trace_path = out_dir / f"{mode_name}_traces.jsonl"
    existing = read_jsonl(trace_path) if trace_path.exists() else []
    done_ids = {r["id"] for r in existing}
    remaining = [x for x in dataset if x["id"] not in done_ids]

    t0 = time.perf_counter()
    print(f"\n>>> [{mode_name}] remaining={len(remaining)}/{len(dataset)} bs={batch_size} max_tok={max_new_tokens}", flush=True)

    for start in range(0, len(remaining), batch_size):
        batch = remaining[start : start + batch_size]
        outs = runner.generate_batch(
            [x["problem"] for x in batch],
            enable_thinking=enable_thinking,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
        )
        print(
            f"  batch {start+1}-{start+len(batch)}/{len(remaining)} | "
            f"agg={outs[0].tokens_per_sec:.1f} tok/s | vram_peak={runner.peak_vram_mib:.0f} MiB",
            flush=True,
        )
        for item, out in zip(batch, outs):
            ver = verify_math_response(out.raw_output, item["answer"])
            ld = analyze_thinking_loops(out.raw_output, truncated=out.truncated)
            rec = {
                "id": item["id"],
                "level": item["level"],
                "subject": item["subject"],
                "mode": mode_name,
                "enable_thinking": enable_thinking,
                "gold_answer": item["answer"],
                "extracted_answer": ver.extracted_answer,
                "is_correct": ver.is_correct,
                "has_boxed": ver.has_boxed,
                "verify_method": ver.method,
                "prompt_tokens": out.prompt_tokens,
                "completion_tokens": out.completion_tokens,
                "think_tokens": out.think_tokens,
                "answer_tokens": out.answer_tokens,
                "truncated": out.truncated,
                "has_think_start": ld.has_think_start,
                "has_think_end": ld.has_think_end,
                "unclosed_think": ld.unclosed_think,
                "is_looping": ld.is_looping,
                "max_ngram_repeats": ld.max_ngram_repeats,
                "repeated_line_ratio": ld.repeated_line_ratio,
                "self_doubt_count": ld.self_doubt_count,
                "latency_s": out.latency_s,
                "batch_agg_tps": out.tokens_per_sec,
                "raw_output": out.raw_output,
            }
            append_jsonl(trace_path, rec)
            existing.append(rec)

    active_ids = {x["id"] for x in dataset}
    recs = [r for r in existing if r["id"] in active_ids]
    summ = summarize(recs)
    summ["wall_time_s"] = round(time.perf_counter() - t0, 1)
    summ["peak_vram_mib"] = runner.peak_vram_mib
    ov = summ["overall"]
    print(
        f"=== [{mode_name}] Acc={ov['accuracy']*100:.1f}% | Trunc={ov['truncated_rate']*100:.1f}% | "
        f"Uncls={ov['unclosed_think_rate']*100:.1f}% | Loop={ov['loop_rate']*100:.1f}% | AvgTok={ov['avg_completion_tokens']:.1f}",
        flush=True,
    )
    return summ


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Qwen3.5-9B reference baseline.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-9B")
    parser.add_argument("--math-file", type=str, default="data/math500_pilot50.jsonl")
    parser.add_argument("--amc-file", type=str, default="data/amc23.jsonl")
    parser.add_argument("--out-dir", type=str, default="results/ref_9b")
    parser.add_argument("--batch-size", type=int, default=5)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Ref9B] Loading {args.model} (bfloat16) ...", flush=True)
    runner = Qwen35Runner(model_id=args.model, dtype="bfloat16", device="cuda")
    print(f"[Ref9B] Loaded {runner.model.__class__.__name__} | Model VRAM: {runner.load_vram_mib} MiB", flush=True)

    math_ds = read_jsonl(args.math_file)
    amc_ds = read_jsonl(args.amc_file)

    summary_path = out_dir / "ref_9b_summary.json"
    all_summary: dict[str, Any] = {
        "hardware": {**get_hardware_metadata(), "model_id": args.model, "load_vram_mib": runner.load_vram_mib},
        "modes": {},
    }

    all_summary["modes"]["math50_non_thinking_1024"] = eval_mode(
        runner, math_ds, "math50_non_thinking_1024", False, 1024, False, args.batch_size, out_dir
    )
    summary_path.write_text(json.dumps(all_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    all_summary["modes"]["math50_thinking_2048"] = eval_mode(
        runner, math_ds, "math50_thinking_2048", True, 2048, True, args.batch_size, out_dir
    )
    summary_path.write_text(json.dumps(all_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    all_summary["modes"]["amc23_non_thinking_1536"] = eval_mode(
        runner, amc_ds, "amc23_non_thinking_1536", False, 1536, False, args.batch_size, out_dir
    )
    summary_path.write_text(json.dumps(all_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== ALL 9B REFERENCE MODES DONE ===", flush=True)


if __name__ == "__main__":
    main()
