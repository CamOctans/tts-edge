"""Unified resumable single-pass evaluator for Base, GRPO LoRA, and 9B reference models.

Logs per-sample accuracy, truncation, unclosed </think>, loop rate, self-doubt counts,
token breakdown (thinking vs answer), latency, throughput, and peak VRAM.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from tts_edge.eval.math_verifier import analyze_thinking_loops, verify_math_response
from tts_edge.models.qwen35_runner import Qwen35Runner
from tts_edge.utils.logging_utils import append_jsonl, get_hardware_metadata, read_jsonl, set_seed


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_level: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_level[int(r["level"])].append(r)

    def _agg(items: list[dict[str, Any]]) -> dict[str, Any]:
        m = max(len(items), 1)
        return {
            "n": len(items),
            "accuracy": round(sum(1 for x in items if x["is_correct"]) / m, 4),
            "boxed_rate": round(sum(1 for x in items if x["has_boxed"]) / m, 4),
            "truncated_rate": round(sum(1 for x in items if x["truncated"]) / m, 4),
            "unclosed_think_rate": round(sum(1 for x in items if x["unclosed_think"]) / m, 4),
            "loop_rate": round(sum(1 for x in items if x["is_looping"]) / m, 4),
            "avg_self_doubt": round(sum(x["self_doubt_count"] for x in items) / m, 2),
            "avg_completion_tokens": round(sum(x["completion_tokens"] for x in items) / m, 1),
            "avg_think_tokens": round(sum(x["think_tokens"] for x in items) / m, 1),
            "avg_answer_tokens": round(sum(x["answer_tokens"] for x in items) / m, 1),
            "avg_latency_s": round(sum(x["latency_s"] for x in items) / m, 2),
        }

    return {
        "overall": _agg(records),
        "by_level": {f"L{lvl}": _agg(by_level[lvl]) for lvl in sorted(by_level.keys())},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-pass evaluation for Base / GRPO / Reference models.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-2B")
    parser.add_argument("--policy-adapter", type=str, default=None)
    parser.add_argument("--dataset", type=str, default="data/math500_pilot50.jsonl")
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--do-sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--out-dir", type=str, default="results/grpo_eval")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / f"{args.run_name}_traces.jsonl"
    summary_path = out_dir / f"{args.run_name}_summary.json"

    dataset = read_jsonl(args.dataset)
    if args.limit > 0:
        dataset = dataset[: args.limit]

    existing = read_jsonl(trace_path) if trace_path.exists() else []
    done_ids = {r["id"] for r in existing}
    remaining = [x for x in dataset if x["id"] not in done_ids]

    print(
        f"[EvalSingle] {args.run_name} | model={args.model} | adapter={args.policy_adapter} | "
        f"thinking={args.enable_thinking} | max_tok={args.max_new_tokens} | rem={len(remaining)}/{len(dataset)}",
        flush=True,
    )

    runner = Qwen35Runner(
        model_id=args.model,
        dtype="bfloat16",
        device="cuda",
        adapter_path=args.policy_adapter,
    )
    print(f"[EvalSingle] Loaded | LoadVRAM={runner.load_vram_mib} MiB", flush=True)

    t_all = time.perf_counter()
    for start in range(0, len(remaining), args.batch_size):
        chunk = remaining[start : start + args.batch_size]
        t0 = time.perf_counter()
        outs = runner.generate_batch(
            [x["problem"] for x in chunk],
            enable_thinking=args.enable_thinking,
            max_new_tokens=args.max_new_tokens,
            do_sample=args.do_sample,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
        )
        for item, out in zip(chunk, outs):
            ver = verify_math_response(out.raw_output, item["answer"])
            ld = analyze_thinking_loops(out.raw_output, truncated=out.truncated)
            rec = {
                "id": item["id"],
                "level": item["level"],
                "subject": item["subject"],
                "run_name": args.run_name,
                "enable_thinking": args.enable_thinking,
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

        done_n = start + len(chunk)
        ch_acc = sum(1 for r in existing[-len(chunk) :] if r["is_correct"]) / max(len(chunk), 1)
        ch_uncl = sum(1 for r in existing[-len(chunk) :] if r["unclosed_think"]) / max(len(chunk), 1)
        print(
            f"  [{args.run_name}] {done_n}/{len(remaining)} | dt={time.perf_counter()-t0:.1f}s | "
            f"chunk_acc={ch_acc*100:.0f}% | chunk_unclosed={ch_uncl*100:.0f}%",
            flush=True,
        )

    active_ids = {x["id"] for x in dataset}
    recs = [r for r in existing if r["id"] in active_ids]
    summ = summarize_records(recs)
    payload = {
        "hardware": get_hardware_metadata(),
        "run_name": args.run_name,
        "model": args.model,
        "policy_adapter": args.policy_adapter,
        "dataset": args.dataset,
        "enable_thinking": args.enable_thinking,
        "max_new_tokens": args.max_new_tokens,
        "do_sample": args.do_sample,
        "temperature": args.temperature,
        "wall_time_total_s": round(time.perf_counter() - t_all, 1),
        "peak_vram_mib": runner.peak_vram_mib,
        "summary": summ,
    }
    summary_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    ov = summ["overall"]
    print(
        f"\n=== [{args.run_name}] Acc={ov['accuracy']*100:.1f}% | Unclosed={ov['unclosed_think_rate']*100:.1f}% | "
        f"Loop={ov['loop_rate']*100:.1f}% | SelfDoubt={ov['avg_self_doubt']:.2f} | "
        f"AvgTok={ov['avg_completion_tokens']:.1f} (Thk={ov['avg_think_tokens']:.1f}) | "
        f"Wall={payload['wall_time_total_s']:.1f}s -> {summary_path} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
