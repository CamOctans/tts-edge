"""Run the 50-problem stratified MATH-500 Pilot Study on Qwen3.5-2B (local RTX 4060 or Colab)."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml
from tqdm import tqdm

from tts_edge.eval.math_verifier import analyze_thinking_loops, verify_math_response
from tts_edge.models.qwen35_runner import Qwen35Runner
from tts_edge.utils.logging_utils import append_jsonl, get_hardware_metadata, read_jsonl, set_seed


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {}

    by_level: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_level[int(r["level"])].append(r)

    def _agg(items: list[dict[str, Any]]) -> dict[str, Any]:
        m = len(items)
        return {
            "n": m,
            "accuracy": round(sum(1 for x in items if x["is_correct"]) / m, 4),
            "boxed_rate": round(sum(1 for x in items if x["has_boxed"]) / m, 4),
            "truncated_rate": round(sum(1 for x in items if x["truncated"]) / m, 4),
            "unclosed_think_rate": round(sum(1 for x in items if x["unclosed_think"]) / m, 4),
            "loop_rate": round(sum(1 for x in items if x["is_looping"]) / m, 4),
            "avg_completion_tokens": round(sum(x["completion_tokens"] for x in items) / m, 1),
            "avg_think_tokens": round(sum(x["think_tokens"] for x in items) / m, 1),
            "avg_answer_tokens": round(sum(x["answer_tokens"] for x in items) / m, 1),
            "avg_latency_s": round(sum(x["latency_s"] for x in items) / m, 2),
        }

    return {
        "overall": _agg(records),
        "by_level": {f"L{lvl}": _agg(by_level[lvl]) for lvl in sorted(by_level.keys())},
    }


def print_summary_table(mode_name: str, summary: dict[str, Any]) -> None:
    print(f"\n================ {mode_name} ================")
    header = f"{'Split':<8} {'N':>3} {'Acc%':>7} {'Trunc%':>7} {'Loop%':>7} {'Uncls%':>7} {'AvgTok':>8} {'ThkTok':>8} {'Lat(s)':>7}"
    print(header)
    print("-" * len(header))

    def _fmt_row(label: str, d: dict[str, Any]) -> str:
        return (
            f"{label:<8} {d['n']:>3d} "
            f"{d['accuracy']*100:>6.1f}% "
            f"{d['truncated_rate']*100:>6.1f}% "
            f"{d['loop_rate']*100:>6.1f}% "
            f"{d['unclosed_think_rate']*100:>6.1f}% "
            f"{d['avg_completion_tokens']:>8.1f} "
            f"{d['avg_think_tokens']:>8.1f} "
            f"{d['avg_latency_s']:>7.2f}"
        )

    for lvl_key, lvl_stats in summary.get("by_level", {}).items():
        print(_fmt_row(lvl_key, lvl_stats))
    print("-" * len(header))
    print(_fmt_row("ALL", summary["overall"]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Qwen3.5-2B Pilot Study on MATH-500.")
    parser.add_argument("--config", type=str, default="configs/pilot_qwen35.yaml")
    parser.add_argument("--limit", type=int, default=0, help="Optional problem limit for smoke test.")
    parser.add_argument("--modes", nargs="*", default=None, help="Optional subset of mode names.")
    parser.add_argument("--skip-profile", action="store_true", help="Skip batch=1 single-stream micro-profile.")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    set_seed(int(cfg["seed"]))

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = read_jsonl(cfg["data"]["pilot_file"])
    if args.limit > 0:
        dataset = dataset[: args.limit]

    local_dir = cfg["model"].get("local_policy_dir")
    load_source = local_dir if (local_dir and Path(local_dir).exists()) else cfg["model"]["policy_id"]
    print(f"[Pilot] Loading {cfg['model']['policy_id']} from {load_source} ({cfg['model']['dtype']}) on {cfg['model']['device']} ...")
    runner = Qwen35Runner(
        model_id=load_source,
        dtype=cfg["model"]["dtype"],
        device=cfg["model"]["device"],
    )
    print(
        f"[Pilot] Loaded {cfg['model']['policy_id']} | "
        f"Model Class: {runner.model.__class__.__name__} | "
        f"Model VRAM: {runner.load_vram_mib} MiB"
    )

    hw_meta = get_hardware_metadata()
    hw_meta["model_id"] = cfg["model"]["policy_id"]
    hw_meta["model_class"] = runner.model.__class__.__name__
    hw_meta["dtype"] = cfg["model"]["dtype"]
    hw_meta["load_vram_mib"] = runner.load_vram_mib

    # Optional single-stream latency micro-profile (batch_size=1)
    single_stream_stats: dict[str, Any] = {}
    if not args.skip_profile:
        prof_cfg = cfg.get("single_stream_profile", {})
        n_prof = min(int(prof_cfg.get("num_samples", 3)), len(dataset))
        max_tok = int(prof_cfg.get("max_new_tokens", 512))
        print(f"[Pilot] Running single-stream (batch=1) latency micro-profile on {n_prof} problems ...")
        tps_list = []
        for item in dataset[:n_prof]:
            res = runner.generate_batch(
                [item["problem"]],
                enable_thinking=False,
                max_new_tokens=max_tok,
                do_sample=False,
            )[0]
            tps_list.append(res.tokens_per_sec)
        single_stream_stats = {
            "num_samples": n_prof,
            "avg_tokens_per_sec_bs1": round(sum(tps_list) / max(len(tps_list), 1), 2),
            "per_sample_tps_bs1": tps_list,
            "peak_vram_mib_bs1": runner.peak_vram_mib,
        }
        print(f"[Pilot] Single-stream (bs=1) speed: {single_stream_stats['avg_tokens_per_sec_bs1']} tok/s | Peak VRAM: {runner.peak_vram_mib} MiB")

    all_summaries: dict[str, Any] = {
        "hardware": hw_meta,
        "single_stream_profile": single_stream_stats,
        "modes": {},
    }

    selected_modes = set(args.modes) if args.modes else None
    for mode_cfg in cfg["modes"]:
        mode_name = mode_cfg["name"]
        if selected_modes and mode_name not in selected_modes:
            continue

        set_seed(int(cfg["seed"]))
        trace_path = out_dir / f"{mode_name}_traces.jsonl"

        # Support resuming interrupted runs cleanly
        completed_ids: set[str] = set()
        existing_records: list[dict[str, Any]] = []
        if trace_path.exists():
            existing_records = read_jsonl(trace_path)
            completed_ids = {r["id"] for r in existing_records}
            print(f"[{mode_name}] Resuming: found {len(completed_ids)} already completed traces.")

        remaining = [item for item in dataset if item["id"] not in completed_ids]
        batch_size = int(mode_cfg.get("batch_size", 4))

        pbar = tqdm(total=len(remaining), desc=f"{mode_name}", unit="prob")
        for start in range(0, len(remaining), batch_size):
            batch_items = remaining[start : start + batch_size]
            outputs = runner.generate_batch(
                [x["problem"] for x in batch_items],
                enable_thinking=bool(mode_cfg.get("enable_thinking", False)),
                max_new_tokens=int(mode_cfg.get("max_new_tokens", 1024)),
                do_sample=bool(mode_cfg.get("do_sample", False)),
                temperature=float(mode_cfg.get("temperature", 0.6)),
                top_p=float(mode_cfg.get("top_p", 0.95)),
                top_k=int(mode_cfg.get("top_k", 20)),
            )

            for item, out in zip(batch_items, outputs):
                ver = verify_math_response(out.raw_output, item["answer"])
                loop_diag = analyze_thinking_loops(out.raw_output, truncated=out.truncated)

                rec = {
                    "id": item["id"],
                    "level": item["level"],
                    "subject": item["subject"],
                    "mode": mode_name,
                    "enable_thinking": bool(mode_cfg.get("enable_thinking", False)),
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
                    "has_think_start": loop_diag.has_think_start,
                    "has_think_end": loop_diag.has_think_end,
                    "unclosed_think": loop_diag.unclosed_think,
                    "is_looping": loop_diag.is_looping,
                    "max_ngram_repeats": loop_diag.max_ngram_repeats,
                    "repeated_line_ratio": loop_diag.repeated_line_ratio,
                    "self_doubt_count": loop_diag.self_doubt_count,
                    "latency_s": out.latency_s,
                    "batch_agg_tps": out.tokens_per_sec,
                    "raw_output": out.raw_output,
                }
                append_jsonl(trace_path, rec)
                existing_records.append(rec)
            pbar.update(len(batch_items))
        pbar.close()

        # Filter to the active dataset IDs in case --limit was used
        active_ids = {item["id"] for item in dataset}
        mode_records = [r for r in existing_records if r["id"] in active_ids]
        summary = summarize_records(mode_records)
        summary["peak_vram_mib"] = runner.peak_vram_mib
        summary["trace_file"] = str(trace_path)
        all_summaries["modes"][mode_name] = summary
        print_summary_table(mode_name, summary)

    summary_path = out_dir / "pilot_summary.json"
    summary_path.write_text(json.dumps(all_summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Pilot] Saved full summary -> {summary_path}")


if __name__ == "__main__":
    main()
