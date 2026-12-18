"""Unified benchmark runner for Classical Search & Adaptive Test-Time Scaling on MATH-500 / AMC23.

Supports both pluggable LogProbHeuristicScorer and trained Qwen3.5-0.8B LoRA PRM scorer,
with lockstep multi-tree batching for 4x-5x faster GPU evaluation on Colab L4/A100.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from tqdm import tqdm

from tts_edge.eval.math_verifier import verify_math_response
from tts_edge.models.prm_model import HybridPRMLogProbScorer, Qwen35PRMScorer
from tts_edge.search import LogProbHeuristicScorer
from tts_edge.search.batch_engines import (
    solve_batch_astar,
    solve_batch_beam,
    solve_batch_majority,
    solve_batch_mcts,
)
from tts_edge.search.step_generator import HFStepGenerator
from tts_edge.utils.logging_utils import append_jsonl, get_hardware_metadata, read_jsonl, set_seed


def summarize_search_traces(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_lvl: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_lvl[int(r["level"])].append(r)

    def _agg(items: list[dict[str, Any]]) -> dict[str, Any]:
        m = len(items)
        out: dict[str, Any] = {
            "n": m,
            "accuracy": round(sum(1 for x in items if x["is_correct"]) / m, 4),
            "avg_tokens": round(sum(x["total_completion_tokens"] for x in items) / m, 1),
            "avg_calls": round(sum(x["num_model_calls"] for x in items) / m, 2),
            "avg_nodes": round(sum(x["num_nodes"] for x in items) / m, 1),
            "avg_wall_s": round(sum(x["wall_time_s"] for x in items) / m, 2),
        }
        if any("majority_correct" in x for x in items):
            out["majority_acc"] = round(sum(1 for x in items if x.get("majority_correct")) / m, 4)
            out["best_of_n_acc"] = round(sum(1 for x in items if x.get("best_of_n_correct")) / m, 4)
            out["weighted_majority_acc"] = round(sum(1 for x in items if x.get("weighted_majority_correct")) / m, 4)
            if any("majority4_correct" in x for x in items):
                out["majority4_acc"] = round(sum(1 for x in items if x.get("majority4_correct")) / m, 4)
                out["weighted_majority4_acc"] = round(sum(1 for x in items if x.get("weighted_majority4_correct")) / m, 4)
        return out

    return {
        "overall": _agg(records),
        "by_level": {f"L{k}": _agg(by_lvl[k]) for k in sorted(by_lvl.keys())},
    }


def run_algo_batched(
    algo: str,
    generator: HFStepGenerator,
    scorer: Any,
    batch_items: list[dict[str, Any]],
    budget: int,
    enable_thinking: bool,
):
    if algo == "majority8":
        return solve_batch_majority(
            generator, scorer, batch_items, num_samples=8, max_new_tokens=1024, temperature=0.7, enable_thinking=enable_thinking
        )
    if algo == "majority4":
        return solve_batch_majority(
            generator, scorer, batch_items, num_samples=4, max_new_tokens=1024, temperature=0.7, enable_thinking=enable_thinking
        )
    if algo == "beam":
        return solve_batch_beam(
            generator, scorer, batch_items, beam_width=3, expand_k=2, max_depth=6, max_step_tokens=280, token_budget=budget, enable_thinking=enable_thinking
        )
    if algo == "astar":
        return solve_batch_astar(
            generator, scorer, batch_items, expand_k=2, max_expansions=10, max_depth=7, max_step_tokens=280, token_budget=budget, cost_norm=2500.0, lambda_h=2.5, target_terminals=4, enable_thinking=enable_thinking
        )
    if algo == "mcts":
        return solve_batch_mcts(
            generator, scorer, batch_items, num_simulations=10, expand_k=2, max_depth=7, max_step_tokens=280, token_budget=budget, c_puct=1.25, enable_thinking=enable_thinking
        )
    raise ValueError(f"Unknown algorithm: {algo}")


def default_batch_problems(algo: str) -> int:
    return {"majority8": 4, "majority4": 6, "beam": 5, "astar": 10, "mcts": 10}.get(algo, 4)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Batched Classical Search Evaluation.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-2B")
    parser.add_argument("--policy-adapter", type=str, default=None, help="Optional PEFT LoRA adapter for Policy (e.g. GRPO).")
    parser.add_argument("--prm-base", type=str, default=None, help="Optional PRM base model (e.g. Qwen/Qwen3.5-0.8B).")
    parser.add_argument("--prm-adapter", type=str, default=None, help="Optional PRM LoRA adapter path.")
    parser.add_argument("--prm-weight", type=float, default=1.0, help="Weight on PRM vs LogProb in Hybrid mode (0..1).")
    parser.add_argument("--batch-problems", type=int, default=0, help="Override batched problems per step (0=auto).")
    parser.add_argument("--dataset", type=str, default="data/math500_pilot50.jsonl")
    parser.add_argument("--algos", nargs="+", default=["majority8", "beam", "astar", "mcts"])
    parser.add_argument("--budget", type=int, default=4096)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--out-dir", type=str, default="results/search_pilot_heuristic")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = read_jsonl(args.dataset)
    if args.limit > 0:
        dataset = dataset[: args.limit]

    print(f"[SearchEval] Loading policy {args.model} (adapter={args.policy_adapter}) ...", flush=True)
    generator = HFStepGenerator(model_id=args.model, dtype="bfloat16", device="cuda")
    if args.policy_adapter:
        from peft import PeftModel

        generator.model = PeftModel.from_pretrained(generator.model, args.policy_adapter).merge_and_unload()
        generator.model.eval()
        print(f"[SearchEval] Merged Policy LoRA adapter: {args.policy_adapter}", flush=True)

    if args.prm_base:
        prm_only = Qwen35PRMScorer(
            base_model_id=args.prm_base,
            adapter_path=args.prm_adapter,
            dtype="bfloat16",
            device="cuda",
            aggregation="last",
        )
        if args.prm_weight < 1.0:
            scorer: Any = HybridPRMLogProbScorer(prm_only, LogProbHeuristicScorer(), prm_weight=args.prm_weight)
            scorer_label = f"Hybrid({args.prm_weight:.2f}*PRM+{1-args.prm_weight:.2f}*LogProb)"
        else:
            scorer = prm_only
            scorer_label = f"PRM({args.prm_base}, adapter={args.prm_adapter})"
    else:
        scorer = LogProbHeuristicScorer()
        scorer_label = "LogProbHeuristicScorer"
    print(f"[SearchEval] Scorer: {scorer_label}", flush=True)

    summary_path = out_dir / "search_summary.json"
    all_summary: dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.exists()
        else {
            "hardware": get_hardware_metadata(),
            "model": args.model,
            "policy_adapter": args.policy_adapter,
            "scorer": scorer_label,
            "dataset": args.dataset,
            "algos": {},
        }
    )

    for algo in args.algos:
        set_seed(args.seed)
        trace_path = out_dir / f"{algo}_traces.jsonl"
        existing = read_jsonl(trace_path) if trace_path.exists() else []
        done_ids = {r["id"] for r in existing}
        remaining = [x for x in dataset if x["id"] not in done_ids]
        bp = args.batch_problems if args.batch_problems > 0 else default_batch_problems(algo)
        print(f"\n>>> Running {algo} | remaining={len(remaining)}/{len(dataset)} | batch_problems={bp}", flush=True)

        t_start = time.perf_counter()
        for start in range(0, len(remaining), bp):
            chunk = remaining[start : start + bp]
            t_ch = time.perf_counter()
            results = run_algo_batched(algo, generator, scorer, chunk, budget=args.budget, enable_thinking=args.enable_thinking)
            for item, res in zip(chunk, results):
                ver = verify_math_response(
                    f"\\boxed{{{res.extracted_answer}}}" if res.extracted_answer else res.final_response,
                    item["answer"],
                )
                rec: dict[str, Any] = {
                    "id": item["id"],
                    "level": item["level"],
                    "subject": item["subject"],
                    "algorithm": algo,
                    "gold_answer": item["answer"],
                    "extracted_answer": res.extracted_answer,
                    "is_correct": ver.is_correct,
                    "verify_method": ver.method,
                    "total_completion_tokens": res.total_completion_tokens,
                    "num_model_calls": res.num_model_calls,
                    "num_nodes_expanded": res.num_nodes_expanded,
                    "num_nodes": len(res.nodes),
                    "wall_time_s": res.wall_time_s,
                    "selected_node_id": res.selected_node_id,
                    "metadata": res.metadata,
                    "nodes": res.nodes,
                }
                if "majority_answer" in res.metadata:
                    for key, field in (
                        ("majority_answer", "majority_correct"),
                        ("best_of_n_answer", "best_of_n_correct"),
                        ("weighted_majority_answer", "weighted_majority_correct"),
                        ("majority4_answer", "majority4_correct"),
                        ("weighted_majority4_answer", "weighted_majority4_correct"),
                    ):
                        if key in res.metadata:
                            ans = res.metadata.get(key, "")
                            rec[field] = verify_math_response(f"\\boxed{{{ans}}}", item["answer"]).is_correct if ans else False
                append_jsonl(trace_path, rec)
                existing.append(rec)

            done_so_far = start + len(chunk)
            chunk_acc = sum(1 for r in existing[-len(chunk) :] if r["is_correct"]) / len(chunk)
            print(
                f"  [{algo}] {done_so_far}/{len(remaining)} | dt={time.perf_counter()-t_ch:.1f}s | chunk_acc={chunk_acc*100:.0f}%",
                flush=True,
            )

        active_ids = {x["id"] for x in dataset}
        algo_recs = [r for r in existing if r["id"] in active_ids]
        summ = summarize_search_traces(algo_recs)
        summ["wall_time_total_s"] = round(time.perf_counter() - t_start, 1)
        all_summary["algos"][algo] = summ
        summary_path.write_text(json.dumps(all_summary, indent=2, ensure_ascii=False), encoding="utf-8")

        ov = summ["overall"]
        print(
            f"=== [{algo}] Acc={ov['accuracy']*100:.1f}% | AvgTok={ov['avg_tokens']:.1f} | "
            f"AvgNodes={ov['avg_nodes']:.1f} | Wall={summ['wall_time_total_s']:.1f}s ===",
            flush=True,
        )
        if "majority_acc" in ov:
            print(
                f"    Maj@4={ov.get('majority4_acc',0)*100:.1f}% | WMaj@4={ov.get('weighted_majority4_acc',0)*100:.1f}% | "
                f"Maj@8={ov['majority_acc']*100:.1f}% | BoN@8={ov['best_of_n_acc']*100:.1f}% | WMaj@8={ov['weighted_majority_acc']*100:.1f}%",
                flush=True,
            )


if __name__ == "__main__":
    main()
