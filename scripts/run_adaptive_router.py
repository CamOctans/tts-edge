"""Adaptive System-1 / System-2 Compute Router: Exact Pareto Sweep & Live Batched Evaluation (RQ3).

Two modes:
  1. --mode sweep: Given paired System-1 traces (with PRM & LogProb scores) and System-2 search traces,
     sweeps tau in [0.0, 1.01] and computes exact Accuracy vs. Avg Tokens, per-level escalation rate,
     and compares Truncation-Only vs. LogProb-Router vs. PRM-Router.
  2. --mode live: Runs genuine end-to-end batched Adaptive Routing on a dataset (e.g. full MATH-500 or AMC23):
     System-1 greedy pass on all items -> PRM / LogProb confidence gate -> System-2 batched search
     ONLY on escalated items, saving full JSONL traces & per-level routing telemetry.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from tts_edge.eval.math_verifier import extract_last_boxed, verify_math_response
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


def _eval_threshold(
    s1_by_id: dict[str, dict[str, Any]],
    s2_by_id: dict[str, dict[str, Any]],
    score_key: str,
    tau: float,
) -> dict[str, Any]:
    shared_ids = sorted(set(s1_by_id.keys()) & set(s2_by_id.keys()))
    by_lvl: dict[int, list[dict[str, Any]]] = defaultdict(list)
    rows: list[dict[str, Any]] = []

    for pid in shared_ids:
        r1 = s1_by_id[pid]
        r2 = s2_by_id[pid]
        sc = float(r1.get(score_key, 0.0))
        accept_s1 = (not bool(r1.get("truncated", False))) and bool(r1.get("has_boxed", False)) and (sc >= tau)
        if accept_s1:
            rec = {
                "id": pid,
                "level": int(r1["level"]),
                "routed_to": "system1",
                "is_correct": bool(r1["is_correct"]),
                "tokens": int(r1["completion_tokens"]),
                "wall_s": float(r1.get("wall_time_s", r1.get("latency_s", 0.0))),
            }
        else:
            rec = {
                "id": pid,
                "level": int(r1["level"]),
                "routed_to": "system2",
                "is_correct": bool(r2["is_correct"]),
                "tokens": int(r1["completion_tokens"]) + int(r2["total_completion_tokens"]),
                "wall_s": float(r1.get("wall_time_s", r1.get("latency_s", 0.0))) + float(r2.get("wall_time_s", 0.0)),
            }
        rows.append(rec)
        by_lvl[rec["level"]].append(rec)

    def _agg(items: list[dict[str, Any]]) -> dict[str, Any]:
        m = max(len(items), 1)
        return {
            "n": len(items),
            "accuracy": round(sum(1 for x in items if x["is_correct"]) / m, 4),
            "avg_tokens": round(sum(x["tokens"] for x in items) / m, 1),
            "avg_wall_s": round(sum(x["wall_s"] for x in items) / m, 2),
            "s2_escalation_rate": round(sum(1 for x in items if x["routed_to"] == "system2") / m, 4),
        }

    return {
        "tau": round(tau, 3),
        "overall": _agg(rows),
        "by_level": {f"L{k}": _agg(by_lvl[k]) for k in sorted(by_lvl.keys())},
    }


def run_sweep_mode(args: argparse.Namespace) -> None:
    s1_recs = read_jsonl(args.s1_traces)
    s2_recs = read_jsonl(args.s2_traces)
    s1_by_id = {r["id"]: r for r in s1_recs}
    s2_by_id = {r["id"]: r for r in s2_recs}

    taus = [0.0, 0.30, 0.45, 0.55, 0.65, 0.72, 0.78, 0.84, 0.88, 0.92, 0.95, 0.98, 1.01]
    out: dict[str, Any] = {
        "s1_traces": args.s1_traces,
        "s2_traces": args.s2_traces,
        "n_shared": len(set(s1_by_id.keys()) & set(s2_by_id.keys())),
        "sweeps": {},
    }

    score_keys = []
    sample_r1 = next(iter(s1_by_id.values()), {})
    for k in ("prm_score", "logprob_score"):
        if k in sample_r1:
            score_keys.append(k)
    if not score_keys:
        score_keys = ["logprob_score"]

    for sk in score_keys:
        curve = [_eval_threshold(s1_by_id, s2_by_id, sk, tau) for tau in taus]
        out["sweeps"][sk] = curve
        print(f"\n=== Adaptive Router Pareto Sweep [{sk}] ===")
        print(f"{'tau':>6s} | {'Acc':>6s} | {'AvgTok':>8s} | {'S2%':>6s} | By-Level S2 Escalation")
        for pt in curve:
            ov = pt["overall"]
            lvls = " ".join(f"{k}:{v['s2_escalation_rate']*100:4.0f}%" for k, v in pt["by_level"].items())
            print(
                f"{pt['tau']:6.2f} | {ov['accuracy']*100:5.1f}% | {ov['avg_tokens']:8.1f} | "
                f"{ov['s2_escalation_rate']*100:5.1f}% | {lvls}"
            )

    out_path = Path(args.out_dir) / "router_pareto_sweep.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved sweep summary -> {out_path}")


def run_live_mode(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = read_jsonl(args.dataset)
    if args.limit > 0:
        dataset = dataset[: args.limit]

    print(f"[LiveRouter] Loading Policy={args.model} (adapter={args.policy_adapter}) ...", flush=True)
    generator = HFStepGenerator(model_id=args.model, dtype="bfloat16", device="cuda")
    if args.policy_adapter:
        from peft import PeftModel

        generator.model = PeftModel.from_pretrained(generator.model, args.policy_adapter).merge_and_unload()
        generator.model.eval()

    heur_scorer = LogProbHeuristicScorer()
    prm_scorer: Qwen35PRMScorer | None = None
    if args.prm_base:
        prm_scorer = Qwen35PRMScorer(
            base_model_id=args.prm_base,
            adapter_path=args.prm_adapter,
            dtype="bfloat16",
            device="cuda",
            aggregation="last",
        )
    if prm_scorer is not None:
        if args.s2_prm_weight <= 0.0:
            active_scorer: Any = heur_scorer
        elif args.s2_prm_weight < 1.0:
            active_scorer = HybridPRMLogProbScorer(prm_scorer, heur_scorer, prm_weight=args.s2_prm_weight)
        else:
            active_scorer = prm_scorer
    else:
        active_scorer = heur_scorer

    # Stage 1: Batched System-1 Greedy Pass (resumable)
    s1_path = out_dir / "system1_traces.jsonl"
    s1_existing = read_jsonl(s1_path) if s1_path.exists() else []
    s1_done = {r["id"] for r in s1_existing}
    s1_rem = [x for x in dataset if x["id"] not in s1_done]

    print(f"\n>>> [Stage 1: System-1 Fast Pass] remaining={len(s1_rem)}/{len(dataset)} bs={args.s1_batch_size}", flush=True)
    t_s1 = time.perf_counter()
    for start in range(0, len(s1_rem), args.s1_batch_size):
        chunk = s1_rem[start : start + args.s1_batch_size]
        t0 = time.perf_counter()
        pairs = [(x["problem"], "") for x in chunk]
        cand_groups = generator.generate_full_multi(
            pairs,
            num_return_sequences=1,
            max_new_tokens=args.s1_max_tokens,
            temperature=0.0,
            do_sample=False,
            enable_thinking=args.s1_thinking,
        )
        dt_per_prob = round((time.perf_counter() - t0) / max(len(chunk), 1), 3)
        for item, grp in zip(chunk, cand_groups):
            cand = grp[0]
            ver = verify_math_response(cand.text, item["answer"])
            lp_sc = heur_scorer.score_batch(item["problem"], [cand.text], [cand.mean_logprob])[0]
            prm_sc = (
                prm_scorer.score_batch(item["problem"], [cand.text], [cand.mean_logprob])[0]
                if prm_scorer is not None
                else lp_sc
            )
            rec = {
                "id": item["id"],
                "level": item["level"],
                "subject": item["subject"],
                "gold_answer": item["answer"],
                "extracted_answer": ver.extracted_answer,
                "is_correct": ver.is_correct,
                "has_boxed": extract_last_boxed(cand.text) is not None,
                "truncated": cand.truncated,
                "completion_tokens": cand.num_tokens,
                "mean_logprob": round(cand.mean_logprob, 5),
                "logprob_score": lp_sc,
                "prm_score": prm_sc,
                "wall_time_s": dt_per_prob,
                "response": cand.text,
            }
            append_jsonl(s1_path, rec)
            s1_existing.append(rec)
        print(
            f"  [System-1] {start+len(chunk)}/{len(s1_rem)} | dt={time.perf_counter()-t0:.1f}s",
            flush=True,
        )

    active_ids = {x["id"] for x in dataset}
    s1_by_id = {r["id"]: r for r in s1_existing if r["id"] in active_ids}
    s1_acc = sum(1 for r in s1_by_id.values() if r["is_correct"]) / max(len(s1_by_id), 1)
    s1_avg_tok = sum(r["completion_tokens"] for r in s1_by_id.values()) / max(len(s1_by_id), 1)
    print(f"=== [System-1 Done] Acc={s1_acc*100:.1f}% | AvgTok={s1_avg_tok:.1f} | Wall={time.perf_counter()-t_s1:.1f}s ===", flush=True)

    # Decide which problems escalate to System-2
    score_key = "prm_score" if prm_scorer is not None else "logprob_score"
    escalated_items = []
    for item in dataset:
        r1 = s1_by_id[item["id"]]
        accept = (not r1["truncated"]) and r1["has_boxed"] and (float(r1[score_key]) >= args.tau)
        if not accept:
            escalated_items.append(item)

    print(
        f"\n>>> [Stage 2: System-2 Escalation ({args.s2_algo})] escalated={len(escalated_items)}/{len(dataset)} "
        f"({len(escalated_items)/max(len(dataset),1)*100:.1f}%) at tau={args.tau:.2f} ({score_key})",
        flush=True,
    )

    s2_path = out_dir / f"system2_{args.s2_algo}_traces.jsonl"
    s2_existing = read_jsonl(s2_path) if s2_path.exists() else []
    s2_done = {r["id"] for r in s2_existing}
    s2_rem = [x for x in escalated_items if x["id"] not in s2_done]

    bp = args.s2_batch_problems if args.s2_batch_problems > 0 else {"majority8": 4, "beam": 5, "astar": 10, "mcts": 10}.get(args.s2_algo, 8)
    t_s2 = time.perf_counter()
    for start in range(0, len(s2_rem), bp):
        chunk = s2_rem[start : start + bp]
        t0 = time.perf_counter()
        if args.s2_algo == "astar":
            res_list = solve_batch_astar(
                generator, active_scorer, chunk, expand_k=2, max_expansions=10, max_depth=7,
                max_step_tokens=280, token_budget=args.budget, cost_norm=2500.0, lambda_h=2.5, target_terminals=4
            )
        elif args.s2_algo == "beam":
            res_list = solve_batch_beam(
                generator, active_scorer, chunk, beam_width=3, expand_k=2, max_depth=6,
                max_step_tokens=280, token_budget=args.budget
            )
        elif args.s2_algo == "mcts":
            res_list = solve_batch_mcts(
                generator, active_scorer, chunk, num_simulations=10, expand_k=2, max_depth=7,
                max_step_tokens=280, token_budget=args.budget
            )
        else:
            res_list = solve_batch_majority(generator, active_scorer, chunk, num_samples=8, max_new_tokens=1024)

        for item, res in zip(chunk, res_list):
            ver = verify_math_response(
                f"\\boxed{{{res.extracted_answer}}}" if res.extracted_answer else res.final_response,
                item["answer"],
            )
            rec = {
                "id": item["id"],
                "level": item["level"],
                "subject": item["subject"],
                "algorithm": args.s2_algo,
                "gold_answer": item["answer"],
                "extracted_answer": res.extracted_answer,
                "is_correct": ver.is_correct,
                "total_completion_tokens": res.total_completion_tokens,
                "num_nodes": len(res.nodes),
                "wall_time_s": res.wall_time_s,
                "selected_node_id": res.selected_node_id,
                "metadata": res.metadata,
                "nodes": res.nodes,
            }
            append_jsonl(s2_path, rec)
            s2_existing.append(rec)
        print(f"  [System-2 {args.s2_algo}] {start+len(chunk)}/{len(s2_rem)} | dt={time.perf_counter()-t0:.1f}s", flush=True)

    # Combine System-1 + System-2 final routed summary
    s2_by_id = {r["id"]: r for r in s2_existing}
    # For accepted items, synthesize matching s2_by_id fallback so _eval_threshold works cleanly
    full_s2_map = {pid: s2_by_id.get(pid, {"is_correct": s1_by_id[pid]["is_correct"], "total_completion_tokens": 0, "wall_time_s": 0.0}) for pid in active_ids}
    routed_summary = _eval_threshold(s1_by_id, full_s2_map, score_key, args.tau)

    final_report = {
        "hardware": get_hardware_metadata(),
        "model": args.model,
        "policy_adapter": args.policy_adapter,
        "prm_base": args.prm_base,
        "prm_adapter": args.prm_adapter,
        "dataset": args.dataset,
        "s2_algo": args.s2_algo,
        "score_key": score_key,
        "tau": args.tau,
        "system1_only": {"accuracy": round(s1_acc, 4), "avg_tokens": round(s1_avg_tok, 1)},
        "adaptive_routed": routed_summary,
        "s2_wall_total_s": round(time.perf_counter() - t_s2, 1),
    }
    report_path = out_dir / f"live_router_{args.s2_algo}_tau{args.tau:.2f}.json"
    report_path.write_text(json.dumps(final_report, indent=2, ensure_ascii=False), encoding="utf-8")
    ov = routed_summary["overall"]
    print(
        f"\n=== [LIVE ADAPTIVE ROUTER DONE] Acc={ov['accuracy']*100:.1f}% | AvgTok={ov['avg_tokens']:.1f} | "
        f"S2_Esc={ov['s2_escalation_rate']*100:.1f}% -> {report_path} ===",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Adaptive System-1/System-2 Compute Router.")
    parser.add_argument("--mode", choices=["sweep", "live"], default="sweep")
    parser.add_argument("--s1-traces", type=str, default="")
    parser.add_argument("--s2-traces", type=str, default="")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-2B")
    parser.add_argument("--policy-adapter", type=str, default=None)
    parser.add_argument("--prm-base", type=str, default=None)
    parser.add_argument("--prm-adapter", type=str, default=None)
    parser.add_argument("--dataset", type=str, default="data/math500_full.jsonl")
    parser.add_argument("--s2-algo", choices=["astar", "beam", "mcts", "majority8"], default="astar")
    parser.add_argument("--s2-prm-weight", type=float, default=1.0, help="PRM weight inside System-2 search (0=LogProb, 0.5=Hybrid, 1.0=PRM).")
    parser.add_argument("--s2-batch-problems", type=int, default=0, help="Override System-2 batch size (0=auto).")
    parser.add_argument("--tau", type=float, default=0.80)
    parser.add_argument("--budget", type=int, default=4096)
    parser.add_argument("--s1-max-tokens", type=int, default=1024)
    parser.add_argument("--s1-batch-size", type=int, default=25)
    parser.add_argument("--s1-thinking", action="store_true")
    parser.add_argument("--out-dir", type=str, default="results/adaptive_router")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    if args.mode == "sweep":
        run_sweep_mode(args)
    else:
        run_live_mode(args)


if __name__ == "__main__":
    main()
