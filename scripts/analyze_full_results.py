"""Comprehensive statistical audit (McNemar exact p-values, 95% Wilson CIs, Full-500 PRM AUROC/ECE,
Full-500 Pareto threshold sweep) and Showcase Search Tree extraction for app/tree_visualizer.html.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from tts_edge.utils.logging_utils import read_jsonl


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (round(max(0.0, center - half) * 100, 2), round(min(1.0, center + half) * 100, 2))


def mcnemar_exact_pvalue(b: int, c: int) -> dict[str, Any]:
    """Exact two-sided binomial McNemar test on discordant pairs (b: A right/B wrong, c: A wrong/B right)."""
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "chi2_cc": 0.0, "p_exact_two_sided": 1.0}
    chi2_cc = ((abs(b - c) - 1) ** 2) / n if abs(b - c) > 0 else 0.0
    m = min(b, c)
    # Exact binomial tail: 2 * sum_{i=0}^m C(n, i) * 0.5^n
    log_half = math.log(0.5)
    p_tail = 0.0
    for i in range(m + 1):
        p_tail += math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + n * log_half)
    p_exact = min(1.0, 2.0 * p_tail)
    return {"b_only_A": b, "c_only_B": c, "chi2_cc": round(chi2_cc, 3), "p_exact_two_sided": p_exact}


def compute_auroc(labels: list[int], scores: list[float]) -> float:
    pos = [s for y, s in zip(labels, scores) if y == 1]
    neg = [s for y, s in zip(labels, scores) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 4)


def compute_ece(labels: list[int], probs: list[float], n_bins: int = 10) -> float:
    if not labels:
        return 0.0
    n = len(labels)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idx = [i for i, p in enumerate(probs) if (lo <= p < hi) or (b == n_bins - 1 and p == 1.0)]
        if not idx:
            continue
        acc = sum(labels[i] for i in idx) / len(idx)
        conf = sum(probs[i] for i in idx) / len(idx)
        ece += (len(idx) / n) * abs(acc - conf)
    return round(ece, 4)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    s1 = read_jsonl(root / "results/full_math500/router_live/system1_traces.jsonl")
    s2 = read_jsonl(root / "results/full_math500/router_live/system2_astar_traces.jsonl")
    r9 = read_jsonl(root / "results/full_math500/ref_9b/qwen35_9b_math500_nothink1k_traces.jsonl")
    math500 = {r["id"]: r for r in read_jsonl(root / "data/math500_full.jsonl")}

    s1_map = {r["id"]: r for r in s1}
    s2_map = {r["id"]: r for r in s2}
    r9_map = {r["id"]: r for r in r9}

    ids = sorted(s1_map.keys())
    assert len(ids) == 500, f"Expected 500, got {len(ids)}"

    # Reconstruct exact Live Router (tau=0.80, prm_score) correctness per problem
    router_ok: dict[str, bool] = {}
    router_tok: dict[str, int] = {}
    for pid in ids:
        a = s1_map[pid]
        accept = (not a["truncated"]) and a["has_boxed"] and (float(a["prm_score"]) >= 0.80)
        if accept:
            router_ok[pid] = bool(a["is_correct"])
            router_tok[pid] = int(a["completion_tokens"])
        else:
            b = s2_map[pid]
            router_ok[pid] = bool(b["is_correct"])
            router_tok[pid] = int(a["completion_tokens"]) + int(b["total_completion_tokens"])

    # 1. Exact McNemar tests on N=500
    b_r_vs_9b = sum(1 for pid in ids if router_ok[pid] and not r9_map[pid]["is_correct"])
    c_r_vs_9b = sum(1 for pid in ids if (not router_ok[pid]) and r9_map[pid]["is_correct"])
    mc_r_vs_9b = mcnemar_exact_pvalue(b_r_vs_9b, c_r_vs_9b)

    b_r_vs_s1 = sum(1 for pid in ids if router_ok[pid] and not s1_map[pid]["is_correct"])
    c_r_vs_s1 = sum(1 for pid in ids if (not router_ok[pid]) and s1_map[pid]["is_correct"])
    mc_r_vs_s1 = mcnemar_exact_pvalue(b_r_vs_s1, c_r_vs_s1)

    b_9b_vs_s1 = sum(1 for pid in ids if r9_map[pid]["is_correct"] and not s1_map[pid]["is_correct"])
    c_9b_vs_s1 = sum(1 for pid in ids if (not r9_map[pid]["is_correct"]) and s1_map[pid]["is_correct"])
    mc_9b_vs_s1 = mcnemar_exact_pvalue(b_9b_vs_s1, c_9b_vs_s1)

    k_s1 = sum(1 for pid in ids if s1_map[pid]["is_correct"])
    k_9b = sum(1 for pid in ids if r9_map[pid]["is_correct"])
    k_rt = sum(1 for pid in ids if router_ok[pid])

    # 2. Full-500 System-1 Verification Diagnostics (0.8B PRM vs 2B LogProb)
    labels = [1 if s1_map[pid]["is_correct"] else 0 for pid in ids]
    prm_scores = [float(s1_map[pid]["prm_score"]) for pid in ids]
    lp_scores = [float(s1_map[pid]["logprob_score"]) for pid in ids]

    clean = [s1_map[pid] for pid in ids if (not s1_map[pid]["truncated"]) and s1_map[pid]["has_boxed"]]
    bad = [s1_map[pid] for pid in ids if s1_map[pid]["truncated"] or (not s1_map[pid]["has_boxed"])]

    # Per-level System-1 accuracy
    s1_by_lvl: dict[str, dict[str, Any]] = {}
    for lvl in range(1, 6):
        sub = [s1_map[pid] for pid in ids if int(s1_map[pid]["level"]) == lvl]
        s1_by_lvl[f"L{lvl}"] = {
            "n": len(sub),
            "accuracy": round(sum(1 for x in sub if x["is_correct"]) / len(sub), 4),
            "avg_tokens": round(sum(x["completion_tokens"] for x in sub) / len(sub), 1),
            "truncated_rate": round(sum(1 for x in sub if x["truncated"]) / len(sub), 4),
        }

    # 3. Exact Full-500 Pareto Threshold Sweep (tau <= 0.80, since every item with prm < 0.80 or truncated has real s2 trace!)
    pareto_500 = []
    for tau in [0.0, 0.25, 0.40, 0.55, 0.65, 0.72, 0.76, 0.80]:
        ok_cnt, tok_sum, esc_cnt = 0, 0, 0
        for pid in ids:
            a = s1_map[pid]
            accept = (not a["truncated"]) and a["has_boxed"] and (float(a["prm_score"]) >= tau)
            if accept:
                ok_cnt += int(a["is_correct"])
                tok_sum += int(a["completion_tokens"])
            else:
                esc_cnt += 1
                b = s2_map[pid]
                ok_cnt += int(b["is_correct"])
                tok_sum += int(a["completion_tokens"]) + int(b["total_completion_tokens"])
        pareto_500.append({
            "tau": tau,
            "accuracy": round(ok_cnt / 500, 4),
            "avg_tokens": round(tok_sum / 500, 1),
            "s2_escalation_rate": round(esc_cnt / 500, 4),
        })

    # Also check System-2 escalation recovery rate
    s2_ok = sum(1 for pid in s2_map if s2_map[pid]["is_correct"])
    s2_was_wrong_now_right = sum(1 for pid in s2_map if (not s1_map[pid]["is_correct"]) and s2_map[pid]["is_correct"])
    s2_was_right_now_wrong = sum(1 for pid in s2_map if s1_map[pid]["is_correct"] and (not s2_map[pid]["is_correct"]))

    # 4. Extract 4 killer real Showcase Cases for app/tree_visualizer.html (real search trees from Full MATH-500 & Pilot-50!)
    # Check if we have paired 2K thinking traces (AccOnly-GRPO ablation) on Pilot-50
    p_acconly = root / "results/step7_grpo/eval/grpo_acconly_s1_pilot50_think2k_traces.jsonl"
    acconly_map = {r["id"]: r for r in read_jsonl(p_acconly)} if p_acconly.exists() else {}

    # Find best showcase trees: System-1 failed, 9B failed (or hard L4/L5), Hybrid Macro-A* SOLVED with rich branching & pruned nodes!
    candidates = []
    for pid, tr in s2_map.items():
        if not tr["is_correct"]:
            continue
        if s1_map[pid]["is_correct"]:
            continue
        nodes = tr.get("nodes", [])
        n_pruned = sum(1 for n in nodes if n.get("pruned"))
        n_term = sum(1 for n in nodes if n.get("is_terminal"))
        if len(nodes) < 7 or len(nodes) > 22:
            continue
        beat_9b = not r9_map[pid]["is_correct"]
        has_native = pid in acconly_map
        score = (
            (10 if beat_9b else 0)
            + (6 if has_native else 0)
            + int(tr["level"]) * 2
            + min(n_pruned, 6)
            + (3 if n_term >= 2 else 0)
        )
        candidates.append((score, pid, beat_9b, has_native))
    candidates.sort(reverse=True)

    showcase: list[dict[str, Any]] = []
    used_subjects: set[str] = set()
    for _, pid, beat_9b, _ in candidates:
        tr = s2_map[pid]
        subj = tr["subject"]
        if len(showcase) < 4 and (subj not in used_subjects or len(showcase) >= 2):
            used_subjects.add(subj)
            prob_text = math500[pid]["problem"]
            s1_rec = s1_map[pid]
            r9_rec = r9_map[pid]
            if pid in acconly_map:
                nt_raw = acconly_map[pid]["raw_output"]
                comp_label = "Implicit Long-CoT (2B Thinking 2K · AccOnly-GRPO Ablation)"
                comp_badge = "OVERTHINKING COLLAPSE"
                nt_label = (
                    f"[Qwen3.5-2B Thinking 2K (AccOnly-GRPO) — Unclosed={acconly_map[pid]['unclosed_think']}, "
                    f"Loop={acconly_map[pid]['is_looping']}, SelfDoubt={acconly_map[pid]['self_doubt_count']}]\n\n" + nt_raw[:2200]
                )
            else:
                comp_label = "System-1 Fast Pass (Qwen3.5-2B Non-Thinking 1K Greedy)"
                comp_badge = "TRUNCATED FAILURE" if s1_rec["truncated"] else "WRONG ANSWER"
                nt_label = (
                    f"[System-1 Fast Pass Failed (Truncated={s1_rec['truncated']}, HasBoxed={s1_rec['has_boxed']}, "
                    f"0.8B PRM={s1_rec['prm_score']:.4f}, 2B LogProb={s1_rec['logprob_score']:.4f}, "
                    f"9B Ref Correct={r9_rec['is_correct']}) -> Escalated to System-2 Hybrid Macro-A*!]\n\n"
                    + s1_rec["response"][:2200]
                )

            showcase.append({
                "id": f"{pid} (L{tr['level']} {subj}{' · Beats 9B!' if beat_9b else ''})",
                "raw_id": pid,
                "level": tr["level"],
                "subject": subj,
                "algorithm": "Hybrid Macro-A* (0.5·PRM + 0.5·LogProb)",
                "problem": prob_text,
                "gold_answer": tr["gold_answer"],
                "extracted_answer": tr["extracted_answer"],
                "is_correct": tr["is_correct"],
                "beat_9b": beat_9b,
                "s1_prm_score": s1_rec["prm_score"],
                "s1_logprob_score": s1_rec["logprob_score"],
                "s1_truncated": s1_rec["truncated"],
                "s1_has_boxed": s1_rec["has_boxed"],
                "comparison_label": comp_label,
                "comparison_badge": comp_badge,
                "total_completion_tokens": tr["total_completion_tokens"],
                "wall_time_s": tr["wall_time_s"],
                "selected_node_id": tr["selected_node_id"],
                "native_thinking_trace": nt_label,
                "nodes": tr["nodes"],
            })
        if len(showcase) >= 4:
            break

    (root / "app/showcase_trees.json").write_text(json.dumps(showcase, indent=2, ensure_ascii=False), encoding="utf-8")

    audit = {
        "full_math500_n": 500,
        "accuracy_and_ci95": {
            "2b_system1": {"correct": k_s1, "acc_pct": round(k_s1 / 5, 2), "ci95": wilson_ci(k_s1, 500)},
            "9b_reference": {"correct": k_9b, "acc_pct": round(k_9b / 5, 2), "ci95": wilson_ci(k_9b, 500)},
            "2b_live_adaptive_router": {"correct": k_rt, "acc_pct": round(k_rt / 5, 2), "ci95": wilson_ci(k_rt, 500)},
        },
        "mcnemar_tests": {
            "router_vs_9b": mc_r_vs_9b,
            "router_vs_2b_s1": mc_r_vs_s1,
            "9b_vs_2b_s1": mc_9b_vs_s1,
        },
        "full500_s1_by_level": s1_by_lvl,
        "full500_s1_verification": {
            "auroc_0.8b_prm": compute_auroc(labels, prm_scores),
            "auroc_2b_logprob": compute_auroc(labels, lp_scores),
            "ece_0.8b_prm": compute_ece(labels, prm_scores),
            "ece_2b_logprob": compute_ece(labels, lp_scores),
            "clean_boxed_n": len(clean),
            "clean_boxed_acc": round(sum(1 for x in clean if x["is_correct"]) / len(clean), 4),
            "clean_boxed_avg_prm": round(sum(x["prm_score"] for x in clean) / len(clean), 4),
            "clean_boxed_avg_logprob": round(sum(x["logprob_score"] for x in clean) / len(clean), 4),
            "trunc_or_nobox_n": len(bad),
            "trunc_or_nobox_acc": round(sum(1 for x in bad if x["is_correct"]) / max(len(bad), 1), 4),
            "trunc_or_nobox_avg_prm": round(sum(x["prm_score"] for x in bad) / max(len(bad), 1), 4),
            "trunc_or_nobox_avg_logprob": round(sum(x["logprob_score"] for x in bad) / max(len(bad), 1), 4),
        },
        "s2_recovery_stats": {
            "escalated_n": len(s2_map),
            "s2_solved_n": s2_ok,
            "s2_acc_on_hard_subset": round(s2_ok / len(s2_map), 4),
            "rescued_wrong_to_right": s2_was_wrong_now_right,
            "regressed_right_to_wrong": s2_was_right_now_wrong,
            "net_gain_problems": s2_was_wrong_now_right - s2_was_right_now_wrong,
        },
        "full500_pareto_sweep": pareto_500,
        "showcase_ids": [x["id"] for x in showcase],
    }

    out_audit = root / "results/full_math500/statistical_audit_full500.json"
    out_audit.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
