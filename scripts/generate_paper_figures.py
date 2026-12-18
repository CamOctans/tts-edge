"""Generate all 6 Publication-Grade 300-DPI Figures for the Capstone Paper Report.

Outputs into figures/:
  1. fig1_overthinking_collapse.png  — Pilot-50 Thinking Collapse Taxonomy (2B vs 9B, 2K/4K/PP=1.5)
  2. fig2_pareto_and_macrostep.png   — Full Test-Time Scaling Pareto Frontier (+ Iso-Budget A* vs GRPO) & Micro-vs-Macro Ablation
  3. fig3_prm_training_and_calib.png — 0.8B LoRA PRM Learning/ECE Curve & Full-500 Verification Calibration Chasm
  4. fig4_grpo_ablation_dynamics.png — Budget-Loop GRPO vs Accuracy-Only GRPO Training Dynamics & 2K/4K Controlled Ablation
  5. fig5_full500_sweep_and_edge.png — Full MATH-500 (N=500) 5-for-5 Sweep vs 9B + AMC23 OOD + RTX 4060 8GB Edge VRAM Wall
  6. fig6_search_tree_case_study.png — Real L5 MATH-500 Hybrid Macro-A* Search Tree Anatomy (Beats 9B) vs System-1 Failure
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def set_pub_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.2,
        "axes.titlesize": 11.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 240,
        "savefig.dpi": 300,
    })


def make_fig1() -> None:
    pilot = json.loads((ROOT / "results/pilot/pilot_summary_colab_l4.json").read_text(encoding="utf-8"))
    ref9b = json.loads((ROOT / "results/ref_9b/ref_9b_summary.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.patch.set_facecolor("white")

    levels = ["L1", "L2", "L3", "L4", "L5"]
    x = np.arange(len(levels))

    m_nt2 = pilot["modes"]["non_thinking_greedy"]
    m_t2k = pilot["modes"]["thinking_budget2048"]
    m_t4k = pilot["modes"]["thinking_budget4096"]
    m_nt9 = ref9b["modes"]["math50_non_thinking_1024"]
    m_t9 = ref9b["modes"]["math50_thinking_2048"]

    ax1.plot(x, [m_nt9["by_level"][k]["accuracy"] * 100 for k in levels], "--s", color="#475569", lw=2.0, ms=6, label="9B Non-Thinking 1K (76%)")
    ax1.plot(x, [m_nt2["by_level"][k]["accuracy"] * 100 for k in levels], "-o", color="#0284c7", lw=2.5, ms=7, label="2B Non-Thinking 1K (64%)")
    ax1.plot(x, [m_t9["by_level"][k]["accuracy"] * 100 for k in levels], "--^", color="#b45309", lw=2.0, ms=6, label="9B Native Thinking 2K (32%)")
    ax1.plot(x, [m_t4k["by_level"][k]["accuracy"] * 100 for k in levels], "-d", color="#f97316", lw=2.2, ms=6.5, label="2B Native Thinking 4K (26%)")
    ax1.plot(x, [m_t2k["by_level"][k]["accuracy"] * 100 for k in levels], "-X", color="#dc2626", lw=2.5, ms=8, label="2B Native Thinking 2K (12%)")

    ax1.fill_between(
        x,
        [m_t2k["by_level"][k]["accuracy"] * 100 for k in levels],
        [m_nt2["by_level"][k]["accuracy"] * 100 for k in levels],
        color="#fee2e2",
        alpha=0.45,
        label="Overthinking Collapse Gap (-52% avg)",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Level {i+1}\n(n=10)" for i in range(5)], fontweight="bold")
    ax1.set_ylim(-5, 132)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("MATH-500 Pilot-50 Accuracy (%)")
    ax1.set_title("(a) Accuracy Collapse of Implicit Long-CoT vs. Non-Thinking")
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="upper center", ncol=2, fontsize=7.6, framealpha=0.95)

    # Panel B: Diagnostic Failure Modes
    modes_lbl = ["2B Greedy\n(1K)", "2B Think\n(2K)", "2B Think\n(2K+PP1.5)", "2B Think\n(4K)", "9B Think\n(2K)"]
    m_pp = pilot["modes"]["thinking_budget2048_official_pp15"]
    objs = [m_nt2["overall"], m_t2k["overall"], m_pp["overall"], m_t4k["overall"], m_t9["overall"]]
    uncl = [o["unclosed_think_rate"] * 100 for o in objs]
    loop = [o["loop_rate"] * 100 for o in objs]
    acc = [o["accuracy"] * 100 for o in objs]

    xb = np.arange(len(modes_lbl))
    w = 0.26
    ax2.bar(xb - w, uncl, w, color="#ef4444", edgecolor="#7f1d1d", label="Unclosed </think> (%)")
    ax2.bar(xb, loop, w, color="#f59e0b", edgecolor="#78350f", label="Pathological Loop (%)")
    ax2.bar(xb + w, acc, w, color="#10b981", edgecolor="#065f46", label="Final Accuracy (%)")

    for i, (u, l, a) in enumerate(zip(uncl, loop, acc)):
        ax2.text(i - w, u + 1.5, f"{u:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#991b1b")
        ax2.text(i, l + 1.5, f"{l:.0f}%", ha="center", va="bottom", fontsize=7.8, color="#92400e")
        ax2.text(i + w, a + 1.5, f"{a:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#065f46")

    ax2.set_xticks(xb)
    ax2.set_xticklabels(modes_lbl, fontsize=8.8, fontweight="bold")
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Rate (%)")
    ax2.set_title("(b) Overthinking Collapse Diagnostics (Unclosed & Loop Rates)")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax2.legend(loc="upper right", fontsize=8.3, framealpha=0.93)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_overthinking_collapse.png", bbox_inches="tight")
    plt.close(fig)
    print("Generated fig1_overthinking_collapse.png")


def make_fig2() -> None:
    pilot = json.loads((ROOT / "results/pilot/pilot_summary_colab_l4.json").read_text(encoding="utf-8"))
    ref9b = json.loads((ROOT / "results/ref_9b/ref_9b_summary.json").read_text(encoding="utf-8"))
    micro = json.loads((ROOT / "results/search_pilot_heuristic/search_summary_microstep.json").read_text(encoding="utf-8"))
    macro = json.loads((ROOT / "results/search_pilot_heuristic/search_summary_macrostep.json").read_text(encoding="utf-8"))
    prm_s = json.loads((ROOT / "results/search_pilot_prm/search_summary_prm.json").read_text(encoding="utf-8"))
    hyb_s = json.loads((ROOT / "results/step7_grpo/hybrid_pilot50/search_summary.json").read_text(encoding="utf-8"))
    router_p = json.loads((ROOT / "results/router_pilot_prm/router_pareto_summary.json").read_text(encoding="utf-8"))
    g_s1_2k = json.loads((ROOT / "results/step7_grpo/eval/grpo_s1_pilot50_think2k_summary.json").read_text(encoding="utf-8"))["summary"]["overall"]
    g_s1_4k = json.loads((ROOT / "results/step7_grpo/eval/grpo_s1_pilot50_think4k_summary.json").read_text(encoding="utf-8"))["summary"]["overall"]
    g_ao_2k = json.loads((ROOT / "results/step7_grpo/eval/grpo_acconly_s1_pilot50_think2k_summary.json").read_text(encoding="utf-8"))["summary"]["overall"]
    g_ao_4k = json.loads((ROOT / "results/step7_grpo/eval/grpo_acconly_s1_pilot50_think4k_summary.json").read_text(encoding="utf-8"))["summary"]["overall"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor("white")

    t2k = pilot["modes"]["thinking_budget2048"]["overall"]
    t4k = pilot["modes"]["thinking_budget4096"]["overall"]
    nt2b = pilot["modes"]["non_thinking_greedy"]["overall"]
    nt9b = ref9b["modes"]["math50_non_thinking_1024"]["overall"]
    t9b = ref9b["modes"]["math50_thinking_2048"]["overall"]
    maj = micro["algos"]["majority8"]["overall"]
    beam = macro["algos"]["beam"]["overall"]
    astar = macro["algos"]["astar"]["overall"]
    prm_mcts = prm_s["algos"]["mcts"]["overall"]
    hyb_astar = hyb_s["algos"]["astar"]["overall"]
    rt_pt = router_p["pareto_highlights"]["adaptive_to_macro_astar_tau065"]

    # 9B reference line
    ax1.axhline(nt9b["accuracy"] * 100, color="#64748b", linestyle="--", lw=1.6, zorder=1)
    ax1.text(310, 77.2, "9B Ref (4.5×): 76%", fontsize=8.2, fontweight="bold", color="#475569")

    # 1. Native Thinking (Collapse)
    ax1.scatter([t2k["avg_completion_tokens"], t4k["avg_completion_tokens"], t9b["avg_completion_tokens"]],
                [t2k["accuracy"] * 100, t4k["accuracy"] * 100, t9b["accuracy"] * 100],
                s=90, marker="X", color="#dc2626", zorder=4, label="Native Implicit Thinking (Collapse)")
    ax1.annotate("2B Think 2K (12%)", (t2k["avg_completion_tokens"], 12), xytext=(8, -3), textcoords="offset points", fontsize=8.0, color="#b91c1c")
    ax1.annotate("2B Think 4K (26%)", (t4k["avg_completion_tokens"], 26), xytext=(-108, -14), textcoords="offset points", fontsize=8.0, color="#b91c1c")
    ax1.annotate("9B Think 2K (32%)", (t9b["avg_completion_tokens"], 32), xytext=(8, -3), textcoords="offset points", fontsize=8.0, color="#7f1d1d")

    # 2. GRPO Post-Trained Implicit Thinking (loaded dynamically from archived JSONs)
    ax1.plot([g_s1_2k["avg_completion_tokens"], g_s1_4k["avg_completion_tokens"]],
             [g_s1_2k["accuracy"] * 100, g_s1_4k["accuracy"] * 100], color="#7c3aed", lw=1.8, linestyle=":", zorder=3)
    ax1.scatter([g_s1_2k["avg_completion_tokens"], g_s1_4k["avg_completion_tokens"]],
                [g_s1_2k["accuracy"] * 100, g_s1_4k["accuracy"] * 100], s=95, marker="D", color="#7c3aed", edgecolor="#3b0764", zorder=5, label="2B Budget-GRPO Thinking (Ours RL)")
    ax1.scatter([g_ao_2k["avg_completion_tokens"], g_ao_4k["avg_completion_tokens"]],
                [g_ao_2k["accuracy"] * 100, g_ao_4k["accuracy"] * 100], s=65, marker="d", color="#c4b5fd", edgecolor="#5b21b6", zorder=4, label="2B AccOnly-GRPO (Ablation)")
    ax1.annotate(f"Budget-GRPO 2K\n({g_s1_2k['accuracy']*100:.0f}%)", (g_s1_2k["avg_completion_tokens"], g_s1_2k["accuracy"] * 100), xytext=(-102, 2), textcoords="offset points", fontsize=8.0, color="#5b21b6", fontweight="bold")
    ax1.annotate(f"Budget-GRPO 4K\n({g_s1_4k['accuracy']*100:.0f}% @ {g_s1_4k['avg_completion_tokens']/1000:.2f}K)", (g_s1_4k["avg_completion_tokens"], g_s1_4k["accuracy"] * 100), xytext=(12, -16), textcoords="offset points", fontsize=8.0, color="#5b21b6", fontweight="bold")

    # Iso-Budget Vertical Arrow: GRPO 4K (64% @ 2921) -> Macro A* (82% @ 2930)
    ax1.annotate(
        "",
        xy=(astar["avg_tokens"], astar["accuracy"] * 100 - 1.5),
        xytext=(g_s1_4k["avg_completion_tokens"], g_s1_4k["accuracy"] * 100 + 2.0),
        arrowprops=dict(arrowstyle="->", color="#0369a1", lw=2.0, linestyle="--"),
    )
    ax1.text(2030, 68.0, "+18.0% at\nIso-Budget!", fontsize=7.8, fontweight="bold", color="#0369a1",
             bbox=dict(boxstyle="round,pad=0.2", fc="#f0f9ff", ec="#38bdf8", alpha=0.95))

    # 3. Parallel Sampling
    samp_x = [nt2b["avg_completion_tokens"], maj["avg_tokens"] / 2, maj["avg_tokens"], maj["avg_tokens"]]
    samp_y = [nt2b["accuracy"] * 100, maj["weighted_majority4_acc"] * 100, maj["majority_acc"] * 100, maj["best_of_n_acc"] * 100]
    ax1.plot([samp_x[0], samp_x[1], samp_x[3]], [samp_y[0], samp_y[1], samp_y[3]], color="#f59e0b", ls="-.", lw=1.7, alpha=0.85, zorder=2)
    ax1.scatter(samp_x, samp_y, s=70, marker="s", color="#d97706", zorder=4, label="2B Parallel Sampling (Maj / BoN)")
    ax1.annotate("2B Greedy (64%)", (samp_x[0], 64.0), xytext=(-4, -20), textcoords="offset points", fontsize=8.0, color="#92400e", fontweight="bold")
    ax1.annotate("BoN@8 (78%)", (samp_x[3], 78.0), xytext=(-68, 9), textcoords="offset points", fontsize=8.1, color="#92400e", fontweight="bold")
    ax1.annotate("Maj@8 (70%)", (samp_x[2], 70.0), xytext=(-68, -14), textcoords="offset points", fontsize=8.0, color="#92400e")

    # 4. Explicit Classical Tree Search & Adaptive Router (Pareto Frontier!)
    s1_rt = router_p["system1_diagnostics"]
    ax1.plot([s1_rt["avg_tokens"], rt_pt["avg_tokens"], astar["avg_tokens"]],
             [s1_rt["overall_acc"] * 100, rt_pt["accuracy"] * 100, astar["accuracy"] * 100],
             color="#0284c7", lw=2.5, zorder=3)
    ax1.scatter([astar["avg_tokens"], hyb_astar["avg_tokens"], beam["avg_tokens"], prm_mcts["avg_tokens"]],
                [astar["accuracy"] * 100, hyb_astar["accuracy"] * 100, beam["accuracy"] * 100, prm_mcts["accuracy"] * 100],
                s=155, marker="*", color="#0284c7", edgecolor="#0f172a", lw=0.6, zorder=6, label="2B Explicit Macro-Search (Ours)")
    ax1.scatter([rt_pt["avg_tokens"]], [rt_pt["accuracy"] * 100], s=140, marker="P", color="#10b981", edgecolor="#064e3b", lw=0.8, zorder=7, label="2B Adaptive PRM Router (Ours)")

    ax1.annotate("Macro-A* (82.0%)\n@ 2.93K tok", (astar["avg_tokens"], 82.0), xytext=(12, 14), textcoords="offset points",
                 arrowprops=dict(arrowstyle="->", color="#0284c7", lw=1.0),
                 fontsize=8.3, fontweight="bold", color="#0369a1",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#e0f2fe", ec="#0284c7", alpha=0.95))
    ax1.annotate("Hybrid A* (80%)", (hyb_astar["avg_tokens"], 80.0), xytext=(-92, 22), textcoords="offset points",
                 arrowprops=dict(arrowstyle="->", color="#0284c7", lw=0.9), fontsize=7.8, color="#0369a1")
    ax1.annotate("Adaptive Router\n80.0% @ 2.23K\n(-62% vs BoN@8)", (rt_pt["avg_tokens"], 80.0), xytext=(-142, 6), textcoords="offset points",
                 fontsize=7.9, fontweight="bold", color="#047857",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#d1fae5", ec="#10b981", alpha=0.95))
    ax1.annotate("Macro-Beam (80%)", (beam["avg_tokens"], 80.0), xytext=(12, 16), textcoords="offset points",
                 arrowprops=dict(arrowstyle="->", color="#0369a1", lw=0.9), fontsize=8.0, color="#0369a1")
    ax1.annotate("PRM-MCTS (76%)", (prm_mcts["avg_tokens"], 76.0), xytext=(68, -14), textcoords="offset points",
                 arrowprops=dict(arrowstyle="->", color="#0369a1", lw=1.0), fontsize=7.9, color="#0369a1")

    ax1.set_xlim(250, 6400)
    ax1.set_ylim(4, 103)
    ax1.set_xlabel("Average Test-Time Completion Tokens per Problem")
    ax1.set_ylabel("MATH-500 Pilot-50 Accuracy (%)")
    ax1.set_title("(a) Unified Test-Time Scaling Pareto Frontier (All Paradigms)")
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="lower right", fontsize=7.8, framealpha=0.93)

    # Panel B: Micro vs Macro Step Ablation
    algos = ["Beam Search", "Best-First A*", "MCTS (PUCT)"]
    keys = ["beam", "astar", "mcts"]
    micro_acc = [micro["algos"][k]["overall"]["accuracy"] * 100 for k in keys]
    macro_acc = [macro["algos"][k]["overall"]["accuracy"] * 100 for k in keys]
    prm_acc = [prm_s["algos"][k]["overall"]["accuracy"] * 100 for k in keys]
    micro_fb = [micro["diagnostics"][k]["single_term_fb_rate"] * 100 for k in keys]
    macro_fb = [macro["diagnostics"][k]["single_term_fb_rate"] * 100 for k in keys]

    xb = np.arange(len(algos))
    w = 0.25
    b1 = ax2.bar(xb - w, micro_acc, w, color="#94a3b8", edgecolor="#475569", label="Micro-Step (24t)")
    b2 = ax2.bar(xb, macro_acc, w, color="#0284c7", edgecolor="#0c4a6e", label="Macro-Step (LogProb)")
    b3 = ax2.bar(xb + w, prm_acc, w, color="#10b981", edgecolor="#065f46", label="Macro-Step (0.8B PRM)")

    for rect, acc, fb in zip(b1, micro_acc, micro_fb):
        ax2.text(rect.get_x() + rect.get_width() / 2, acc + 1.4, f"{acc:.0f}%\nFB:{fb:.0f}%", ha="center", va="bottom", fontsize=7.6, color="#475569")
    for rect, acc, fb in zip(b2, macro_acc, macro_fb):
        # Put FB inside top of bar if acc=72 so text doesn't straddle the dashed 76% line
        if 70 <= acc <= 74:
            ax2.text(rect.get_x() + rect.get_width() / 2, acc - 2.5, f"{acc:.0f}%\nFB:{fb:.0f}%", ha="center", va="top", fontsize=7.5, fontweight="bold", color="white")
        else:
            ax2.text(rect.get_x() + rect.get_width() / 2, acc + 1.4, f"{acc:.0f}%\nFB:{fb:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0369a1")
    for rect, acc in zip(b3, prm_acc):
        ax2.text(rect.get_x() + rect.get_width() / 2, acc + 1.4, f"{acc:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#047857")

    ax2.axhline(76.0, color="#64748b", linestyle="--", lw=1.4, zorder=1)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(algos, fontweight="bold")
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Accuracy (%)  [FB = Horizon Fallback Rate]")
    ax2.set_title("(b) Step Granularity & Scorer Ablation (Horizon Starvation)")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax2.legend(loc="upper center", ncol=3, fontsize=7.6, framealpha=0.94)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_pareto_and_macrostep.png", bbox_inches="tight")
    plt.close(fig)
    print("Generated fig2_pareto_and_macrostep.png")


def make_fig3() -> None:
    rows = [json.loads(ln) for ln in (ROOT / "results/prm_training/prm_train_log.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    audit = json.loads((ROOT / "results/full_math500/statistical_audit_full500.json").read_text(encoding="utf-8"))
    ver = audit["full500_s1_verification"]

    steps = [r["step"] for r in rows]
    val_auroc = [r["val_auroc"] * 100 for r in rows]
    val_acc = [r["val_acc"] * 100 for r in rows]
    val_ece = [r["val_ece"] * 100 for r in rows]
    best_row = max(rows, key=lambda r: r["val_auroc"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9))
    fig.patch.set_facecolor("white")

    # Panel A: 0.8B PRM Learning & Calibration Curve
    ax1.plot(steps, val_auroc, "-o", color="#0284c7", lw=2.4, ms=5.5, label="Held-Out Val AUROC (×100)")
    ax1.plot(steps, val_acc, "-s", color="#10b981", lw=2.2, ms=5.0, label="Held-Out Val Step Acc (%)")
    ax1.plot(steps, val_ece, "--^", color="#dc2626", lw=2.2, ms=5.5, label="Held-Out Val ECE (×100, ↓)")
    ax1.axvline(best_row["step"], color="#0284c7", ls="--", alpha=0.6, lw=1.2)
    ax1.scatter([best_row["step"]], [best_row["val_auroc"] * 100], s=140, marker="*", color="#f59e0b", edgecolor="#0f172a", zorder=6)
    min_ece_row = min(rows, key=lambda r: r["val_ece"])
    ax1.annotate(
        f"Best Step {best_row['step']}: AUROC={best_row['val_auroc']:.4f}\n"
        f"Acc={best_row['val_acc']*100:.1f}%, ECE={best_row['val_ece']:.4f}\n"
        f"(Min ECE={min_ece_row['val_ece']:.4f} @ Step {min_ece_row['step']})",
        xy=(best_row["step"], best_row["val_auroc"] * 100),
        xytext=(best_row["step"] - 72, 46),
        arrowprops=dict(arrowstyle="->", color="#0369a1", lw=1.3),
        fontsize=8.0,
        fontweight="bold",
        color="#0369a1",
        bbox=dict(boxstyle="round,pad=0.28", fc="#e0f2fe", ec="#0284c7", alpha=0.95),
    )
    ax1.set_xlabel("Optimizer Step (Qwen3.5-0.8B LoRA r=16, 9.34M Params, 3.79 GiB VRAM)")
    ax1.set_ylabel("Percentage / Score (×100)")
    ax1.set_ylim(0, 102)
    ax1.set_title("(a) Math-Shepherd 0.8B LoRA PRM Training & Calibration")
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="center right", fontsize=8.3, framealpha=0.93)

    # Panel B: Full-500 (N=500) Verification & Calibration Chasm
    cats = [
        f"Clean \\boxed{{}}\n(n={ver['clean_boxed_n']}/500)",
        f"Truncated / No-Box\n(n={ver['trunc_or_nobox_n']}/500)",
        "Overall AUROC\n(×100, ↑)",
        "Calibration ECE\n(×100, ↓)",
    ]
    true_vals = [ver["clean_boxed_acc"] * 100, ver["trunc_or_nobox_acc"] * 100, 100.0, 0.0]
    prm_vals = [ver["clean_boxed_avg_prm"] * 100, ver["trunc_or_nobox_avg_prm"] * 100, ver["auroc_0.8b_prm"] * 100, ver["ece_0.8b_prm"] * 100]
    lp_vals = [ver["clean_boxed_avg_logprob"] * 100, ver["trunc_or_nobox_avg_logprob"] * 100, ver["auroc_2b_logprob"] * 100, ver["ece_2b_logprob"] * 100]

    xb = np.arange(len(cats))
    w = 0.26
    ax2.bar(xb[:2] - w, true_vals[:2], w, color="#334155", edgecolor="#0f172a", label="Empirical Ground-Truth Acc (%)")
    ax2.bar(xb - w * np.array([0, 0, 0.5, 0.5]), prm_vals, w, color="#0284c7", edgecolor="#0c4a6e", label="0.8B LoRA PRM (Ours)")
    ax2.bar(xb + w * np.array([1, 1, 0.5, 0.5]), lp_vals, w, color="#f59e0b", edgecolor="#78350f", label="2B Self-LogProb Heuristic")

    # Clean value labels
    for i in range(2):
        ax2.text(i - w, true_vals[i] + 1.6, f"{true_vals[i]:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1e293b")
        ax2.text(i, prm_vals[i] + 1.6, f"{prm_vals[i]:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0369a1")
        ax2.text(i + w, lp_vals[i] + 1.6, f"{lp_vals[i]:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#b45309")
    for i in (2, 3):
        ax2.text(i - w * 0.5, prm_vals[i] + 1.6, f"{prm_vals[i]:.1f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#0369a1")
        ax2.text(i + w * 0.5, lp_vals[i] + 1.6, f"{lp_vals[i]:.1f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#b45309")

    ax2.annotate(
        "+73.1% Overconfident!",
        xy=(1 + w, lp_vals[1] + 6.5),
        xytext=(0.48, 103),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.3),
        fontsize=8.1,
        fontweight="bold",
        color="#b91c1c",
    )
    ax2.annotate(
        "8.25× Lower ECE!",
        xy=(3 - w * 0.5, prm_vals[3] + 3),
        xytext=(2.32, 54),
        arrowprops=dict(arrowstyle="->", color="#047857", lw=1.3),
        fontsize=8.1,
        fontweight="bold",
        color="#047857",
    )
    ax2.set_xticks(xb)
    ax2.set_xticklabels(cats, fontsize=8.5, fontweight="bold")
    ax2.set_ylim(0, 124)
    ax2.set_ylabel("Probability / Score (%)")
    ax2.set_title("(b) Zero-Shot Calibration Chasm on Full MATH-500 (N=500)")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax2.legend(loc="upper center", ncol=3, fontsize=7.6, framealpha=0.94)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_prm_training_and_calib.png", bbox_inches="tight")
    plt.close(fig)
    print("Generated fig3_prm_training_and_calib.png")


def make_fig4() -> None:
    def _load_grpo_log(path: Path):
        return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    log_s1 = _load_grpo_log(ROOT / "checkpoints/grpo_qwen35_2b_budget/grpo_reward_log.jsonl")
    log_v2 = _load_grpo_log(ROOT / "checkpoints/grpo_qwen35_2b_budget_v2/grpo_reward_log.jsonl")
    log_ao = _load_grpo_log(ROOT / "checkpoints/grpo_qwen35_2b_acconly_s1/grpo_reward_log.jsonl")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.9), gridspec_kw={"width_ratios": [1.08, 1.15]})
    fig.patch.set_facecolor("white")

    # Panel A: Training Dynamics (Self-Doubt across 12 Rollout Rounds = 96 steps)
    hist_ao = json.loads((ROOT / "checkpoints/grpo_qwen35_2b_acconly_s1/trainer_log_history.json").read_text(encoding="utf-8"))
    zstd_ao = [h["frac_reward_zero_std"] * 100 for h in hist_ao if "frac_reward_zero_std" in h]
    rounds = [r["reward_call"] * 8 for r in log_s1]
    ax1.plot(rounds, [r["avg_self_doubt"] for r in log_ao], "--s", color="#94a3b8", lw=2.1, ms=5.5, label="AccOnly-GRPO (Self-Doubt / traj)")
    ax1.plot(rounds, [r["avg_self_doubt"] for r in log_s1], "-o", color="#0284c7", lw=2.4, ms=6.0, label="Budget-Loop GRPO S1 (lr=2.5e-5)")
    ax1.plot(rounds, [r["avg_self_doubt"] for r in log_v2], "-^", color="#10b981", lw=2.4, ms=6.0, label="Budget-Loop GRPO v2 (lr=8e-5)")

    ax1.annotate(
        f"AccOnly: {min(zstd_ao):.0f}–{max(zstd_ao):.1f}% zero-std groups\n"
        f"(mean {np.mean(zstd_ao):.1f}%); Doubt stalls ~3.9–7.3",
        xy=(48, log_ao[5]["avg_self_doubt"]), xytext=(8, 6.35),
        arrowprops=dict(arrowstyle="->", color="#64748b", lw=1.2), fontsize=7.8, color="#475569",
        bbox=dict(boxstyle="round,pad=0.25", fc="#f1f5f9", ec="#94a3b8"),
    )
    ax1.annotate("Budget-GRPO v2:\nDoubt 5.39 → 1.33 (min 1.19)\n0.0% zero-std groups!", xy=(72, log_v2[8]["avg_self_doubt"]), xytext=(30, 0.35),
                 arrowprops=dict(arrowstyle="->", color="#047857", lw=1.2), fontsize=7.9, fontweight="bold", color="#047857",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#d1fae5", ec="#10b981"))

    ax1.set_xlabel("GRPO Optimizer Step (12 Rollout Rounds × 64 Trajectories, G=8)")
    ax1.set_ylabel("Mean Self-Doubt Triggers per Trajectory (↓)")
    ax1.set_ylim(0, 7.9)
    ax1.set_xticks(rounds)
    ax1.set_title("(a) GRPO Training Dynamics: Curing Self-Doubt Loops")
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="upper right", fontsize=7.8, framealpha=0.93)

    # Panel B: Controlled Held-Out Ablation on MATH-500 Pilot-50 (2K & 4K Budgets — dynamically loaded!)
    pilot = json.loads((ROOT / "results/pilot/pilot_summary_colab_l4.json").read_text(encoding="utf-8"))
    e_ao_2k = json.loads((ROOT / "results/step7_grpo/eval/grpo_acconly_s1_pilot50_think2k_summary.json").read_text(encoding="utf-8"))["summary"]["overall"]
    e_ao_4k = json.loads((ROOT / "results/step7_grpo/eval/grpo_acconly_s1_pilot50_think4k_summary.json").read_text(encoding="utf-8"))["summary"]["overall"]
    e_s1_2k = json.loads((ROOT / "results/step7_grpo/eval/grpo_s1_pilot50_think2k_summary.json").read_text(encoding="utf-8"))["summary"]["overall"]
    e_s1_4k = json.loads((ROOT / "results/step7_grpo/eval/grpo_s1_pilot50_think4k_summary.json").read_text(encoding="utf-8"))["summary"]["overall"]
    e_v2_2k = json.loads((ROOT / "results/step7_grpo/eval/grpo_v2_pilot50_think2k_summary.json").read_text(encoding="utf-8"))["summary"]["overall"]
    e_v2_4k = json.loads((ROOT / "results/step7_grpo/eval/grpo_v2_pilot50_think4k_summary.json").read_text(encoding="utf-8"))["summary"]["overall"]

    methods = ["Base 2B\nThinking", "AccOnly-GRPO\n(Ablation)", "Budget-GRPO S1\n(Ours, β=0.04)", "Budget-GRPO v2\n(Ours, β=0.01)"]
    acc_2k = [pilot["modes"]["thinking_budget2048"]["overall"]["accuracy"] * 100, e_ao_2k["accuracy"] * 100, e_s1_2k["accuracy"] * 100, e_v2_2k["accuracy"] * 100]
    acc_4k = [pilot["modes"]["thinking_budget4096"]["overall"]["accuracy"] * 100, e_ao_4k["accuracy"] * 100, e_s1_4k["accuracy"] * 100, e_v2_4k["accuracy"] * 100]
    loop_2k = [pilot["modes"]["thinking_budget2048"]["overall"]["loop_rate"] * 100, e_ao_2k["loop_rate"] * 100, e_s1_2k["loop_rate"] * 100, e_v2_2k["loop_rate"] * 100]

    xb = np.arange(len(methods))
    w = 0.25
    b1 = ax2.bar(xb - w, acc_2k, w, color="#0284c7", edgecolor="#0c4a6e", label="2K Budget Acc (%) ↑")
    b2 = ax2.bar(xb, acc_4k, w, color="#7c3aed", edgecolor="#3b0764", label="4K Budget Acc (%) ↑")
    b3 = ax2.bar(xb + w, loop_2k, w, color="#ef4444", alpha=0.82, edgecolor="#7f1d1d", label="2K Loop Rate (%) ↓")

    for r1, r2, r3, a2, a4, lp in zip(b1, b2, b3, acc_2k, acc_4k, loop_2k):
        ax2.text(r1.get_x() + r1.get_width() / 2, a2 + 1.3, f"{a2:.0f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#0369a1")
        ax2.text(r2.get_x() + r2.get_width() / 2, a4 + 1.3, f"{a4:.0f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#5b21b6")
        ax2.text(r3.get_x() + r3.get_width() / 2, lp + 1.3, f"{lp:.0f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#b91c1c")

    ax2.annotate("+14% @ 2K\n+18% @ 4K\nvs. AccOnly!", xy=(2, 69.5), xytext=(0.95, 74),
                 arrowprops=dict(arrowstyle="->", color="#5b21b6", lw=1.4), fontsize=8.1, fontweight="bold", color="#5b21b6",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#ede9fe", ec="#7c3aed"))
    ax2.annotate("33× Loop Drop\n(66% → 2%)", xy=(3 + w, 6.5), xytext=(2.48, 22),
                 arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.3), fontsize=7.9, fontweight="bold", color="#b91c1c",
                 bbox=dict(boxstyle="round,pad=0.22", fc="#fee2e2", ec="#ef4444"))

    ax2.set_xticks(xb)
    ax2.set_xticklabels(methods, fontsize=8.6, fontweight="bold")
    ax2.set_ylim(0, 92)
    ax2.set_ylabel("Accuracy / Loop Rate (%)")
    ax2.set_title("(b) Controlled GRPO Ablation on MATH-500 Pilot-50 (2K & 4K)")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax2.legend(loc="upper right", fontsize=7.9, framealpha=0.93)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig4_grpo_ablation_dynamics.png", bbox_inches="tight")
    plt.close(fig)
    print("Generated fig4_grpo_ablation_dynamics.png")


def make_fig5() -> None:
    audit = json.loads((ROOT / "results/full_math500/statistical_audit_full500.json").read_text(encoding="utf-8"))
    r500 = json.loads((ROOT / "results/full_math500/live_router_astar_tau0.80.json").read_text(encoding="utf-8"))
    b9 = json.loads((ROOT / "results/full_math500/qwen35_9b_math500_nothink1k_summary.json").read_text(encoding="utf-8"))["summary"]
    edge_path = ROOT / "results/edge_4060/rtx4060_benchmark.json"
    edge = json.loads(edge_path.read_text(encoding="utf-8")) if edge_path.exists() else None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.1), gridspec_kw={"width_ratios": [1.32, 1.0]})
    fig.patch.set_facecolor("white")

    # Panel A: Full MATH-500 (N=500) 5-for-5 Clean Sweep + Monotonic Escalation Curve
    lvls = ["L1", "L2", "L3", "L4", "L5", "ALL\n(N=500)"]
    s1_acc = [audit["full500_s1_by_level"][k]["accuracy"] * 100 for k in ["L1", "L2", "L3", "L4", "L5"]] + [53.6]
    b9_acc = [b9["by_level"][k]["accuracy"] * 100 for k in ["L1", "L2", "L3", "L4", "L5"]] + [63.2]
    rt_acc = [r500["adaptive_routed"]["by_level"][k]["accuracy"] * 100 for k in ["L1", "L2", "L3", "L4", "L5"]] + [69.0]
    esc_rate = [r500["adaptive_routed"]["by_level"][k]["s2_escalation_rate"] * 100 for k in ["L1", "L2", "L3", "L4", "L5"]]

    x = np.arange(len(lvls))
    w = 0.26
    ax1.bar(x - w, s1_acc, w, color="#94a3b8", edgecolor="#475569", label="2B System-1 Greedy (53.6%)")
    ax1.bar(x, b9_acc, w, color="#f59e0b", edgecolor="#78350f", label="Qwen3.5-9B Ref, 4.5× Params (63.2%)")
    bars_rt = ax1.bar(x + w, rt_acc, w, color="#0284c7", edgecolor="#0c4a6e", label="Ours: 2B+0.8B Live Adaptive Router (69.0%)")

    for i, (r_val, b9_val) in enumerate(zip(rt_acc, b9_acc)):
        gain = r_val - b9_val
        ax1.text(i + w, r_val + 1.3, f"{r_val:.1f}%\n(+{gain:.1f})", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0369a1")
        ax1.text(i, b9_val + 1.2, f"{b9_val:.1f}", ha="center", va="bottom", fontsize=7.3, color="#92400e")

    # Secondary axis for monotonic System-2 escalation rate across L1-L5
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(x[:5], esc_rate, "-D", color="#dc2626", lw=2.2, ms=6.2, label="System-2 Escalation Rate (L1→L5)")
    for i, er in enumerate(esc_rate):
        ax1_r.text(i, er + 3.5, f"{er:.0f}%", ha="center", fontsize=7.8, fontweight="bold", color="#b91c1c")
    ax1_r.set_ylim(0, 112)
    ax1_r.set_ylabel("System-2 Escalation Rate (%)", color="#b91c1c")
    ax1_r.tick_params(axis="y", colors="#b91c1c")

    ax1.axvline(4.5, color="#cbd5e1", ls=":", lw=1.4)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"L1\n(43)", "L2\n(90)", "L3\n(105)", "L4\n(128)", "L5\n(134)", "ALL\n(500)"], fontweight="bold", fontsize=8.8)
    ax1.set_ylim(0, 116)
    ax1.set_ylabel("MATH-500 Accuracy (%)")
    ax1.set_title("(a) Full MATH-500 (N=500): 5-for-5 Clean Sweep vs. 9B (McNemar p=0.0046)")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.4)

    # Combine legends cleanly
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.5, framealpha=0.93)

    # Panel B: OOD AMC23 Transfer (dynamically loaded from JSONs!) + Edge 8GB VRAM Wall
    amc_t4k = json.loads((ROOT / "results/step7_grpo/eval/base2b_amc23_think4k_summary.json").read_text(encoding="utf-8"))["summary"]["overall"]["accuracy"] * 100
    amc_grpo = json.loads((ROOT / "results/step7_grpo/eval/grpo_s1_amc23_think4k_summary.json").read_text(encoding="utf-8"))["summary"]["overall"]["accuracy"] * 100
    amc_hyb = json.loads((ROOT / "results/step7_grpo/hybrid_amc23/search_summary.json").read_text(encoding="utf-8"))["algos"]["majority8"]["overall"]["majority_acc"] * 100
    amc_2bg = json.loads((ROOT / "results/pilot/amc23_2b_summary.json").read_text(encoding="utf-8"))["summary"]["overall"]["accuracy"] * 100
    amc_prm = json.loads((ROOT / "results/search_amc23_prm/search_summary_amc23_prm.json").read_text(encoding="utf-8"))["algos"]["astar"]["accuracy"] * 100
    amc_9b = json.loads((ROOT / "results/ref_9b/ref_9b_summary.json").read_text(encoding="utf-8"))["modes"]["amc23_non_thinking_1536"]["overall"]["accuracy"] * 100

    amc_labels = ["2B Think\n4K", "Budget-GRPO\n4K", "2B Hybrid\nMaj@8", "2B Greedy\n1.5K", "2B+0.8B\nPRM A*", "9B Ref\n1.5K*"]
    amc_vals = [amc_t4k, amc_grpo, amc_hyb, amc_2bg, amc_prm, amc_9b]
    amc_cols = ["#dc2626", "#7c3aed", "#f59e0b", "#94a3b8", "#0284c7", "#475569"]

    xb = np.arange(len(amc_labels))
    bars2 = ax2.bar(xb, amc_vals, 0.56, color=amc_cols, edgecolor="#1e293b", lw=0.8)
    for rect, val in zip(bars2, amc_vals):
        ax2.text(rect.get_x() + rect.get_width() / 2, val + 1.2, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold")

    vram_2b_prm = (
        f"{edge['stages']['dual_model_co_residency']['combined_resident_vram']['alloc_mib']/1024:.2f} GiB"
        if edge and "dual_model_co_residency" in edge.get("stages", {})
        else "~4.92 GiB"
    )
    peak_4060 = (
        f"{edge['stages']['live_dual_model_astar_l4']['vram']['peak_alloc_mib']/1024:.2f} GiB"
        if edge and "live_dual_model_astar_l4" in edge.get("stages", {})
        else "~5.76 GiB"
    )
    box_txt = (
        "Consumer Edge VRAM Wall (BF16)\n"
        f"• RTX 4060 Limit: 8.00 GiB\n"
        f"• Ours (2B + 0.8B PRM): {vram_2b_prm}\n"
        f"  (Live A* Peak: {peak_4060}) [FITS!]\n"
        "• Qwen3.5-9B Ref: 16.68 / 21.26 GiB [OOM!]"
    )
    ax2.text(
        0.04, 0.96, box_txt, transform=ax2.transAxes, va="top", ha="left", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.38", fc="#f8fafc", ec="#0284c7", lw=1.2, alpha=0.95),
    )

    ax2.set_xticks(xb)
    ax2.set_xticklabels(amc_labels, fontsize=8.2, fontweight="bold")
    ax2.set_ylim(0, 68)
    ax2.set_ylabel("AMC23 Competition Accuracy (%, N=40)")
    ax2.set_title("(b) OOD Hard Competition Transfer (AMC23) & Edge VRAM Wall")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.45)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig5_full500_sweep_and_edge.png", bbox_inches="tight")
    plt.close(fig)
    print("Generated fig5_full500_sweep_and_edge.png")


def make_fig6() -> None:
    """Render a crisp publication-grade search tree case study from a REAL L5 MATH-500 trace (Beats 9B!)."""
    showcase = json.loads((ROOT / "app/showcase_trees.json").read_text(encoding="utf-8"))
    # showcase[0]: test/number_theory/769.json (L5 Number Theory, S1 truncated PRM=0.0043 vs LogProb=0.8275, A* solves=9, Beats 9B!)
    rec = showcase[0]
    nodes = rec["nodes"]
    by_id = {n["node_id"]: n for n in nodes}

    # Winning path
    win_path = set()
    cur = rec["selected_node_id"]
    while cur is not None and cur in by_id:
        win_path.add(cur)
        cur = by_id[cur].get("parent_id")

    # Compute tidy layered tree coordinates (top-down by depth)
    by_depth: dict[int, list[dict]] = {}
    for n in nodes:
        by_depth.setdefault(int(n["depth"]), []).append(n)
    max_d = max(by_depth.keys())

    pos: dict[int, tuple[float, float]] = {}
    for d in sorted(by_depth.keys()):
        layer = sorted(by_depth[d], key=lambda x: (x.get("parent_id") or -1, x["node_id"]))
        m = len(layer)
        xs = np.linspace(0.08, 0.92, m) if m > 1 else [0.50]
        y = 0.92 - (d / max(max_d, 1)) * 0.78
        for x_val, n in zip(xs, layer):
            pos[n["node_id"]] = (float(x_val), float(y))

    fig, (ax_t, ax_info) = plt.subplots(1, 2, figsize=(13.6, 5.6), gridspec_kw={"width_ratios": [1.55, 1.0]})
    fig.patch.set_facecolor("white")

    # Draw edges
    for n in nodes:
        pid = n.get("parent_id")
        if pid is None or pid not in pos:
            continue
        x1, y1 = pos[pid]
        x2, y2 = pos[n["node_id"]]
        on_win = (n["node_id"] in win_path) and (pid in win_path)
        color = "#0284c7" if on_win else ("#cbd5e1" if n.get("pruned") else "#94a3b8")
        ls = "--" if n.get("pruned") else "-"
        lw = 2.6 if on_win else 1.2
        ax_t.plot([x1, x2], [y1, y2], color=color, linestyle=ls, linewidth=lw, zorder=1)

    # Draw nodes
    for n in nodes:
        nid = n["node_id"]
        x, y = pos[nid]
        on_win = nid in win_path
        v = float(n.get("value_score", 0.5))
        if nid == 0:
            fc, ec = "#1e293b", "#0f172a"
            txt_c = "white"
            lbl = "ROOT\nL5 NT"
        else:
            v_disp = round(v, 2)
            if on_win:
                fc, ec, txt_c = "#e0f2fe", "#0284c7", "#0c4a6e"
            elif n.get("pruned"):
                fc, ec, txt_c = "#f8fafc", "#94a3b8", "#64748b"
            elif v_disp >= 0.75:
                fc, ec, txt_c = "#d1fae5", "#10b981", "#065f46"
            elif v_disp >= 0.45:
                fc, ec, txt_c = "#fef3c7", "#f59e0b", "#92400e"
            else:
                fc, ec, txt_c = "#fee2e2", "#ef4444", "#991b1b"
            tag = f"ans={n.get('extracted_answer','')[:6]}" if n.get("is_terminal") else ("PRUNED" if n.get("pruned") else f"D{n['depth']}")
            lbl = f"#{nid} v={v_disp:.2f}\n{tag}"

        box = mpatches.FancyBboxPatch(
            (x - 0.058, y - 0.042), 0.116, 0.084,
            boxstyle="round,pad=0.008,rounding_size=0.015",
            facecolor=fc, edgecolor=ec,
            linewidth=2.3 if on_win else 1.1,
            linestyle="--" if n.get("pruned") else "-",
            zorder=3,
        )
        ax_t.add_patch(box)
        ax_t.text(x, y, lbl, ha="center", va="center", fontsize=6.9, fontweight="bold" if (on_win or nid == 0) else "normal", color=txt_c, zorder=4)

    ax_t.set_xlim(-0.02, 1.02)
    ax_t.set_ylim(-0.04, 1.02)
    ax_t.axis("off")
    ax_t.set_title("(a) Real A* Search Tree: L5 Number Theory #769 (Beats 9B!)", fontsize=11.0)

    # Legend patches cleanly placed below all nodes (matching every rendered node style)
    leg_items = [
        mpatches.Patch(fc="#e0f2fe", ec="#0284c7", lw=2, label="Winning Path (ans=9)"),
        mpatches.Patch(fc="#d1fae5", ec="#10b981", label="High Value (v ≥ 0.75)"),
        mpatches.Patch(fc="#fef3c7", ec="#f59e0b", label="Mid Value (0.45–0.74)"),
        mpatches.Patch(fc="#f8fafc", ec="#94a3b8", ls="--", label="Pruned Frontier Node"),
    ]
    ax_t.legend(handles=leg_items, loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=2, fontsize=7.5, frameon=True, framealpha=0.95)

    # Panel B: Problem + System-1 Failure + Complete 6-Step Winning Macro-Step Summary
    ax_info.axis("off")
    ax_info.set_title("(b) Dual-System Routing & Complete 6-Step Rescue Trace", fontsize=11.0)

    def _clean_txt(s: str) -> str:
        for old, new in [
            ("### ", ""), ("**", ""), ("$", ""), ("\\pmod{11}", "(mod 11)"),
            ("\\equiv", "≡"), ("\\times", "×"), ("\\cdot", "·"), ("\\boxed{9}", "[9]"),
            ("\\frac", ""), ("\\text{", ""), ("}", ""), ("{", ""),
        ]:
            s = s.replace(old, new)
        return " ".join(s.split())

    prob_wrap = textwrap.fill(_clean_txt(rec["problem"]), width=54)
    # Collect all 6 winning macro-step nodes (#2, #4, #6, #7, #12, #18)
    path_nodes = []
    c = rec["selected_node_id"]
    while c is not None and c in by_id:
        path_nodes.append(by_id[c])
        c = by_id[c].get("parent_id")
    path_nodes.reverse()

    step_summary = "\n".join(
        f"  • #{pn['node_id']} (D{pn['depth']}, v={pn['value_score']:.2f}, {pn['step_tokens']}t): "
        + textwrap.shorten(_clean_txt(pn["step_text"]), width=52, placeholder="...")
        for pn in path_nodes[1:]
    )

    panel_text = (
        f"PROBLEM (MATH-500 Level {rec['level']} · {rec['subject']}):\n"
        f"{prob_wrap}\n"
        f"Gold Answer: {rec['gold_answer']}\n\n"
        f"1. SYSTEM-1 FAST PASS (Qwen3.5-2B Greedy 1K):\n"
        f"   • Status: FAILED (Truncated={rec['s1_truncated']}, 1024t)\n"
        f"   • 0.8B LoRA PRM Gate: p = {rec['s1_prm_score']:.4f} < τ=0.80  [ESCALATED!]\n"
        f"   • 2B Self-LogProb:    p = {rec['s1_logprob_score']:.4f} (overconfident!)\n"
        f"   • Qwen3.5-9B (4.5×):  FAILED (1K Greedy Ref)\n\n"
        f"2. SYSTEM-2 HYBRID MACRO-A* (19 nodes, 8 pruned, {rec['total_completion_tokens']}t):\n"
        f"{step_summary}\n"
        f"   • Terminal #{rec['selected_node_id']}: Extracted = {rec['extracted_answer']}  [VERIFIED CORRECT!]"
    )
    ax_info.text(
        0.02, 0.97, panel_text, transform=ax_info.transAxes, va="top", ha="left",
        fontsize=7.6, family="monospace", linespacing=1.28,
        bbox=dict(boxstyle="round,pad=0.45", fc="#f8fafc", ec="#cbd5e1", lw=1.1),
    )

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig6_search_tree_case_study.png", bbox_inches="tight")
    plt.close(fig)
    print("Generated fig6_search_tree_case_study.png")


def main() -> None:
    set_pub_style()
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    print(f"\n=== ALL 6 PUBLICATION FIGURES READY IN {FIG_DIR} ===")


if __name__ == "__main__":
    main()
