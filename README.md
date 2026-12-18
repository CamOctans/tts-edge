# TTS-Edge: Explicit Classical Search vs. Implicit Long-CoT on Edge LLMs

**显式经典搜索与隐式长思维链的对比研究：面向边缘大语言模型的预算感知自适应测试时扩展**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E.svg)](LICENSE)
[![Models: Qwen3.5 2B + 0.8B](https://img.shields.io/badge/Models-Qwen3.5--2B%20%2B%200.8B%20LoRA%20PRM-0284C7)](src/tts_edge/models/)
[![Edge Hardware: RTX 4060 8 GiB](https://img.shields.io/badge/Edge%20Verified-RTX%204060%208%20GiB%20BF16-76B900)](results/edge_4060/rtx4060_benchmark.json)

> **TL;DR**: Under realistic edge token budgets (`1K–4K`) and consumer `8 GiB` VRAM limits, enabling implicit Long-CoT (`<think>...</think>`) on `Qwen3.5-2B` triggers catastrophic **Overthinking Collapse** (`64% → 12%` at 2K). By reviving classical AI heuristic search (**Macro-Step Batched Beam / Best-First A\* / PUCT MCTS**) guided by an ultra-lightweight calibrated **`Qwen3.5-0.8B` LoRA Process Reward Model** (`0.9714` AUROC, `0.0360` ECE zero-shot on `MATH-500`) inside a **System-1 / System-2 Adaptive Router**, our `2B + 0.8B` edge stack achieves **69.0% (345/500)** live (**69.2%** Pareto optimum at `τ = 0.00`) on full **`MATH-500`**—sweeping the **4.5× larger `Qwen3.5-9B`** 1K single-pass reference (`63.2%`, 316/500) **5-for-5 across all difficulty levels L1–L5** (exact McNemar `p = 0.00464`) while running natively in **BF16 on a consumer RTX 4060 Laptop 8 GiB** (`4.92 GiB` co-resident / `5.76 GiB` live A\* peak, vs. `16.68 / 21.26 GiB` OOM for `9B`).

<p align="center">
  <img src="figures/fig5_full500_sweep_and_edge.png" alt="Full MATH-500 5-for-5 Sweep vs Qwen3.5-9B and AMC23 OOD Transfer" width="96%" />
</p>

---

## Key Research Findings

1. **Overthinking Collapse on Edge LLMs (`Pilot-50`, $N=50$)**: Turning on native `<think>` mode at a 2K budget causes `Qwen3.5-2B` accuracy to collapse from **64.0%** (non-thinking greedy) to **12.0%** (**-52.0 pp**), with **92.0%** unclosed `</think>`, **66.0%** semantic loops, and **6.46** self-doubt triggers/trace. Even doubling to 4K leaves accuracy at **26.0%** (78% loops, 14.40 self-doubts), and 4.5× larger `Qwen3.5-9B` drops to **32.0%** at 2K.
2. **Tree Horizon Starvation & Macro-Step Batched Search**: Splitting LLM steps by micro-paragraphs (`24` tokens) starves search trees before reaching `\boxed{}` (`40%–82%` fallback). Switching to **Macro-Step chunking** (`120–280` tokens, `≥ 360` chars) with **Lockstep Multi-Tree GPU Batching** boosts Beam, A\*, and MCTS by **+12% / +36% / +32%**, with `Macro-A*` reaching **82.0%** on Pilot-50 (`2,930.0` tok, **-50.5%** tokens vs. `BoN@8`).
3. **Ultra-Calibrated `0.8B` LoRA PRM & Weak-to-Strong Trade-off**: Trained from **1,963 strictly decontaminated** Math-Shepherd Monte Carlo soft labels (`0 / 540` overlap with `MATH-500 + AMC23`) using `logits_to_keep=1` + left-truncation in only **3.79 GiB peak VRAM** (`9.34M` LoRA params), our `0.8B` PRM reaches **0.9016** held-out AUROC (best-checkpoint ECE **0.0938**, trajectory-min ECE **0.0700**) and **0.9714 AUROC / 0.0360 ECE** zero-shot on full `MATH-500` (**8.25× lower ECE** than `2B` self-LogProb `0.2969`). Combining `0.5·PRM + 0.5·LogProb` yields a **Hybrid Verifier** that bridges weak-verifier capacity limits on L4–L5 while preserving calibration.
4. **Controlled Budget- & Loop-Aware GRPO vs. Explicit Search**: In a tightly controlled 96-step (`0.24`-epoch) ablation against `Accuracy-Only GRPO`, our continuous loop/self-doubt/closure/conciseness reward eliminates **25.0%–87.5% (mean 63.5%)** zero-variance rollout groups down to **0.0%**, outperforming standard GRPO by **+14.0%** at 2K (`42%` vs. `28%`) and **+18.0%** at 4K (`64%` vs. `46%`), while our aggressive `v2` configuration slashes 2K loops **33×** (`66% → 2%`). Yet at a ~`2,925`-token iso-budget (`2,930` vs. `2,921`), explicit **`Macro-A*` (`82.0%`)** still beats lightweight RL-tuned Long-CoT (`64.0%`) by **+18.0 pp**.
5. **Full `MATH-500` ($N=500$) Statistical Victory & `RTX 4060 8 GiB` Native Deployment**: Zero-parameter System-1 / System-2 routing automatically scales escalation monotonically with difficulty (`L1: 16.3% → L5: 76.9%`), sweeps `9B` 5-for-5 across L1–L5 (`p = 0.00464`), reaches **45.0%** (`18/40`) OOD on `AMC23` (4.5× `GRPO 4K`'s `10.0%`), and runs live in native BF16 on an **RTX 4060 Laptop 8 GiB** with **+2.24 GiB** VRAM headroom.

---

## Headline Results

### 1. Full `MATH-500` ($N=500$) End-to-End Evaluation (BF16)

| Method | VRAM (Res / Peak, BF16) | L1 (43) | L2 (90) | L3 (105) | L4 (128) | L5 (134) | Overall (500) | 95% Wilson CI | Avg Tokens | S2 Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3.5-2B` System-1 (1K Greedy) | 3.51 / 4.79 GiB | 83.7% | 73.3% | 65.7% | 50.0% | 24.6% | **53.6%** (268/500) | [49.2%, 57.9%] | 786.7 | 0.0% |
| `Qwen3.5-9B` Ref (1K Greedy, 4.5×) | 16.68 / 21.26 GiB (OOM) | 93.0% | 83.3% | 76.2% | 57.8% | 35.1% | **63.2%** (316/500) | [58.9%, 67.3%] | 770.2 | — |
| **Ours: Live Adaptive Router (`τ = 0.80`)** | **4.92 / 5.76 GiB (✓)** | **95.3%** | **86.7%** | **81.0%** | **68.8%** | **39.6%** | **69.0%** (345/500) | [64.8%, 72.9%] | 2,764.1 | 46.0% |
| **Ours: Pareto Optimum (`τ = 0.00` gate)** | **4.92 / 5.76 GiB (✓)** | — | — | — | — | — | **69.2%** (346/500) | [65.0%, 73.1%] | **2,664.5** | **42.8%** |
| **Delta vs. `9B` (`τ = 0.80`)** | **-70.5% / -72.9%** | **+2.3%** | **+3.3%** | **+4.8%** | **+10.9%** | **+4.5%** | **+5.8% (+29)** | **McNemar `p = 0.00464`** | 3.59× tok | — |

> **Comparison Note**: The `Qwen3.5-9B` reference runs single-pass 1K non-thinking greedy decoding (`38.2%` overall truncation). This evaluates how much edge test-time compute (`3.59×` average tokens) enables a consumer-8-GiB-feasible `2B + 0.8B` stack to surpass a 4.5× larger single-pass model that OOMs on 8 GiB GPUs. Full statistical audit: [`results/full_math500/statistical_audit_full500.json`](results/full_math500/statistical_audit_full500.json).

### 2. Local Consumer Hardware Telemetry (`RTX 4060 Laptop GPU, 8.00 GiB`, Native BF16)

| Benchmark Stage (Native `BF16`, PyTorch Allocated VRAM) | Resident VRAM | Peak VRAM | 8 GiB Margin | Measured Speed / Latency |
| :--- | :---: | :---: | :---: | :---: |
| Stage 1: `Qwen3.5-2B` System-1 (`bs=1`, `max_new_tokens=512`, 3 L1/L2 items) | 3.51 GiB | 4.79 GiB | +3.21 GiB | **31.23 tok/s** (11.6–16.2 s/problem) |
| Stage 2: **`2B` Policy + `0.8B` LoRA PRM Co-Residency** | **4.92 GiB** | **4.99 GiB** | **+3.01 GiB** | PRM short **40.82 ms** / 524t full trace **56.60 ms** / `bs=4` **56.15 ms** |
| Stage 3: **Live `Hybrid Macro-A*` on L4 `#246`** (`E_max=8, D_max=6, B=3072`) | 4.92 GiB | **5.76 GiB** | **+2.24 GiB** | **42.87 s** (15 nodes, **51.20 tok/s**, **Correct ✓**) |
| Stage 4: Merged `Budget-GRPO` LoRA (`merge_and_unload`, standalone) | **3.51 GiB** | **4.73 GiB** | +3.27 GiB | **31.11 tok/s** (**0.00 GiB / 0 ms overhead**) |
| Reference: `Qwen3.5-9B` (Colab A100/L4 measured) | 16.68 GiB | 21.26 GiB | **-13.26 GiB** | **OOM on 8 GiB** |

*(Corresponding PyTorch `memory_reserved` on RTX 4060: `5.64 GiB` in Stage 2 and `6.47 GiB` in Stage 3—comfortably inside `8.00 GiB`.)*

---

## Visual Highlights & Interactive Search Tree Explorer

| Overthinking Collapse (`Pilot-50`) | Search Tree Anatomy (`L5 #769`, Beats `9B`) |
| :---: | :---: |
| ![Overthinking Collapse](figures/fig1_overthinking_collapse.png) | ![L5 #769 Search Tree](figures/fig6_search_tree_case_study.png) |

- **Academic Report (22-page A4 Chinese/Bilingual Monograph)**:
  - Print-ready A4 PDF: [`report/capstone_paper.pdf`](report/capstone_paper.pdf)
  - Self-contained A4 HTML (embedded figures & KaTeX): [`report/capstone_paper.html`](report/capstone_paper.html)
  - Source Markdown: [`report/capstone_paper.md`](report/capstone_paper.md)
- **Interactive Search Tree Visualizer** (zero-backend single-file HTML, preloaded with 4 real `MATH-500` Level 5 trees that beat `Qwen3.5-9B`):
  - Open [`app/tree_visualizer.html`](app/tree_visualizer.html) directly in any browser (supports step-by-step animation, PRM vs. LogProb telemetry cards, baseline failure comparison, and drag-and-drop `.jsonl` logs).
- **3-Minute Research Demo Video Script**: [`docs/DEMO_VIDEO_SCRIPT.md`](docs/DEMO_VIDEO_SCRIPT.md)

---

## Repository Layout

```text
.
├── src/tts_edge/
│   ├── data/benchmarks.py          # Deterministic MATH-500 / Pilot-50 / AMC23 loaders (seed=42)
│   ├── eval/math_verifier.py       # 3-tier symbolic verifier (2s SIGALRM guard) & loop diagnostics
│   ├── models/
│   │   ├── qwen35_runner.py        # Qwen3.5 BF16 wrapper, LoRA merge_and_unload, VRAM telemetry
│   │   └── prm_model.py            # 0.8B LoRA PRM (logits_to_keep=1) & HybridPRMLogProbScorer
│   └── search/
│       ├── step_generator.py       # Macro-step (120–280t, >=360 chars) boundary generator
│       ├── batch_engines.py        # Lockstep multi-tree GPU batching (Majority/Beam/A*/MCTS)
│       └── {base,majority,beam,astar,mcts,router}.py
├── scripts/
│   ├── prepare_datasets.py         # Export standardized JSONL benchmarks
│   ├── test_search_engine.py       # 9 offline deterministic unit tests (no GPU needed)
│   ├── test_verifier.py            # 6 symbolic verifier & loop detector tests
│   ├── run_pilot.py                # Pilot-50 overthinking collapse & decoding diagnostics
│   ├── run_reference_9b.py         # Qwen3.5-9B reference evaluation
│   ├── generate_prm_data.py        # Decontaminated Math-Shepherd MC rollout labeling
│   ├── train_prm.py                # Low-VRAM 0.8B LoRA PRM training (3.79 GiB peak)
│   ├── train_grpo.py               # Budget- & Loop-Aware GRPO vs. Accuracy-Only ablation
│   ├── eval_single_pass.py         # Unified single-pass / GRPO evaluator
│   ├── run_search_eval.py          # Batched Majority / Beam / A* / MCTS evaluator
│   ├── run_adaptive_router.py      # Offline Pareto sweep & live System-1/System-2 router
│   ├── benchmark_rtx4060.py        # Consumer RTX 4060 8 GiB 4-stage profiler
│   ├── analyze_full_results.py     # McNemar exact test, Wilson CI, AUROC/ECE & case export
│   ├── generate_paper_figures.py   # Dynamically plot all 6 publication 300-DPI PNGs from JSON
│   ├── embed_showcase_html.py      # Embed 4 L5 showcase trees into standalone HTML visualizer
│   └── render_report_html.py       # Export A4 academic three-line-table HTML & PDF
├── app/
│   ├── tree_visualizer.html        # Standalone interactive search tree visualizer
│   └── showcase_trees.json         # 4 real L5 MATH-500 search trees beating Qwen3.5-9B
├── configs/pilot_qwen35.yaml       # Experiment configuration template
├── data/                           # Standardized MATH-500, Pilot-50, and AMC23 JSONLs
├── figures/                        # All 6 publication-grade 300-DPI PNG figures
├── report/                         # Capstone paper (.md, self-contained .html, 22-page .pdf)
├── results/                        # Complete desensitized JSON/JSONL logs & statistical audits
├── checkpoints/                    # PRM & GRPO training histories and LoRA configs (no binaries)
├── docs/DEMO_VIDEO_SCRIPT.md       # 3-minute storyboard & narration script
├── pyproject.toml
└── LICENSE
```

> **Model Weights Note**: Large binary adapter weights (`*.safetensors`) and intermediate trainer states are excluded via `.gitignore` to keep the repository lightweight, while all training JSON histories, adapter configs, and evaluation traces are tracked so every statistical table and figure reproduces out of the box.

---

## Quickstart & Reproduction

### 1. Environment Setup

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate
pip install -e .
# Optional: for GRPO reinforcement learning training on Linux/A100
pip install -e ".[rl]"
```

### 2. Offline Verification (No GPU / No Network Required)

```bash
# Run all 9 deterministic search engine tests & 6 symbolic verifier tests
PYTHONPATH=src python scripts/test_search_engine.py
PYTHONPATH=src python scripts/test_verifier.py

# Reproduce full MATH-500 McNemar tests, Wilson CIs, AUROC/ECE & showcase JSON
PYTHONPATH=src python scripts/analyze_full_results.py

# Dynamically regenerate all 6 300-DPI paper figures directly from archived JSON logs
python scripts/generate_paper_figures.py

# Re-render A4 three-line-table HTML & PDF report (requires Chrome/Edge for PDF)
python scripts/render_report_html.py
```

*(On Windows PowerShell 5.1, set `$env:PYTHONPATH="src"` before running `python ...`.)*

### 3. Local RTX 4060 8 GiB Benchmark (Supports Full Offline Mode)

Once `Qwen/Qwen3.5-2B`, `Qwen/Qwen3.5-0.8B`, and your trained LoRA adapters (`checkpoints/prm_qwen35_0.8b/best_adapter`, `checkpoints/grpo_qwen35_2b_budget/final_adapter`) are cached locally:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src python scripts/benchmark_rtx4060.py
```

### 4. End-to-End Training & Full Evaluation Pipeline (Cloud GPU / A100)

```bash
# 1. Prepare benchmarks
PYTHONPATH=src python scripts/prepare_datasets.py

# 2. Generate strictly decontaminated Math-Shepherd MC labels & train 0.8B LoRA PRM
PYTHONPATH=src python scripts/generate_prm_data.py
PYTHONPATH=src python scripts/train_prm.py

# 3. Train Budget- & Loop-Aware GRPO (or --reward-mode acc_only for controlled ablation)
PYTHONPATH=src python scripts/train_grpo.py --reward-mode budget_loop

# 4. Run full MATH-500 live System-1 / System-2 adaptive routing
PYTHONPATH=src python scripts/run_adaptive_router.py --dataset data/math500_full.jsonl --live
```

---

## Citation & License

Released under the [MIT License](LICENSE). If you build upon this codebase or methodology, please cite the accompanying capstone report (`report/capstone_paper.pdf`) along with the foundational works listed in its bibliography (Qwen3.5, Math-Shepherd, DeepSeek-R1/GRPO, DAPO, Snell et al. 2025).
