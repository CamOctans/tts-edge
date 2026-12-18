"""Math-Shepherd Automated Monte Carlo Rollout Data Generator for Step-Level PRM Training.

Strictly decontaminates against MATH-500 test problems and AMC23 before sampling.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from tts_edge.eval.math_verifier import verify_math_response
from tts_edge.models.prm_model import split_reasoning_steps
from tts_edge.models.qwen35_runner import SYSTEM_PROMPT
from tts_edge.utils.logging_utils import append_jsonl, read_jsonl, set_seed


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def load_decontaminated_math_train(
    exclude_files: list[str],
    num_problems: int = 300,
    seed: int = 42,
    level_weights: dict[int, float] | None = None,
) -> list[dict[str, Any]]:
    """Load MATH training split, strictly removing any overlap with test benchmarks."""
    excluded: set[str] = set()
    for path in exclude_files:
        p = Path(path)
        if p.exists():
            for rec in read_jsonl(p):
                excluded.add(_norm_text(rec["problem"]))

    candidates = [
        ("DigitalLearningGmbH/MATH-lighteval", "train"),
        ("hendrycks/competition_math", "train"),
        ("qwedsacf/competition_math", "train"),
        ("EleutherAI/hendrycks_math", "train"),
    ]
    ds = None
    used_repo = None
    last_err: Exception | None = None
    for repo, split in candidates:
        try:
            ds = load_dataset(repo, split=split)
            used_repo = repo
            break
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    if ds is None:
        raise RuntimeError(f"Could not load MATH train split from any candidate repo: {last_err}")

    by_level: dict[int, list[dict[str, Any]]] = defaultdict(list)
    skipped_overlap = 0
    for idx, row in enumerate(ds):
        prob = str(row.get("problem", "")).strip()
        if not prob or _norm_text(prob) in excluded:
            skipped_overlap += 1
            continue
        lvl_raw = str(row.get("level", "0"))
        lvl = int("".join(c for c in lvl_raw if c.isdigit()) or 0)
        sol = str(row.get("solution", "")).strip()
        ans = str(row.get("answer", "")).strip()
        if not ans:
            ver = verify_math_response(sol, "__dummy__")
            ans = ver.extracted_answer
        if not ans:
            continue
        by_level[lvl].append(
            {
                "id": f"math_train_{idx:05d}",
                "level": lvl,
                "subject": str(row.get("type") or row.get("subject") or "Unknown"),
                "problem": prob,
                "answer": ans,
            }
        )

    rng = random.Random(seed)
    # Weight sampling slightly toward harder levels (L2..L5) where PRM signal is richest
    weights = level_weights or {1: 0.10, 2: 0.15, 3: 0.25, 4: 0.25, 5: 0.25}
    selected: list[dict[str, Any]] = []
    for lvl, frac in weights.items():
        pool = by_level.get(lvl, [])
        rng.shuffle(pool)
        k = int(round(num_problems * frac))
        selected.extend(pool[:k])
    rng.shuffle(selected)
    print(
        f"[PRMData] Loaded {len(selected)} decontaminated MATH-train problems from {used_repo} "
        f"(excluded {skipped_overlap} test overlaps)",
        flush=True,
    )
    return selected[:num_problems]


@torch.inference_mode()
def batched_generate(
    model: Any,
    tokenizer: Any,
    eos_ids: list[int],
    prompts: list[str],
    max_new_tokens: int,
    temperature: float,
    batch_size: int,
) -> list[str]:
    eos_set = set(eos_ids)
    outputs: list[str] = []
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(model.device)
        in_len = inputs["input_ids"].shape[1]
        out_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0),
            temperature=max(temperature, 1e-5),
            top_p=0.95,
            top_k=20,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=eos_ids,
        )
        new_batch = out_ids[:, in_len:].cpu().tolist()
        for row in new_batch:
            cut = next((i for i, tid in enumerate(row) if tid in eos_set), None)
            trimmed = row[:cut] if cut is not None else row
            outputs.append(tokenizer.decode(trimmed, skip_special_tokens=False))
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Math-Shepherd MC step labels for PRM training.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-2B")
    parser.add_argument("--num-problems", type=int, default=250)
    parser.add_argument("--solutions-per-problem", type=int, default=2)
    parser.add_argument("--mc-rollouts", type=int, default=4)
    parser.add_argument("--max-prefixes-per-sol", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--out-file", type=str, default="data/prm_mc_dataset.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    problems = load_decontaminated_math_train(
        exclude_files=["data/math500_full.jsonl", "data/amc23.jsonl"],
        num_problems=args.num_problems,
        seed=args.seed,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True, use_kernels=True
    )
    model.eval()
    eos_ids = sorted(
        {
            int(x)
            for src in (tokenizer.eos_token_id, getattr(model.generation_config, "eos_token_id", None))
            for x in (src if isinstance(src, (list, tuple)) else ([src] if isinstance(src, int) else []))
        }
    )

    def fmt_prompt(prob: str, prefix: str = "") -> str:
        base = tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prob}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return base + prefix

    out_path = Path(args.out_file)
    existing = read_jsonl(out_path) if out_path.exists() else []
    done_prob_ids = {r["problem_id"] for r in existing}
    remaining = [p for p in problems if p["id"] not in done_prob_ids]
    print(f"[PRMData] Remaining problems: {len(remaining)}/{len(problems)}", flush=True)

    # Process in chunks of 25 problems for crash-safe incremental saving
    chunk_size = 25
    t_all = time.perf_counter()
    total_written = len(existing)

    for c_start in range(0, len(remaining), chunk_size):
        chunk = remaining[c_start : c_start + chunk_size]
        t0 = time.perf_counter()

        # Phase 1: Generate diverse candidate solutions for chunk
        sol_prompts = []
        sol_meta = []
        for prob in chunk:
            for s_idx in range(args.solutions_per_problem):
                sol_prompts.append(fmt_prompt(prob["problem"]))
                sol_meta.append((prob, s_idx))

        sol_texts = batched_generate(
            model, tokenizer, eos_ids, sol_prompts, max_new_tokens=900, temperature=0.8, batch_size=args.batch_size
        )

        # Phase 2: Select balanced prefixes (intermediate + terminal) for MC rollouts
        mc_prompts = []
        mc_prefix_jobs = []
        terminal_records = []

        for (prob, s_idx), sol_txt in zip(sol_meta, sol_texts):
            steps = split_reasoning_steps(sol_txt)
            if len(steps) < 2:
                continue

            # Always include the full terminal solution with exact ground-truth label 1.0 / 0.0
            full_ok = verify_math_response(sol_txt, prob["answer"]).is_correct
            terminal_records.append(
                {
                    "problem_id": prob["id"],
                    "level": prob["level"],
                    "problem": prob["problem"],
                    "gold_answer": prob["answer"],
                    "prefix_text": sol_txt.strip(),
                    "step_idx": len(steps),
                    "total_steps": len(steps),
                    "is_terminal": True,
                    "mc_soft_label": 1.0 if full_ok else 0.0,
                    "mc_hard_label": 1 if full_ok else 0,
                    "mc_k": 1,
                }
            )

            # Sample up to max_prefixes_per_sol intermediate prefixes evenly across the trajectory
            inter_indices = list(range(1, len(steps)))
            if len(inter_indices) > args.max_prefixes_per_sol:
                step_stride = len(inter_indices) / args.max_prefixes_per_sol
                chosen_idx = [inter_indices[int(i * step_stride)] for i in range(args.max_prefixes_per_sol)]
            else:
                chosen_idx = inter_indices

            for k_idx in chosen_idx:
                pfx_text = "\n\n".join(steps[:k_idx]) + "\n\n"
                job_idx = len(mc_prefix_jobs)
                mc_prefix_jobs.append(
                    {
                        "problem_id": prob["id"],
                        "level": prob["level"],
                        "problem": prob["problem"],
                        "gold_answer": prob["answer"],
                        "prefix_text": pfx_text.strip(),
                        "step_idx": k_idx,
                        "total_steps": len(steps),
                        "is_terminal": False,
                    }
                )
                for _ in range(args.mc_rollouts):
                    mc_prompts.append((job_idx, fmt_prompt(prob["problem"], prefix=pfx_text)))

        # Phase 3: Run all MC rollouts for this chunk in large GPU batches
        rollout_outputs = batched_generate(
            model,
            tokenizer,
            eos_ids,
            [p for _, p in mc_prompts],
            max_new_tokens=640,
            temperature=0.75,
            batch_size=args.batch_size,
        )

        hits_by_job: dict[int, list[int]] = defaultdict(list)
        for (job_idx, _), completion in zip(mc_prompts, rollout_outputs):
            job = mc_prefix_jobs[job_idx]
            full_rollout = job["prefix_text"] + "\n\n" + completion
            ok = verify_math_response(full_rollout, job["gold_answer"]).is_correct
            hits_by_job[job_idx].append(1 if ok else 0)

        # Save terminal + MC-labeled intermediate prefixes
        for rec in terminal_records:
            append_jsonl(out_path, rec)
            total_written += 1

        for job_idx, job in enumerate(mc_prefix_jobs):
            hits = hits_by_job[job_idx]
            soft = round(sum(hits) / max(len(hits), 1), 4)
            rec = {
                **job,
                "mc_soft_label": soft,
                "mc_hard_label": 1 if soft >= 0.5 else 0,
                "mc_k": len(hits),
            }
            append_jsonl(out_path, rec)
            total_written += 1

        print(
            f"[PRMData] Chunk {c_start+1}-{c_start+len(chunk)}/{len(remaining)} | "
            f"dt={time.perf_counter()-t0:.1f}s | total_examples={total_written} | elapsed={time.perf_counter()-t_all:.0f}s",
            flush=True,
        )

    print(f"=== PRM DATA GENERATION COMPLETE: {total_written} examples -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
