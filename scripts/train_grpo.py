"""Budget- & Loop-Aware GRPO Post-Training for Qwen/Qwen3.5-2B (fixing Overthinking Collapse).

Directly targets the Pilot Study failure mode where native thinking collapses to 10-12% under a
2048-token edge budget due to unclosed </think> blocks and compulsive self-doubt loops.

Supports two controlled modes for paper ablation:
  - --reward-mode budget_loop_aware (Ours: Acc + ClosedThink + LoopPenalty + ConcisenessBonus)
  - --reward-mode accuracy_only     (Ablation baseline: Acc + Format only)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer

from tts_edge.eval.math_verifier import analyze_thinking_loops, verify_math_response
from tts_edge.models.qwen35_runner import SYSTEM_PROMPT
from tts_edge.utils.logging_utils import append_jsonl, set_seed

# Reuse strict decontamination loader from PRM data generator
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_prm_data import load_decontaminated_math_train  # noqa: E402


def discover_qwen35_lora_targets(model: torch.nn.Module) -> list[str]:
    preferred = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "in_proj_qkv", "out_proj"}
    found = {
        name.split(".")[-1]
        for name, mod in model.named_modules()
        if isinstance(mod, torch.nn.Linear) and name.split(".")[-1] in preferred
    }
    return sorted(found)


def main() -> None:
    parser = argparse.ArgumentParser(description="Budget- & Loop-Aware GRPO for Qwen3.5-2B.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-2B")
    parser.add_argument("--reward-mode", choices=["budget_loop_aware", "accuracy_only"], default="budget_loop_aware")
    parser.add_argument("--num-problems", type=int, default=400)
    parser.add_argument("--max-steps", type=int, default=96)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--max-completion-length", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--generation-batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2.5e-5)
    parser.add_argument("--beta-kl", type=float, default=0.04)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--save-steps", type=int, default=48)
    parser.add_argument("--logging-steps", type=int, default=1)
    parser.add_argument("--out-dir", type=str, default="checkpoints/grpo_qwen35_2b_budget")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from trl import GRPOConfig, GRPOTrainer  # Lazy import so local CPU scripts don't require trl

    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    step_log_path = out_dir / "grpo_reward_log.jsonl"

    problems = load_decontaminated_math_train(
        exclude_files=["data/math500_full.jsonl", "data/amc23.jsonl"],
        num_problems=args.num_problems,
        seed=args.seed,
        level_weights={1: 0.20, 2: 0.25, 3: 0.25, 4: 0.20, 5: 0.10},
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Build GRPO dataset with explicit thinking-mode prompts
    rows = []
    for p in problems:
        prompt_str = tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": p["problem"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        rows.append({"prompt": prompt_str, "answer": p["answer"], "level": p["level"], "problem_id": p["id"]})
    train_ds = Dataset.from_list(rows)

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True, use_kernels=True
    )
    targets = discover_qwen35_lora_targets(base_model)
    print(f"[GRPO] Model={args.model} | RewardMode={args.reward_mode} | LoRA targets={targets}", flush=True)

    peft_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=targets,
    )

    call_counter = {"n": 0, "t0": time.perf_counter()}

    def composite_reward_fn(completions: list[str], answer: list[str], **kwargs: Any) -> list[float]:
        """Compute per-completion verifiable reward and log batch diagnostics."""
        call_counter["n"] += 1
        rewards: list[float] = []
        acc_hits, closed_hits, loop_hits, doubt_sum, tok_sum = 0, 0, 0, 0, 0

        for comp, gold in zip(completions, answer):
            if isinstance(comp, list):
                comp = "\n".join(str(m.get("content", "")) for m in comp if isinstance(m, dict))
            full_text = comp if comp.lstrip().startswith("<think>") else ("<think>\n" + comp)
            tok_len = len(tokenizer.encode(comp, add_special_tokens=False))
            truncated = tok_len >= int(args.max_completion_length * 0.98)

            ver = verify_math_response(full_text, gold)
            ld = analyze_thinking_loops(full_text, truncated=truncated)

            r_acc = 1.0 if ver.is_correct else 0.0
            closed_ok = (not ld.unclosed_think) and ver.has_boxed

            if args.reward_mode == "accuracy_only":
                # Standard R1-style outcome + format reward (ablation baseline without loop/budget shaping)
                r_total = r_acc + (0.10 if closed_ok else 0.0)
            else:
                # 1. Explicit closure & format shaping (rewards closing </think> even before correctness converges)
                if closed_ok:
                    r_closed = 0.25
                elif not ld.unclosed_think:
                    r_closed = 0.10
                else:
                    r_closed = -0.15

                # 2. Continuous loop, self-doubt & repetition penalty (ensures within-group advantage variance at Step 1)
                r_loop = 0.0
                if ld.is_looping:
                    r_loop -= 0.20
                r_loop -= 0.03 * min(ld.self_doubt_count, 10)
                r_loop -= 0.15 * min(float(ld.repeated_line_ratio), 1.0)

                # 3. Budget-aware conciseness shaping
                r_len = 0.0
                if r_acc > 0.5:
                    target_len = 900.0
                    if tok_len <= target_len:
                        r_len = 0.20
                    else:
                        excess = (tok_len - target_len) / max(args.max_completion_length - target_len, 1.0)
                        r_len = max(0.0, 0.20 * (1.0 - excess))
                elif truncated or ld.unclosed_think:
                    r_len = -0.15

                r_total = r_acc + r_closed + r_loop + r_len

            rewards.append(round(float(r_total), 4))
            acc_hits += int(ver.is_correct)
            closed_hits += int(closed_ok)
            loop_hits += int(ld.is_looping)
            doubt_sum += ld.self_doubt_count
            tok_sum += tok_len

        m = max(len(completions), 1)
        mean_r = sum(rewards) / m
        std_r = (sum((x - mean_r) ** 2 for x in rewards) / m) ** 0.5
        log_row = {
            "reward_call": call_counter["n"],
            "elapsed_s": round(time.perf_counter() - call_counter["t0"], 1),
            "mean_reward": round(mean_r, 4),
            "std_reward": round(std_r, 4),
            "acc_rate": round(acc_hits / m, 4),
            "closed_boxed_rate": round(closed_hits / m, 4),
            "loop_rate": round(loop_hits / m, 4),
            "avg_self_doubt": round(doubt_sum / m, 2),
            "avg_tokens": round(tok_sum / m, 1),
        }
        append_jsonl(step_log_path, log_row)
        print(f"[GRPO-Log] {log_row}", flush=True)
        return rewards

    grpo_cfg = GRPOConfig(
        output_dir=str(out_dir),
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        generation_batch_size=args.generation_batch_size,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=min(10, max(args.max_steps // 10, 1)),
        max_grad_norm=1.0,
        beta=args.beta_kl,
        loss_type="dapo",
        mask_truncated_completions=False,
        bf16=True,
        temperature=0.8,
        top_p=0.95,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=2,
        report_to="none",
        seed=args.seed,
        gradient_checkpointing=True,
    )

    trainer = GRPOTrainer(
        model=base_model,
        processing_class=tokenizer,
        reward_funcs=composite_reward_fn,
        args=grpo_cfg,
        train_dataset=train_ds,
        peft_config=peft_cfg,
    )

    t_train = time.perf_counter()
    train_res = trainer.train()
    trainer.save_model(str(out_dir / "final_adapter"))
    tokenizer.save_pretrained(str(out_dir / "final_adapter"))
    (out_dir / "trainer_log_history.json").write_text(
        json.dumps(trainer.state.log_history, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    summary = {
        "model": args.model,
        "reward_mode": args.reward_mode,
        "max_steps": args.max_steps,
        "num_generations": args.num_generations,
        "max_completion_length": args.max_completion_length,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "generation_batch_size": args.generation_batch_size,
        "lr": args.lr,
        "beta_kl": args.beta_kl,
        "lora_r": args.lora_r,
        "wall_time_s": round(time.perf_counter() - t_train, 1),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 1) if torch.cuda.is_available() else 0.0,
        "global_step": int(train_res.global_step),
        "training_loss": round(float(train_res.training_loss), 5),
        "adapter_dir": str(out_dir / "final_adapter"),
    }
    (out_dir / "grpo_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== GRPO TRAINING COMPLETE -> {out_dir / 'final_adapter'} | {summary} ===", flush=True)


if __name__ == "__main__":
    main()
