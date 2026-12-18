"""Train Qwen/Qwen3.5-0.8B LoRA Process Reward Model (PRM) with Soft-BCE loss on +/- logits."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from tts_edge.models.prm_model import format_prm_input
from tts_edge.utils.logging_utils import append_jsonl, read_jsonl, set_seed


class PRMDataset(Dataset):
    def __init__(self, records: list[dict[str, Any]], label_key: str = "mc_soft_label") -> None:
        self.items = [
            (format_prm_input(r["problem"], r["prefix_text"]), float(r[label_key]))
            for r in records
        ]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[str, float]:
        return self.items[idx]


def compute_auroc(y_true_bin: list[int], y_prob: list[float]) -> float:
    """Exact rank-based AUROC without requiring scikit-learn."""
    pairs = sorted(zip(y_prob, y_true_bin), key=lambda x: x[0])
    n_pos = sum(y_true_bin)
    n_neg = len(y_true_bin) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            if pairs[k][1] == 1:
                rank_sum += avg_rank
        i = j
    return round((rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg), 4)


def compute_ece(y_true: list[float], y_prob: list[float], n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) over probability bins."""
    if not y_true:
        return 0.0
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_prob, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (yp >= lo) & (yp <= hi if b == n_bins - 1 else yp < hi)
        if np.any(mask):
            ece += (mask.sum() / len(yp)) * abs(yt[mask].mean() - yp[mask].mean())
    return round(float(ece), 4)


def discover_lora_targets(model: torch.nn.Module) -> list[str]:
    """Find linear projection leaf names suitable for LoRA in Qwen3.5 hybrid DeltaNet+Attention."""
    preferred = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "in_proj_qkv", "out_proj"}
    found: set[str] = set()
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear):
            leaf = name.split(".")[-1]
            if leaf in preferred:
                found.add(leaf)
    return sorted(found)


def _forward_last_logits(model: Any, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
    """Compute final-token logits only (avoids materializing B*L*248K vocab tensor)."""
    try:
        out = model(**inputs, logits_to_keep=1, use_cache=False)
    except TypeError:
        out = model(**inputs, use_cache=False)
    return out.logits[:, -1, :].float()


@torch.inference_mode()
def evaluate(
    model: Any,
    loader: DataLoader,
    pos_id: int,
    neg_id: int,
) -> dict[str, float]:
    model.eval()
    losses, probs_all, soft_all, bin_all = [], [], [], []
    for batch in loader:
        inputs = {k: v.to(model.device) for k, v in batch["inputs"].items()}
        labels = batch["labels"].to(model.device, dtype=torch.float32)
        last_logits = _forward_last_logits(model, inputs)
        diff = last_logits[:, pos_id] - last_logits[:, neg_id]
        loss = F.binary_cross_entropy_with_logits(diff, labels)
        losses.append(float(loss.item()))
        probs = torch.sigmoid(diff).cpu().tolist()
        probs_all.extend(probs)
        soft_all.extend(labels.cpu().tolist())
        bin_all.extend([1 if y >= 0.5 else 0 for y in labels.cpu().tolist()])

    acc = sum(1 for p, b in zip(probs_all, bin_all) if (p >= 0.5) == (b == 1)) / max(len(bin_all), 1)
    return {
        "val_loss": round(float(np.mean(losses)), 4),
        "val_acc": round(float(acc), 4),
        "val_auroc": compute_auroc(bin_all, probs_all),
        "val_ece": compute_ece(soft_all, probs_all),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Qwen3.5-0.8B LoRA Process Reward Model.")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--data-file", type=str, default="data/prm_mc_dataset.jsonl")
    parser.add_argument("--out-dir", type=str, default="checkpoints/prm_qwen35_0.8b")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=1536)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "prm_train_log.jsonl"
    if log_path.exists():
        log_path.unlink()

    records = read_jsonl(args.data_file)
    # Split strictly by problem_id (90% train / 10% val) so zero problems leak across split
    by_prob: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_prob[r["problem_id"]].append(r)
    prob_ids = sorted(by_prob.keys())
    rng = random.Random(args.seed)
    rng.shuffle(prob_ids)
    n_val = max(1, int(0.1 * len(prob_ids)))
    val_ids = set(prob_ids[:n_val])
    train_recs = [r for r in records if r["problem_id"] not in val_ids]
    val_recs = [r for r in records if r["problem_id"] in val_ids]
    print(f"[PRMTrain] Train={len(train_recs)} ({len(prob_ids)-n_val} probs) | Val={len(val_recs)} ({n_val} probs)", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    pos_id = tokenizer.encode(" +", add_special_tokens=False)[-1]
    neg_id = tokenizer.encode(" -", add_special_tokens=False)[-1]
    print(f"[PRMTrain] Verdict token IDs: pos(+)={pos_id}, neg(-)={neg_id}", flush=True)

    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True, use_kernels=True
    )
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable()
    base_model.enable_input_require_grads()
    targets = discover_lora_targets(base_model)
    print(f"[PRMTrain] LoRA target modules: {targets}", flush=True)

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=targets,
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    def collate_fn(batch: list[tuple[str, float]]) -> dict[str, Any]:
        texts, labels = zip(*batch)
        enc = tokenizer(
            list(texts), return_tensors="pt", padding=True, truncation=True, max_length=args.max_length
        )
        return {"inputs": enc, "labels": torch.tensor(labels, dtype=torch.float32)}

    train_loader = DataLoader(PRMDataset(train_recs), batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(PRMDataset(val_recs), batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    # Evaluate zero-shot base model before training (Step 0 baseline!)
    val0 = evaluate(model, val_loader, pos_id, neg_id)
    print(f"[PRMTrain] Step 0 (Zero-shot): {val0}", flush=True)
    append_jsonl(log_path, {"step": 0, "epoch": 0.0, **val0})

    total_opt_steps = max(1, math.ceil(len(train_loader) / args.grad_accum) * args.epochs)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.08 * total_opt_steps), total_opt_steps)

    best_auroc = val0["val_auroc"]
    opt_step = 0
    t0 = time.perf_counter()
    running_loss = 0.0
    micro_since_log = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        for step_idx, batch in enumerate(train_loader, start=1):
            inputs = {k: v.to(model.device) for k, v in batch["inputs"].items()}
            labels = batch["labels"].to(model.device, dtype=torch.float32)

            last_logits = _forward_last_logits(model, inputs)
            diff = last_logits[:, pos_id] - last_logits[:, neg_id]
            loss = F.binary_cross_entropy_with_logits(diff, labels) / args.grad_accum
            loss.backward()
            running_loss += float(loss.item()) * args.grad_accum
            micro_since_log += 1

            if step_idx % args.grad_accum == 0 or step_idx == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                opt_step += 1

                if opt_step % 15 == 0 or opt_step == total_opt_steps:
                    avg_tr = round(running_loss / max(micro_since_log, 1), 4)
                    running_loss = 0.0
                    micro_since_log = 0
                    val_metrics = evaluate(model, val_loader, pos_id, neg_id)
                    model.train()
                    row = {
                        "step": opt_step,
                        "epoch": round(epoch - 1 + step_idx / len(train_loader), 2),
                        "train_loss": avg_tr,
                        "lr": round(float(scheduler.get_last_lr()[0]), 7),
                        "elapsed_s": round(time.perf_counter() - t0, 1),
                        **val_metrics,
                    }
                    append_jsonl(log_path, row)
                    print(f"[PRMTrain] step={opt_step}/{total_opt_steps} {row}", flush=True)
                    if val_metrics["val_auroc"] >= best_auroc:
                        best_auroc = val_metrics["val_auroc"]
                        model.save_pretrained(out_dir / "best_adapter")
                        tokenizer.save_pretrained(out_dir / "best_adapter")

    model.save_pretrained(out_dir / "final_adapter")
    summary = {
        "base_model": args.base_model,
        "train_examples": len(train_recs),
        "val_examples": len(val_recs),
        "zero_shot_val": val0,
        "best_val_auroc": best_auroc,
        "total_opt_steps": opt_step,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "prm_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== PRM TRAINING COMPLETE: best_auroc={best_auroc} ===", flush=True)


if __name__ == "__main__":
    main()
