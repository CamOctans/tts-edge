"""Lightweight Qwen3.5-0.8B Process Reward Model (PRM) using +/- logit difference scoring.

Follows the Math-Shepherd / Shepherd PRM formulation:
Given (problem, reasoning_prefix), appends a concise verification cue and scores
P(correct | problem, prefix) = sigmoid(logit("+") - logit("-")) in a single forward pass.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from tts_edge.search.base import StepScorer

try:
    from peft import PeftModel
except ImportError:
    PeftModel = None  # type: ignore[assignment]


PRM_PROMPT_TEMPLATE = (
    "Evaluate whether the following partial math solution is mathematically sound and on track "
    "to reach the correct final answer. Respond with + if valid or - if flawed.\n\n"
    "Problem:\n{problem}\n\n"
    "Partial Solution:\n{trajectory}\n\n"
    "Verdict:"
)


def format_prm_input(problem: str, trajectory: str) -> str:
    return PRM_PROMPT_TEMPLATE.format(problem=problem.strip(), trajectory=trajectory.strip())


def split_reasoning_steps(solution_text: str) -> list[str]:
    """Split a reasoning trajectory into non-empty paragraph-level steps."""
    raw_steps = [s.strip() for s in solution_text.split("\n\n") if s.strip()]
    if not raw_steps and solution_text.strip():
        return [solution_text.strip()]
    return raw_steps


class Qwen35PRMScorer(StepScorer):
    """Learned step-level Process Reward Model backed by Qwen/Qwen3.5-0.8B (+ optional LoRA adapter)."""

    def __init__(
        self,
        base_model_id: str = "Qwen/Qwen3.5-0.8B",
        adapter_path: str | Path | None = None,
        dtype: str = "bfloat16",
        device: str = "cuda",
        aggregation: str = "last",  # "last" | "min" | "mean"
        max_length: int = 1536,
    ) -> None:
        self.base_model_id = base_model_id
        self.adapter_path = str(adapter_path) if adapter_path else None
        self.device = device
        self.aggregation = aggregation
        self.max_length = max_length
        self.dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype

        self.tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
        self.tokenizer.padding_side = "left"
        self.tokenizer.truncation_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        # Resolve single-token IDs for " +" and " -" (or "+" and "-")
        pos_ids = self.tokenizer.encode(" +", add_special_tokens=False)
        neg_ids = self.tokenizer.encode(" -", add_special_tokens=False)
        self.pos_token_id = pos_ids[-1]
        self.neg_token_id = neg_ids[-1]

        has_triton = importlib.util.find_spec("triton") is not None
        self.model = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            dtype=self.dtype,
            device_map=device,
            trust_remote_code=True,
            use_kernels=has_triton,
        )
        if adapter_path is not None:
            if PeftModel is None:
                raise ImportError("peft is required to load a LoRA PRM adapter.")
            self.model = PeftModel.from_pretrained(self.model, str(adapter_path)).merge_and_unload()
        self.model.eval()

    @torch.inference_mode()
    def _score_texts_once(self, texts: list[str]) -> list[float]:
        if not texts:
            return []
        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        ).to(self.model.device)
        try:
            out = self.model(**inputs, logits_to_keep=1, use_cache=False)
        except TypeError:
            out = self.model(**inputs, use_cache=False)
        # Left-padding guarantees index -1 is the final non-pad token for every batch row
        last_logits = out.logits[:, -1, :].float()
        diff = last_logits[:, self.pos_token_id] - last_logits[:, self.neg_token_id]
        probs = torch.sigmoid(diff).cpu().tolist()
        return [round(float(p), 4) for p in probs]

    def score_batch(
        self,
        problem: str,
        trajectories: list[str],
        mean_logprobs: list[float] | None = None,
    ) -> list[float]:
        if self.aggregation == "last":
            prompts = [format_prm_input(problem, traj) for traj in trajectories]
            return self._score_texts_once(prompts)

        # Step-aggregated scoring (min or mean across cumulative step prefixes)
        flat_prompts: list[str] = []
        slices: list[tuple[int, int]] = []
        for traj in trajectories:
            steps = split_reasoning_steps(traj)
            start = len(flat_prompts)
            cum = ""
            for st in steps:
                cum = (cum + "\n\n" + st) if cum else st
                flat_prompts.append(format_prm_input(problem, cum))
            slices.append((start, len(flat_prompts)))

        flat_scores = self._score_texts_once(flat_prompts)
        agg_scores: list[float] = []
        for s, e in slices:
            chunk = flat_scores[s:e] or [0.5]
            if self.aggregation == "min":
                agg_scores.append(round(float(min(chunk)), 4))
            else:
                agg_scores.append(round(float(sum(chunk) / len(chunk)), 4))
        return agg_scores


class HybridPRMLogProbScorer(StepScorer):
    """Blends calibrated 0.8B PRM probability with 2B policy self-LogProb heuristic."""

    def __init__(
        self,
        prm_scorer: Qwen35PRMScorer,
        logprob_scorer: StepScorer,
        prm_weight: float = 0.5,
    ) -> None:
        self.prm_scorer = prm_scorer
        self.logprob_scorer = logprob_scorer
        self.prm_weight = float(prm_weight)

    def score_batch(
        self,
        problem: str,
        trajectories: list[str],
        mean_logprobs: list[float] | None = None,
    ) -> list[float]:
        w = self.prm_weight
        if w >= 1.0:
            return self.prm_scorer.score_batch(problem, trajectories, mean_logprobs)
        if w <= 0.0:
            return self.logprob_scorer.score_batch(problem, trajectories, mean_logprobs)
        p_scores = self.prm_scorer.score_batch(problem, trajectories, mean_logprobs)
        l_scores = self.logprob_scorer.score_batch(problem, trajectories, mean_logprobs)
        return [round(float(w * p + (1.0 - w) * l), 4) for p, l in zip(p_scores, l_scores)]
