"""Batched step-level & full-rollout generator with exact transition log-probabilities."""

from __future__ import annotations

import importlib.util
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

from tts_edge.eval.math_verifier import extract_last_boxed
from tts_edge.models.qwen35_runner import SYSTEM_PROMPT
from tts_edge.search.base import StepCandidate

try:
    from transformers import AutoModelForImageTextToText
except ImportError:
    AutoModelForImageTextToText = None  # type: ignore[assignment]


class StepBoundaryStoppingCriteria(StoppingCriteria):
    """Stop each sequence in a batch once it emits a paragraph break (\\n\\n) after min_step_tokens,
    or once it closes a \\boxed{...} answer, or emits EOS.
    """

    def __init__(
        self,
        tokenizer: Any,
        prompt_len: int,
        eos_token_ids: set[int],
        min_step_tokens: int = 120,
    ) -> None:
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len
        self.eos_token_ids = eos_token_ids
        self.min_step_tokens = min_step_tokens
        self.finished: list[bool] = []

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> bool:
        bsz, seq_len = input_ids.shape
        gen_len = seq_len - self.prompt_len
        if not self.finished:
            self.finished = [False] * bsz
        if gen_len < self.min_step_tokens:
            return False

        # Check every 16 tokens to minimize GPU->CPU pipeline sync overhead
        if gen_len % 16 != 0:
            return all(self.finished)

        for i in range(bsz):
            if self.finished[i]:
                continue
            row = input_ids[i, self.prompt_len :].tolist()
            if any(tid in self.eos_token_ids for tid in row):
                self.finished[i] = True
                continue
            tail_txt = self.tokenizer.decode(row[-20:], skip_special_tokens=False)
            if "\n\n" in tail_txt:
                self.finished[i] = True
                continue
            if "\\boxed{" in tail_txt and "}" in tail_txt:
                full_txt = self.tokenizer.decode(row, skip_special_tokens=False)
                if extract_last_boxed(full_txt) is not None:
                    self.finished[i] = True
        return all(self.finished)


class HFStepGenerator:
    """HuggingFace batched generator exposing step-level expansion and full rollouts with logprobs."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3.5-2B",
        dtype: str = "bfloat16",
        device: str = "cuda",
        model: Any | None = None,
        tokenizer: Any | None = None,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype

        if tokenizer is not None:
            self.tokenizer = tokenizer
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        if model is not None:
            self.model = model
        else:
            has_triton = importlib.util.find_spec("triton") is not None
            kwargs: dict[str, Any] = {
                "dtype": self.dtype,
                "device_map": device,
                "trust_remote_code": True,
                "use_kernels": has_triton,
            }
            try:
                self.model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
            except (ValueError, KeyError):
                if AutoModelForImageTextToText is not None:
                    self.model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)
                else:
                    raise
        self.model.eval()

        eos_ids: set[int] = set()
        for src in (self.tokenizer.eos_token_id, getattr(self.model.generation_config, "eos_token_id", None)):
            if isinstance(src, int):
                eos_ids.add(src)
            elif isinstance(src, (list, tuple)):
                eos_ids.update(int(x) for x in src)
        self.eos_token_ids = sorted(eos_ids)
        self.eos_set = set(self.eos_token_ids)

    def build_prompt(self, problem: str, prefix: str = "", enable_thinking: bool = False) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": problem},
        ]
        base = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
        return base + prefix

    def _postprocess_sequence(
        self,
        seq_ids: list[int],
        token_logprobs: list[float],
        max_new_tokens: int,
        stop_at_step: bool,
    ) -> StepCandidate:
        # 1. Trim at EOS
        cut = next((i for i, tid in enumerate(seq_ids) if tid in self.eos_set), None)
        hit_eos = cut is not None
        if hit_eos:
            seq_ids = seq_ids[:cut]
            token_logprobs = token_logprobs[:cut]

        text = self.tokenizer.decode(seq_ids, skip_special_tokens=False)

        # 2. If step-level expansion, trim cleanly right after the first \n\n beyond min chars
        hit_step_break = False
        if stop_at_step and not hit_eos:
            # Find paragraph boundary after a reasonable reasoning chunk
            sep_idx = text.find("\n\n", 40)
            if sep_idx != -1:
                text = text[: sep_idx + 2]
                hit_step_break = True
                # Approximate token slice proportionally
                n_toks = max(1, len(self.tokenizer.encode(text, add_special_tokens=False)))
                token_logprobs = token_logprobs[:n_toks]
                seq_ids = seq_ids[:n_toks]

        num_tokens = len(seq_ids)
        valid_lps = [lp for lp in token_logprobs if lp > -100.0]
        mean_lp = float(sum(valid_lps) / max(len(valid_lps), 1)) if valid_lps else -0.5

        has_boxed = extract_last_boxed(text) is not None
        is_terminal = hit_eos or has_boxed
        truncated = (not hit_eos) and (not hit_step_break) and (num_tokens >= max_new_tokens)

        return StepCandidate(
            text=text,
            num_tokens=num_tokens,
            mean_logprob=mean_lp,
            is_terminal=is_terminal,
            truncated=truncated,
        )

    @torch.inference_mode()
    def _compute_mean_logprobs(
        self,
        full_ids: torch.LongTensor,
        prompt_len: int,
        gen_lengths: list[int],
    ) -> list[float]:
        """Compute exact mean token log-prob via streaming F.cross_entropy (tiny peak VRAM)."""
        bsz = full_ids.shape[0]
        if full_ids.shape[1] <= prompt_len:
            return [-0.5] * bsz
        results: list[float] = []
        for idx in range(bsz):
            g_len = max(gen_lengths[idx], 1)
            end_pos = min(prompt_len + g_len, full_ids.shape[1])
            sub_ids = full_ids[idx : idx + 1, :end_pos]
            attn_mask = (sub_ids != self.tokenizer.pad_token_id).long()
            logits = self.model(input_ids=sub_ids, attention_mask=attn_mask).logits
            # Shift: logits at t-1 predict token at t
            gen_logits = logits[0, prompt_len - 1 : end_pos - 1, :]
            gen_targets = sub_ids[0, prompt_len:end_pos]
            if gen_targets.numel() == 0:
                results.append(-0.5)
                continue
            nll = F.cross_entropy(gen_logits.float(), gen_targets, reduction="mean")
            results.append(float(-nll.item()))
            del logits, gen_logits
        return results

    @torch.inference_mode()
    def _run_batched_generate(
        self,
        prompts: list[str],
        num_return_sequences: int,
        max_new_tokens: int,
        do_sample: bool,
        temperature: float,
        top_p: float,
        top_k: int,
        stop_at_step: bool,
        min_step_tokens: int = 120,
    ) -> list[list[StepCandidate]]:
        inputs = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.model.device)
        in_len = inputs["input_ids"].shape[1]

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "num_return_sequences": num_return_sequences,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.eos_token_ids,
        }
        if do_sample:
            gen_kwargs.update({"temperature": temperature, "top_p": top_p, "top_k": top_k})
        if stop_at_step:
            gen_kwargs["stopping_criteria"] = StoppingCriteriaList(
                [StepBoundaryStoppingCriteria(self.tokenizer, in_len, self.eos_set, min_step_tokens=min_step_tokens)]
            )

        out_ids = self.model.generate(**inputs, **gen_kwargs)
        sequences = out_ids[:, in_len:]
        seq_list = sequences.cpu().tolist()

        # Pre-compute trimmed lengths for exact mean log-prob accounting
        trimmed_info: list[tuple[list[int], str, bool, bool]] = []
        gen_lengths: list[int] = []
        min_chars = max(min_step_tokens * 3, 280)
        for row in seq_list:
            cut = next((i for i, tid in enumerate(row) if tid in self.eos_set), None)
            hit_eos = cut is not None
            seq = row[:cut] if hit_eos else row
            text = self.tokenizer.decode(seq, skip_special_tokens=False)
            hit_step_break = False
            if stop_at_step and not hit_eos and extract_last_boxed(text) is None:
                sep_idx = text.find("\n\n", min_chars)
                if sep_idx != -1:
                    text = text[: sep_idx + 2]
                    hit_step_break = True
                    seq = self.tokenizer.encode(text, add_special_tokens=False)
            trimmed_info.append((seq, text, hit_eos, hit_step_break))
            gen_lengths.append(len(seq))

        mean_lps = self._compute_mean_logprobs(out_ids, in_len, gen_lengths)

        grouped: list[list[StepCandidate]] = []
        for p_idx in range(len(prompts)):
            group: list[StepCandidate] = []
            for k in range(num_return_sequences):
                row_idx = p_idx * num_return_sequences + k
                seq, text, hit_eos, hit_step_break = trimmed_info[row_idx]
                num_tokens = len(seq)
                has_boxed = extract_last_boxed(text) is not None
                is_terminal = hit_eos or has_boxed
                truncated = (not hit_eos) and (not hit_step_break) and (num_tokens >= max_new_tokens)
                group.append(
                    StepCandidate(
                        text=text,
                        num_tokens=num_tokens,
                        mean_logprob=mean_lps[row_idx],
                        is_terminal=is_terminal,
                        truncated=truncated,
                    )
                )
            grouped.append(group)
        return grouped

    def generate_steps_multi(
        self,
        problem_prefix_pairs: list[tuple[str, str]],
        num_return_sequences: int = 1,
        max_step_tokens: int = 280,
        temperature: float = 0.7,
        top_p: float = 0.95,
        enable_thinking: bool = False,
        min_step_tokens: int = 120,
    ) -> list[list[StepCandidate]]:
        """Generate candidate steps for multiple independent (problem, prefix) pairs in one GPU batch."""
        prompts = [
            self.build_prompt(prob, prefix=pfx, enable_thinking=enable_thinking)
            for prob, pfx in problem_prefix_pairs
        ]
        return self._run_batched_generate(
            prompts=prompts,
            num_return_sequences=num_return_sequences,
            max_new_tokens=max_step_tokens,
            do_sample=(temperature > 0.0),
            temperature=max(temperature, 1e-5),
            top_p=top_p,
            top_k=20,
            stop_at_step=True,
            min_step_tokens=min_step_tokens,
        )

    def generate_full_multi(
        self,
        problem_prefix_pairs: list[tuple[str, str]],
        num_return_sequences: int = 1,
        max_new_tokens: int = 1024,
        temperature: float = 0.7,
        top_p: float = 0.95,
        do_sample: bool = True,
        enable_thinking: bool = False,
    ) -> list[list[StepCandidate]]:
        """Generate full rollouts for multiple independent (problem, prefix) pairs in one GPU batch."""
        prompts = [
            self.build_prompt(prob, prefix=pfx, enable_thinking=enable_thinking)
            for prob, pfx in problem_prefix_pairs
        ]
        return self._run_batched_generate(
            prompts=prompts,
            num_return_sequences=num_return_sequences,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=max(temperature, 1e-5),
            top_p=top_p,
            top_k=20,
            stop_at_step=False,
        )

    def generate_steps(
        self,
        problem: str,
        prefixes: list[str],
        num_return_sequences: int = 1,
        max_step_tokens: int = 280,
        temperature: float = 0.7,
        top_p: float = 0.95,
        enable_thinking: bool = False,
        min_step_tokens: int = 120,
    ) -> list[list[StepCandidate]]:
        prompts = [self.build_prompt(problem, prefix=pfx, enable_thinking=enable_thinking) for pfx in prefixes]
        return self._run_batched_generate(
            prompts=prompts,
            num_return_sequences=num_return_sequences,
            max_new_tokens=max_step_tokens,
            do_sample=(temperature > 0.0),
            temperature=max(temperature, 1e-5),
            top_p=top_p,
            top_k=20,
            stop_at_step=True,
            min_step_tokens=min_step_tokens,
        )

    def generate_full(
        self,
        problem: str,
        prefix: str = "",
        num_return_sequences: int = 1,
        max_new_tokens: int = 1024,
        temperature: float = 0.7,
        top_p: float = 0.95,
        do_sample: bool = True,
        enable_thinking: bool = False,
    ) -> list[StepCandidate]:
        prompt = self.build_prompt(problem, prefix=prefix, enable_thinking=enable_thinking)
        return self._run_batched_generate(
            prompts=[prompt],
            num_return_sequences=num_return_sequences,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=max(temperature, 1e-5),
            top_p=top_p,
            top_k=20,
            stop_at_step=False,
        )[0]
