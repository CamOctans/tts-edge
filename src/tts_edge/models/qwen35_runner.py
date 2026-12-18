"""Local/Cloud Qwen3.5 runner with BF16/CUDA telemetry, thinking toggle, and exact token accounting."""

from __future__ import annotations

import importlib.util
import time
from dataclasses import dataclass
from typing import Any

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

try:
    from transformers import AutoModelForImageTextToText
except ImportError:
    AutoModelForImageTextToText = None  # type: ignore[assignment]


SYSTEM_PROMPT = (
    "You are a precise mathematical problem solver. "
    "Solve the problem step by step and put your final answer inside \\boxed{}."
)


@dataclass
class GenerationOutput:
    prompt_text: str
    raw_output: str
    prompt_tokens: int
    completion_tokens: int
    think_tokens: int
    answer_tokens: int
    truncated: bool
    latency_s: float
    tokens_per_sec: float


class Qwen35Runner:
    """Clean, memory-profiled HuggingFace inference wrapper for Qwen3.5 models."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3.5-2B",
        dtype: str = "bfloat16",
        device: str = "cuda",
        attn_implementation: str | None = None,
        adapter_path: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.adapter_path = adapter_path
        self.device = device
        self.dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype

        self.config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        has_triton = importlib.util.find_spec("triton") is not None
        load_kwargs: dict[str, Any] = {
            "dtype": self.dtype,
            "trust_remote_code": True,
            "use_kernels": has_triton,
        }
        if attn_implementation:
            load_kwargs["attn_implementation"] = attn_implementation

        if torch.cuda.is_available() and device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
            load_kwargs["device_map"] = device

        self.model = self._load_model(model_id, load_kwargs)
        if adapter_path:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, str(adapter_path)).merge_and_unload()
        self.model.eval()

        # Collect all stop token IDs (EOS + im_end if present)
        eos_ids: set[int] = set()
        if isinstance(self.tokenizer.eos_token_id, int):
            eos_ids.add(self.tokenizer.eos_token_id)
        elif isinstance(self.tokenizer.eos_token_id, (list, tuple)):
            eos_ids.update(int(x) for x in self.tokenizer.eos_token_id)
        gen_eos = getattr(self.model.generation_config, "eos_token_id", None)
        if isinstance(gen_eos, int):
            eos_ids.add(gen_eos)
        elif isinstance(gen_eos, (list, tuple)):
            eos_ids.update(int(x) for x in gen_eos)
        self.eos_token_ids = sorted(eos_ids)

        self.load_vram_mib = self.get_current_vram_mib()
        self.peak_vram_mib = self.get_peak_vram_mib()

    @staticmethod
    def _load_model(model_id: str, load_kwargs: dict[str, Any]):
        try:
            return AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
        except (ValueError, KeyError) as first_err:
            if AutoModelForImageTextToText is not None:
                return AutoModelForImageTextToText.from_pretrained(model_id, **load_kwargs)
            raise first_err

    @staticmethod
    def get_current_vram_mib() -> float:
        if not torch.cuda.is_available():
            return 0.0
        return round(torch.cuda.memory_allocated() / (1024**2), 1)

    @staticmethod
    def get_peak_vram_mib() -> float:
        if not torch.cuda.is_available():
            return 0.0
        return round(torch.cuda.max_memory_allocated() / (1024**2), 1)

    def format_prompt(self, problem: str, enable_thinking: bool = False) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": problem},
        ]
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            # Fallback if a custom tokenizer template does not expose enable_thinking kwarg
            base = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            if not enable_thinking and "<think>" not in base:
                return base + "<think>\n\n</think>\n"
            return base

    def _trim_at_eos(self, token_ids: list[int], max_new_tokens: int) -> tuple[list[int], bool]:
        """Trim trailing tokens after the first EOS token and determine true truncation."""
        eos_set = set(self.eos_token_ids)
        for idx, tid in enumerate(token_ids):
            if tid in eos_set:
                return token_ids[:idx], False
        # No EOS encountered -> truncated if it reached the generation limit
        return token_ids, len(token_ids) >= max_new_tokens

    def _count_think_and_answer_tokens(self, raw_text: str) -> tuple[int, int]:
        if "</think>" in raw_text:
            before, after = raw_text.rsplit("</think>", 1)
            think_part = before.split("<think>", 1)[-1] if "<think>" in before else before
            t_toks = len(self.tokenizer.encode(think_part, add_special_tokens=False))
            a_toks = len(self.tokenizer.encode(after, add_special_tokens=False))
            return t_toks, a_toks
        if "<think>" in raw_text:
            think_part = raw_text.split("<think>", 1)[-1]
            t_toks = len(self.tokenizer.encode(think_part, add_special_tokens=False))
            return t_toks, 0
        return 0, len(self.tokenizer.encode(raw_text, add_special_tokens=False))

    @torch.inference_mode()
    def generate_batch(
        self,
        problems: list[str],
        enable_thinking: bool = False,
        max_new_tokens: int = 1024,
        do_sample: bool = False,
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int = 20,
        presence_penalty: float | None = None,
    ) -> list[GenerationOutput]:
        prompts = [self.format_prompt(p, enable_thinking=enable_thinking) for p in problems]
        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=False,
        ).to(self.model.device)

        input_len = inputs["input_ids"].shape[1]
        prompt_lens = inputs["attention_mask"].sum(dim=1).tolist()

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.eos_token_ids,
        }
        if do_sample:
            gen_kwargs.update(
                {
                    "temperature": temperature,
                    "top_p": top_p,
                    "top_k": top_k,
                }
            )
        if presence_penalty is not None and presence_penalty > 0:
            gen_kwargs["repetition_penalty"] = 1.0 + presence_penalty

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_ids = self.model.generate(**inputs, **gen_kwargs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        self.peak_vram_mib = max(self.peak_vram_mib, self.get_peak_vram_mib())

        new_ids_batch = out_ids[:, input_len:]
        total_batch_tokens = 0
        trimmed_rows: list[tuple[list[int], bool]] = []
        for row in new_ids_batch:
            trimmed, truncated = self._trim_at_eos(row.tolist(), max_new_tokens=max_new_tokens)
            trimmed_rows.append((trimmed, truncated))
            total_batch_tokens += len(trimmed)

        agg_tps = total_batch_tokens / max(elapsed, 1e-6)
        per_sample_latency = elapsed / max(len(problems), 1)

        results: list[GenerationOutput] = []
        for idx, (trimmed, truncated) in enumerate(trimmed_rows):
            decoded = self.tokenizer.decode(trimmed, skip_special_tokens=False)
            # Re-attach <think> prefix if the chat template injected it into the prompt
            prompt_str = prompts[idx]
            if enable_thinking and prompt_str.rstrip().endswith("<think>") and not decoded.lstrip().startswith("<think>"):
                full_raw = "<think>\n" + decoded
            else:
                full_raw = decoded

            think_toks, ans_toks = self._count_think_and_answer_tokens(full_raw)
            results.append(
                GenerationOutput(
                    prompt_text=prompt_str,
                    raw_output=full_raw,
                    prompt_tokens=int(prompt_lens[idx]),
                    completion_tokens=len(trimmed),
                    think_tokens=think_toks,
                    answer_tokens=ans_toks,
                    truncated=truncated,
                    latency_s=round(per_sample_latency, 3),
                    tokens_per_sec=round(agg_tps, 2),
                )
            )
        return results
