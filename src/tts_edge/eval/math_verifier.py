"""Symbolic math answer extraction, equivalence checking, and thinking-loop detection."""

from __future__ import annotations

import os
import re
import signal
from collections import Counter
from dataclasses import dataclass
from typing import Any

import sympy as sp

try:
    from latex2sympy2_extended import latex2sympy

    HAS_LATEX2SYMPY = True
except Exception:  # noqa: BLE001
    HAS_LATEX2SYMPY = False

try:
    from math_verify import LatexExtractionConfig, ExprExtractionConfig, parse as mv_parse, verify as mv_verify

    HAS_MATH_VERIFY = True
except Exception:  # noqa: BLE001
    HAS_MATH_VERIFY = False


@dataclass
class VerificationResult:
    extracted_answer: str
    gold_answer: str
    is_correct: bool
    has_boxed: bool
    method: str


@dataclass
class LoopDiagnostics:
    has_think_start: bool
    has_think_end: bool
    unclosed_think: bool
    is_looping: bool
    max_ngram_repeats: int
    repeated_line_ratio: float
    self_doubt_count: int
    thinking_text: str
    answer_text: str


def split_thinking_and_answer(raw_text: str) -> tuple[str, str, bool, bool]:
    """Split Qwen3/3.5 <think>...</think> reasoning block from final answer text."""
    has_start = "<think>" in raw_text
    has_end = "</think>" in raw_text

    if has_end:
        before, after = raw_text.rsplit("</think>", 1)
        think_part = before.split("<think>", 1)[-1] if "<think>" in before else before
        return think_part.strip(), after.strip(), has_start, has_end
    if has_start:
        # Unclosed <think> block (typically hit max_new_tokens during thinking)
        think_part = raw_text.split("<think>", 1)[-1]
        return think_part.strip(), "", has_start, has_end
    return "", raw_text.strip(), False, False


def extract_last_boxed(text: str) -> str | None:
    """Extract the content of the last balanced \\boxed{...} or \\fbox{...} command."""
    for macro in ("\\boxed{", "\\fbox{"):
        idx = text.rfind(macro)
        if idx == -1:
            continue
        start = idx + len(macro)
        depth = 1
        i = start
        while i < len(text) and depth > 0:
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            i += 1
        if depth == 0:
            return text[start : i - 1].strip()
    return None


def extract_fallback_answer(text: str) -> str:
    """Fallback answer extractor when \\boxed{} is absent."""
    # Common explicit final-answer markers
    patterns = [
        r"(?:final answer|the answer)\s*(?:is|:)\s*\$?([^\n\.$]+)\$?",
        r"####\s*([^\n]+)",
    ]
    for pat in patterns:
        matches = re.findall(pat, text, flags=re.IGNORECASE)
        if matches:
            return matches[-1].strip().rstrip(".")

    # Last inline/display math expression or number
    math_matches = re.findall(r"\$([^$]+)\$", text)
    if math_matches:
        return math_matches[-1].strip()
    num_matches = re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", text)
    if num_matches:
        return num_matches[-1].strip()
    return ""


def _clean_latex_str(s: str) -> str:
    s = s.strip()
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\:", "")
    s = s.replace("\\$", "").replace("$", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\s+", "", s)
    s = s.rstrip(".")
    return s


def _latex_to_sympy(expr: str) -> Any:
    cleaned = _clean_latex_str(expr)
    if HAS_LATEX2SYMPY:
        try:
            return latex2sympy(cleaned)
        except Exception:  # noqa: BLE001
            pass
    s = cleaned.replace("^", "**")
    frac_pat = re.compile(r"\\frac\{([^{}]+)\}\{([^{}]+)\}")
    for _ in range(4):
        s = frac_pat.sub(r"((\1)/(\2))", s)
    return sp.sympify(s)


def _sympy_equiv(pred: str, gold: str) -> bool:
    """In-process symbolic equivalence check with strict complexity & timeout guards."""
    if len(pred) > 120 or len(gold) > 120:
        return False
    # Guard against catastrophic integer/power expansion (e.g., 2^{10000}, 9999!)
    if re.search(r"(\^\s*\{?\s*\d{3,}|!\s*!|\d{3,}\s*!)", pred):
        return False

    old_handler = None
    use_alarm = hasattr(signal, "SIGALRM") and os.name != "nt"

    def _timeout_handler(_signum: int, _frame: Any) -> None:
        raise TimeoutError("sympy_timeout")

    try:
        if use_alarm:
            old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
            signal.alarm(2)
        pe = _latex_to_sympy(pred)
        ge = _latex_to_sympy(gold)
        if pe == ge:
            return True
        if isinstance(pe, sp.Basic) and isinstance(ge, sp.Basic):
            if pe.is_number and ge.is_number:
                if abs(complex(pe.evalf()) - complex(ge.evalf())) < 1e-6:
                    return True
            if sp.simplify(pe - ge) == 0:
                return True
    except Exception:  # noqa: BLE001
        return False
    finally:
        if use_alarm:
            signal.alarm(0)
            if old_handler is not None:
                signal.signal(signal.SIGALRM, old_handler)
    return False


def verify_math_response(response_text: str, gold_answer: str) -> VerificationResult:
    """Extract final answer from model response and verify symbolic equivalence."""
    _, answer_part, has_start, has_end = split_thinking_and_answer(response_text)
    unclosed_think = has_start and not has_end

    # If the model never exited <think>, only accept an explicit \boxed{} (never guess random digits from truncated thoughts)
    if unclosed_think:
        boxed = extract_last_boxed(response_text)
        has_boxed = boxed is not None
        pred = boxed if boxed is not None else ""
    else:
        search_text = answer_part if answer_part else response_text
        boxed = extract_last_boxed(search_text)
        if boxed is None and answer_part:
            boxed = extract_last_boxed(response_text)
        has_boxed = boxed is not None
        pred = boxed if boxed is not None else extract_fallback_answer(search_text)

    gold = str(gold_answer).strip()

    if not pred:
        return VerificationResult("", gold, False, has_boxed, "unclosed_no_boxed" if unclosed_think else "empty")

    # Layer 1: Exact normalized string match
    if _clean_latex_str(pred) == _clean_latex_str(gold):
        return VerificationResult(pred, gold, True, has_boxed, "exact_norm")

    # Layer 2: Official HuggingFace math_verify (guard extreme expressions + short timeout)
    if HAS_MATH_VERIFY and len(pred) <= 160 and len(gold) <= 160:
        try:
            gold_wrapped = f"${gold}$" if not gold.startswith("$") else gold
            pred_wrapped = f"${pred}$" if not pred.startswith("$") else pred
            cfg = [LatexExtractionConfig(), ExprExtractionConfig()]
            timeout = None if os.name == "nt" else 2
            g_parsed = mv_parse(gold_wrapped, extraction_config=cfg, parsing_timeout=timeout)
            p_parsed = mv_parse(pred_wrapped, extraction_config=cfg, parsing_timeout=timeout)
            if mv_verify(g_parsed, p_parsed, timeout_seconds=timeout):
                return VerificationResult(pred, gold, True, has_boxed, "math_verify")
        except Exception:  # noqa: BLE001
            pass

    # Layer 3: In-process latex2sympy + SymPy fallback
    if _sympy_equiv(pred, gold):
        return VerificationResult(pred, gold, True, has_boxed, "sympy")

    return VerificationResult(pred, gold, False, has_boxed, "mismatch")


def analyze_thinking_loops(raw_text: str, truncated: bool = False) -> LoopDiagnostics:
    """Quantify unclosed thinking blocks and repetitive reasoning loops."""
    think_text, answer_text, has_start, has_end = split_thinking_and_answer(raw_text)
    unclosed_think = has_start and not has_end

    target = think_text if think_text else raw_text

    # 1. Word 12-gram repetition check (catches semantic loop cycles like "Wait, let me re-check...")
    words = re.findall(r"\S+", target.lower())
    max_ngram_repeats = 0
    if len(words) >= 24:
        n = 12
        ngrams = (" ".join(words[i : i + n]) for i in range(len(words) - n + 1))
        counts = Counter(ngrams)
        if counts:
            max_ngram_repeats = counts.most_common(1)[0][1]

    # 2. Non-trivial line repetition ratio
    lines = [ln.strip() for ln in target.splitlines() if len(ln.strip()) >= 20]
    repeated_line_ratio = 0.0
    if len(lines) >= 6:
        unique_lines = len(set(lines))
        repeated_line_ratio = round(1.0 - (unique_lines / len(lines)), 4)

    # 3. Semantic overthinking / self-doubt trigger count
    doubt_patterns = [
        r"\bwait\b",
        r"\bhold on\b",
        r"\bdouble check\b",
        r"\blet me re-?read\b",
        r"\balternative (?:approach|interpretation)\b",
        r"\bis there a catch\b",
        r"\bis it possible\b",
    ]
    self_doubt_count = sum(len(re.findall(p, target, flags=re.IGNORECASE)) for p in doubt_patterns)

    # Declare loop if strong phrase repetition, high line duplication, or pathological self-doubt truncation
    is_looping = (
        max_ngram_repeats >= 5
        or repeated_line_ratio >= 0.35
        or (truncated and max_ngram_repeats >= 3)
        or (truncated and unclosed_think and self_doubt_count >= 6)
    )

    return LoopDiagnostics(
        has_think_start=has_start,
        has_think_end=has_end,
        unclosed_think=unclosed_think,
        is_looping=is_looping,
        max_ngram_repeats=max_ngram_repeats,
        repeated_line_ratio=repeated_line_ratio,
        self_doubt_count=self_doubt_count,
        thinking_text=think_text,
        answer_text=answer_text,
    )
