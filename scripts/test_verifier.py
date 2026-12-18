"""Quick sanity checks for symbolic math verification and thinking-loop detection."""

from tts_edge.eval.math_verifier import analyze_thinking_loops, verify_math_response


def main() -> None:
    cases = [
        (r"Therefore the answer is \boxed{\frac{1}{2}}.", r"0.5", True),
        (r"<think>2+2=4</think>The final answer is \boxed{4}.", r"4", True),
        (r"We simplify to \boxed{\dfrac{2\sqrt{3}}{3}}.", r"\frac{2\sqrt{3}}{3}", True),
        (r"So x = \boxed{(2, -3)}.", r"(2,-3)", True),
        (r"Thus the value is \boxed{7}.", r"8", False),
    ]
    for resp, gold, expected in cases:
        res = verify_math_response(resp, gold)
        assert res.is_correct == expected, f"Failed: {resp} vs {gold} -> {res}"
        print(f"[PASS] pred={res.extracted_answer!r} gold={gold!r} ok={res.is_correct} via={res.method}")

    loop_txt = "<think>\n" + ("Wait, let me double check the quadratic root calculation carefully again. " * 12)
    diag = analyze_thinking_loops(loop_txt, truncated=True)
    assert diag.unclosed_think and diag.is_looping, f"Loop check failed: {diag}"
    print(f"[PASS] loop detector: unclosed={diag.unclosed_think}, looping={diag.is_looping}, repeats={diag.max_ngram_repeats}")


if __name__ == "__main__":
    main()
