"""Difficulty-Adaptive System-1 / System-2 Compute Router (RQ3)."""

from __future__ import annotations

import time

from tts_edge.eval.math_verifier import extract_last_boxed, verify_math_response
from tts_edge.search.base import (
    SearchEngine,
    SearchNode,
    SearchResult,
    StepGeneratorProtocol,
    StepScorer,
)


class AdaptiveComputeRouter(SearchEngine):
    """Routes easy problems to fast System-1 (single pass) and escalates uncertain/truncated ones to System-2 Search."""

    def __init__(
        self,
        generator: StepGeneratorProtocol,
        scorer: StepScorer,
        system2_engine: SearchEngine,
        confidence_threshold: float = 0.78,
        system1_max_tokens: int = 1024,
        system1_thinking: bool = False,
    ) -> None:
        self.generator = generator
        self.scorer = scorer
        self.system2_engine = system2_engine
        self.confidence_threshold = confidence_threshold
        self.system1_max_tokens = system1_max_tokens
        self.system1_thinking = system1_thinking
        self.name = f"adaptive_tau{confidence_threshold:.2f}_{system2_engine.name}"

    def solve(self, problem_id: str, problem: str) -> SearchResult:
        t0 = time.perf_counter()

        # System-1 Fast Pass (deterministic greedy)
        s1_cand = self.generator.generate_full(
            problem=problem,
            prefix="",
            num_return_sequences=1,
            max_new_tokens=self.system1_max_tokens,
            temperature=0.0,
            do_sample=False,
            enable_thinking=self.system1_thinking,
        )[0]

        s1_score = self.scorer.score_batch(problem, [s1_cand.text], [s1_cand.mean_logprob])[0]
        has_boxed = extract_last_boxed(s1_cand.text) is not None
        ver = verify_math_response(s1_cand.text, "__dummy__")

        # Decision gate: accept System-1 iff not truncated, cleanly boxed, and score >= tau
        accept_s1 = (not s1_cand.truncated) and has_boxed and (s1_score >= self.confidence_threshold)

        if accept_s1:
            node = SearchNode(
                node_id=0,
                parent_id=None,
                depth=1,
                step_text=s1_cand.text,
                full_text=s1_cand.text,
                step_tokens=s1_cand.num_tokens,
                cum_tokens=s1_cand.num_tokens,
                mean_logprob=s1_cand.mean_logprob,
                value_score=s1_score,
                visits=1,
                value_sum=s1_score,
                is_terminal=True,
                extracted_answer=ver.extracted_answer,
            )
            return SearchResult(
                algorithm=self.name,
                problem_id=problem_id,
                final_response=s1_cand.text,
                extracted_answer=ver.extracted_answer,
                total_completion_tokens=s1_cand.num_tokens,
                num_model_calls=1,
                num_nodes_expanded=1,
                wall_time_s=round(time.perf_counter() - t0, 3),
                selected_node_id=0,
                nodes=[node.to_dict()],
                metadata={
                    "routed_to": "system1",
                    "system1_score": round(s1_score, 4),
                    "system1_tokens": s1_cand.num_tokens,
                    "system1_truncated": s1_cand.truncated,
                },
            )

        # Escalate to System-2 Explicit Search
        s2_res = self.system2_engine.solve(problem_id, problem)
        total_wall = round(time.perf_counter() - t0, 3)

        return SearchResult(
            algorithm=self.name,
            problem_id=problem_id,
            final_response=s2_res.final_response,
            extracted_answer=s2_res.extracted_answer,
            total_completion_tokens=s1_cand.num_tokens + s2_res.total_completion_tokens,
            num_model_calls=1 + s2_res.num_model_calls,
            num_nodes_expanded=1 + s2_res.num_nodes_expanded,
            wall_time_s=total_wall,
            selected_node_id=s2_res.selected_node_id,
            nodes=s2_res.nodes,
            metadata={
                "routed_to": "system2",
                "system1_score": round(s1_score, 4),
                "system1_tokens": s1_cand.num_tokens,
                "system1_truncated": s1_cand.truncated,
                "system2_tokens": s2_res.total_completion_tokens,
                "system2_meta": s2_res.metadata,
            },
        )
