"""Parallel Test-Time Scaling: Self-Consistency (Majority@N), Best-of-N, and Weighted Majority@N."""

from __future__ import annotations

import time
from typing import Any

from tts_edge.eval.math_verifier import verify_math_response
from tts_edge.search.base import (
    SearchEngine,
    SearchNode,
    SearchResult,
    StepGeneratorProtocol,
    StepScorer,
    aggregate_weighted_vote,
)


class MajorityVotingEngine(SearchEngine):
    """Samples N independent trajectories and supports Majority@N, Best-of-N, and Weighted-Majority@N."""

    def __init__(
        self,
        generator: StepGeneratorProtocol,
        scorer: StepScorer,
        num_samples: int = 8,
        max_new_tokens: int = 1024,
        temperature: float = 0.7,
        top_p: float = 0.95,
        enable_thinking: bool = False,
        aggregation: str = "weighted_majority",  # "majority" | "best_of_n" | "weighted_majority"
    ) -> None:
        self.generator = generator
        self.scorer = scorer
        self.num_samples = num_samples
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.enable_thinking = enable_thinking
        self.aggregation = aggregation
        self.name = f"{aggregation}@{num_samples}"

    def solve(self, problem_id: str, problem: str) -> SearchResult:
        t0 = time.perf_counter()
        cands = self.generator.generate_full(
            problem=problem,
            prefix="",
            num_return_sequences=self.num_samples,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            do_sample=(self.num_samples > 1 or self.temperature > 0.0),
            enable_thinking=self.enable_thinking,
        )

        texts = [c.text for c in cands]
        lps = [c.mean_logprob for c in cands]
        scores = self.scorer.score_batch(problem, texts, mean_logprobs=lps)

        root = SearchNode(
            node_id=0,
            parent_id=None,
            depth=0,
            step_text="<ROOT>",
            full_text="",
            step_tokens=0,
            cum_tokens=0,
            mean_logprob=0.0,
            value_score=0.5,
        )
        nodes: list[SearchNode] = [root]
        total_tokens = 0
        for idx, (cand, sc) in enumerate(zip(cands, scores), start=1):
            ver = verify_math_response(cand.text, "__dummy__")
            node = SearchNode(
                node_id=idx,
                parent_id=0,
                depth=1,
                step_text=cand.text,
                full_text=cand.text,
                step_tokens=cand.num_tokens,
                cum_tokens=cand.num_tokens,
                mean_logprob=cand.mean_logprob,
                value_score=sc,
                visits=1,
                value_sum=sc,
                is_terminal=True,
                extracted_answer=ver.extracted_answer,
            )
            root.children_ids.append(idx)
            nodes.append(node)
            total_tokens += cand.num_tokens

        leaf_nodes = nodes[1:]

        # Always compute all aggregation views (including prefix @4 slice if N >= 4) so one run yields multiple ablations!
        maj_ans, maj_nid, maj_map = aggregate_weighted_vote([(n.full_text, 1.0, n.node_id) for n in leaf_nodes])
        wmaj_ans, wmaj_nid, wmaj_map = aggregate_weighted_vote(
            [(n.full_text, max(n.value_score, 1e-4), n.node_id) for n in leaf_nodes]
        )
        bon_node = max(leaf_nodes, key=lambda n: n.value_score)
        extra_slices: dict[str, Any] = {}
        if len(leaf_nodes) >= 4:
            m4_ans, _, _ = aggregate_weighted_vote([(n.full_text, 1.0, n.node_id) for n in leaf_nodes[:4]])
            wm4_ans, _, _ = aggregate_weighted_vote(
                [(n.full_text, max(n.value_score, 1e-4), n.node_id) for n in leaf_nodes[:4]]
            )
            extra_slices = {"majority4_answer": m4_ans, "weighted_majority4_answer": wm4_ans}

        if self.aggregation == "majority":
            sel_ans, sel_nid = maj_ans, maj_nid
        elif self.aggregation == "best_of_n":
            sel_ans, sel_nid = bon_node.extracted_answer, bon_node.node_id
        else:
            sel_ans, sel_nid = wmaj_ans, wmaj_nid

        sel_node = next((n for n in leaf_nodes if n.node_id == sel_nid), bon_node)
        wall = round(time.perf_counter() - t0, 3)

        return SearchResult(
            algorithm=self.name,
            problem_id=problem_id,
            final_response=sel_node.full_text,
            extracted_answer=sel_ans or sel_node.extracted_answer,
            total_completion_tokens=total_tokens,
            num_model_calls=1,
            num_nodes_expanded=len(leaf_nodes),
            wall_time_s=wall,
            selected_node_id=sel_node.node_id,
            nodes=[n.to_dict() for n in nodes],
            metadata={
                "majority_answer": maj_ans,
                "weighted_majority_answer": wmaj_ans,
                "best_of_n_answer": bon_node.extracted_answer,
                "vote_clusters_majority": maj_map,
                "vote_clusters_weighted": wmaj_map,
                **extra_slices,
            },
        )
