"""Classic AI Step-Level Beam Search guided by a StepScorer / PRM."""

from __future__ import annotations

import time

from tts_edge.eval.math_verifier import verify_math_response
from tts_edge.search.base import (
    SearchEngine,
    SearchNode,
    SearchResult,
    StepGeneratorProtocol,
    StepScorer,
    aggregate_weighted_vote,
)


class StepBeamSearchEngine(SearchEngine):
    """Step-level Beam Search: expands beam_width * expand_k candidates per depth and prunes to top beam_width."""

    def __init__(
        self,
        generator: StepGeneratorProtocol,
        scorer: StepScorer,
        beam_width: int = 3,
        expand_k: int = 2,
        max_depth: int = 8,
        max_step_tokens: int = 220,
        token_budget: int = 4096,
        temperature: float = 0.7,
        top_p: float = 0.95,
        enable_thinking: bool = False,
    ) -> None:
        self.generator = generator
        self.scorer = scorer
        self.beam_width = beam_width
        self.expand_k = expand_k
        self.max_depth = max_depth
        self.max_step_tokens = max_step_tokens
        self.token_budget = token_budget
        self.temperature = temperature
        self.top_p = top_p
        self.enable_thinking = enable_thinking
        self.name = f"beam_w{beam_width}_k{expand_k}"

    def solve(self, problem_id: str, problem: str) -> SearchResult:
        t0 = time.perf_counter()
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
        all_nodes: list[SearchNode] = [root]
        active_beam: list[SearchNode] = [root]
        terminals: list[SearchNode] = []

        total_tokens = 0
        num_calls = 0
        num_expanded = 0
        next_id = 1

        for depth in range(1, self.max_depth + 1):
            if not active_beam or total_tokens >= self.token_budget:
                break

            prefixes = [n.full_text for n in active_beam]
            # First step generates beam_width * expand_k diverse openings from root
            k = (self.beam_width * self.expand_k) if depth == 1 else self.expand_k
            step_groups = self.generator.generate_steps(
                problem=problem,
                prefixes=prefixes,
                num_return_sequences=k,
                max_step_tokens=self.max_step_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                enable_thinking=self.enable_thinking,
            )
            num_calls += 1

            candidates: list[SearchNode] = []
            for parent, cands in zip(active_beam, step_groups):
                num_expanded += 1
                for cand in cands:
                    full_txt = parent.full_text + cand.text
                    cum_toks = parent.cum_tokens + cand.num_tokens
                    total_tokens += cand.num_tokens
                    ver = verify_math_response(full_txt, "__dummy__") if cand.is_terminal else None
                    node = SearchNode(
                        node_id=next_id,
                        parent_id=parent.node_id,
                        depth=depth,
                        step_text=cand.text,
                        full_text=full_txt,
                        step_tokens=cand.num_tokens,
                        cum_tokens=cum_toks,
                        mean_logprob=cand.mean_logprob,
                        is_terminal=cand.is_terminal,
                        extracted_answer=ver.extracted_answer if ver else "",
                    )
                    next_id += 1
                    parent.children_ids.append(node.node_id)
                    all_nodes.append(node)
                    candidates.append(node)

            if not candidates:
                break

            # Score all generated candidates in a single batch
            scores = self.scorer.score_batch(
                problem=problem,
                trajectories=[c.full_text for c in candidates],
                mean_logprobs=[c.mean_logprob for c in candidates],
            )
            for node, sc in zip(candidates, scores):
                node.value_score = sc
                node.visits = 1
                node.value_sum = sc

            # Separate terminal completions from ongoing partial trajectories
            ongoing = []
            for node in candidates:
                if node.is_terminal:
                    terminals.append(node)
                else:
                    ongoing.append(node)

            # Prune ongoing frontier to top beam_width
            ongoing.sort(key=lambda n: n.value_score, reverse=True)
            active_beam = ongoing[: self.beam_width]
            for pruned_node in ongoing[self.beam_width :]:
                pruned_node.pruned = True

            # Early stop if we already have >= beam_width high-confidence terminal answers
            if len(terminals) >= self.beam_width and max(t.value_score for t in terminals) >= 0.85:
                break

        # If no branch terminated naturally within max_depth/budget, force-complete top active leaf
        if not terminals and active_beam:
            best_partial = max(active_beam, key=lambda n: n.value_score)
            rem = 768
            finish_cands = self.generator.generate_full(
                problem=problem,
                prefix=best_partial.full_text,
                num_return_sequences=1,
                max_new_tokens=rem,
                temperature=0.0,
                do_sample=False,
                enable_thinking=self.enable_thinking,
            )
            num_calls += 1
            fc = finish_cands[0]
            full_txt = best_partial.full_text + fc.text
            total_tokens += fc.num_tokens
            sc = self.scorer.score_batch(problem, [full_txt], [fc.mean_logprob])[0]
            ver = verify_math_response(full_txt, "__dummy__")
            term = SearchNode(
                node_id=next_id,
                parent_id=best_partial.node_id,
                depth=best_partial.depth + 1,
                step_text=fc.text,
                full_text=full_txt,
                step_tokens=fc.num_tokens,
                cum_tokens=best_partial.cum_tokens + fc.num_tokens,
                mean_logprob=fc.mean_logprob,
                value_score=sc,
                visits=1,
                value_sum=sc,
                is_terminal=True,
                extracted_answer=ver.extracted_answer,
            )
            best_partial.children_ids.append(term.node_id)
            all_nodes.append(term)
            terminals.append(term)

        # Select final answer via PRM-weighted symbolic voting over terminal leaves
        best_ans, best_nid, vote_map = aggregate_weighted_vote(
            [(t.full_text, max(t.value_score, 1e-4), t.node_id) for t in terminals]
        )
        sel_node = next((n for n in terminals if n.node_id == best_nid), terminals[0])
        wall = round(time.perf_counter() - t0, 3)

        return SearchResult(
            algorithm=self.name,
            problem_id=problem_id,
            final_response=sel_node.full_text,
            extracted_answer=best_ans or sel_node.extracted_answer,
            total_completion_tokens=total_tokens,
            num_model_calls=num_calls,
            num_nodes_expanded=num_expanded,
            wall_time_s=wall,
            selected_node_id=sel_node.node_id,
            nodes=[n.to_dict() for n in all_nodes],
            metadata={
                "num_terminals": len(terminals),
                "vote_clusters_weighted": vote_map,
                "best_terminal_score": round(sel_node.value_score, 4),
            },
        )
