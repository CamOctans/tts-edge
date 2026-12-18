"""Classic AI Best-First / A*-Style Heuristic Search over LLM Reasoning Steps.

Priority function:
    f(s) = g(s) + lambda_h * (1.0 - h(s))
where:
    g(s) = cum_tokens(s) / cost_norm  (normalized path / compute cost)
    h(s) = StepScorer(s) in [0, 1]    (estimated probability of reaching a correct solution)
"""

from __future__ import annotations

import heapq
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


class BestFirstAStarEngine(SearchEngine):
    """Best-First / A* search using a min-heap over f(s) = g(s) + lambda_h * (1 - h(s))."""

    def __init__(
        self,
        generator: StepGeneratorProtocol,
        scorer: StepScorer,
        expand_k: int = 3,
        max_expansions: int = 8,
        max_depth: int = 10,
        max_step_tokens: int = 220,
        token_budget: int = 4096,
        cost_norm: float = 1500.0,
        lambda_h: float = 2.0,
        target_terminals: int = 3,
        temperature: float = 0.7,
        top_p: float = 0.95,
        enable_thinking: bool = False,
    ) -> None:
        self.generator = generator
        self.scorer = scorer
        self.expand_k = expand_k
        self.max_expansions = max_expansions
        self.max_depth = max_depth
        self.max_step_tokens = max_step_tokens
        self.token_budget = token_budget
        self.cost_norm = cost_norm
        self.lambda_h = lambda_h
        self.target_terminals = target_terminals
        self.temperature = temperature
        self.top_p = top_p
        self.enable_thinking = enable_thinking
        self.name = f"astar_k{expand_k}_lam{lambda_h}"

    def _compute_f(self, cum_tokens: int, h_score: float) -> tuple[float, float]:
        g_cost = cum_tokens / max(self.cost_norm, 1.0)
        f_score = g_cost + self.lambda_h * (1.0 - h_score)
        return g_cost, f_score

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
            g_cost=0.0,
            f_score=self.lambda_h * 0.5,
        )
        all_nodes: list[SearchNode] = [root]
        terminals: list[SearchNode] = []

        # Min-heap entries: (f_score, node_id)
        open_heap: list[tuple[float, int]] = [(root.f_score, root.node_id)]
        id_to_node: dict[int, SearchNode] = {0: root}

        total_tokens = 0
        num_calls = 0
        num_expanded = 0
        next_id = 1

        while open_heap and num_expanded < self.max_expansions and total_tokens < self.token_budget:
            if len(terminals) >= self.target_terminals:
                break

            _, curr_id = heapq.heappop(open_heap)
            curr = id_to_node[curr_id]
            if curr.is_terminal or curr.depth >= self.max_depth:
                continue

            step_cands = self.generator.generate_steps(
                problem=problem,
                prefixes=[curr.full_text],
                num_return_sequences=self.expand_k,
                max_step_tokens=self.max_step_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                enable_thinking=self.enable_thinking,
            )[0]
            num_calls += 1
            num_expanded += 1

            children: list[SearchNode] = []
            for cand in step_cands:
                full_txt = curr.full_text + cand.text
                cum_toks = curr.cum_tokens + cand.num_tokens
                total_tokens += cand.num_tokens
                ver = verify_math_response(full_txt, "__dummy__") if cand.is_terminal else None
                child = SearchNode(
                    node_id=next_id,
                    parent_id=curr.node_id,
                    depth=curr.depth + 1,
                    step_text=cand.text,
                    full_text=full_txt,
                    step_tokens=cand.num_tokens,
                    cum_tokens=cum_toks,
                    mean_logprob=cand.mean_logprob,
                    is_terminal=cand.is_terminal,
                    extracted_answer=ver.extracted_answer if ver else "",
                )
                next_id += 1
                curr.children_ids.append(child.node_id)
                all_nodes.append(child)
                id_to_node[child.node_id] = child
                children.append(child)

            scores = self.scorer.score_batch(
                problem=problem,
                trajectories=[c.full_text for c in children],
                mean_logprobs=[c.mean_logprob for c in children],
            )
            for child, h_val in zip(children, scores):
                g_val, f_val = self._compute_f(child.cum_tokens, h_val)
                child.value_score = h_val
                child.g_cost = g_val
                child.f_score = f_val
                child.visits = 1
                child.value_sum = h_val
                if child.is_terminal:
                    terminals.append(child)
                else:
                    heapq.heappush(open_heap, (f_val, child.node_id))

        # Mark unexpanded remaining frontier nodes as pruned for clear tree visualization
        for _, rem_id in open_heap:
            if not id_to_node[rem_id].is_terminal:
                id_to_node[rem_id].pruned = True

        # Fallback completion if budget exhausted before any terminal node found
        if not terminals:
            candidates = [n for n in all_nodes if n.node_id != 0]
            best_partial = max(candidates, key=lambda n: (n.depth >= 2, n.value_score, n.depth)) if candidates else root
            fc = self.generator.generate_full(
                problem=problem,
                prefix=best_partial.full_text,
                num_return_sequences=1,
                max_new_tokens=768,
                temperature=0.0,
                do_sample=False,
                enable_thinking=self.enable_thinking,
            )[0]
            num_calls += 1
            full_txt = best_partial.full_text + fc.text
            total_tokens += fc.num_tokens
            sc = self.scorer.score_batch(problem, [full_txt], [fc.mean_logprob])[0]
            g_val, f_val = self._compute_f(best_partial.cum_tokens + fc.num_tokens, sc)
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
                g_cost=g_val,
                f_score=f_val,
                visits=1,
                value_sum=sc,
                is_terminal=True,
                extracted_answer=ver.extracted_answer,
            )
            best_partial.children_ids.append(term.node_id)
            all_nodes.append(term)
            terminals.append(term)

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
                "best_terminal_f": round(sel_node.f_score, 4),
            },
        )
