"""Classic AI Monte Carlo Tree Search (MCTS) with PUCT Selection & PRM Value Backup."""

from __future__ import annotations

import math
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


class MCTSEngine(SearchEngine):
    """PUCT-guided MCTS over step-level reasoning states with full tree provenance."""

    def __init__(
        self,
        generator: StepGeneratorProtocol,
        scorer: StepScorer,
        num_simulations: int = 8,
        expand_k: int = 3,
        max_depth: int = 8,
        max_step_tokens: int = 220,
        token_budget: int = 4096,
        c_puct: float = 1.25,
        temperature: float = 0.7,
        top_p: float = 0.95,
        enable_thinking: bool = False,
    ) -> None:
        self.generator = generator
        self.scorer = scorer
        self.num_simulations = num_simulations
        self.expand_k = expand_k
        self.max_depth = max_depth
        self.max_step_tokens = max_step_tokens
        self.token_budget = token_budget
        self.c_puct = c_puct
        self.temperature = temperature
        self.top_p = top_p
        self.enable_thinking = enable_thinking
        self.name = f"mcts_s{num_simulations}_k{expand_k}"

    def _puct_score(self, parent: SearchNode, child: SearchNode) -> float:
        q = child.q_value
        u = self.c_puct * child.prior * math.sqrt(max(parent.visits, 1)) / (1.0 + child.visits)
        return q + u

    @staticmethod
    def _softmax_priors(logprobs: list[float]) -> list[float]:
        if not logprobs:
            return []
        m = max(logprobs)
        exps = [math.exp(max(lp - m, -20.0)) for lp in logprobs]
        denom = sum(exps) or 1.0
        return [e / denom for e in exps]

    def _backpropagate(self, id_to_node: dict[int, SearchNode], node: SearchNode, value: float) -> None:
        curr: SearchNode | None = node
        while curr is not None:
            curr.visits += 1
            curr.value_sum += value
            curr = id_to_node[curr.parent_id] if curr.parent_id is not None else None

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
            prior=1.0,
            value_score=0.5,
        )
        all_nodes: list[SearchNode] = [root]
        id_to_node: dict[int, SearchNode] = {0: root}
        terminals: list[SearchNode] = []

        total_tokens = 0
        num_calls = 0
        num_expanded = 0
        next_id = 1

        for _sim in range(self.num_simulations):
            if total_tokens >= self.token_budget:
                break

            # 1. SELECTION: traverse down highest-PUCT non-terminal children until reaching an unexpanded leaf
            curr = root
            while curr.children_ids and not curr.is_terminal:
                expandable_children = [
                    id_to_node[cid]
                    for cid in curr.children_ids
                    if not id_to_node[cid].is_terminal and id_to_node[cid].depth < self.max_depth
                ]
                if not expandable_children:
                    # All children are terminal or hit max_depth -> backpropagate best child value and exit loop
                    best_child = max((id_to_node[cid] for cid in curr.children_ids), key=lambda n: n.q_value)
                    self._backpropagate(id_to_node, best_child, best_child.value_score)
                    curr = best_child
                    break
                curr = max(expandable_children, key=lambda ch: self._puct_score(curr, ch))

            if curr.is_terminal or curr.depth >= self.max_depth:
                continue

            # 2. EXPANSION: generate expand_k candidate reasoning steps in a single batched forward pass
            cands = self.generator.generate_steps(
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

            priors = self._softmax_priors([c.mean_logprob for c in cands])
            children: list[SearchNode] = []
            for cand, prior in zip(cands, priors):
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
                    prior=prior,
                    is_terminal=cand.is_terminal,
                    extracted_answer=ver.extracted_answer if ver else "",
                )
                next_id += 1
                curr.children_ids.append(child.node_id)
                all_nodes.append(child)
                id_to_node[child.node_id] = child
                children.append(child)

            # 3. EVALUATION: score children with PRM / StepScorer
            scores = self.scorer.score_batch(
                problem=problem,
                trajectories=[c.full_text for c in children],
                mean_logprobs=[c.mean_logprob for c in children],
            )
            for child, sc in zip(children, scores):
                child.value_score = sc
                if child.is_terminal:
                    terminals.append(child)

            # 4. BACKPROPAGATION: backpropagate best child's value (and visit counts) up to root
            best_new = max(children, key=lambda c: c.value_score)
            for child in children:
                # Give every expanded child 1 initial evaluation visit so Q(s, a) is initialized
                child.visits = 1
                child.value_sum = child.value_score
            self._backpropagate(id_to_node, curr, best_new.value_score)

        # If no terminal reached during simulations, complete the highest-Q leaf path greedily
        if not terminals:
            leaves = [n for n in all_nodes if n.node_id != 0 and not n.children_ids]
            best_leaf = max(leaves, key=lambda n: (n.q_value, n.depth)) if leaves else root
            fc = self.generator.generate_full(
                problem=problem,
                prefix=best_leaf.full_text,
                num_return_sequences=1,
                max_new_tokens=768,
                temperature=0.0,
                do_sample=False,
                enable_thinking=self.enable_thinking,
            )[0]
            num_calls += 1
            full_txt = best_leaf.full_text + fc.text
            total_tokens += fc.num_tokens
            sc = self.scorer.score_batch(problem, [full_txt], [fc.mean_logprob])[0]
            ver = verify_math_response(full_txt, "__dummy__")
            term = SearchNode(
                node_id=next_id,
                parent_id=best_leaf.node_id,
                depth=best_leaf.depth + 1,
                step_text=fc.text,
                full_text=full_txt,
                step_tokens=fc.num_tokens,
                cum_tokens=best_leaf.cum_tokens + fc.num_tokens,
                mean_logprob=fc.mean_logprob,
                value_score=sc,
                visits=1,
                value_sum=sc,
                is_terminal=True,
                extracted_answer=ver.extracted_answer,
            )
            best_leaf.children_ids.append(term.node_id)
            all_nodes.append(term)
            id_to_node[term.node_id] = term
            self._backpropagate(id_to_node, best_leaf, sc)
            terminals.append(term)

        # Final answer selection: weighted symbolic voting over terminal leaves (weighted by Q * sqrt(visits))
        weighted_terms = [
            (t.full_text, max(t.q_value, 1e-4) * math.sqrt(max(t.visits, 1)), t.node_id) for t in terminals
        ]
        best_ans, best_nid, vote_map = aggregate_weighted_vote(weighted_terms)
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
                "root_visits": root.visits,
                "best_terminal_q": round(sel_node.q_value, 4),
            },
        )
