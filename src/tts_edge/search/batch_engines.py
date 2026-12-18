"""Lockstep Multi-Tree Batched Expansion for Majority@N, Beam Search, Best-First A*, and MCTS.

Preserves exact single-tree algorithm semantics while batching frontier expansions across multiple
independent problems simultaneously to saturate GPU memory bandwidth (4x-5x speedup on L4/A100).
"""

from __future__ import annotations

import heapq
import math
import time
from typing import Any

from tts_edge.eval.math_verifier import verify_math_response
from tts_edge.search.base import (
    SearchNode,
    SearchResult,
    StepScorer,
    aggregate_weighted_vote,
)


def _score_multi(
    scorer: StepScorer,
    items: list[tuple[str, str, float]],
) -> list[float]:
    """Score (problem, trajectory, mean_logprob) tuples across multiple problems."""
    # Group by problem so PRM/Heuristic scorers can batch cleanly
    out = [0.5] * len(items)
    by_prob: dict[str, list[tuple[int, str, float]]] = {}
    for idx, (prob, traj, lp) in enumerate(items):
        by_prob.setdefault(prob, []).append((idx, traj, lp))
    for prob, group in by_prob.items():
        idxs = [g[0] for g in group]
        trajs = [g[1] for g in group]
        lps = [g[2] for g in group]
        scores = scorer.score_batch(prob, trajs, mean_logprobs=lps)
        for i, sc in zip(idxs, scores):
            out[i] = sc
    return out


def solve_batch_majority(
    generator: Any,
    scorer: StepScorer,
    batch_items: list[dict[str, Any]],
    num_samples: int = 8,
    max_new_tokens: int = 1024,
    temperature: float = 0.7,
    enable_thinking: bool = False,
) -> list[SearchResult]:
    t0 = time.perf_counter()
    pairs = [(item["problem"], "") for item in batch_items]
    cand_groups = generator.generate_full_multi(
        pairs,
        num_return_sequences=num_samples,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        do_sample=(num_samples > 1 or temperature > 0.0),
        enable_thinking=enable_thinking,
    )
    elapsed_per_prob = round((time.perf_counter() - t0) / max(len(batch_items), 1), 3)

    results: list[SearchResult] = []
    for item, cands in zip(batch_items, cand_groups):
        scores = scorer.score_batch(item["problem"], [c.text for c in cands], [c.mean_logprob for c in cands])
        root = SearchNode(0, None, 0, "<ROOT>", "", 0, 0, 0.0, value_score=0.5)
        nodes = [root]
        total_toks = 0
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
            total_toks += cand.num_tokens

        leaves = nodes[1:]
        maj_ans, _, maj_map = aggregate_weighted_vote([(n.full_text, 1.0, n.node_id) for n in leaves])
        wmaj_ans, wmaj_nid, wmaj_map = aggregate_weighted_vote(
            [(n.full_text, max(n.value_score, 1e-4), n.node_id) for n in leaves]
        )
        bon_node = max(leaves, key=lambda n: n.value_score)
        extra: dict[str, Any] = {}
        if len(leaves) >= 4:
            m4_ans, _, _ = aggregate_weighted_vote([(n.full_text, 1.0, n.node_id) for n in leaves[:4]])
            wm4_ans, _, _ = aggregate_weighted_vote(
                [(n.full_text, max(n.value_score, 1e-4), n.node_id) for n in leaves[:4]]
            )
            extra = {"majority4_answer": m4_ans, "weighted_majority4_answer": wm4_ans}

        sel_node = next((n for n in leaves if n.node_id == wmaj_nid), bon_node)
        results.append(
            SearchResult(
                algorithm=f"weighted_majority@{num_samples}",
                problem_id=item["id"],
                final_response=sel_node.full_text,
                extracted_answer=wmaj_ans or sel_node.extracted_answer,
                total_completion_tokens=total_toks,
                num_model_calls=1,
                num_nodes_expanded=len(leaves),
                wall_time_s=elapsed_per_prob,
                selected_node_id=sel_node.node_id,
                nodes=[n.to_dict() for n in nodes],
                metadata={
                    "majority_answer": maj_ans,
                    "weighted_majority_answer": wmaj_ans,
                    "best_of_n_answer": bon_node.extracted_answer,
                    "vote_clusters_majority": maj_map,
                    "vote_clusters_weighted": wmaj_map,
                    **extra,
                },
            )
        )
    return results


def solve_batch_beam(
    generator: Any,
    scorer: StepScorer,
    batch_items: list[dict[str, Any]],
    beam_width: int = 3,
    expand_k: int = 2,
    max_depth: int = 8,
    max_step_tokens: int = 220,
    token_budget: int = 4096,
    temperature: float = 0.7,
    enable_thinking: bool = False,
) -> list[SearchResult]:
    t0 = time.perf_counter()
    states = []
    for item in batch_items:
        root = SearchNode(0, None, 0, "<ROOT>", "", 0, 0, 0.0, value_score=0.5)
        states.append(
            {
                "item": item,
                "nodes": [root],
                "beam": [root],
                "terminals": [],
                "tokens": 0,
                "calls": 0,
                "expanded": 0,
                "next_id": 1,
                "done": False,
            }
        )

    for depth in range(1, max_depth + 1):
        # Gather active expansion slots across all unfinished problems
        pairs: list[tuple[str, str]] = []
        owners: list[tuple[int, SearchNode]] = []
        k = (beam_width * expand_k) if depth == 1 else expand_k

        for s_idx, st in enumerate(states):
            if st["done"] or not st["beam"] or st["tokens"] >= token_budget:
                st["done"] = True
                continue
            st["calls"] += 1
            for parent in st["beam"]:
                pairs.append((st["item"]["problem"], parent.full_text))
                owners.append((s_idx, parent))

        if not pairs:
            break

        step_groups = generator.generate_steps_multi(
            pairs,
            num_return_sequences=k,
            max_step_tokens=max_step_tokens,
            temperature=temperature,
            enable_thinking=enable_thinking,
        )

        # Create child nodes and batch-score across all problems
        score_jobs: list[tuple[str, str, float]] = []
        new_nodes_by_state: dict[int, list[SearchNode]] = {i: [] for i in range(len(states))}
        flat_children: list[SearchNode] = []

        for (s_idx, parent), cands in zip(owners, step_groups):
            st = states[s_idx]
            st["expanded"] += 1
            for cand in cands:
                full_txt = parent.full_text + cand.text
                st["tokens"] += cand.num_tokens
                ver = verify_math_response(full_txt, "__dummy__") if cand.is_terminal else None
                node = SearchNode(
                    node_id=st["next_id"],
                    parent_id=parent.node_id,
                    depth=depth,
                    step_text=cand.text,
                    full_text=full_txt,
                    step_tokens=cand.num_tokens,
                    cum_tokens=parent.cum_tokens + cand.num_tokens,
                    mean_logprob=cand.mean_logprob,
                    is_terminal=cand.is_terminal,
                    extracted_answer=ver.extracted_answer if ver else "",
                )
                st["next_id"] += 1
                parent.children_ids.append(node.node_id)
                st["nodes"].append(node)
                new_nodes_by_state[s_idx].append(node)
                flat_children.append(node)
                score_jobs.append((st["item"]["problem"], full_txt, cand.mean_logprob))

        scores = _score_multi(scorer, score_jobs)
        for node, sc in zip(flat_children, scores):
            node.value_score = sc
            node.visits = 1
            node.value_sum = sc

        for s_idx, st in enumerate(states):
            if st["done"]:
                continue
            ongoing = []
            for n in new_nodes_by_state[s_idx]:
                if n.is_terminal:
                    st["terminals"].append(n)
                else:
                    ongoing.append(n)
            ongoing.sort(key=lambda x: x.value_score, reverse=True)
            st["beam"] = ongoing[:beam_width]
            for pr in ongoing[beam_width:]:
                pr.pruned = True
            if len(st["terminals"]) >= beam_width and max(t.value_score for t in st["terminals"]) >= 0.85:
                st["done"] = True

    # Batched fallback completion for any problem with zero terminal nodes
    fb_pairs, fb_owners = [], []
    for s_idx, st in enumerate(states):
        if not st["terminals"]:
            pool = st["beam"] or [n for n in st["nodes"] if n.node_id != 0] or [st["nodes"][0]]
            best_p = max(pool, key=lambda n: n.value_score)
            fb_pairs.append((st["item"]["problem"], best_p.full_text))
            fb_owners.append((s_idx, best_p))
    if fb_pairs:
        fb_groups = generator.generate_full_multi(
            fb_pairs,
            num_return_sequences=1,
            max_new_tokens=768,
            temperature=0.0,
            do_sample=False,
            enable_thinking=enable_thinking,
        )
        for (s_idx, parent), grp in zip(fb_owners, fb_groups):
            st = states[s_idx]
            fc = grp[0]
            st["calls"] += 1
            st["tokens"] += fc.num_tokens
            full_txt = parent.full_text + fc.text
            sc = scorer.score_batch(st["item"]["problem"], [full_txt], [fc.mean_logprob])[0]
            ver = verify_math_response(full_txt, "__dummy__")
            term = SearchNode(
                node_id=st["next_id"],
                parent_id=parent.node_id,
                depth=parent.depth + 1,
                step_text=fc.text,
                full_text=full_txt,
                step_tokens=fc.num_tokens,
                cum_tokens=parent.cum_tokens + fc.num_tokens,
                mean_logprob=fc.mean_logprob,
                value_score=sc,
                visits=1,
                value_sum=sc,
                is_terminal=True,
                extracted_answer=ver.extracted_answer,
            )
            st["next_id"] += 1
            parent.children_ids.append(term.node_id)
            st["nodes"].append(term)
            st["terminals"].append(term)

    elapsed_per_prob = round((time.perf_counter() - t0) / max(len(batch_items), 1), 3)
    results = []
    for st in states:
        best_ans, best_nid, vote_map = aggregate_weighted_vote(
            [(t.full_text, max(t.value_score, 1e-4), t.node_id) for t in st["terminals"]]
        )
        sel = next((n for n in st["terminals"] if n.node_id == best_nid), st["terminals"][0])
        results.append(
            SearchResult(
                algorithm=f"beam_w{beam_width}_k{expand_k}",
                problem_id=st["item"]["id"],
                final_response=sel.full_text,
                extracted_answer=best_ans or sel.extracted_answer,
                total_completion_tokens=st["tokens"],
                num_model_calls=st["calls"],
                num_nodes_expanded=st["expanded"],
                wall_time_s=elapsed_per_prob,
                selected_node_id=sel.node_id,
                nodes=[n.to_dict() for n in st["nodes"]],
                metadata={
                    "num_terminals": len(st["terminals"]),
                    "vote_clusters_weighted": vote_map,
                    "best_terminal_score": round(sel.value_score, 4),
                },
            )
        )
    return results


def solve_batch_astar(
    generator: Any,
    scorer: StepScorer,
    batch_items: list[dict[str, Any]],
    expand_k: int = 2,
    max_expansions: int = 10,
    max_depth: int = 7,
    max_step_tokens: int = 280,
    token_budget: int = 4096,
    cost_norm: float = 2500.0,
    lambda_h: float = 2.5,
    target_terminals: int = 4,
    temperature: float = 0.7,
    enable_thinking: bool = False,
) -> list[SearchResult]:
    t0 = time.perf_counter()
    states = []
    for item in batch_items:
        root = SearchNode(0, None, 0, "<ROOT>", "", 0, 0, 0.0, value_score=0.5, g_cost=0.0, f_score=lambda_h * 0.5)
        states.append(
            {
                "item": item,
                "nodes": [root],
                "id_map": {0: root},
                "heap": [(root.f_score, 0)],
                "terminals": [],
                "tokens": 0,
                "calls": 0,
                "expanded": 0,
                "next_id": 1,
            }
        )

    for _round in range(max_expansions):
        pairs, owners = [], []
        for s_idx, st in enumerate(states):
            if st["expanded"] >= max_expansions or st["tokens"] >= token_budget or len(st["terminals"]) >= target_terminals:
                continue
            curr = None
            while st["heap"]:
                _, nid = heapq.heappop(st["heap"])
                cand_node = st["id_map"][nid]
                if not cand_node.is_terminal and cand_node.depth < max_depth:
                    curr = cand_node
                    break
            if curr is not None:
                pairs.append((st["item"]["problem"], curr.full_text))
                owners.append((s_idx, curr))

        if not pairs:
            break

        step_groups = generator.generate_steps_multi(
            pairs,
            num_return_sequences=expand_k,
            max_step_tokens=max_step_tokens,
            temperature=temperature,
            enable_thinking=enable_thinking,
        )

        score_jobs, flat_children, child_states = [], [], []
        for (s_idx, curr), cands in zip(owners, step_groups):
            st = states[s_idx]
            st["calls"] += 1
            st["expanded"] += 1
            for cand in cands:
                full_txt = curr.full_text + cand.text
                st["tokens"] += cand.num_tokens
                ver = verify_math_response(full_txt, "__dummy__") if cand.is_terminal else None
                child = SearchNode(
                    node_id=st["next_id"],
                    parent_id=curr.node_id,
                    depth=curr.depth + 1,
                    step_text=cand.text,
                    full_text=full_txt,
                    step_tokens=cand.num_tokens,
                    cum_tokens=curr.cum_tokens + cand.num_tokens,
                    mean_logprob=cand.mean_logprob,
                    is_terminal=cand.is_terminal,
                    extracted_answer=ver.extracted_answer if ver else "",
                )
                st["next_id"] += 1
                curr.children_ids.append(child.node_id)
                st["nodes"].append(child)
                st["id_map"][child.node_id] = child
                flat_children.append(child)
                child_states.append(st)
                score_jobs.append((st["item"]["problem"], full_txt, cand.mean_logprob))

        scores = _score_multi(scorer, score_jobs)
        for child, st, h_val in zip(flat_children, child_states, scores):
            g_val = child.cum_tokens / max(cost_norm, 1.0)
            f_val = g_val + lambda_h * (1.0 - h_val)
            child.value_score = h_val
            child.g_cost = g_val
            child.f_score = f_val
            child.visits = 1
            child.value_sum = h_val
            if child.is_terminal:
                st["terminals"].append(child)
            else:
                heapq.heappush(st["heap"], (f_val, child.node_id))

    # Prune remaining heap & fallback-complete any state without terminals
    fb_pairs, fb_owners = [], []
    for s_idx, st in enumerate(states):
        for _, rem_id in st["heap"]:
            if not st["id_map"][rem_id].is_terminal:
                st["id_map"][rem_id].pruned = True
        if not st["terminals"]:
            pool = [n for n in st["nodes"] if n.node_id != 0] or [st["nodes"][0]]
            best_p = max(pool, key=lambda n: (n.depth >= 2, n.value_score, n.depth))
            fb_pairs.append((st["item"]["problem"], best_p.full_text))
            fb_owners.append((s_idx, best_p))

    if fb_pairs:
        fb_groups = generator.generate_full_multi(
            fb_pairs, num_return_sequences=1, max_new_tokens=768, temperature=0.0, do_sample=False, enable_thinking=enable_thinking
        )
        for (s_idx, parent), grp in zip(fb_owners, fb_groups):
            st = states[s_idx]
            fc = grp[0]
            st["calls"] += 1
            st["tokens"] += fc.num_tokens
            full_txt = parent.full_text + fc.text
            sc = scorer.score_batch(st["item"]["problem"], [full_txt], [fc.mean_logprob])[0]
            g_val = (parent.cum_tokens + fc.num_tokens) / max(cost_norm, 1.0)
            f_val = g_val + lambda_h * (1.0 - sc)
            ver = verify_math_response(full_txt, "__dummy__")
            term = SearchNode(
                node_id=st["next_id"], parent_id=parent.node_id, depth=parent.depth + 1,
                step_text=fc.text, full_text=full_txt, step_tokens=fc.num_tokens,
                cum_tokens=parent.cum_tokens + fc.num_tokens, mean_logprob=fc.mean_logprob,
                value_score=sc, g_cost=g_val, f_score=f_val, visits=1, value_sum=sc,
                is_terminal=True, extracted_answer=ver.extracted_answer,
            )
            st["next_id"] += 1
            parent.children_ids.append(term.node_id)
            st["nodes"].append(term)
            st["terminals"].append(term)

    elapsed_per_prob = round((time.perf_counter() - t0) / max(len(batch_items), 1), 3)
    results = []
    for st in states:
        best_ans, best_nid, vote_map = aggregate_weighted_vote(
            [(t.full_text, max(t.value_score, 1e-4), t.node_id) for t in st["terminals"]]
        )
        sel = next((n for n in st["terminals"] if n.node_id == best_nid), st["terminals"][0])
        results.append(
            SearchResult(
                algorithm=f"astar_k{expand_k}_lam{lambda_h}",
                problem_id=st["item"]["id"],
                final_response=sel.full_text,
                extracted_answer=best_ans or sel.extracted_answer,
                total_completion_tokens=st["tokens"],
                num_model_calls=st["calls"],
                num_nodes_expanded=st["expanded"],
                wall_time_s=elapsed_per_prob,
                selected_node_id=sel.node_id,
                nodes=[n.to_dict() for n in st["nodes"]],
                metadata={"num_terminals": len(st["terminals"]), "vote_clusters_weighted": vote_map, "best_terminal_f": round(sel.f_score, 4)},
            )
        )
    return results


def solve_batch_mcts(
    generator: Any,
    scorer: StepScorer,
    batch_items: list[dict[str, Any]],
    num_simulations: int = 10,
    expand_k: int = 2,
    max_depth: int = 7,
    max_step_tokens: int = 280,
    token_budget: int = 4096,
    c_puct: float = 1.25,
    temperature: float = 0.7,
    enable_thinking: bool = False,
) -> list[SearchResult]:
    t0 = time.perf_counter()
    states = []
    for item in batch_items:
        root = SearchNode(0, None, 0, "<ROOT>", "", 0, 0, 0.0, prior=1.0, value_score=0.5)
        states.append(
            {
                "item": item,
                "root": root,
                "nodes": [root],
                "id_map": {0: root},
                "terminals": [],
                "tokens": 0,
                "calls": 0,
                "expanded": 0,
                "next_id": 1,
            }
        )

    def _puct(parent: SearchNode, ch: SearchNode) -> float:
        return ch.q_value + c_puct * ch.prior * math.sqrt(max(parent.visits, 1)) / (1.0 + ch.visits)

    def _backprop(id_map: dict[int, SearchNode], node: SearchNode, val: float) -> None:
        curr: SearchNode | None = node
        while curr is not None:
            curr.visits += 1
            curr.value_sum += val
            curr = id_map[curr.parent_id] if curr.parent_id is not None else None

    for _sim in range(num_simulations):
        pairs, owners = [], []
        for s_idx, st in enumerate(states):
            if st["tokens"] >= token_budget:
                continue
            curr = st["root"]
            id_map = st["id_map"]
            while curr.children_ids and not curr.is_terminal:
                exp_children = [
                    id_map[cid] for cid in curr.children_ids
                    if not id_map[cid].is_terminal and id_map[cid].depth < max_depth
                ]
                if not exp_children:
                    best_ch = max((id_map[cid] for cid in curr.children_ids), key=lambda n: n.q_value)
                    _backprop(id_map, best_ch, best_ch.value_score)
                    curr = best_ch
                    break
                curr = max(exp_children, key=lambda ch: _puct(curr, ch))
            if not curr.is_terminal and curr.depth < max_depth:
                pairs.append((st["item"]["problem"], curr.full_text))
                owners.append((s_idx, curr))

        if not pairs:
            break

        step_groups = generator.generate_steps_multi(
            pairs,
            num_return_sequences=expand_k,
            max_step_tokens=max_step_tokens,
            temperature=temperature,
            enable_thinking=enable_thinking,
        )

        score_jobs, flat_children = [], []
        children_by_owner: list[tuple[dict[str, Any], SearchNode, list[SearchNode]]] = []
        for (s_idx, curr), cands in zip(owners, step_groups):
            st = states[s_idx]
            st["calls"] += 1
            st["expanded"] += 1
            lps = [c.mean_logprob for c in cands]
            m = max(lps)
            exps = [math.exp(max(lp - m, -20.0)) for lp in lps]
            denom = sum(exps) or 1.0
            priors = [e / denom for e in exps]

            ch_list = []
            for cand, pr in zip(cands, priors):
                full_txt = curr.full_text + cand.text
                st["tokens"] += cand.num_tokens
                ver = verify_math_response(full_txt, "__dummy__") if cand.is_terminal else None
                child = SearchNode(
                    node_id=st["next_id"], parent_id=curr.node_id, depth=curr.depth + 1,
                    step_text=cand.text, full_text=full_txt, step_tokens=cand.num_tokens,
                    cum_tokens=curr.cum_tokens + cand.num_tokens, mean_logprob=cand.mean_logprob,
                    prior=pr, is_terminal=cand.is_terminal, extracted_answer=ver.extracted_answer if ver else "",
                )
                st["next_id"] += 1
                curr.children_ids.append(child.node_id)
                st["nodes"].append(child)
                st["id_map"][child.node_id] = child
                ch_list.append(child)
                flat_children.append(child)
                score_jobs.append((st["item"]["problem"], full_txt, cand.mean_logprob))
            children_by_owner.append((st, curr, ch_list))

        scores = _score_multi(scorer, score_jobs)
        for child, sc in zip(flat_children, scores):
            child.value_score = sc
            child.visits = 1
            child.value_sum = sc

        for st, curr, ch_list in children_by_owner:
            for ch in ch_list:
                if ch.is_terminal:
                    st["terminals"].append(ch)
            best_new = max(ch_list, key=lambda c: c.value_score)
            _backprop(st["id_map"], curr, best_new.value_score)

    # Batched fallback completion for trees with no terminals yet
    fb_pairs, fb_owners = [], []
    for s_idx, st in enumerate(states):
        if not st["terminals"]:
            leaves = [n for n in st["nodes"] if n.node_id != 0 and not n.children_ids]
            best_leaf = max(leaves, key=lambda n: (n.q_value, n.depth)) if leaves else st["root"]
            fb_pairs.append((st["item"]["problem"], best_leaf.full_text))
            fb_owners.append((s_idx, best_leaf))

    if fb_pairs:
        fb_groups = generator.generate_full_multi(
            fb_pairs, num_return_sequences=1, max_new_tokens=768, temperature=0.0, do_sample=False, enable_thinking=enable_thinking
        )
        for (s_idx, leaf), grp in zip(fb_owners, fb_groups):
            st = states[s_idx]
            fc = grp[0]
            st["calls"] += 1
            st["tokens"] += fc.num_tokens
            full_txt = leaf.full_text + fc.text
            sc = scorer.score_batch(st["item"]["problem"], [full_txt], [fc.mean_logprob])[0]
            ver = verify_math_response(full_txt, "__dummy__")
            term = SearchNode(
                node_id=st["next_id"], parent_id=leaf.node_id, depth=leaf.depth + 1,
                step_text=fc.text, full_text=full_txt, step_tokens=fc.num_tokens,
                cum_tokens=leaf.cum_tokens + fc.num_tokens, mean_logprob=fc.mean_logprob,
                value_score=sc, visits=1, value_sum=sc, is_terminal=True, extracted_answer=ver.extracted_answer,
            )
            st["next_id"] += 1
            leaf.children_ids.append(term.node_id)
            st["nodes"].append(term)
            st["id_map"][term.node_id] = term
            _backprop(st["id_map"], leaf, sc)
            st["terminals"].append(term)

    elapsed_per_prob = round((time.perf_counter() - t0) / max(len(batch_items), 1), 3)
    results = []
    for st in states:
        weighted = [(t.full_text, max(t.q_value, 1e-4) * math.sqrt(max(t.visits, 1)), t.node_id) for t in st["terminals"]]
        best_ans, best_nid, vote_map = aggregate_weighted_vote(weighted)
        sel = next((n for n in st["terminals"] if n.node_id == best_nid), st["terminals"][0])
        results.append(
            SearchResult(
                algorithm=f"mcts_s{num_simulations}_k{expand_k}",
                problem_id=st["item"]["id"],
                final_response=sel.full_text,
                extracted_answer=best_ans or sel.extracted_answer,
                total_completion_tokens=st["tokens"],
                num_model_calls=st["calls"],
                num_nodes_expanded=st["expanded"],
                wall_time_s=elapsed_per_prob,
                selected_node_id=sel.node_id,
                nodes=[n.to_dict() for n in st["nodes"]],
                metadata={"num_terminals": len(st["terminals"]), "vote_clusters_weighted": vote_map, "root_visits": st["root"].visits, "best_terminal_q": round(sel.q_value, 4)},
            )
        )
    return results
