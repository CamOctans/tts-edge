"""Fast deterministic CPU unit tests for all 5 classical search & routing engines."""

from __future__ import annotations

import json

from tts_edge.search import (
    AdaptiveComputeRouter,
    BestFirstAStarEngine,
    LogProbHeuristicScorer,
    MCTSEngine,
    MajorityVotingEngine,
    StepBeamSearchEngine,
    StepCandidate,
)


class MockStepGenerator:
    """Deterministic multi-branch mock math step generator for testing search behavior."""

    def __init__(self, fail_s1: bool = False) -> None:
        self.fail_s1 = fail_s1

    def generate_steps(
        self,
        problem: str,
        prefixes: list[str],
        num_return_sequences: int = 1,
        max_step_tokens: int = 220,
        temperature: float = 0.7,
        top_p: float = 0.95,
        enable_thinking: bool = False,
    ) -> list[list[StepCandidate]]:
        out: list[list[StepCandidate]] = []
        for pfx in prefixes:
            depth = pfx.count("\n\n")
            group: list[StepCandidate] = []
            for k in range(num_return_sequences):
                if depth == 0:
                    if k == 0:
                        group.append(StepCandidate("Step 1: Let u = 2x, so u = 1.\n\n", 20, -0.08, False))
                    else:
                        group.append(StepCandidate("Step 1: Guess wrong branch x = 99.\n\n", 22, -0.75, False))
                elif depth == 1:
                    if "u = 1" in pfx and k == 0:
                        group.append(StepCandidate("Step 2: Therefore x = \\boxed{\\frac{1}{2}}.", 18, -0.05, True))
                    elif "u = 1" in pfx:
                        group.append(StepCandidate("Step 2: Equivalently x = \\boxed{0.5}.", 18, -0.10, True))
                    else:
                        group.append(StepCandidate("Step 2: Wrong conclusion \\boxed{99}.", 18, -0.90, True))
                else:
                    group.append(StepCandidate("Final: \\boxed{0.5}.", 10, -0.12, True))
            out.append(group)
        return out

    def generate_steps_multi(self, pairs, **kwargs):
        return [self.generate_steps(prob, [pfx], **kwargs)[0] for prob, pfx in pairs]

    def generate_full_multi(self, pairs, **kwargs):
        return [self.generate_full(prob, prefix=pfx, **kwargs) for prob, pfx in pairs]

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
        if num_return_sequences == 1 and not do_sample:
            if self.fail_s1:
                return [StepCandidate("Step 1: Unsure derivation...", 120, -1.2, False, truncated=True)]
            return [StepCandidate("Step 1: 2x = 1 => \\boxed{0.5}.", 30, -0.05, True, truncated=False)]

        cands = []
        for i in range(num_return_sequences):
            if i % 3 == 0:
                cands.append(StepCandidate("Solution A: \\boxed{\\frac{1}{2}}.", 40, -0.08, True))
            elif i % 3 == 1:
                cands.append(StepCandidate("Solution B: \\boxed{0.5}.", 42, -0.10, True))
            else:
                cands.append(StepCandidate("Solution C: \\boxed{99}.", 50, -0.85, True))
        return cands


def main() -> None:
    scorer = LogProbHeuristicScorer()
    gen = MockStepGenerator(fail_s1=False)
    prob = "Solve 2x = 1 for x."

    # 1. Majority@N (tests symbolic equivalence clustering \frac{1}{2} == 0.5)
    maj = MajorityVotingEngine(gen, scorer, num_samples=6, aggregation="weighted_majority")
    r_maj = maj.solve("p1", prob)
    assert r_maj.extracted_answer in {"\\frac{1}{2}", "0.5"}, r_maj
    assert len(r_maj.metadata["vote_clusters_majority"]) == 2, r_maj.metadata
    print(f"[PASS] Majority@6 -> ans={r_maj.extracted_answer!r} clusters={r_maj.metadata['vote_clusters_majority']}")

    # 2. Step-Level Beam Search
    beam = StepBeamSearchEngine(gen, scorer, beam_width=2, expand_k=2, max_depth=4, token_budget=500)
    r_beam = beam.solve("p1", prob)
    assert r_beam.extracted_answer in {"\\frac{1}{2}", "0.5"}, r_beam
    assert any(n["pruned"] for n in r_beam.nodes), "Expected some pruned nodes in Beam Search"
    print(f"[PASS] Beam -> ans={r_beam.extracted_answer!r} nodes={len(r_beam.nodes)} toks={r_beam.total_completion_tokens}")

    # 3. Best-First / A* Search
    astar = BestFirstAStarEngine(gen, scorer, expand_k=2, max_expansions=4, token_budget=500)
    r_astar = astar.solve("p1", prob)
    assert r_astar.extracted_answer in {"\\frac{1}{2}", "0.5"}, r_astar
    assert any(n["f_score"] > 0 for n in r_astar.nodes), "Expected non-zero f(s) scores"
    print(f"[PASS] Best-First A* -> ans={r_astar.extracted_answer!r} nodes={len(r_astar.nodes)} toks={r_astar.total_completion_tokens}")

    # 4. MCTS (PUCT)
    mcts = MCTSEngine(gen, scorer, num_simulations=4, expand_k=2, max_depth=4, token_budget=500)
    r_mcts = mcts.solve("p1", prob)
    assert r_mcts.extracted_answer in {"\\frac{1}{2}", "0.5"}, r_mcts
    assert r_mcts.metadata["root_visits"] >= 2, r_mcts.metadata
    # Ensure full tree is cleanly JSON serializable
    json.dumps(r_mcts.nodes)
    print(f"[PASS] MCTS -> ans={r_mcts.extracted_answer!r} nodes={len(r_mcts.nodes)} root_visits={r_mcts.metadata['root_visits']}")

    # 5. Adaptive Router (System-1 fast path vs System-2 escalation)
    router_fast = AdaptiveComputeRouter(MockStepGenerator(fail_s1=False), scorer, mcts, confidence_threshold=0.75)
    r_fast = router_fast.solve("p1", prob)
    assert r_fast.metadata["routed_to"] == "system1", r_fast.metadata
    assert r_fast.total_completion_tokens == 30

    router_esc = AdaptiveComputeRouter(MockStepGenerator(fail_s1=True), scorer, mcts, confidence_threshold=0.75)
    r_esc = router_esc.solve("p1", prob)
    assert r_esc.metadata["routed_to"] == "system2", r_esc.metadata
    assert r_esc.extracted_answer in {"\\frac{1}{2}", "0.5"}, r_esc
    print(f"[PASS] Adaptive Router -> fast={r_fast.metadata['routed_to']} ({r_fast.total_completion_tokens} tok) | hard={r_esc.metadata['routed_to']} ({r_esc.total_completion_tokens} tok)")

    # 6. Lockstep Multi-Tree Batched Engines
    from tts_edge.search.batch_engines import (
        solve_batch_astar,
        solve_batch_beam,
        solve_batch_majority,
        solve_batch_mcts,
    )
    batch = [{"id": "p1", "problem": prob}, {"id": "p2", "problem": prob}]
    for fn, name in (
        (solve_batch_majority, "batch_majority"),
        (solve_batch_beam, "batch_beam"),
        (solve_batch_astar, "batch_astar"),
        (solve_batch_mcts, "batch_mcts"),
    ):
        res_list = fn(gen, scorer, batch)
        assert len(res_list) == 2 and all(r.extracted_answer in {"\\frac{1}{2}", "0.5"} for r in res_list), res_list
        print(f"[PASS] {name} (2 problems lockstep) -> ans={[r.extracted_answer for r in res_list]}")


if __name__ == "__main__":
    main()
