"""Core abstractions for classical tree search over LLM reasoning steps."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Protocol

from tts_edge.eval.math_verifier import extract_last_boxed, verify_math_response


@dataclass
class StepCandidate:
    """Single candidate reasoning step produced by a step generator."""

    text: str
    num_tokens: int
    mean_logprob: float
    is_terminal: bool
    truncated: bool = False


@dataclass
class SearchNode:
    """Tree node representing a partial or terminal reasoning trajectory."""

    node_id: int
    parent_id: int | None
    depth: int
    step_text: str
    full_text: str
    step_tokens: int
    cum_tokens: int
    mean_logprob: float
    prior: float = 1.0
    value_score: float = 0.5  # Heuristic / PRM score h(s) in [0, 1]
    g_cost: float = 0.0  # Path cost g(s) for A* / Best-First
    f_score: float = 0.0  # Priority f(s) = g(s) + lambda * (1 - h(s))
    visits: int = 0
    value_sum: float = 0.0
    is_terminal: bool = False
    pruned: bool = False
    extracted_answer: str = ""
    children_ids: list[int] = field(default_factory=list)

    @property
    def q_value(self) -> float:
        return self.value_sum / self.visits if self.visits > 0 else self.value_score

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "parent_id": self.parent_id,
            "depth": self.depth,
            "step_text": self.step_text,
            "step_tokens": self.step_tokens,
            "cum_tokens": self.cum_tokens,
            "mean_logprob": round(self.mean_logprob, 4),
            "prior": round(self.prior, 4),
            "value_score": round(self.value_score, 4),
            "g_cost": round(self.g_cost, 4),
            "f_score": round(self.f_score, 4),
            "visits": self.visits,
            "q_value": round(self.q_value, 4),
            "is_terminal": self.is_terminal,
            "pruned": self.pruned,
            "extracted_answer": self.extracted_answer,
            "children_ids": list(self.children_ids),
        }


@dataclass
class SearchResult:
    """Unified output of any test-time scaling / classical search algorithm."""

    algorithm: str
    problem_id: str
    final_response: str
    extracted_answer: str
    total_completion_tokens: int
    num_model_calls: int
    num_nodes_expanded: int
    wall_time_s: float
    selected_node_id: int | None
    nodes: list[dict[str, Any]]
    metadata: dict[str, Any] = field(default_factory=dict)


class StepGeneratorProtocol(Protocol):
    """Protocol implemented by HF/Colab/Mock generators for step & full rollouts."""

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
        ...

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
        ...


class StepScorer(ABC):
    """Pluggable heuristic / Process Reward Model interface h(s) -> [0, 1]."""

    @abstractmethod
    def score_batch(
        self,
        problem: str,
        trajectories: list[str],
        mean_logprobs: list[float] | None = None,
    ) -> list[float]:
        """Return scalar scores in [0, 1] estimating probability of reaching a correct answer."""


class LogProbHeuristicScorer(StepScorer):
    """Intrinsic model confidence heuristic mapping step mean log-prob smoothly to (0, 1)."""

    def __init__(self, temp: float = 0.5, boxed_bonus: float = 0.08) -> None:
        self.temp = temp
        self.boxed_bonus = boxed_bonus

    def score_batch(
        self,
        problem: str,
        trajectories: list[str],
        mean_logprobs: list[float] | None = None,
    ) -> list[float]:
        lps = mean_logprobs if mean_logprobs is not None else [-0.5] * len(trajectories)
        scores: list[float] = []
        for traj, lp in zip(trajectories, lps):
            # exp(lp) is geometric mean token probability in (0, 1]
            base = math.exp(max(min(lp, 0.0), -10.0) / max(self.temp, 1e-6))
            # Mild calibration into (0.05, 0.98)
            val = 0.05 + 0.90 * base
            if extract_last_boxed(traj) is not None:
                val = min(0.99, val + self.boxed_bonus)
            scores.append(round(float(val), 4))
        return scores


def aggregate_weighted_vote(
    candidates: list[tuple[str, float, int]],
) -> tuple[str, int, dict[str, float]]:
    """Cluster equivalent math answers symbolically and pick the highest weighted cluster.

    Args:
        candidates: list of (full_response, weight, node_id)
    Returns:
        (best_answer_str, representative_node_id, cluster_weight_map)
    """
    clusters: list[dict[str, Any]] = []
    for resp, weight, nid in candidates:
        ver = verify_math_response(resp, "__dummy__")
        ans = ver.extracted_answer.strip()
        if not ans:
            continue
        matched_cluster = None
        for cl in clusters:
            if verify_math_response(f"\\boxed{{{ans}}}", cl["canonical"]).is_correct:
                matched_cluster = cl
                break
        if matched_cluster is None:
            clusters.append(
                {
                    "canonical": ans,
                    "weight": float(weight),
                    "best_weight": float(weight),
                    "best_node_id": nid,
                    "count": 1,
                }
            )
        else:
            matched_cluster["weight"] += float(weight)
            matched_cluster["count"] += 1
            if weight > matched_cluster["best_weight"]:
                matched_cluster["best_weight"] = float(weight)
                matched_cluster["best_node_id"] = nid

    if not clusters:
        # Fall back to highest-weight candidate even if no answer could be extracted
        if candidates:
            best = max(candidates, key=lambda x: x[1])
            return "", best[2], {}
        return "", -1, {}

    clusters.sort(key=lambda c: (c["weight"], c["count"]), reverse=True)
    winner = clusters[0]
    weight_map = {c["canonical"]: round(c["weight"], 4) for c in clusters}
    return winner["canonical"], winner["best_node_id"], weight_map


class SearchEngine(ABC):
    """Abstract base class for all test-time search algorithms."""

    name: str = "base"

    @abstractmethod
    def solve(self, problem_id: str, problem: str) -> SearchResult:
        """Solve a single math problem and return full structured search trace."""
