"""Classical search algorithms (Majority@N, Beam, Best-First A*, MCTS) and Adaptive Router."""

from tts_edge.search.astar import BestFirstAStarEngine
from tts_edge.search.base import (
    LogProbHeuristicScorer,
    SearchEngine,
    SearchNode,
    SearchResult,
    StepCandidate,
    StepGeneratorProtocol,
    StepScorer,
    aggregate_weighted_vote,
)
from tts_edge.search.beam import StepBeamSearchEngine
from tts_edge.search.majority import MajorityVotingEngine
from tts_edge.search.mcts import MCTSEngine
from tts_edge.search.router import AdaptiveComputeRouter

__all__ = [
    "AdaptiveComputeRouter",
    "BestFirstAStarEngine",
    "LogProbHeuristicScorer",
    "MCTSEngine",
    "MajorityVotingEngine",
    "SearchEngine",
    "SearchNode",
    "SearchResult",
    "StepBeamSearchEngine",
    "StepCandidate",
    "StepGeneratorProtocol",
    "StepScorer",
    "aggregate_weighted_vote",
]
