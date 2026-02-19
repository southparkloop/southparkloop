"""
Search module: MCTS and strategy computation for casino games.

MCTS drives real-time decision making during live Stake blackjack sessions.
UCB constant C=1.414, 60 simulations per hand decision.
Deep CFR and subgame solving provide offline strategy refinement.
"""

from lisaloop.core.search.abstraction import (
    ActionAbstraction,
    CardBucketing,
    HandBucket,
    HandFeatureExtractor,
)
from lisaloop.core.search.deep_cfr import (
    AdvantageMemory,
    AdvantageNetwork,
    DeepCFRSolver,
    StrategyNetwork,
)
from lisaloop.core.search.mccfr import (
    MCCFRSolver,
    RegretStats,
)
from lisaloop.core.search.subgame_solver import (
    DepthLimitedSearch,
    GadgetGame,
    SubgameSolution,
    SubgameSolver,
)

__all__ = [
    "ActionAbstraction",
    "AdvantageMemory",
    "AdvantageNetwork",
    "CardBucketing",
    "DeepCFRSolver",
    "DepthLimitedSearch",
    "GadgetGame",
    "HandBucket",
    "HandFeatureExtractor",
    "MCCFRSolver",
    "RegretStats",
    "StrategyNetwork",
    "SubgameSolution",
    "SubgameSolver",
]
