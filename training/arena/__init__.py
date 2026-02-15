"""Arena evaluation module for model comparison and ranking.

Provides match-based evaluation with ELO rating system, statistical significance
testing, and head-to-head tournament play.
"""

from lisaloop.training.arena.evaluator import ArenaEvaluator, EloRatingSystem

__all__ = [
    "ArenaEvaluator",
    "EloRatingSystem",
]
