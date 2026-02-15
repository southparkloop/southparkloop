"""Curriculum learning module for progressive training.

Provides adaptive difficulty scheduling with stake escalation, opponent
level progression, and game complexity control.
"""

from lisaloop.training.curriculum.scheduler import CurriculumScheduler, CurriculumStage

__all__ = [
    "CurriculumScheduler",
    "CurriculumStage",
]
