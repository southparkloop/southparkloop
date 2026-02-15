"""Self-play game generation module for South Park Casino training pipeline.

Provides parallel game generation with async workers, temperature scheduling,
and exploration noise injection for robust learning.
"""

from lisaloop.training.selfplay.generator import SelfPlayGenerator, GameGenerationConfig
from lisaloop.training.selfplay.worker import SelfPlayWorker

__all__ = [
    "SelfPlayGenerator",
    "GameGenerationConfig",
    "SelfPlayWorker",
]
