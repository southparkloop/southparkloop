"""Training pipeline for South Park Casino agents.

Orchestrates the full training loop for all four agents (Stan, Kyle, Kenny, Cartman):
- Synthetic round generation via Arctic-AWM-4B world model
- Experience replay with prioritized sampling
- Policy and value head optimization
- Arena evaluation (champion vs challenger, 500 rounds)
- Progressive curriculum: stakes escalation over time
- Distributed training coordination across agent workers

Typical usage:
    >>> from lisaloop.training import Orchestrator
    >>> orchestrator = Orchestrator(config)
    >>> orchestrator.run(max_iterations=1000)
"""

from lisaloop.training.orchestrator import Orchestrator, TrainingState, CheckpointManager

__all__ = [
    "Orchestrator",
    "TrainingState",
    "CheckpointManager",
]

__version__ = "0.2.0"
