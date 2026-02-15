"""Distributed training coordination module using Ray.

Provides orchestration for distributed self-play, training, and evaluation
across multiple machines with fault tolerance and load balancing.
"""

from lisaloop.training.distributed.coordinator import DistributedTrainingCoordinator

__all__ = [
    "DistributedTrainingCoordinator",
]
