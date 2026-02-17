"""Leak detection module for identifying strategic errors."""

from .detector import (
    LeakDetector,
    LeakReport,
    StrategicLeak,
)

__all__ = ["LeakDetector", "LeakReport", "StrategicLeak"]
