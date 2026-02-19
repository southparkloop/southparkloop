"""
utils/timing.py: Performance timing and profiling.

Provides decorators for function timing, context managers for code profiling,
and latency tracking.
"""

from __future__ import annotations

import asyncio
import functools
import time
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Optional, TypeVar

from lisaloop.utils.logging import get_logger

logger = get_logger(__name__)

T = TypeVar("T")


@dataclass
class TimingContext:
    """Timing information for code block."""
    name: str
    start_time: float
    end_time: Optional[float] = None
    elapsed_ms: float = 0.0
    
    def finish(self) -> None:
        """Record end time."""
        self.end_time = time.time()
        self.elapsed_ms = (self.end_time - self.start_time) * 1000


@contextmanager
def timing_context(name: str, log_level: str = "debug") -> Any:
    """Context manager for timing code blocks."""
    context = TimingContext(name=name, start_time=time.time())
    
    try:
        yield context
    finally:
        context.finish()
        
        log_fn = getattr(logger, log_level.lower(), logger.debug)
        log_fn(
            "timing",
            operation=name,
            elapsed_ms=context.elapsed_ms,
        )


@asynccontextmanager
async def async_timing_context(name: str, log_level: str = "debug") -> Any:
    """Async context manager for timing async code blocks."""
    context = TimingContext(name=name, start_time=time.time())
    
    try:
        yield context
    finally:
        context.finish()
        
        log_fn = getattr(logger, log_level.lower(), logger.debug)
        log_fn(
            "async_timing",
            operation=name,
            elapsed_ms=context.elapsed_ms,
        )


def timing_decorator(
    name: Optional[str] = None,
    log_level: str = "debug",
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """Decorator to time function execution."""
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        func_name = name or func.__name__
        
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> T:
            with timing_context(func_name, log_level=log_level):
                return func(*args, **kwargs)
        
        return wrapper
    
    return decorator


def async_timing_decorator(
    name: Optional[str] = None,
    log_level: str = "debug",
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator to time async function execution."""
    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        func_name = name or func.__name__
        
        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            async with async_timing_context(func_name, log_level=log_level):
                return await func(*args, **kwargs)
        
        return wrapper
    
    return decorator


class LatencyTracker:
    """Track latencies for operations."""
    
    def __init__(self, name: str, max_samples: int = 1000) -> None:
        """Initialize latency tracker."""
        self.name = name
        self.max_samples = max_samples
        self._samples: list[float] = []
    
    def record(self, latency_ms: float) -> None:
        """Record a latency measurement."""
        self._samples.append(latency_ms)
        
        # Keep only recent samples
        if len(self._samples) > self.max_samples:
            self._samples = self._samples[-self.max_samples:]
    
    def get_percentile(self, percentile: float) -> float:
        """Get latency at percentile."""
        if not self._samples:
            return 0.0
        
        sorted_samples = sorted(self._samples)
        idx = int(len(sorted_samples) * percentile / 100.0)
        idx = min(idx, len(sorted_samples) - 1)
        
        return sorted_samples[idx]
    
    def get_stats(self) -> dict[str, float]:
        """Get latency statistics."""
        if not self._samples:
            return {
                "count": 0,
                "min": 0.0,
                "max": 0.0,
                "mean": 0.0,
                "p50": 0.0,
                "p95": 0.0,
                "p99": 0.0,
            }
        
        import statistics
        
        return {
            "count": len(self._samples),
            "min": min(self._samples),
            "max": max(self._samples),
            "mean": statistics.mean(self._samples),
            "p50": self.get_percentile(50),
            "p95": self.get_percentile(95),
            "p99": self.get_percentile(99),
        }


class ProfilingContext:
    """Context for profiling code execution."""
    
    def __init__(self) -> None:
        """Initialize profiling context."""
        self._timings: dict[str, list[float]] = {}
    
    def record_timing(self, name: str, elapsed_ms: float) -> None:
        """Record a timing measurement."""
        if name not in self._timings:
            self._timings[name] = []
        
        self._timings[name].append(elapsed_ms)
    
    def get_report(self) -> dict[str, dict[str, float]]:
        """Get profiling report."""
        import statistics
        
        report = {}
        for name, timings in self._timings.items():
            if timings:
                report[name] = {
                    "calls": len(timings),
                    "total_ms": sum(timings),
                    "mean_ms": statistics.mean(timings),
                    "min_ms": min(timings),
                    "max_ms": max(timings),
                }
        
        return report
