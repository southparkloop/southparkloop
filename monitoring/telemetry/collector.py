"""
Prometheus metrics collection and telemetry.

Collects:
- Hands per second
- Profit metrics
- API credit usage
- Model latency
- Memory usage
- Training loss
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np


@dataclass
class PerformanceMetrics:
    """Performance-related metrics."""

    hands_per_second: float
    hands_total: int
    profit_bb: float
    profit_bb_per_100: float
    win_rate: float
    roi_percentage: float
    variance: float
    timestamps: list[float] = field(default_factory=list)
    profits: list[float] = field(default_factory=list)


@dataclass
class SystemMetrics:
    """System-level metrics."""

    memory_usage_mb: float
    cpu_percent: float
    gpu_percent: Optional[float]
    api_credits_used: float
    api_credits_remaining: float
    model_latency_ms: float
    api_calls_per_minute: float
    error_rate: float
    uptime_seconds: int


@dataclass
class TrainingMetrics:
    """Model training metrics."""

    loss: float
    validation_loss: float
    learning_rate: float
    epoch: int
    batch_size: int
    loss_history: list[float] = field(default_factory=list)
    convergence_score: float = 0.0


class MetricsCollector:
    """
    Comprehensive metrics collection for Prometheus integration.

    Asynchronously collects performance, system, and training metrics
    with automatic aggregation and export capabilities.
    """

    def __init__(self, collection_interval: float = 5.0) -> None:
        """
        Initialize metrics collector.

        Args:
            collection_interval: Seconds between collections
        """
        self.collection_interval = collection_interval
        self.start_time = time.time()

        self.performance_metrics: Optional[PerformanceMetrics] = None
        self.system_metrics: Optional[SystemMetrics] = None
        self.training_metrics: Optional[TrainingMetrics] = None

        self.metrics_history: dict[str, list] = {
            "hands_per_second": [],
            "profit_bb_per_100": [],
            "model_latency": [],
            "memory_usage": [],
        }

        self.is_collecting = False
        self.collection_task: Optional[asyncio.Task] = None

    async def start_collection(self) -> None:
        """Start asynchronous metrics collection."""
        self.is_collecting = True
        self.collection_task = asyncio.create_task(self._collect_loop())

    async def stop_collection(self) -> None:
        """Stop metrics collection."""
        self.is_collecting = False
        if self.collection_task:
            self.collection_task.cancel()
            try:
                await self.collection_task
            except asyncio.CancelledError:
                pass

    def record_hand(
        self,
        profit_bb: float,
        duration_ms: float,
    ) -> None:
        """
        Record metrics for single hand.

        Args:
            profit_bb: Profit from hand in big blinds
            duration_ms: Duration of hand in milliseconds
        """
        if self.performance_metrics is None:
            self.performance_metrics = PerformanceMetrics(
                hands_per_second=0.0,
                hands_total=0,
                profit_bb=0.0,
                profit_bb_per_100=0.0,
                win_rate=0.0,
                roi_percentage=0.0,
                variance=0.0,
            )

        metrics = self.performance_metrics
        metrics.hands_total += 1
        metrics.profit_bb += profit_bb
        metrics.timestamps.append(time.time())
        metrics.profits.append(profit_bb)

        # Calculate running metrics
        if len(metrics.timestamps) > 1:
            elapsed = metrics.timestamps[-1] - metrics.timestamps[0]
            metrics.hands_per_second = metrics.hands_total / (elapsed + 1e-6)

        if metrics.hands_total >= 100:
            metrics.profit_bb_per_100 = (metrics.profit_bb / metrics.hands_total) * 100

        metrics.variance = float(np.var(metrics.profits)) if len(metrics.profits) > 1 else 0.0
        metrics.win_rate = sum(1 for p in metrics.profits if p > 0) / len(metrics.profits)

    def record_system_metrics(
        self,
        memory_mb: float,
        cpu_percent: float,
        api_credits_remaining: float,
        api_credits_used: float,
        model_latency_ms: float,
        gpu_percent: Optional[float] = None,
        api_calls_per_minute: float = 0.0,
        error_rate: float = 0.0,
    ) -> None:
        """
        Record system-level metrics.

        Args:
            memory_mb: Memory usage in MB
            cpu_percent: CPU usage percentage
            api_credits_remaining: Remaining API credits
            api_credits_used: Total API credits used
            model_latency_ms: Model inference latency
            gpu_percent: GPU usage percentage
            api_calls_per_minute: API call rate
            error_rate: Error rate (0-1)
        """
        uptime = int(time.time() - self.start_time)

        self.system_metrics = SystemMetrics(
            memory_usage_mb=memory_mb,
            cpu_percent=cpu_percent,
            gpu_percent=gpu_percent,
            api_credits_used=api_credits_used,
            api_credits_remaining=api_credits_remaining,
            model_latency_ms=model_latency_ms,
            api_calls_per_minute=api_calls_per_minute,
            error_rate=error_rate,
            uptime_seconds=uptime,
        )

        # Track history
        self.metrics_history["memory_usage"].append(memory_mb)
        self.metrics_history["model_latency"].append(model_latency_ms)

    def record_training_metrics(
        self,
        loss: float,
        validation_loss: float,
        learning_rate: float,
        epoch: int,
        batch_size: int,
    ) -> None:
        """
        Record training progress metrics.

        Args:
            loss: Training loss
            validation_loss: Validation loss
            learning_rate: Current learning rate
            epoch: Current epoch
            batch_size: Batch size
        """
        if self.training_metrics is None:
            self.training_metrics = TrainingMetrics(
                loss=loss,
                validation_loss=validation_loss,
                learning_rate=learning_rate,
                epoch=epoch,
                batch_size=batch_size,
            )
        else:
            self.training_metrics.loss = loss
            self.training_metrics.validation_loss = validation_loss
            self.training_metrics.learning_rate = learning_rate
            self.training_metrics.epoch = epoch

        self.training_metrics.loss_history.append(loss)
        self._compute_convergence()

    def get_prometheus_metrics(self) -> str:
        """
        Generate Prometheus-formatted metrics.

        Returns:
            Prometheus text format metrics
        """
        lines = [
            "# HELP lisaloop_hands_total Total hands processed",
            "# TYPE lisaloop_hands_total counter",
        ]

        if self.performance_metrics:
            lines.append(f"lisaloop_hands_total {self.performance_metrics.hands_total}")
            lines.append(f"lisaloop_hands_per_second {self.performance_metrics.hands_per_second:.2f}")
            lines.append(f"lisaloop_profit_bb {self.performance_metrics.profit_bb:.2f}")
            lines.append(f"lisaloop_profit_bb_per_100 {self.performance_metrics.profit_bb_per_100:.2f}")
            lines.append(f"lisaloop_win_rate {self.performance_metrics.win_rate:.2f}")
            lines.append(f"lisaloop_variance {self.performance_metrics.variance:.2f}")

        if self.system_metrics:
            lines.append(f"lisaloop_memory_mb {self.system_metrics.memory_usage_mb:.2f}")
            lines.append(f"lisaloop_cpu_percent {self.system_metrics.cpu_percent:.2f}")
            if self.system_metrics.gpu_percent is not None:
                lines.append(f"lisaloop_gpu_percent {self.system_metrics.gpu_percent:.2f}")
            lines.append(f"lisaloop_api_credits_remaining {self.system_metrics.api_credits_remaining:.2f}")
            lines.append(f"lisaloop_api_credits_used {self.system_metrics.api_credits_used:.2f}")
            lines.append(f"lisaloop_model_latency_ms {self.system_metrics.model_latency_ms:.2f}")
            lines.append(f"lisaloop_api_calls_per_minute {self.system_metrics.api_calls_per_minute:.2f}")
            lines.append(f"lisaloop_error_rate {self.system_metrics.error_rate:.4f}")
            lines.append(f"lisaloop_uptime_seconds {self.system_metrics.uptime_seconds}")

        if self.training_metrics:
            lines.append(f"lisaloop_training_loss {self.training_metrics.loss:.6f}")
            lines.append(f"lisaloop_validation_loss {self.training_metrics.validation_loss:.6f}")
            lines.append(f"lisaloop_learning_rate {self.training_metrics.learning_rate:.6f}")
            lines.append(f"lisaloop_training_epoch {self.training_metrics.epoch}")
            lines.append(f"lisaloop_convergence_score {self.training_metrics.convergence_score:.4f}")

        return "\n".join(lines)

    def get_summary_statistics(self) -> dict:
        """Get summary statistics for dashboard."""
        summary = {
            "uptime_seconds": int(time.time() - self.start_time),
            "performance": None,
            "system": None,
            "training": None,
        }

        if self.performance_metrics:
            summary["performance"] = {
                "hands_total": self.performance_metrics.hands_total,
                "hands_per_second": round(self.performance_metrics.hands_per_second, 2),
                "profit_bb": round(self.performance_metrics.profit_bb, 2),
                "profit_bb_per_100": round(self.performance_metrics.profit_bb_per_100, 2),
                "win_rate": round(self.performance_metrics.win_rate, 4),
                "variance": round(self.performance_metrics.variance, 2),
            }

        if self.system_metrics:
            summary["system"] = {
                "memory_mb": round(self.system_metrics.memory_usage_mb, 2),
                "cpu_percent": round(self.system_metrics.cpu_percent, 2),
                "gpu_percent": round(self.system_metrics.gpu_percent, 2) if self.system_metrics.gpu_percent else None,
                "api_credits_remaining": round(self.system_metrics.api_credits_remaining, 2),
                "model_latency_ms": round(self.system_metrics.model_latency_ms, 2),
                "error_rate": round(self.system_metrics.error_rate, 6),
            }

        if self.training_metrics:
            summary["training"] = {
                "loss": round(self.training_metrics.loss, 6),
                "validation_loss": round(self.training_metrics.validation_loss, 6),
                "epoch": self.training_metrics.epoch,
                "convergence_score": round(self.training_metrics.convergence_score, 4),
            }

        return summary

    def _compute_convergence(self) -> None:
        """Compute training convergence score."""
        if self.training_metrics is None or len(self.training_metrics.loss_history) < 2:
            return

        history = self.training_metrics.loss_history[-20:]  # Last 20 values
        if len(history) < 2:
            return

        loss_change = history[0] - history[-1]
        std_dev = float(np.std(history))

        if std_dev > 0:
            convergence = 1.0 / (1.0 + std_dev)
        else:
            convergence = 1.0

        self.training_metrics.convergence_score = min(1.0, max(0.0, convergence))

    async def _collect_loop(self) -> None:
        """Background collection loop."""
        while self.is_collecting:
            try:
                await asyncio.sleep(self.collection_interval)
                # Placeholder for periodic collection
            except asyncio.CancelledError:
                break
            except Exception:
                pass
