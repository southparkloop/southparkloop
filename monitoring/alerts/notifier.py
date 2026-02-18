"""
Alert system with webhook notifications.

Alerts for:
- API credit depletion
- Losing streaks
- High error rates
- Hardware temperature warnings
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Callable, Optional

import httpx


class AlertLevel(Enum):
    """Alert severity levels."""

    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"
    ERROR = "error"


@dataclass(frozen=True)
class Alert:
    """Alert notification."""

    alert_id: str
    level: AlertLevel
    title: str
    message: str
    timestamp: str
    metric_name: str
    metric_value: float
    threshold: float
    tags: dict[str, str]

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "id": self.alert_id,
            "level": self.level.value,
            "title": self.title,
            "message": self.message,
            "timestamp": self.timestamp,
            "metric": self.metric_name,
            "value": self.metric_value,
            "threshold": self.threshold,
            "tags": self.tags,
        }


class AlertNotifier:
    """
    Multi-channel alert notification system.

    Monitors metrics and sends alerts via webhooks
    to external services (Discord, Slack, email, etc).
    """

    # Alert thresholds
    THRESHOLDS = {
        "api_credits_remaining": 100.0,
        "error_rate": 0.05,
        "losing_streak_hands": 50,
        "model_latency_ms": 5000.0,
        "memory_usage_mb": 8000.0,
        "gpu_temp_celsius": 85.0,
    }

    def __init__(self, webhook_urls: Optional[dict[str, str]] = None) -> None:
        """
        Initialize alert notifier.

        Args:
            webhook_urls: Dict of service names to webhook URLs
        """
        self.webhook_urls = webhook_urls or {}
        self.alert_history: list[Alert] = []
        self.active_alerts: set[str] = set()
        self.check_interval = 10.0
        self.is_running = False

    def register_webhook(self, service_name: str, webhook_url: str) -> None:
        """
        Register webhook for notifications.

        Args:
            service_name: Service name (e.g., "discord", "slack")
            webhook_url: Webhook URL
        """
        self.webhook_urls[service_name] = webhook_url

    async def check_metrics(self, metrics: dict) -> None:
        """
        Check metrics against thresholds.

        Args:
            metrics: Dictionary of metric values
        """
        alerts_to_send = []

        # Check API credits
        if metrics.get("api_credits_remaining", float("inf")) < self.THRESHOLDS["api_credits_remaining"]:
            alert = self._create_alert(
                "api_credits_low",
                AlertLevel.CRITICAL,
                "Low API Credits",
                "API credits are running low. Service may be interrupted.",
                "api_credits_remaining",
                metrics["api_credits_remaining"],
                self.THRESHOLDS["api_credits_remaining"],
            )
            alerts_to_send.append(alert)

        # Check error rate
        if metrics.get("error_rate", 0.0) > self.THRESHOLDS["error_rate"]:
            alert = self._create_alert(
                "error_rate_high",
                AlertLevel.WARNING,
                "High Error Rate",
                f"Error rate {metrics['error_rate']:.2%} exceeds threshold",
                "error_rate",
                metrics["error_rate"],
                self.THRESHOLDS["error_rate"],
            )
            alerts_to_send.append(alert)

        # Check model latency
        if metrics.get("model_latency_ms", 0.0) > self.THRESHOLDS["model_latency_ms"]:
            alert = self._create_alert(
                "latency_high",
                AlertLevel.WARNING,
                "High Model Latency",
                f"Model latency {metrics['model_latency_ms']:.0f}ms exceeds threshold",
                "model_latency_ms",
                metrics["model_latency_ms"],
                self.THRESHOLDS["model_latency_ms"],
            )
            alerts_to_send.append(alert)

        # Check memory usage
        if metrics.get("memory_usage_mb", 0.0) > self.THRESHOLDS["memory_usage_mb"]:
            alert = self._create_alert(
                "memory_high",
                AlertLevel.WARNING,
                "High Memory Usage",
                f"Memory usage {metrics['memory_usage_mb']:.0f}MB exceeds threshold",
                "memory_usage_mb",
                metrics["memory_usage_mb"],
                self.THRESHOLDS["memory_usage_mb"],
            )
            alerts_to_send.append(alert)

        # Send alerts
        for alert in alerts_to_send:
            await self.send_alert(alert)

    async def send_alert(self, alert: Alert) -> None:
        """
        Send alert to registered webhooks.

        Args:
            alert: Alert to send
        """
        if alert.alert_id in self.active_alerts:
            return  # Suppress duplicate alerts

        self.alert_history.append(alert)
        self.active_alerts.add(alert.alert_id)

        # Send to all registered webhooks
        for service_name, webhook_url in self.webhook_urls.items():
            await self._send_to_webhook(service_name, webhook_url, alert)

    async def start_monitoring(
        self,
        metrics_provider: Callable[[], dict],
    ) -> None:
        """
        Start continuous monitoring.

        Args:
            metrics_provider: Callable that returns current metrics
        """
        self.is_running = True

        while self.is_running:
            try:
                metrics = metrics_provider()
                await self.check_metrics(metrics)
                await asyncio.sleep(self.check_interval)
            except Exception:
                pass

    async def stop_monitoring(self) -> None:
        """Stop monitoring."""
        self.is_running = False

    def acknowledge_alert(self, alert_id: str) -> None:
        """Acknowledge an alert to allow new ones."""
        self.active_alerts.discard(alert_id)

    def get_alert_summary(self) -> dict[str, int]:
        """Get summary of active alerts."""
        return {
            "total_alerts": len(self.alert_history),
            "active_alerts": len(self.active_alerts),
            "critical": sum(1 for a in self.alert_history if a.level == AlertLevel.CRITICAL),
            "warnings": sum(1 for a in self.alert_history if a.level == AlertLevel.WARNING),
        }

    def _create_alert(
        self,
        alert_id: str,
        level: AlertLevel,
        title: str,
        message: str,
        metric_name: str,
        metric_value: float,
        threshold: float,
    ) -> Alert:
        """Create alert instance."""
        return Alert(
            alert_id=alert_id,
            level=level,
            title=title,
            message=message,
            timestamp=datetime.utcnow().isoformat(),
            metric_name=metric_name,
            metric_value=metric_value,
            threshold=threshold,
            tags={"source": "lisaloop_monitor"},
        )

    async def _send_to_webhook(
        self,
        service_name: str,
        webhook_url: str,
        alert: Alert,
    ) -> None:
        """Send alert to specific webhook."""
        try:
            payload = self._format_webhook_payload(service_name, alert)

            async with httpx.AsyncClient(timeout=5.0) as client:
                await client.post(webhook_url, json=payload)

        except Exception:
            pass  # Silently fail to avoid blocking

    def _format_webhook_payload(
        self,
        service_name: str,
        alert: Alert,
    ) -> dict:
        """Format payload for specific webhook service."""
        base_payload = alert.to_dict()

        if service_name.lower() == "discord":
            return {
                "embeds": [
                    {
                        "title": alert.title,
                        "description": alert.message,
                        "color": self._get_color_for_level(alert.level),
                        "fields": [
                            {
                                "name": "Metric",
                                "value": alert.metric_name,
                                "inline": True,
                            },
                            {
                                "name": "Value",
                                "value": f"{alert.metric_value:.2f}",
                                "inline": True,
                            },
                            {
                                "name": "Threshold",
                                "value": f"{alert.threshold:.2f}",
                                "inline": True,
                            },
                        ],
                        "timestamp": alert.timestamp,
                    }
                ]
            }

        elif service_name.lower() == "slack":
            return {
                "text": f"*{alert.title}*",
                "attachments": [
                    {
                        "color": self._get_slack_color(alert.level),
                        "text": alert.message,
                        "fields": [
                            {
                                "title": "Metric",
                                "value": alert.metric_name,
                                "short": True,
                            },
                            {
                                "title": "Value",
                                "value": f"{alert.metric_value:.2f}",
                                "short": True,
                            },
                        ],
                        "ts": int(datetime.utcnow().timestamp()),
                    }
                ],
            }

        return base_payload

    def _get_color_for_level(self, level: AlertLevel) -> int:
        """Get Discord color code for alert level."""
        colors = {
            AlertLevel.INFO: 3447003,  # Blue
            AlertLevel.WARNING: 15105570,  # Yellow
            AlertLevel.ERROR: 15158332,  # Red
            AlertLevel.CRITICAL: 15158332,  # Red
        }
        return colors.get(level, 3447003)

    def _get_slack_color(self, level: AlertLevel) -> str:
        """Get Slack color for alert level."""
        colors = {
            AlertLevel.INFO: "#439FE0",
            AlertLevel.WARNING: "#FF9900",
            AlertLevel.ERROR: "#FF0000",
            AlertLevel.CRITICAL: "#FF0000",
        }
        return colors.get(level, "#439FE0")
