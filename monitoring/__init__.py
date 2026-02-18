"""
Monitoring module for South Park Casino agents.

Provides telemetry, alerting, and real-time dashboard
for agent performance and health monitoring.
"""

__version__ = "1.0.0"
__author__ = "lisaloop team"

from . import alerts, dashboard, telemetry

__all__ = ["telemetry", "alerts", "dashboard"]
