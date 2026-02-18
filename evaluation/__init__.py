"""
Evaluation module for South Park Casino agents.

Provides comprehensive evaluation capabilities including:
- Poker-specific metrics (BB/100, VPIP, PFR, etc.)
- Baseline agent benchmarking
- Exploitability analysis
- Nash distance estimation
"""

__version__ = "1.0.0"
__author__ = "lisaloop team"

from . import benchmarks, exploitability, metrics

__all__ = ["metrics", "benchmarks", "exploitability"]
