"""
Strategic leak detection engine.

Identifies deviations from GTO strategy by analyzing:
- C-bet frequencies by position and board texture
- Positional decision patterns
- Range construction errors
- Frequencies vs. optimal play
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np


class LeakSeverity(Enum):
    """Leak severity levels."""

    MINOR = "minor"
    MODERATE = "moderate"
    CRITICAL = "critical"


class StreetType(Enum):
    """Poker streets."""

    PREFLOP = "preflop"
    FLOP = "flop"
    TURN = "turn"
    RIVER = "river"


@dataclass(frozen=True)
class StrategicLeak:
    """Represents a single strategic leak."""

    leak_id: str
    street: StreetType
    position: str
    action: str
    detected_frequency: float
    optimal_frequency: float
    deviation_magnitude: float
    severity: LeakSeverity
    affected_hands: set[str]
    estimated_bb_loss: float
    confidence: float
    exploitation_method: str

    def explain(self) -> str:
        """Get human-readable explanation of leak."""
        direction = (
            "too frequently"
            if self.detected_frequency > self.optimal_frequency
            else "too infrequently"
        )
        return (
            f"{self.action.upper()} {direction} on {self.street.value} "
            f"from {self.position} ({self.detected_frequency:.1%} vs {self.optimal_frequency:.1%}). "
            f"Loss: ~{self.estimated_bb_loss:.2f} BB/100"
        )


@dataclass(frozen=True)
class LeakReport:
    """Complete leak analysis report."""

    total_leaks_found: int
    critical_leaks: int
    moderate_leaks: int
    minor_leaks: int
    estimated_total_loss_bb100: float
    prioritized_leaks: list[StrategicLeak]
    confidence_level: float
    analysis_hands: int


class LeakDetector:
    """
    Detects strategic leaks by comparing to GTO benchmarks.

    Analyzes decision frequencies and identifies
    exploitable deviations from equilibrium play.
    """

    # GTO benchmarks by position and street
    GTO_BENCHMARKS = {
        "preflop": {
            "UTG": {"raise": 0.06, "fold": 0.90, "call": 0.04},
            "CO": {"raise": 0.12, "fold": 0.80, "call": 0.08},
            "BTN": {"raise": 0.20, "fold": 0.65, "call": 0.15},
            "SB": {"raise": 0.25, "fold": 0.55, "call": 0.20},
            "BB": {"raise": 0.00, "fold": 0.20, "call": 0.80},
        },
        "flop": {
            "IP": {"cbet": 0.65, "check": 0.35},
            "OOP": {"check": 0.70, "bet": 0.30},
        },
        "turn": {
            "IP": {"cbet": 0.50, "check": 0.50},
            "OOP": {"check": 0.80, "bet": 0.20},
        },
        "river": {
            "IP": {"bet": 0.40, "check": 0.60},
            "OOP": {"check": 0.75, "bet": 0.25},
        },
    }

    LEAK_SEVERITY_THRESHOLDS = {
        LeakSeverity.CRITICAL: 0.20,
        LeakSeverity.MODERATE: 0.12,
        LeakSeverity.MINOR: 0.06,
    }

    def __init__(self, confidence_threshold: float = 0.95) -> None:
        """
        Initialize leak detector.

        Args:
            confidence_threshold: Minimum confidence for detection
        """
        self.confidence_threshold = confidence_threshold

    def detect_leaks(
        self,
        action_history: list[dict],
        gto_strategy: Optional[dict] = None,
    ) -> LeakReport:
        """
        Analyze action history to detect leaks.

        Args:
            action_history: List of actions taken
            gto_strategy: Optional custom GTO strategy

        Returns:
            Leak report with identified issues
        """
        if not action_history:
            return LeakReport(
                total_leaks_found=0,
                critical_leaks=0,
                moderate_leaks=0,
                minor_leaks=0,
                estimated_total_loss_bb100=0.0,
                prioritized_leaks=[],
                confidence_level=0.0,
                analysis_hands=0,
            )

        gto_benchmarks = gto_strategy or self.GTO_BENCHMARKS

        # Analyze by position and street
        action_frequencies = self._compute_frequencies(action_history)

        # Detect deviations
        leaks = self._find_deviations(action_frequencies, gto_benchmarks)

        # Prioritize by severity
        leaks = sorted(leaks, key=lambda x: (-x.severity.value.count("c"), -x.estimated_bb_loss))

        # Aggregate by severity
        critical = [l for l in leaks if l.severity == LeakSeverity.CRITICAL]
        moderate = [l for l in leaks if l.severity == LeakSeverity.MODERATE]
        minor = [l for l in leaks if l.severity == LeakSeverity.MINOR]

        total_loss = sum(l.estimated_bb_loss for l in leaks)

        return LeakReport(
            total_leaks_found=len(leaks),
            critical_leaks=len(critical),
            moderate_leaks=len(moderate),
            minor_leaks=len(minor),
            estimated_total_loss_bb100=total_loss,
            prioritized_leaks=leaks[:10],  # Top 10 leaks
            confidence_level=np.mean([l.confidence for l in leaks]) if leaks else 0.0,
            analysis_hands=len(action_history),
        )

    def analyze_cbet_frequency(
        self,
        cbet_actions: list[dict],
        position: str,
        board_texture: str,
    ) -> dict[str, float]:
        """
        Analyze c-bet frequency by position and board texture.

        Args:
            cbet_actions: List of flop c-bet actions
            position: Position (IP or OOP)
            board_texture: Board texture description

        Returns:
            Frequency analysis with deviations
        """
        total_cbets = sum(1 for a in cbet_actions if a.get("action") == "bet")
        total_opportunities = len(cbet_actions)

        if total_opportunities == 0:
            return {"frequency": 0.0, "optimal": 0.65, "deviation": 0.65}

        actual_frequency = total_cbets / total_opportunities
        optimal_frequency = self.GTO_BENCHMARKS.get("flop", {}).get(position, {}).get("cbet", 0.65)

        return {
            "frequency": actual_frequency,
            "optimal": optimal_frequency,
            "deviation": abs(actual_frequency - optimal_frequency),
            "sample_size": total_opportunities,
            "texture": board_texture,
        }

    def detect_positional_leaks(
        self,
        position_data: dict[str, list[dict]],
    ) -> dict[str, list[StrategicLeak]]:
        """
        Detect leaks specific to each position.

        Args:
            position_data: Action data grouped by position

        Returns:
            Leaks grouped by position
        """
        leaks_by_position: dict[str, list[StrategicLeak]] = {}

        for position, actions in position_data.items():
            if not actions:
                continue

            position_leaks = []
            frequencies = self._compute_position_frequencies(actions)

            for street, freq_data in frequencies.items():
                for action_type, actual_freq in freq_data.items():
                    optimal_freq = self.GTO_BENCHMARKS.get(
                        street, {}
                    ).get(position, {}).get(action_type, 0.0)

                    deviation = abs(actual_freq - optimal_freq)

                    if deviation > 0.06:  # Minimum detectable deviation
                        severity = self._classify_severity(deviation)

                        leak = StrategicLeak(
                            leak_id=f"{position}_{street}_{action_type}",
                            street=StreetType(street),
                            position=position,
                            action=action_type,
                            detected_frequency=actual_freq,
                            optimal_frequency=optimal_freq,
                            deviation_magnitude=deviation,
                            severity=severity,
                            affected_hands=set(),
                            estimated_bb_loss=self._estimate_bb_loss(
                                deviation, action_type
                            ),
                            confidence=self._compute_confidence(len(actions)),
                            exploitation_method=self._suggest_exploitation(
                                action_type, actual_freq > optimal_freq
                            ),
                        )
                        position_leaks.append(leak)

            leaks_by_position[position] = position_leaks

        return leaks_by_position

    def _compute_frequencies(self, action_history: list[dict]) -> dict:
        """Compute action frequencies from history."""
        frequencies = {}
        for position in ["UTG", "CO", "BTN", "SB", "BB"]:
            pos_actions = [a for a in action_history if a.get("position") == position]
            if pos_actions:
                frequencies[position] = self._compute_position_frequencies(pos_actions)

        return frequencies

    def _compute_position_frequencies(self, actions: list[dict]) -> dict:
        """Compute frequencies for specific position."""
        frequencies = {}
        for street in ["preflop", "flop", "turn", "river"]:
            street_actions = [a for a in actions if a.get("street") == street]
            if not street_actions:
                continue

            action_counts: dict[str, int] = {}
            for action in street_actions:
                action_type = action.get("action", "unknown")
                action_counts[action_type] = action_counts.get(action_type, 0) + 1

            total = sum(action_counts.values())
            frequencies[street] = {
                action: count / total for action, count in action_counts.items()
            }

        return frequencies

    def _find_deviations(
        self,
        frequencies: dict,
        benchmarks: dict,
    ) -> list[StrategicLeak]:
        """Find deviations from GTO benchmarks."""
        leaks = []

        for position, freq_data in frequencies.items():
            if position not in benchmarks.get("preflop", {}):
                continue

            for street, actions in freq_data.items():
                for action, actual_freq in actions.items():
                    optimal_freq = benchmarks.get(street, {}).get(position, {}).get(action, 0.0)
                    deviation = abs(actual_freq - optimal_freq)

                    if deviation > 0.05:
                        leak = StrategicLeak(
                            leak_id=f"{position}_{street}_{action}",
                            street=StreetType(street),
                            position=position,
                            action=action,
                            detected_frequency=actual_freq,
                            optimal_frequency=optimal_freq,
                            deviation_magnitude=deviation,
                            severity=self._classify_severity(deviation),
                            affected_hands=set(),
                            estimated_bb_loss=self._estimate_bb_loss(deviation, action),
                            confidence=min(0.95, 0.5 + deviation),
                            exploitation_method=self._suggest_exploitation(
                                action, actual_freq > optimal_freq
                            ),
                        )
                        leaks.append(leak)

        return leaks

    def _classify_severity(self, deviation: float) -> LeakSeverity:
        """Classify leak severity by deviation magnitude."""
        if deviation >= self.LEAK_SEVERITY_THRESHOLDS[LeakSeverity.CRITICAL]:
            return LeakSeverity.CRITICAL
        elif deviation >= self.LEAK_SEVERITY_THRESHOLDS[LeakSeverity.MODERATE]:
            return LeakSeverity.MODERATE
        return LeakSeverity.MINOR

    def _estimate_bb_loss(self, deviation: float, action: str) -> float:
        """Estimate BB/100 loss from deviation."""
        action_weights = {
            "fold": 2.0,
            "check": 1.5,
            "call": 1.8,
            "bet": 2.5,
            "raise": 3.0,
            "cbet": 2.8,
        }
        weight = action_weights.get(action, 1.0)
        return deviation * weight * 5.0

    def _compute_confidence(self, sample_size: int) -> float:
        """Compute confidence based on sample size."""
        return min(1.0, sample_size / 1000.0)

    def _suggest_exploitation(self, action: str, is_overplayed: bool) -> str:
        """Suggest how to exploit the leak."""
        if action == "cbet" and is_overplayed:
            return "Apply constant pressure and raise frequently"
        elif action == "check" and is_overplayed:
            return "Bet aggressively when checked to"
        elif action == "fold" and is_overplayed:
            return "Apply aggression and bluff more"
        return "Exploit through position and range advantage"
