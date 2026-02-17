"""
Opponent modeling and dynamic strategy adjustment.

Implements Bayesian player profiling with:
- Archetype classification (Tight, Loose, Aggressive, Passive, etc.)
- Dynamic strategy updates based on observations
- Exploit coefficient computation
- Adaptation tracking
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np


class PlayerArchetype(Enum):
    """Player archetype categories."""

    TIGHT_AGGRESSIVE = "TAG"
    TIGHT_PASSIVE = "TP"
    LOOSE_AGGRESSIVE = "LAG"
    LOOSE_PASSIVE = "LP"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class PlayerStats:
    """Player statistics snapshot."""

    vpip: float
    pfr: float
    three_bet: float
    af: float
    wtsd: float
    wsd: float
    sample_size: int


@dataclass(frozen=True)
class OpponentProfile:
    """Complete opponent model."""

    player_id: str
    archetype: PlayerArchetype
    base_stats: PlayerStats
    positional_stats: dict[str, PlayerStats]
    vulnerability_score: float  # 0-1, higher = more exploitable
    adjustment_factor: float  # How much to deviate from GTO
    confidence_level: float  # Confidence in profile
    last_updated: int  # Hand number
    adjustment_history: list[tuple[int, float]] = field(default_factory=list)
    exploitable_tendencies: dict[str, float] = field(default_factory=dict)

    def is_reliable(self, min_hands: int = 100) -> bool:
        """Check if profile has enough data."""
        return self.base_stats.sample_size >= min_hands


class OpponentProfiler:
    """
    Bayesian opponent modeling engine.

    Builds dynamic models of opponents and computes
    optimal exploitation strategies.
    """

    # Archetype definitions (VPIP/PFR)
    ARCHETYPE_RANGES = {
        PlayerArchetype.TIGHT_AGGRESSIVE: {
            "vpip": (0.08, 0.15),
            "pfr": (0.06, 0.12),
            "three_bet": (0.04, 0.08),
        },
        PlayerArchetype.TIGHT_PASSIVE: {
            "vpip": (0.08, 0.15),
            "pfr": (0.02, 0.06),
            "three_bet": (0.01, 0.03),
        },
        PlayerArchetype.LOOSE_AGGRESSIVE: {
            "vpip": (0.30, 0.50),
            "pfr": (0.15, 0.30),
            "three_bet": (0.06, 0.15),
        },
        PlayerArchetype.LOOSE_PASSIVE: {
            "vpip": (0.30, 0.50),
            "pfr": (0.05, 0.15),
            "three_bet": (0.01, 0.05),
        },
    }

    def __init__(self, initial_prior: float = 0.25) -> None:
        """
        Initialize profiler.

        Args:
            initial_prior: Initial probability for each archetype
        """
        self.initial_prior = initial_prior
        self.profiles: dict[str, OpponentProfile] = {}
        self.update_history: dict[str, list] = {}

    def observe_hand(
        self,
        player_id: str,
        action: str,
        position: str,
        street: str,
        hand_number: int,
    ) -> None:
        """
        Update opponent model with new observation.

        Args:
            player_id: Opponent identifier
            action: Action taken
            position: Table position
            street: Poker street
            hand_number: Hand number for tracking
        """
        if player_id not in self.profiles:
            self.profiles[player_id] = self._initialize_profile(player_id)
            self.update_history[player_id] = []

        self.update_history[player_id].append({
            "hand": hand_number,
            "action": action,
            "position": position,
            "street": street,
        })

    def update_profile(self, player_id: str, new_stats: PlayerStats) -> OpponentProfile:
        """
        Update player profile with computed statistics.

        Args:
            player_id: Player identifier
            new_stats: Updated player statistics

        Returns:
            Updated opponent profile
        """
        old_profile = self.profiles.get(player_id)

        # Classify archetype
        archetype = self._classify_archetype(new_stats)

        # Compute vulnerability
        vulnerability = self._compute_vulnerability(new_stats, archetype)

        # Compute adjustment factor
        adjustment = self._compute_adjustment_factor(vulnerability)

        # Update profile
        profile = OpponentProfile(
            player_id=player_id,
            archetype=archetype,
            base_stats=new_stats,
            positional_stats={},
            vulnerability_score=vulnerability,
            adjustment_factor=adjustment,
            confidence_level=min(1.0, new_stats.sample_size / 500.0),
            last_updated=new_stats.sample_size,
            adjustment_history=(
                old_profile.adjustment_history + [(new_stats.sample_size, adjustment)]
                if old_profile
                else [(new_stats.sample_size, adjustment)]
            ),
            exploitable_tendencies=self._identify_tendencies(new_stats, archetype),
        )

        self.profiles[player_id] = profile
        return profile

    def compute_exploit_coefficient(
        self,
        player_id: str,
        vs_archetype: PlayerArchetype,
    ) -> dict[str, float]:
        """
        Compute how much to exploit specific archetype.

        Args:
            player_id: Opponent identifier
            vs_archetype: Opponent archetype

        Returns:
            Exploit coefficients by action
        """
        profile = self.profiles.get(player_id)

        if not profile or not profile.is_reliable():
            return self._default_exploits()

        coefficients = {}

        # Tight players: increase aggression
        if profile.archetype in [PlayerArchetype.TIGHT_AGGRESSIVE, PlayerArchetype.TIGHT_PASSIVE]:
            coefficients["aggression_increase"] = 0.15
            coefficients["steal_increase"] = 0.20
            coefficients["cbet_increase"] = 0.10
        else:
            coefficients["aggression_increase"] = 0.05
            coefficients["steal_increase"] = 0.10
            coefficients["cbet_increase"] = 0.15

        # Passive players: bet more frequently
        if profile.archetype in [PlayerArchetype.LOOSE_PASSIVE, PlayerArchetype.TIGHT_PASSIVE]:
            coefficients["value_bet_increase"] = 0.25
            coefficients["bluff_decrease"] = 0.20
        else:
            coefficients["value_bet_increase"] = 0.10
            coefficients["bluff_decrease"] = 0.05

        # Scale by vulnerability
        for key in coefficients:
            coefficients[key] *= (1.0 + profile.vulnerability_score)

        return coefficients

    def get_dynamic_strategy(
        self,
        player_id: str,
        base_strategy: dict[str, float],
    ) -> dict[str, float]:
        """
        Get adjusted strategy against opponent.

        Args:
            player_id: Opponent identifier
            base_strategy: Base GTO strategy

        Returns:
            Adjusted strategy for opponent
        """
        profile = self.profiles.get(player_id)

        if not profile or not profile.is_reliable():
            return base_strategy

        adjusted_strategy = base_strategy.copy()

        # Apply adjustment factor
        for action, original_freq in base_strategy.items():
            adjustment = profile.adjustment_factor
            adjusted_strategy[action] = min(
                1.0, max(0.0, original_freq + adjustment * (0.5 - original_freq))
            )

        return adjusted_strategy

    def predict_action(
        self,
        player_id: str,
        position: str,
        street: str,
        board: str,
    ) -> dict[str, float]:
        """
        Predict opponent action probabilities.

        Args:
            player_id: Opponent identifier
            position: Table position
            street: Poker street
            board: Board state

        Returns:
            Predicted action probabilities
        """
        profile = self.profiles.get(player_id)

        if not profile:
            return {"fold": 0.33, "check": 0.33, "bet": 0.34}

        # Base prediction on archetype
        if profile.archetype == PlayerArchetype.TIGHT_AGGRESSIVE:
            return {"fold": 0.40, "check": 0.20, "bet": 0.40}
        elif profile.archetype == PlayerArchetype.TIGHT_PASSIVE:
            return {"fold": 0.50, "check": 0.40, "bet": 0.10}
        elif profile.archetype == PlayerArchetype.LOOSE_AGGRESSIVE:
            return {"fold": 0.30, "check": 0.10, "bet": 0.60}
        elif profile.archetype == PlayerArchetype.LOOSE_PASSIVE:
            return {"fold": 0.35, "check": 0.50, "bet": 0.15}
        else:
            return {"fold": 0.33, "check": 0.33, "bet": 0.34}

    def _initialize_profile(self, player_id: str) -> OpponentProfile:
        """Initialize new opponent profile."""
        base_stats = PlayerStats(
            vpip=0.25,
            pfr=0.15,
            three_bet=0.04,
            af=1.0,
            wtsd=0.25,
            wsd=0.50,
            sample_size=0,
        )

        return OpponentProfile(
            player_id=player_id,
            archetype=PlayerArchetype.UNKNOWN,
            base_stats=base_stats,
            positional_stats={},
            vulnerability_score=0.0,
            adjustment_factor=0.0,
            confidence_level=0.0,
            last_updated=0,
        )

    def _classify_archetype(self, stats: PlayerStats) -> PlayerArchetype:
        """Classify player archetype from stats."""
        vpip = stats.vpip
        pfr = stats.pfr

        tight = vpip < 0.20
        loose = vpip >= 0.30
        aggressive = pfr > vpip * 0.65
        passive = pfr < vpip * 0.40

        if tight and aggressive:
            return PlayerArchetype.TIGHT_AGGRESSIVE
        elif tight and passive:
            return PlayerArchetype.TIGHT_PASSIVE
        elif loose and aggressive:
            return PlayerArchetype.LOOSE_AGGRESSIVE
        elif loose and passive:
            return PlayerArchetype.LOOSE_PASSIVE
        else:
            return PlayerArchetype.UNKNOWN

    def _compute_vulnerability(
        self,
        stats: PlayerStats,
        archetype: PlayerArchetype,
    ) -> float:
        """Compute how vulnerable player is to exploitation."""
        # Tighter ranges are less vulnerable
        tightness_score = 1.0 - min(stats.vpip, 0.5) * 2.0

        # High aggression factor indicates harder to exploit
        aggression_penalty = min(stats.af / 3.0, 1.0)

        # Passive players are more vulnerable
        passivity_bonus = 1.0 - min(stats.pfr / stats.vpip, 1.0)

        vulnerability = (tightness_score + passivity_bonus) * (1.0 - aggression_penalty * 0.3)

        return min(1.0, max(0.0, vulnerability))

    def _compute_adjustment_factor(self, vulnerability: float) -> float:
        """Compute adjustment factor based on vulnerability."""
        return vulnerability * 0.20  # Max 20% deviation from GTO

    def _default_exploits(self) -> dict[str, float]:
        """Get default exploit coefficients."""
        return {
            "aggression_increase": 0.10,
            "steal_increase": 0.15,
            "cbet_increase": 0.10,
            "value_bet_increase": 0.15,
            "bluff_decrease": 0.10,
        }

    def _identify_tendencies(
        self,
        stats: PlayerStats,
        archetype: PlayerArchetype,
    ) -> dict[str, float]:
        """Identify specific exploitable tendencies."""
        tendencies = {}

        if stats.three_bet < 0.02:
            tendencies["under_3bet"] = 0.3
        if stats.three_bet > 0.08:
            tendencies["over_3bet"] = 0.2

        if stats.af > 2.5:
            tendencies["hyper_aggressive"] = 0.4
        if stats.af < 0.5:
            tendencies["very_passive"] = 0.35

        if stats.wtsd > 0.35:
            tendencies["calls_too_much"] = 0.3
        if stats.wtsd < 0.10:
            tendencies["folds_too_much"] = 0.25

        return tendencies
