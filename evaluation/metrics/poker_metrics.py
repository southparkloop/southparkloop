"""
Poker-specific metrics computation with statistical analysis.

Metrics computed:
- BB/100: Big blinds per 100 hands
- VPIP: Voluntarily Put In Pot percentage
- PFR: Preflop Raise percentage
- 3-Bet%: 3-bet percentage
- Aggression Factor: (Raises + Bets) / Calls
- WTSD%: Went To Showdown percentage
- W$SD%: Won $ at Showdown percentage
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional

import numpy as np


class ConfidenceLevel(Enum):
    """Statistical confidence levels."""

    CI_90 = 0.90
    CI_95 = 0.95
    CI_99 = 0.99


class AggregationWindow(Enum):
    """Time-based aggregation windows."""

    SESSION = "session"
    DAILY = "daily"
    WEEKLY = "weekly"
    MONTHLY = "monthly"
    TOTAL = "total"


@dataclass(frozen=True)
class ConfidenceInterval:
    """Statistical confidence interval representation."""

    lower: float
    point_estimate: float
    upper: float
    confidence_level: ConfidenceLevel
    standard_error: float

    def width(self) -> float:
        """Calculate confidence interval width."""
        return self.upper - self.lower

    def relative_error(self) -> float:
        """Calculate relative error as percentage."""
        if self.point_estimate == 0:
            return float("inf")
        return (self.width() / 2) / abs(self.point_estimate) * 100

    def is_significant_at_level(self, alpha: float) -> bool:
        """Check if interval excludes zero (significant at alpha level)."""
        return not (self.lower <= 0 <= self.upper)


@dataclass(frozen=True)
class StatisticalSignificance:
    """Statistical significance test result."""

    p_value: float
    is_significant: bool
    effect_size: float
    test_name: str
    degrees_freedom: Optional[int] = None

    def interpretation(self) -> str:
        """Get human-readable interpretation."""
        if self.p_value < 0.001:
            return "Highly significant (p < 0.001)"
        elif self.p_value < 0.01:
            return "Very significant (p < 0.01)"
        elif self.p_value < 0.05:
            return "Significant (p < 0.05)"
        return "Not significant (p >= 0.05)"


class PokerMetrics:
    """
    Comprehensive poker metrics calculation engine.

    Computes standard poker metrics with statistical confidence intervals
    and significance testing. All metrics include:
    - Point estimates
    - Confidence intervals (95% default)
    - Statistical power assessment
    - Variance and standard error
    """

    # Recommended sample sizes for metric stability
    MIN_HANDS_FOR_RELIABILITY: int = 1000
    GOOD_SAMPLE_SIZE: int = 5000
    EXCELLENT_SAMPLE_SIZE: int = 10000

    def __init__(
        self,
        confidence_level: ConfidenceLevel = ConfidenceLevel.CI_95,
    ) -> None:
        """
        Initialize metrics calculator.

        Args:
            confidence_level: Statistical confidence level for intervals
        """
        self.confidence_level = confidence_level
        self._z_scores = {
            ConfidenceLevel.CI_90: 1.645,
            ConfidenceLevel.CI_95: 1.960,
            ConfidenceLevel.CI_99: 2.576,
        }

    def _z_critical(self) -> float:
        """Get critical z-value for confidence level."""
        return self._z_scores[self.confidence_level]

    def _calculate_ci_binomial(
        self,
        successes: int,
        trials: int,
        proportion: float,
    ) -> ConfidenceInterval:
        """
        Calculate confidence interval for binomial proportion.

        Uses Wilson score interval (more accurate for extreme proportions).
        """
        if trials == 0:
            return ConfidenceInterval(0, 0, 0, self.confidence_level, 0)

        z = self._z_critical()
        z_sq = z * z

        denominator = 1 + z_sq / trials
        center = (proportion + z_sq / (2 * trials)) / denominator
        margin = z * math.sqrt(
            (proportion * (1 - proportion) + z_sq / (4 * trials)) / trials
        ) / denominator

        se = math.sqrt(proportion * (1 - proportion) / trials)

        return ConfidenceInterval(
            lower=max(0, center - margin),
            point_estimate=proportion,
            upper=min(1, center + margin),
            confidence_level=self.confidence_level,
            standard_error=se,
        )

    def _calculate_ci_continuous(
        self,
        values: np.ndarray,
    ) -> ConfidenceInterval:
        """Calculate confidence interval for continuous data."""
        if len(values) == 0:
            return ConfidenceInterval(0, 0, 0, self.confidence_level, 0)

        mean = float(np.mean(values))
        se = float(np.std(values, ddof=1) / np.sqrt(len(values)))
        margin = self._z_critical() * se

        return ConfidenceInterval(
            lower=mean - margin,
            point_estimate=mean,
            upper=mean + margin,
            confidence_level=self.confidence_level,
            standard_error=se,
        )

    def bb_per_100(
        self,
        profit_bb: float,
        hands_played: int,
    ) -> ConfidenceInterval:
        """
        Calculate BB/100 with confidence interval.

        Args:
            profit_bb: Total profit in big blinds
            hands_played: Number of hands played

        Returns:
            Confidence interval for BB/100 metric
        """
        if hands_played < 100:
            return ConfidenceInterval(0, 0, 0, self.confidence_level, 0)

        bb_per_100_val = (profit_bb / hands_played) * 100
        variance = 30.0  # Empirical variance for BB/100
        se = math.sqrt(variance / (hands_played / 100))

        z = self._z_critical()
        margin = z * se

        return ConfidenceInterval(
            lower=bb_per_100_val - margin,
            point_estimate=bb_per_100_val,
            upper=bb_per_100_val + margin,
            confidence_level=self.confidence_level,
            standard_error=se,
        )

    def vpip(
        self,
        hands_played_pot: int,
        hands_total: int,
    ) -> ConfidenceInterval:
        """
        Calculate VPIP (Voluntarily Put In Pot) percentage.

        Args:
            hands_played_pot: Hands where player voluntarily invested
            hands_total: Total hands played

        Returns:
            Confidence interval for VPIP percentage
        """
        if hands_total == 0:
            return ConfidenceInterval(0, 0, 0, self.confidence_level, 0)

        proportion = hands_played_pot / hands_total
        return self._calculate_ci_binomial(hands_played_pot, hands_total, proportion)

    def pfr(
        self,
        hands_raised: int,
        hands_total: int,
    ) -> ConfidenceInterval:
        """
        Calculate PFR (Preflop Raise) percentage.

        Args:
            hands_raised: Hands where player raised preflop
            hands_total: Total hands played

        Returns:
            Confidence interval for PFR percentage
        """
        if hands_total == 0:
            return ConfidenceInterval(0, 0, 0, self.confidence_level, 0)

        proportion = hands_raised / hands_total
        return self._calculate_ci_binomial(hands_raised, hands_total, proportion)

    def three_bet_percentage(
        self,
        three_bets: int,
        opportunities: int,
    ) -> ConfidenceInterval:
        """
        Calculate 3-Bet percentage.

        Args:
            three_bets: Number of 3-bet actions
            opportunities: Number of 3-bet opportunities

        Returns:
            Confidence interval for 3-bet percentage
        """
        if opportunities == 0:
            return ConfidenceInterval(0, 0, 0, self.confidence_level, 0)

        proportion = three_bets / opportunities
        return self._calculate_ci_binomial(three_bets, opportunities, proportion)

    def aggression_factor(
        self,
        raises: int,
        bets: int,
        calls: int,
    ) -> tuple[float, float]:
        """
        Calculate Aggression Factor.

        Formula: (Raises + Bets) / Calls
        Higher AF indicates more aggressive play.

        Args:
            raises: Total raises
            bets: Total bets
            calls: Total calls

        Returns:
            Tuple of (aggression_factor, reliability_score)
        """
        if calls == 0:
            return (0.0, 0.0)

        af = (raises + bets) / calls
        total_actions = raises + bets + calls
        reliability = min(1.0, total_actions / 500)

        return (af, reliability)

    def wtsd_percentage(
        self,
        showdowns: int,
        hands_total: int,
    ) -> ConfidenceInterval:
        """
        Calculate WTSD% (Went To ShowDown).

        Args:
            showdowns: Number of hands reaching showdown
            hands_total: Total hands played

        Returns:
            Confidence interval for WTSD percentage
        """
        if hands_total == 0:
            return ConfidenceInterval(0, 0, 0, self.confidence_level, 0)

        proportion = showdowns / hands_total
        return self._calculate_ci_binomial(showdowns, hands_total, proportion)

    def w_sd_percentage(
        self,
        showdowns_won: int,
        showdowns_total: int,
    ) -> ConfidenceInterval:
        """
        Calculate W$SD% (Won money at ShowDown).

        Args:
            showdowns_won: Showdowns won
            showdowns_total: Total showdowns

        Returns:
            Confidence interval for W$SD percentage
        """
        if showdowns_total == 0:
            return ConfidenceInterval(0, 0, 0, self.confidence_level, 0)

        proportion = showdowns_won / showdowns_total
        return self._calculate_ci_binomial(
            showdowns_won, showdowns_total, proportion
        )

    def cbet_frequency(
        self,
        cbets_made: int,
        cbet_opportunities: int,
    ) -> ConfidenceInterval:
        """
        Calculate c-bet frequency percentage.

        Args:
            cbets_made: Number of continuation bets made
            cbet_opportunities: Opportunities to c-bet

        Returns:
            Confidence interval for c-bet frequency
        """
        if cbet_opportunities == 0:
            return ConfidenceInterval(0, 0, 0, self.confidence_level, 0)

        proportion = cbets_made / cbet_opportunities
        return self._calculate_ci_binomial(
            cbets_made, cbet_opportunities, proportion
        )

    def sample_size_required(
        self,
        metric: Callable[[int], float],
        target_margin_of_error: float,
        initial_estimate: float = 0.25,
    ) -> int:
        """
        Calculate sample size needed for desired precision.

        Args:
            metric: Metric function to evaluate
            target_margin_of_error: Desired margin of error
            initial_estimate: Initial proportion estimate

        Returns:
            Required sample size in hands
        """
        z = self._z_critical()
        p = initial_estimate
        numerator = (z * z * p * (1 - p)) / (target_margin_of_error * target_margin_of_error)
        return int(math.ceil(numerator))

    def power_analysis(
        self,
        effect_size: float,
        alpha: float = 0.05,
        beta: float = 0.20,
    ) -> dict[str, float]:
        """
        Perform statistical power analysis.

        Args:
            effect_size: Expected effect size (Cohen's d)
            alpha: Type I error rate
            beta: Type II error rate (power = 1 - beta)

        Returns:
            Dictionary with power analysis results
        """
        z_alpha = abs(np.percentile(np.random.standard_normal(100000), alpha * 100))
        z_beta = abs(np.percentile(np.random.standard_normal(100000), beta * 100))

        return {
            "power": 1.0 - beta,
            "effect_size": effect_size,
            "alpha": alpha,
            "beta": beta,
            "z_alpha": float(z_alpha),
            "z_beta": float(z_beta),
        }
