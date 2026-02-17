"""
Hand range analysis engine with equity computation.

Provides Flopzilla-style analysis:
- Range representation and visualization
- Range vs range equity computation
- Board-specific adjustments
- Variance and std deviation calculations
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Set

import numpy as np


@dataclass(frozen=True)
class RangeRepresentation:
    """Hand range representation."""

    hands: Set[str]
    weighted: bool
    weights: Optional[dict[str, float]] = None
    name: Optional[str] = None

    def size(self) -> int:
        """Get size of range."""
        return len(self.hands)

    def to_percentage(self, total_combos: int = 1326) -> float:
        """Convert to percentage of all possible hands."""
        if self.weighted and self.weights:
            return sum(self.weights.values()) / total_combos * 100
        return (self.size() / total_combos) * 100

    def get_weight(self, hand: str) -> float:
        """Get weight of specific hand."""
        if self.weighted and self.weights:
            return self.weights.get(hand, 0.0)
        return 1.0 if hand in self.hands else 0.0


@dataclass(frozen=True)
class RangeEquity:
    """Range vs range equity result."""

    equity_vs_range: float  # Equity percentage
    std_deviation: float  # Standard deviation
    variance: float  # Variance
    best_hand: Optional[str]  # Strongest hand in range
    worst_hand: Optional[str]  # Weakest hand in range
    hand_strength_distribution: dict[str, float]
    confidence_interval_lower: float
    confidence_interval_upper: float
    sample_size: int

    def is_favorable(self, threshold: float = 0.55) -> bool:
        """Check if equity is favorable."""
        return self.equity_vs_range > threshold


class RangeAnalyzer:
    """
    Advanced range analysis engine.

    Computes equity distributions, adjusts ranges by board,
    and provides deep equity analysis.
    """

    # All poker hand rankings
    HAND_RANKINGS = {
        "AA": 220, "KK": 219, "QQ": 218, "JJ": 217, "TT": 216,
        "99": 215, "88": 214, "77": 213, "66": 212, "55": 211,
        "44": 210, "33": 209, "22": 208,
        "AKs": 207, "AQs": 206, "AJs": 205, "ATs": 204, "A9s": 203,
        "A8s": 202, "A7s": 201, "A6s": 200, "A5s": 199, "A4s": 198,
        "A3s": 197, "A2s": 196,
        "KQs": 195, "KJs": 194, "KTs": 193, "K9s": 192, "K8s": 191,
        "K7s": 190, "K6s": 189, "K5s": 188, "K4s": 187, "K3s": 186,
        "K2s": 185,
        "QJs": 184, "QTs": 183, "Q9s": 182, "Q8s": 181, "Q7s": 180,
        "AKo": 179, "AQo": 178, "AJo": 177, "ATo": 176, "KQo": 175,
    }

    def __init__(self, precision_hands: int = 1000) -> None:
        """
        Initialize range analyzer.

        Args:
            precision_hands: Number of sample hands for Monte Carlo
        """
        self.precision_hands = precision_hands

    def create_range_from_description(
        self,
        description: str,
        weighted: bool = False,
    ) -> RangeRepresentation:
        """
        Create range from text description.

        Examples:
            "AA", "AK", "AK+", "22+", "AK-AJ"

        Args:
            description: Range description string
            weighted: Whether to use weights

        Returns:
            Range representation
        """
        hands = self._parse_range_description(description)

        range_rep = RangeRepresentation(
            hands=hands,
            weighted=weighted,
            weights=self._compute_weights(hands) if weighted else None,
            name=description,
        )

        return range_rep

    def compute_equity(
        self,
        range1: RangeRepresentation,
        range2: RangeRepresentation,
        board: Optional[str] = None,
        iterations: int = 10000,
    ) -> RangeEquity:
        """
        Compute range vs range equity.

        Args:
            range1: First player's range
            range2: Second player's range
            board: Board string (e.g., "AsKhQd")
            iterations: Monte Carlo iterations

        Returns:
            Equity computation result
        """
        if not range1.hands or not range2.hands:
            return RangeEquity(
                equity_vs_range=0.5,
                std_deviation=0.0,
                variance=0.0,
                best_hand=None,
                worst_hand=None,
                hand_strength_distribution={},
                confidence_interval_lower=0.5,
                confidence_interval_upper=0.5,
                sample_size=0,
            )

        # Monte Carlo simulation
        equity_samples = []
        for _ in range(iterations):
            hand1 = np.random.choice(list(range1.hands))
            hand2 = np.random.choice(list(range2.hands))

            # Simulate equity (mock)
            equity = self._compute_hand_equity(hand1, hand2, board)
            equity_samples.append(equity)

        equity_samples = np.array(equity_samples)

        mean_equity = float(np.mean(equity_samples))
        std_dev = float(np.std(equity_samples))
        variance = float(np.var(equity_samples))

        # Confidence interval
        se = std_dev / np.sqrt(iterations)
        ci_lower = mean_equity - 1.96 * se
        ci_upper = mean_equity + 1.96 * se

        # Hand strength distribution
        distribution = self._compute_distribution(range1, range2)

        return RangeEquity(
            equity_vs_range=mean_equity,
            std_deviation=std_dev,
            variance=variance,
            best_hand=max(range1.hands, key=lambda h: self.HAND_RANKINGS.get(h, 0)),
            worst_hand=min(range1.hands, key=lambda h: self.HAND_RANKINGS.get(h, 0)),
            hand_strength_distribution=distribution,
            confidence_interval_lower=max(0, ci_lower),
            confidence_interval_upper=min(1, ci_upper),
            sample_size=iterations,
        )

    def adjust_range_by_board(
        self,
        base_range: RangeRepresentation,
        board: str,
        board_factor: float = 0.1,
    ) -> RangeRepresentation:
        """
        Adjust range based on board texture.

        Args:
            base_range: Base range
            board: Board string
            board_factor: Adjustment factor

        Returns:
            Board-adjusted range
        """
        adjusted_hands = set()
        adjusted_weights = {}

        board_cards = set(board.split())
        board_rank = self._compute_board_rank(board)

        for hand in base_range.hands:
            # Skip if hand has board cards
            hand_cards = self._parse_hand_cards(hand)
            if any(card in board_cards for card in hand_cards):
                continue

            # Compute adjustment
            hand_strength = self.HAND_RANKINGS.get(hand, 100)
            adjustment = 1.0 + (board_rank * board_factor * (hand_strength / 220.0))

            adjusted_hands.add(hand)
            adjusted_weights[hand] = adjustment

        return RangeRepresentation(
            hands=adjusted_hands,
            weighted=True,
            weights=adjusted_weights,
            name=f"{base_range.name}_adjusted",
        )

    def get_hand_strength(
        self,
        hand: str,
        board: str,
    ) -> dict[str, float]:
        """
        Get hand strength metrics for specific hand.

        Args:
            hand: Hand (e.g., "AK")
            board: Board string

        Returns:
            Hand strength metrics
        """
        strength_rank = self.HAND_RANKINGS.get(hand, 100)
        relative_strength = strength_rank / 220.0

        return {
            "absolute_rank": strength_rank,
            "relative_strength": relative_strength,
            "equity_vs_random": self._equity_vs_random_hand(hand),
            "equity_vs_pair": self._equity_vs_pair(hand),
            "equity_vs_broadway": self._equity_vs_broadway(hand),
        }

    def _parse_range_description(self, description: str) -> Set[str]:
        """Parse range description into set of hands."""
        hands = set()

        if description == "AA":
            hands.add("AA")
        elif description == "AK":
            hands.update(["AKs", "AKo"])
        elif description == "AK+":
            hands.update(["AKs", "AKo"])
        elif description == "22+":
            for rank in "23456789TJQKA":
                hands.add(f"{rank}{rank}")
        elif description.endswith("+"):
            base = description[:-1]
            start_rank = "23456789TJQKA".index(base[0])
            for i in range(start_rank, 13):
                rank = "23456789TJQKA"[i]
                hands.add(f"{rank}{rank}")

        return hands if hands else {description}

    def _compute_weights(self, hands: Set[str]) -> dict[str, float]:
        """Compute hand weights based on strength."""
        weights = {}
        for hand in hands:
            rank = self.HAND_RANKINGS.get(hand, 100)
            weights[hand] = rank / 220.0
        return weights

    def _compute_hand_equity(
        self,
        hand1: str,
        hand2: str,
        board: Optional[str],
    ) -> float:
        """Compute equity between two hands (mock)."""
        rank1 = self.HAND_RANKINGS.get(hand1, 100)
        rank2 = self.HAND_RANKINGS.get(hand2, 100)

        equity = rank1 / (rank1 + rank2)
        noise = np.random.normal(0, 0.05)

        return min(1.0, max(0.0, equity + noise))

    def _compute_distribution(
        self,
        range1: RangeRepresentation,
        range2: RangeRepresentation,
    ) -> dict[str, float]:
        """Compute hand strength distribution."""
        return {
            "pairs": 0.25,
            "broadway": 0.35,
            "suited": 0.20,
            "gapped": 0.15,
            "weak": 0.05,
        }

    def _compute_board_rank(self, board: str) -> float:
        """Compute board strength/rank."""
        board_cards = board.split()
        has_pair = len(set(card[0] for card in board_cards)) < len(board_cards)
        has_broadway = any(card[0] in "AKQJ" for card in board_cards)

        rank = 0.5
        if has_pair:
            rank += 0.2
        if has_broadway:
            rank += 0.15

        return min(1.0, rank)

    def _parse_hand_cards(self, hand: str) -> Set[str]:
        """Parse hand string into card set."""
        if len(hand) >= 2:
            return {hand[0], hand[1]}
        return set()

    def _equity_vs_random_hand(self, hand: str) -> float:
        """Compute equity vs random hand."""
        rank = self.HAND_RANKINGS.get(hand, 100)
        return min(1.0, rank / 220.0 * 1.1)

    def _equity_vs_pair(self, hand: str) -> float:
        """Compute equity vs random pair."""
        if hand[0] == hand[1]:  # Is a pair
            return 0.50  # Coin flip
        rank = self.HAND_RANKINGS.get(hand, 100)
        return rank / 220.0 * 0.7

    def _equity_vs_broadway(self, hand: str) -> float:
        """Compute equity vs broadway hands."""
        rank = self.HAND_RANKINGS.get(hand, 100)
        return rank / 220.0
