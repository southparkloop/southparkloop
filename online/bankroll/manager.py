"""
bankroll/manager.py: Bankroll and risk management.

Implements Kelly criterion stake selection, risk of ruin calculations,
and stake sizing based on win rate and variance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from lisaloop.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class WinRateEstimate:
    """Estimated win rate and variance."""
    bb_per_100: float
    win_probability: float
    std_dev: float
    sample_size: int = 0
    last_updated: datetime = field(default_factory=datetime.utcnow)


@dataclass
class BankrollSnapshot:
    """Snapshot of bankroll state."""
    total_balance: float
    available_for_play: float
    used_in_games: float
    timestamp: datetime = field(default_factory=datetime.utcnow)


class BankrollManager:
    """Manages bankroll with Kelly criterion and risk assessment."""
    
    # Kelly criterion defaults
    DEFAULT_KELLY_FRACTION = 0.25  # Use 1/4 Kelly for safety
    DEFAULT_MIN_BUY_IN_BB = 20.0
    DEFAULT_MAX_BUY_IN_BB = 200.0
    DEFAULT_RISK_OF_RUIN_THRESHOLD = 0.05  # 5% max RoR
    
    def __init__(
        self,
        initial_balance: float,
        kelly_fraction: float = DEFAULT_KELLY_FRACTION,
        risk_of_ruin_threshold: float = DEFAULT_RISK_OF_RUIN_THRESHOLD,
    ) -> None:
        """Initialize bankroll manager."""
        self.initial_balance = initial_balance
        self.current_balance = initial_balance
        self.kelly_fraction = kelly_fraction
        self.risk_of_ruin_threshold = risk_of_ruin_threshold
        
        self.win_rate_estimates: dict[str, WinRateEstimate] = {}
        self._snapshots: list[BankrollSnapshot] = []
        self._session_profit = 0.0
        self._locked_for_games = 0.0
    
    def update_balance(self, delta: float) -> None:
        """Update balance after session or session adjustment."""
        self.current_balance += delta
        self._session_profit += delta
        
        logger.info(
            "bankroll_updated",
            balance=self.current_balance,
            delta=delta,
            session_profit=self._session_profit,
        )
    
    def update_win_rate(
        self,
        game_type: str,
        bb_per_100: float,
        sample_size: int,
        std_dev: float,
    ) -> None:
        """Update estimated win rate for game type."""
        win_prob = self._calculate_win_probability(bb_per_100)
        
        self.win_rate_estimates[game_type] = WinRateEstimate(
            bb_per_100=bb_per_100,
            win_probability=win_prob,
            std_dev=std_dev,
            sample_size=sample_size,
        )
        
        logger.info(
            "win_rate_updated",
            game_type=game_type,
            bb_per_100=bb_per_100,
            sample_size=sample_size,
        )
    
    def get_recommended_stake(
        self,
        game_type: str = "general",
        min_stake_bb: float = DEFAULT_MIN_BUY_IN_BB,
        max_stake_bb: float = DEFAULT_MAX_BUY_IN_BB,
    ) -> float:
        """Get recommended stake using Kelly criterion."""
        estimate = self.win_rate_estimates.get(game_type)
        if not estimate:
            # Default to conservative stake
            return min(max_stake_bb * 0.5, self.current_balance / 100.0)
        
        kelly_stake = self._calculate_kelly_stake(estimate)
        bankroll_stake = self._calculate_bankroll_based_stake()
        
        # Use conservative of Kelly and bankroll-based stakes
        recommended = min(kelly_stake, bankroll_stake)
        
        # Clamp to configured bounds
        recommended = max(min_stake_bb, min(recommended, max_stake_bb))
        
        logger.debug(
            "stake_recommended",
            game_type=game_type,
            kelly_stake=kelly_stake,
            bankroll_stake=bankroll_stake,
            recommended=recommended,
        )
        
        return recommended
    
    def calculate_risk_of_ruin(
        self,
        stake_bb: float,
        game_type: str = "general",
    ) -> float:
        """Calculate risk of ruin for given stake."""
        estimate = self.win_rate_estimates.get(game_type)
        if not estimate or estimate.bb_per_100 <= 0:
            return 1.0  # Assume certain loss if no positive edge
        
        # Simple risk of ruin formula
        # RoR ≈ exp(-2 * A * p / v^2)
        # where A = bankroll in BB, p = win probability, v = variance
        
        bankroll_bb = self.current_balance / stake_bb
        
        if bankroll_bb <= 0:
            return 1.0
        
        p = estimate.win_probability
        v_squared = estimate.std_dev ** 2
        
        if v_squared <= 0:
            return 0.0 if p > 0 else 1.0
        
        exponent = -2.0 * bankroll_bb * p / v_squared
        
        # Clamp to avoid overflow
        exponent = max(exponent, -100)
        ror = math.exp(exponent)
        
        return min(ror, 1.0)
    
    def is_stake_safe(
        self,
        stake_bb: float,
        game_type: str = "general",
    ) -> bool:
        """Check if stake meets risk of ruin threshold."""
        ror = self.calculate_risk_of_ruin(stake_bb, game_type)
        is_safe = ror <= self.risk_of_ruin_threshold
        
        logger.debug(
            "stake_safety_check",
            stake_bb=stake_bb,
            game_type=game_type,
            risk_of_ruin=ror,
            is_safe=is_safe,
        )
        
        return is_safe
    
    def lock_for_game(self, amount: float) -> bool:
        """Lock bankroll for an active game."""
        if amount > self.available_for_play:
            logger.warning(
                "insufficient_bankroll",
                requested=amount,
                available=self.available_for_play,
            )
            return False
        
        self._locked_for_games += amount
        logger.debug("bankroll_locked", amount=amount)
        return True
    
    def unlock_from_game(self, amount: float) -> None:
        """Unlock bankroll from active game."""
        self._locked_for_games = max(0, self._locked_for_games - amount)
        logger.debug("bankroll_unlocked", amount=amount)
    
    def create_snapshot(self) -> BankrollSnapshot:
        """Create snapshot of current bankroll state."""
        snapshot = BankrollSnapshot(
            total_balance=self.current_balance,
            available_for_play=self.available_for_play,
            used_in_games=self._locked_for_games,
        )
        self._snapshots.append(snapshot)
        return snapshot
    
    def get_required_bankroll(
        self,
        stake_bb: float,
        target_ror: float = 0.01,
    ) -> float:
        """Calculate required bankroll for given stake and RoR."""
        estimate = self.win_rate_estimates.get("general")
        if not estimate or estimate.std_dev <= 0:
            # Default to 100 buy-ins if no data
            return stake_bb * 100
        
        p = estimate.win_probability
        v = estimate.std_dev
        
        if p <= 0:
            return float("inf")
        
        # Rearrange RoR formula: A = -v^2 * ln(RoR) / (2 * p)
        required_bb = -v ** 2 * math.log(target_ror) / (2.0 * p)
        
        return required_bb * stake_bb
    
    @property
    def available_for_play(self) -> float:
        """Get available balance for new games."""
        return self.current_balance - self._locked_for_games
    
    def _calculate_kelly_stake(self, estimate: WinRateEstimate) -> float:
        """Calculate optimal stake using Kelly criterion."""
        if estimate.bb_per_100 <= 0:
            return 0.0
        
        # Kelly formula: f* = (p * b - q) / b
        # where p = win prob, q = loss prob, b = odds
        # For poker: Kelly = win_rate / (standard_dev^2)
        
        kelly_optimal = estimate.bb_per_100 / (estimate.std_dev ** 2 + 1e-6)
        
        # Apply kelly fraction for safety
        kelly_stake = kelly_optimal * self.kelly_fraction
        
        # Cap to bankroll percentage
        max_percentage = self.current_balance * 0.05  # Max 5% per stake
        
        return min(kelly_stake, max_percentage)
    
    def _calculate_bankroll_based_stake(self) -> float:
        """Calculate stake based on bankroll size."""
        # Recommended: 1-5% of bankroll per buy-in
        return self.current_balance * 0.02
    
    def _calculate_win_probability(self, bb_per_100: float) -> float:
        """Convert bb/100 to win probability."""
        # Approximation: bb_per_100 is linear with win probability
        # Standard: 50% win rate = 0 bb/100
        return 0.5 + (bb_per_100 / 200.0)
