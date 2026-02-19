"""
utils/math_utils.py: Poker mathematics and calculations.

Provides equity calculations, pot odds, implied odds, combinatorics,
and hand range operations.
"""

from __future__ import annotations

from typing import Optional
import itertools
import math


class Card:
    """Represents a playing card."""
    
    SUITS = "cdhs"
    RANKS = "23456789TJQKA"
    
    def __init__(self, rank: str, suit: str) -> None:
        """Initialize card."""
        self.rank = rank
        self.suit = suit
    
    def __str__(self) -> str:
        return f"{self.rank}{self.suit}"
    
    def __repr__(self) -> str:
        return f"Card({self.rank}{self.suit})"
    
    @classmethod
    def from_string(cls, card_str: str) -> Card:
        """Create card from string."""
        return cls(card_str[0], card_str[1])


class PokerMath:
    """Poker mathematics calculations."""
    
    @staticmethod
    def calculate_equity(
        hole_cards: list[str],
        board: list[str],
        num_opponents: int = 1,
        num_simulations: int = 1000,
    ) -> float:
        """Calculate hand equity against random hands."""
        # This is a simplified approximation
        # In production, would use Montecarlo or precomputed values
        
        num_hole_ranks = len(set(card[0] for card in hole_cards))
        base_equity = 0.5 * (1.0 - 1.0 / (num_opponents + 1))
        
        if num_hole_ranks == 1:
            # Pocket pair
            base_equity *= 1.15
        elif num_hole_ranks == 2:
            # Connected or gapped
            if (
                abs(
                    PokerMath._rank_index(hole_cards[0][0])
                    - PokerMath._rank_index(hole_cards[1][0])
                )
                <= 2
            ):
                base_equity *= 1.05
        
        return min(base_equity, 1.0)
    
    @staticmethod
    def pot_odds(
        bet_size: float,
        pot_before_bet: float,
    ) -> float:
        """Calculate pot odds as percentage."""
        total_pot = pot_before_bet + bet_size
        odds_ratio = bet_size / total_pot
        
        return odds_ratio
    
    @staticmethod
    def implied_odds(
        current_odds: float,
        expected_future_winnings: float,
        current_investment: float,
    ) -> float:
        """Calculate implied odds including future betting."""
        total_implied_pot = (
            1.0 / current_odds + expected_future_winnings / current_investment
        )
        
        return current_investment / total_implied_pot
    
    @staticmethod
    def breakeven_percentage(bet_size: float, pot_size: float) -> float:
        """Calculate breakeven equity percentage."""
        total_pot = pot_size + bet_size
        return bet_size / total_pot
    
    @staticmethod
    def calculate_outs(
        hole_cards: str,
        board: str,
    ) -> tuple[int, float]:
        """Calculate outs and hand strength."""
        # Simplified outs calculation
        ranks = "23456789TJQKA"
        
        hole_ranks = [hole_cards[i] for i in [0, 2]]
        board_ranks = [board[i] for i in range(0, len(board), 2)]
        
        # Count available cards for draws
        straight_outs = 0
        flush_outs = 0
        pair_outs = 0
        
        if hole_cards[1] == hole_cards[3]:  # Flush draw
            flush_outs = 9 - len(set(board[i] for i in [1, 3, 5]))
        
        # Two-overcards
        hole_rank_indices = [ranks.index(r) for r in hole_ranks]
        board_rank_indices = [ranks.index(r) for r in board_ranks]
        
        if all(h > max(board_rank_indices) for h in hole_rank_indices):
            pair_outs = 6
        
        total_outs = straight_outs + flush_outs + pair_outs
        equity = (total_outs * 4) / 100.0  # Rule of 4 on turn
        
        return total_outs, equity
    
    @staticmethod
    def hand_range_to_combos(hand_range: str) -> list[str]:
        """Convert hand range notation to list of hand combos."""
        combos = []
        
        # Parse hand range (simplified)
        # Examples: "AA", "AK", "JJ-TT", "AK-AQ", etc.
        
        ranks = "23456789TJQKA"
        
        if "-" in hand_range:
            # Range notation
            start, end = hand_range.split("-")
            start_idx = ranks.index(start[0])
            end_idx = ranks.index(end[0])
            
            for i in range(end_idx, start_idx + 1):
                combos.append(f"{ranks[i]}{ranks[i]}")
        else:
            # Specific hand
            if hand_range[0] == hand_range[1]:
                # Pocket pair: 6 combos
                for suit1 in "cdhs":
                    for suit2 in "cdhs":
                        if suit1 < suit2:
                            combos.append(f"{hand_range[0]}{suit1}{hand_range[1]}{suit2}")
            else:
                # Unpaired: 16 combos (4 for each suit combo)
                for suit1 in "cdhs":
                    for suit2 in "cdhs":
                        if suit1 != suit2:
                            combos.append(f"{hand_range[0]}{suit1}{hand_range[1]}{suit2}")
        
        return combos
    
    @staticmethod
    def combos_in_range(
        hole_cards: str,
        dead_cards: Optional[list[str]] = None,
    ) -> int:
        """Count combinations for a specific hand."""
        dead_cards = dead_cards or []
        
        if hole_cards[0] == hole_cards[1]:
            # Pocket pair
            removed = sum(1 for card in dead_cards if card[0] == hole_cards[0])
            return max(0, 6 - removed * 2)
        else:
            # Unpaired
            removed = sum(1 for card in dead_cards if card[0] in hole_cards)
            return max(0, 16 - removed * 4)
    
    @staticmethod
    def kelly_criterion(
        win_probability: float,
        win_amount: float,
        lose_amount: float,
    ) -> float:
        """Calculate Kelly Criterion bet size."""
        loss_probability = 1.0 - win_probability
        
        if lose_amount <= 0:
            return 0.0
        
        kelly = (
            (win_probability * win_amount - loss_probability * lose_amount)
            / win_amount
        )
        
        return max(kelly, 0.0)
    
    @staticmethod
    def _rank_index(rank: str) -> int:
        """Get index of rank."""
        ranks = "23456789TJQKA"
        return ranks.index(rank) if rank in ranks else -1
