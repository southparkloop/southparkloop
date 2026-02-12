"""
Immutable game state representation with Zobrist hashing.

Provides efficient state comparison and history tracking.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import FrozenSet, Optional, Sequence

from lisaloop.core.engine.card import Card
from lisaloop.core.engine.poker_engine import Street


@dataclass(frozen=True)
class GameState:
    """
    Immutable poker game state with Zobrist hashing.
    
    Attributes:
        hole_cards: List of player hole card lists
        community_cards: Community cards
        street: Current street
        action_history: Tuple of (player_idx, action) tuples
        stacks: Player stack sizes
        pot: Current pot size
        button: Button position
        zobrist_hash: Pre-computed Zobrist hash
    """
    hole_cards: tuple[tuple[Card, ...], ...] = ()
    community_cards: tuple[Card, ...] = ()
    street: Street = Street.PREFLOP
    action_history: tuple[tuple[int, str], ...] = ()
    stacks: tuple[int, ...] = ()
    pot: int = 0
    button: int = 0
    zobrist_hash: Optional[int] = None

    def __hash__(self) -> int:
        """Return hash for use in dictionaries."""
        if self.zobrist_hash is not None:
            return self.zobrist_hash
        return self._compute_zobrist_hash()

    def __eq__(self, other: object) -> bool:
        """Check equality based on hash."""
        if not isinstance(other, GameState):
            return False
        return hash(self) == hash(other)

    def _compute_zobrist_hash(self) -> int:
        """
        Compute Zobrist hash for rapid comparison.
        
        Uses XOR of bit patterns for cards, street, action counts.
        """
        hash_val = 0

        # Hash cards
        for cards in self.hole_cards:
            for card in cards:
                hash_val ^= card.bit_value

        for card in self.community_cards:
            hash_val ^= card.bit_value

        # Hash state
        hash_val ^= self.street.value << 20
        hash_val ^= len(self.action_history) << 22
        hash_val ^= self.button << 24

        return hash_val

    @property
    def is_terminal(self) -> bool:
        """Check if game state is terminal."""
        if self.street == Street.RIVER:
            return True
        
        active_players = sum(1 for stack in self.stacks if stack > 0)
        return active_players <= 1

    @property
    def player_count(self) -> int:
        """Get number of players."""
        return len(self.stacks)

    @property
    def is_allin(self) -> bool:
        """Check if any player is all-in."""
        return any(
            stack == 0 for stack in self.stacks
            if len(self.action_history) > 0
        )

    def with_action(self, player_idx: int, action: str) -> GameState:
        """
        Create new state with action applied.
        
        Args:
            player_idx: Acting player index
            action: Action string
            
        Returns:
            New immutable GameState
        """
        new_history = self.action_history + ((player_idx, action),)
        return GameState(
            hole_cards=self.hole_cards,
            community_cards=self.community_cards,
            street=self.street,
            action_history=new_history,
            stacks=self.stacks,
            pot=self.pot,
            button=self.button
        )

    def with_street(self, new_street: Street,
                   new_cards: Sequence[Card]) -> GameState:
        """
        Create new state advanced to next street.
        
        Args:
            new_street: Next street
            new_cards: Cards added to community
            
        Returns:
            New immutable GameState
        """
        new_community = self.community_cards + tuple(new_cards)
        return GameState(
            hole_cards=self.hole_cards,
            community_cards=new_community,
            street=new_street,
            action_history=self.action_history,
            stacks=self.stacks,
            pot=self.pot,
            button=self.button
        )

    def get_history_since_street(self) -> tuple[tuple[int, str], ...]:
        """Get action history since current street began."""
        # Count actions per street and extract current street actions
        flop_start = next(
            (i for i, (_, a) in enumerate(self.action_history) 
             if a == 'flop_start'), len(self.action_history)
        )
        return self.action_history[flop_start:]

    def get_canonical_form(self, player: int) -> GameState:
        """
        Get canonical form from player's perspective.
        
        Args:
            player: Player index
            
        Returns:
            State rotated to player perspective
        """
        # Rotate player indices to perspective
        rotated_hole_cards = self.hole_cards[player:] + self.hole_cards[:player]
        rotated_stacks = self.stacks[player:] + self.stacks[:player]
        
        return GameState(
            hole_cards=rotated_hole_cards,
            community_cards=self.community_cards,
            street=self.street,
            action_history=self.action_history,
            stacks=rotated_stacks,
            pot=self.pot,
            button=(self.button - player) % self.player_count
        )

    def summarize(self) -> str:
        """Get human-readable state summary."""
        return (
            f"GameState(street={self.street.name}, pot={self.pot}, "
            f"stacks={self.stacks}, actions={len(self.action_history)})"
        )
