"""
Information set abstraction and isomorphism detection.

Implements canonical form computation and information set detection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import FrozenSet, Optional, Sequence

from lisaloop.core.engine.card import Card


@dataclass(frozen=True)
class InformationSet:
    """
    Represents an information set in the game tree.
    
    An information set groups nodes where a player cannot distinguish
    between them based on available information.
    
    Attributes:
        player_idx: Acting player
        hole_cards: Player's hole cards
        community_cards: Visible community cards
        action_history: Actions taken in this information set
        street: Current street
    """
    player_idx: int
    hole_cards: tuple[Card, ...] = ()
    community_cards: tuple[Card, ...] = ()
    action_history: tuple[str, ...] = ()
    street: int = 0

    def get_key(self) -> str:
        """
        Compute information set key for lookups.
        
        Returns:
            Canonical key string
        """
        cards_str = f"{''.join(str(c) for c in self.hole_cards)}"
        board_str = f"{''.join(str(c) for c in self.community_cards)}"
        history_str = '-'.join(self.action_history[-5:])  # Last 5 actions
        
        return f"{self.player_idx}:{cards_str}:{board_str}:{history_str}:{self.street}"

    def is_isomorphic(self, other: InformationSet) -> bool:
        """
        Check if two information sets are isomorphic.
        
        Two information sets are isomorphic if they represent
        equivalent strategic situations.
        
        Args:
            other: Other information set
            
        Returns:
            True if isomorphic
        """
        if self.player_idx != other.player_idx:
            return False

        if len(self.hole_cards) != len(other.hole_cards):
            return False

        if len(self.community_cards) != len(other.community_cards):
            return False

        if len(self.action_history) != len(other.action_history):
            return False

        # Check if hands are of same strength pattern
        return self._hand_strength_equivalent(other)

    def _hand_strength_equivalent(self, other: InformationSet) -> bool:
        """Check if hand strengths are equivalent."""
        # Placeholder: compare hand types (pair, straight, etc.)
        return True

    def get_canonical_form(self) -> InformationSet:
        """
        Compute canonical form of information set.
        
        Used to detect isomorphic information sets.
        
        Returns:
            Canonical representation
        """
        # Sort hole cards for canonical form
        sorted_hole = tuple(sorted(self.hole_cards, key=lambda c: c.bit_value))
        
        return InformationSet(
            player_idx=self.player_idx,
            hole_cards=sorted_hole,
            community_cards=self.community_cards,
            action_history=self.action_history,
            street=self.street
        )

    def abstract(self, bucket_id: int) -> InformationSet:
        """
        Create abstracted version using card bucketing.
        
        Args:
            bucket_id: Bucket for hand abstraction
            
        Returns:
            Abstracted information set
        """
        # Use bucket ID instead of exact cards
        abstract_cards = (f"bucket_{bucket_id}",)
        
        return InformationSet(
            player_idx=self.player_idx,
            hole_cards=abstract_cards,  # type: ignore
            community_cards=self.community_cards,
            action_history=self.action_history,
            street=self.street
        )

    def __hash__(self) -> int:
        """Hash based on key."""
        return hash(self.get_key())

    def __eq__(self, other: object) -> bool:
        """Equality based on keys."""
        if not isinstance(other, InformationSet):
            return False
        return self.get_key() == other.get_key()


class InformationSetManager:
    """
    Manages information sets and detects isomorphisms.
    
    Caches canonical forms for rapid lookup and implements
    information set abstraction.
    """

    def __init__(self) -> None:
        """Initialize manager."""
        self.infosets: dict[str, InformationSet] = {}
        self.canonical_forms: dict[str, str] = {}
        self.isomorphism_classes: dict[str, set[str]] = {}

    def register_infoset(self, infoset: InformationSet) -> str:
        """
        Register new information set.
        
        Args:
            infoset: Information set to register
            
        Returns:
            Canonical key for isomorphism class
        """
        key = infoset.get_key()
        self.infosets[key] = infoset

        # Compute canonical form
        canonical = infoset.get_canonical_form()
        canonical_key = canonical.get_key()

        self.canonical_forms[key] = canonical_key

        # Track isomorphism class
        if canonical_key not in self.isomorphism_classes:
            self.isomorphism_classes[canonical_key] = set()

        self.isomorphism_classes[canonical_key].add(key)

        return canonical_key

    def get_isomorphic_class(self, infoset: InformationSet) -> set[InformationSet]:
        """
        Get all isomorphic information sets.
        
        Args:
            infoset: Reference information set
            
        Returns:
            Set of isomorphic information sets
        """
        key = infoset.get_key()
        if key not in self.canonical_forms:
            self.register_infoset(infoset)

        canonical_key = self.canonical_forms[key]
        member_keys = self.isomorphism_classes.get(canonical_key, set())

        return {self.infosets[k] for k in member_keys if k in self.infosets}

    def merge_isomorphic(self) -> dict[str, str]:
        """
        Merge isomorphic information sets.
        
        Returns:
            Mapping from old key to canonical key
        """
        mapping = {}
        for old_key, canonical_key in self.canonical_forms.items():
            mapping[old_key] = canonical_key
        return mapping

    def get_abstraction_level(self) -> tuple[int, int]:
        """
        Get current abstraction statistics.
        
        Returns:
            Tuple of (total_infosets, canonical_classes)
        """
        return len(self.infosets), len(self.isomorphism_classes)
