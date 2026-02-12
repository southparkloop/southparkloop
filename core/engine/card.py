"""
Card representation and deck management using bit manipulation encoding.

This module provides efficient card representation using bit-level encoding,
enabling fast comparison, deck operations, and hand evaluation.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Iterator, Set, FrozenSet


class Suit(enum.IntEnum):
    """Suit enumeration with bit-encoded values for fast operations."""
    SPADES = 0
    HEARTS = 1
    DIAMONDS = 2
    CLUBS = 3


class Rank(enum.IntEnum):
    """Rank enumeration with bit-encoded values (deuce=0, ace=12)."""
    DEUCE = 0
    THREE = 1
    FOUR = 2
    FIVE = 3
    SIX = 4
    SEVEN = 5
    EIGHT = 6
    NINE = 7
    TEN = 8
    JACK = 9
    QUEEN = 10
    KING = 11
    ACE = 12


@dataclass(frozen=True)
class Card:
    """
    Immutable card representation with bit-manipulation encoding.
    
    Each card is encoded as a 6-bit integer:
    - Bits 0-3: rank (0-12)
    - Bits 4-5: suit (0-3)
    
    Attributes:
        rank: Card rank (deuce through ace)
        suit: Card suit (spades, hearts, diamonds, clubs)
    """
    rank: Rank
    suit: Suit

    def __post_init__(self) -> None:
        """Validate card state."""
        if not isinstance(self.rank, Rank) or not isinstance(self.suit, Suit):
            raise ValueError("Invalid rank or suit")

    @property
    def bit_value(self) -> int:
        """Compute bit-encoded representation for efficient operations."""
        return (self.suit << 4) | self.rank

    @classmethod
    def from_string(cls, card_str: str) -> Card:
        """
        Parse card from string notation (e.g., 'As', 'Kh', '2d').
        
        Args:
            card_str: Two-character string representing card
            
        Returns:
            Card instance
            
        Raises:
            ValueError: If card string is invalid
        """
        rank_map = {'2': Rank.DEUCE, '3': Rank.THREE, '4': Rank.FOUR,
                    '5': Rank.FIVE, '6': Rank.SIX, '7': Rank.SEVEN,
                    '8': Rank.EIGHT, '9': Rank.NINE, 'T': Rank.TEN,
                    'J': Rank.JACK, 'Q': Rank.QUEEN, 'K': Rank.KING, 'A': Rank.ACE}
        suit_map = {'s': Suit.SPADES, 'h': Suit.HEARTS, 'd': Suit.DIAMONDS, 'c': Suit.CLUBS}
        
        if len(card_str) != 2 or card_str[0] not in rank_map or card_str[1] not in suit_map:
            raise ValueError(f"Invalid card string: {card_str}")
        
        return cls(rank=rank_map[card_str[0]], suit=suit_map[card_str[1]])

    def __str__(self) -> str:
        """Return standard card notation."""
        rank_symbols = ['2', '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K', 'A']
        suit_symbols = ['s', 'h', 'd', 'c']
        return rank_symbols[self.rank] + suit_symbols[self.suit]

    def __repr__(self) -> str:
        """Return detailed representation."""
        return f"Card({self.rank.name}, {self.suit.name})"


@dataclass
class Deck:
    """
    Standard 52-card poker deck with efficient operations.
    
    Maintains deck state as a frozenset of cards for O(1) membership testing
    and efficient set operations.
    """
    cards: FrozenSet[Card]

    @classmethod
    def full_deck(cls) -> Deck:
        """Create a complete 52-card deck."""
        return cls(frozenset(
            Card(rank, suit) 
            for rank in Rank 
            for suit in Suit
        ))

    @classmethod
    def from_cards(cls, *cards: Card) -> Deck:
        """Create deck from specific cards."""
        return cls(frozenset(cards))

    def deal(self, num_cards: int) -> tuple[list[Card], Deck]:
        """
        Deal cards from deck.
        
        Args:
            num_cards: Number of cards to deal
            
        Returns:
            Tuple of (dealt_cards, remaining_deck)
        """
        if num_cards > len(self.cards):
            raise ValueError(f"Cannot deal {num_cards} cards from {len(self.cards)} card deck")
        
        dealt = list(self.cards)[:num_cards]
        remaining = Deck(frozenset(self.cards - set(dealt)))
        return dealt, remaining

    def remove(self, *cards: Card) -> Deck:
        """
        Remove cards from deck.
        
        Args:
            cards: Cards to remove
            
        Returns:
            New Deck with cards removed
        """
        return Deck(self.cards - set(cards))

    def add(self, *cards: Card) -> Deck:
        """
        Add cards to deck.
        
        Args:
            cards: Cards to add
            
        Returns:
            New Deck with cards added
        """
        return Deck(self.cards | set(cards))

    def sample(self, num_cards: int, rng_seed: int | None = None) -> list[Card]:
        """
        Sample cards without replacement.
        
        Args:
            num_cards: Number of cards to sample
            rng_seed: Optional random seed
            
        Returns:
            List of sampled cards
        """
        import random
        cards_list = list(self.cards)
        if rng_seed is not None:
            random.seed(rng_seed)
        return random.sample(cards_list, num_cards)

    def __len__(self) -> int:
        """Return number of cards in deck."""
        return len(self.cards)

    def __iter__(self) -> Iterator[Card]:
        """Iterate over cards in deck."""
        return iter(self.cards)

    def __repr__(self) -> str:
        """Return detailed representation."""
        return f"Deck({len(self.cards)} cards)"
