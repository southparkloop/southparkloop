"""
utils/rng.py: Deterministic random number generation.

Provides seeded RNG with mulberry32 implementation for reproducible
shuffling and randomization.
"""

from __future__ import annotations

from typing import Any, Optional
import random


class Mulberry32:
    """Mulberry32 pseudorandom number generator (fast, deterministic)."""
    
    def __init__(self, seed: int) -> None:
        """Initialize with seed."""
        self.state = seed
    
    def next(self) -> int:
        """Generate next random integer."""
        self.state |= 0  # Convert to 32-bit
        x = self.state ^ (self.state << 13)
        x ^= x >> 17
        x ^= x << 5
        
        self.state = (self.state + 1) & 0xffffffff
        
        return x & 0xffffffff
    
    def next_float(self) -> float:
        """Generate random float in [0, 1)."""
        return (self.next() >>> 0) / 4294967296.0
    
    def randint(self, a: int, b: int) -> int:
        """Generate random integer in [a, b]."""
        range_size = b - a + 1
        return a + (self.next() % range_size)
    
    def choice(self, seq: list[Any]) -> Any:
        """Choose random element from sequence."""
        if not seq:
            raise IndexError("Cannot choose from empty sequence")
        
        idx = self.next() % len(seq)
        return seq[idx]
    
    def shuffle(self, seq: list[Any]) -> None:
        """Shuffle sequence in place."""
        for i in range(len(seq) - 1, 0, -1):
            j = self.next() % (i + 1)
            seq[i], seq[j] = seq[j], seq[i]


class SeededRNG:
    """Seedable RNG for reproducible poker simulations."""
    
    def __init__(self, seed: Optional[int] = None) -> None:
        """Initialize RNG with optional seed."""
        self.seed = seed or 0
        self._rng = Mulberry32(self.seed)
        self._random = random.Random(self.seed)
    
    def set_seed(self, seed: int) -> None:
        """Reset with new seed."""
        self.seed = seed
        self._rng = Mulberry32(seed)
        self._random.seed(seed)
    
    def randint(self, a: int, b: int) -> int:
        """Generate random integer in [a, b]."""
        return self._rng.randint(a, b)
    
    def random(self) -> float:
        """Generate random float in [0, 1)."""
        return self._rng.next_float()
    
    def choice(self, seq: list[Any]) -> Any:
        """Choose random element."""
        return self._rng.choice(seq)
    
    def shuffle(self, seq: list[Any]) -> None:
        """Shuffle sequence."""
        self._rng.shuffle(seq)
    
    def sample(self, population: list[Any], k: int) -> list[Any]:
        """Sample k elements without replacement."""
        if k > len(population):
            raise ValueError("Sample size cannot exceed population")
        
        population_copy = population.copy()
        sample = []
        
        for _ in range(k):
            idx = self._rng.next() % len(population_copy)
            sample.append(population_copy.pop(idx))
        
        return sample
    
    def shuffle_deck(self, deck: Optional[list[str]] = None) -> list[str]:
        """Shuffle a standard poker deck."""
        if deck is None:
            suits = "cdhs"
            ranks = "23456789TJQKA"
            deck = [f"{rank}{suit}" for rank in ranks for suit in suits]
        
        deck_copy = deck.copy()
        self.shuffle(deck_copy)
        return deck_copy
    
    def deal_hole_cards(self, num_players: int) -> list[list[str]]:
        """Deal hole cards to players."""
        deck = self.shuffle_deck()
        hole_cards = []
        
        for i in range(num_players):
            hole_cards.append([deck[i * 2], deck[i * 2 + 1]])
        
        return hole_cards
    
    def deal_community_cards(self, deck: list[str], num_cards: int) -> list[str]:
        """Deal community cards."""
        # Skip burn cards in real poker
        cards = []
        used = set()
        
        idx = 0
        while len(cards) < num_cards and idx < len(deck):
            if deck[idx] not in used:
                cards.append(deck[idx])
                used.add(deck[idx])
            idx += 1
        
        return cards


def create_reproducible_sequence(
    seed: int,
    length: int,
    max_value: int = 100,
) -> list[int]:
    """Create reproducible random sequence."""
    rng = SeededRNG(seed)
    return [rng.randint(0, max_value) for _ in range(length)]


def create_reproducible_shuffles(
    items: list[Any],
    num_shuffles: int,
    seed: int,
) -> list[list[Any]]:
    """Create reproducible shuffles of items."""
    rng = SeededRNG(seed)
    shuffles = []
    
    for _ in range(num_shuffles):
        shuffled = items.copy()
        rng.shuffle(shuffled)
        shuffles.append(shuffled)
    
    return shuffles
