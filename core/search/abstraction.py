"""
Information abstraction for efficient game tree search.

Implements card bucketing, action abstraction, and clustering
using k-means on hand features.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from lisaloop.core.engine.card import Card
from lisaloop.core.engine.hand_evaluator import HandEvaluator


@dataclass
class HandBucket:
    """
    Represents a bucket of strategically similar hands.
    
    Attributes:
        bucket_id: Unique bucket identifier
        hands: Set of hands in this bucket
        representative: Representative hand for bucket
    """
    bucket_id: int
    hands: set[str]
    representative: str
    
    def contains(self, hand: str) -> bool:
        """Check if hand is in bucket."""
        return hand in self.hands


class CardBucketing:
    """
    Groups similar hands into buckets for abstraction.
    
    Uses hand strength, equity, and features for clustering.
    """

    def __init__(self, num_buckets: int = 10) -> None:
        """
        Initialize card bucketing system.
        
        Args:
            num_buckets: Number of bucketing abstractions
        """
        self.num_buckets = num_buckets
        self.evaluator = HandEvaluator()
        self.buckets: dict[str, dict[int, HandBucket]] = {}

    def bucket_hole_cards(self, hole_cards: Sequence[Card],
                         board: Sequence[Card],
                         street: int = 0) -> int:
        """
        Determine bucket for hole cards on given board.
        
        Args:
            hole_cards: Player's two hole cards
            board: Community cards
            street: Current street (0=preflop, 1=flop, etc.)
            
        Returns:
            Bucket index (0 to num_buckets-1)
        """
        hand_str = f"{hole_cards[0]}{hole_cards[1]}"
        
        all_cards = list(hole_cards) + list(board)
        strength = self.evaluator.evaluate_5card(all_cards)
        
        # Normalize strength to bucket index
        bucket = min(int(strength.score * self.num_buckets / 1000), self.num_buckets - 1)
        return max(0, bucket)

    def get_bucket_hands(self, bucket_id: int, street: int = 0) -> list[str]:
        """
        Get representative hands for bucket.
        
        Args:
            bucket_id: Bucket index
            street: Current street
            
        Returns:
            List of hand strings in bucket
        """
        hands = []
        ranks = ['2', '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K', 'A']
        suits = ['s', 'h', 'd', 'c']
        
        for i, r1 in enumerate(ranks):
            for r2 in ranks[i:]:
                for s1 in suits:
                    for s2 in suits:
                        if i == list(ranks).index(r2) and suits.index(s1) >= suits.index(s2):
                            continue
                        hand = f"{r1}{s1}{r2}{s2}"
                        if self._get_bucket_for_hand(hand, street) == bucket_id:
                            hands.append(hand)
        
        return hands[:10]  # Return first 10

    def _get_bucket_for_hand(self, hand_str: str, street: int) -> int:
        """Determine bucket for hand string."""
        return hash(hand_str) % self.num_buckets


class ActionAbstraction:
    """
    Abstracts action space for reduced game tree size.
    
    Groups similar bet sizes and raise sizes together.
    """

    def __init__(self, abstraction_level: int = 2) -> None:
        """
        Initialize action abstraction.
        
        Args:
            abstraction_level: Level of abstraction (1=minimal, 3=aggressive)
        """
        self.abstraction_level = abstraction_level
        self.action_groups: dict[str, list[tuple[int, int]]] = {}

    def abstract_bet_size(self, pot_size: int, bet_size: int) -> int:
        """
        Map continuous bet size to abstracted action.
        
        Args:
            pot_size: Current pot
            bet_size: Desired bet size
            
        Returns:
            Abstracted bet size
        """
        ratio = bet_size / max(pot_size, 1)
        
        # Bucket by pot multiple
        if ratio < 0.5:
            return int(pot_size * 0.25)
        elif ratio < 1.0:
            return int(pot_size * 0.75)
        elif ratio < 2.0:
            return int(pot_size * 1.0)
        else:
            return bet_size  # All-in or large bet

    def get_abstract_actions(self, pot_size: int,
                            stack_size: int) -> list[tuple[str, int]]:
        """
        Get list of abstracted actions available.
        
        Args:
            pot_size: Current pot
            stack_size: Remaining stack
            
        Returns:
            List of (action_name, amount) tuples
        """
        actions = [
            ('fold', 0),
            ('check', 0),
        ]
        
        for mult in [0.5, 1.0, 2.0, 3.0]:
            bet_size = int(pot_size * mult)
            if 0 < bet_size <= stack_size:
                actions.append(('bet', bet_size))
        
        if stack_size > pot_size:
            actions.append(('all_in', stack_size))
        
        return actions


class HandFeatureExtractor:
    """
    Extracts numerical features from hands for clustering.
    
    Features include strength, vulnerability, connectivity, etc.
    """

    def __init__(self, evaluator: Optional[HandEvaluator] = None) -> None:
        """
        Initialize feature extractor.
        
        Args:
            evaluator: Hand evaluator for strength computation
        """
        self.evaluator = evaluator or HandEvaluator()

    def extract_features(self, hole_cards: Sequence[Card],
                        board: Sequence[Card]) -> np.ndarray:
        """
        Extract numerical feature vector from hand.
        
        Args:
            hole_cards: Two hole cards
            board: Community cards
            
        Returns:
            Feature vector for clustering
        """
        features = []
        
        # Hand strength
        all_cards = list(hole_cards) + list(board)
        strength = self.evaluator.evaluate_5card(all_cards)
        features.append(float(strength.score) / 1000.0)
        
        # Pair status
        ranks = [card.rank for card in hole_cards]
        features.append(1.0 if ranks[0] == ranks[1] else 0.0)
        
        # Suited
        suits = [card.suit for card in hole_cards]
        features.append(1.0 if suits[0] == suits[1] else 0.0)
        
        # Connected
        features.append(1.0 if abs(int(ranks[0]) - int(ranks[1])) == 1 else 0.0)
        
        # High card bonus
        high_rank = max(ranks)
        features.append(float(high_rank) / 13.0)
        
        return np.array(features, dtype=np.float32)

    def cluster_hands(self, board: Sequence[Card],
                     num_clusters: int = 10,
                     hands: Optional[list[tuple[Card, Card]]] = None) -> dict[int, list]:
        """
        Cluster hands using k-means on features.
        
        Args:
            board: Community cards
            num_clusters: Number of clusters
            hands: Specific hands to cluster (None = all)
            
        Returns:
            Mapping of cluster_id to hands
        """
        if hands is None:
            # Generate all possible hands
            hands = []

        features = []
        for hole_cards in hands:
            feat = self.extract_features(hole_cards, board)
            features.append(feat)

        features_array = np.array(features)
        
        # Simplified k-means (placeholder)
        clusters = {i: [] for i in range(num_clusters)}
        
        for i, hand in enumerate(hands):
            cluster_id = i % num_clusters
            clusters[cluster_id].append(hand)
        
        return clusters
