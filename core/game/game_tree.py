"""
Game tree representation with information sets and node types.

Provides game tree structure with chance nodes, terminal nodes,
and decision nodes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Protocol, Sequence, Tuple

import numpy as np

from lisaloop.core.engine.card import Card
from lisaloop.core.game.information_set import InformationSet


class GameNode(ABC):
    """
    Abstract base class for game tree nodes.
    
    Supports decision nodes, chance nodes, and terminal nodes.
    """

    @abstractmethod
    def is_terminal(self) -> bool:
        """Check if node is terminal."""
        pass

    @abstractmethod
    def is_chance_node(self) -> bool:
        """Check if node is a chance node."""
        pass

    @abstractmethod
    def get_player_to_move(self) -> Optional[int]:
        """Get player to move (None for chance nodes)."""
        pass

    @abstractmethod
    def get_legal_actions(self) -> list[str]:
        """Get legal actions."""
        pass

    @abstractmethod
    def get_child(self, action: str) -> GameNode:
        """Get child node for action."""
        pass

    @abstractmethod
    def payoff(self, player: int) -> float:
        """Get payoff for player (only for terminal nodes)."""
        pass


class DecisionNode(GameNode):
    """
    Decision node where a player chooses an action.
    
    Attributes:
        player: Acting player index
        infoset: Information set
        legal_actions: Available actions
        children: Child nodes
        parent: Parent node
    """

    def __init__(self, player: int, infoset: InformationSet,
                 legal_actions: Sequence[str],
                 parent: Optional[GameNode] = None) -> None:
        """
        Initialize decision node.
        
        Args:
            player: Player to move
            infoset: Information set
            legal_actions: Available actions
            parent: Parent node
        """
        self.player = player
        self.infoset = infoset
        self.legal_actions = list(legal_actions)
        self.children: dict[str, GameNode] = {}
        self.parent = parent

    def is_terminal(self) -> bool:
        """Decision nodes are not terminal."""
        return False

    def is_chance_node(self) -> bool:
        """Decision nodes are not chance nodes."""
        return False

    def get_player_to_move(self) -> int:
        """Return player to move."""
        return self.player

    def get_legal_actions(self) -> list[str]:
        """Return legal actions."""
        return self.legal_actions

    def get_infoset(self) -> InformationSet:
        """Return information set."""
        return self.infoset

    def get_child(self, action: str) -> GameNode:
        """Get or create child node."""
        if action not in self.children:
            raise ValueError(f"Unknown action: {action}")
        return self.children[action]

    def set_child(self, action: str, child: GameNode) -> None:
        """Set child node for action."""
        if action not in self.legal_actions:
            raise ValueError(f"Illegal action: {action}")
        self.children[action] = child

    def payoff(self, player: int) -> float:
        """Decision nodes have no payoff."""
        raise RuntimeError("Cannot get payoff from decision node")


class ChanceNode(GameNode):
    """
    Chance node representing random events (card dealing).
    
    Attributes:
        outcomes: Possible outcomes and their probabilities
        children: Child nodes
        parent: Parent node
    """

    def __init__(self, outcomes: Sequence[Tuple[str, float]],
                 parent: Optional[GameNode] = None) -> None:
        """
        Initialize chance node.
        
        Args:
            outcomes: List of (outcome, probability) tuples
            parent: Parent node
        """
        self.outcomes = list(outcomes)
        self.children: dict[str, GameNode] = {}
        self.parent = parent

    def is_terminal(self) -> bool:
        """Chance nodes are not terminal."""
        return False

    def is_chance_node(self) -> bool:
        """Chance nodes are chance nodes."""
        return True

    def get_player_to_move(self) -> None:
        """Chance nodes have no player to move."""
        return None

    def get_legal_actions(self) -> list[str]:
        """Return possible outcomes."""
        return [outcome for outcome, _ in self.outcomes]

    def get_chance_probs(self) -> Sequence[Tuple[str, float]]:
        """Get outcome probabilities."""
        return self.outcomes

    def get_child(self, outcome: str) -> GameNode:
        """Get child node for outcome."""
        if outcome not in self.children:
            raise ValueError(f"Unknown outcome: {outcome}")
        return self.children[outcome]

    def set_child(self, outcome: str, child: GameNode) -> None:
        """Set child node for outcome."""
        valid_outcomes = [o for o, _ in self.outcomes]
        if outcome not in valid_outcomes:
            raise ValueError(f"Invalid outcome: {outcome}")
        self.children[outcome] = child

    def payoff(self, player: int) -> float:
        """Chance nodes have no payoff."""
        raise RuntimeError("Cannot get payoff from chance node")


class TerminalNode(GameNode):
    """
    Terminal node representing end of game.
    
    Attributes:
        payoffs: Payoff for each player
    """

    def __init__(self, payoffs: Sequence[float]) -> None:
        """
        Initialize terminal node.
        
        Args:
            payoffs: Payoff for each player
        """
        self.payoffs = list(payoffs)

    def is_terminal(self) -> bool:
        """Terminal nodes are terminal."""
        return True

    def is_chance_node(self) -> bool:
        """Terminal nodes are not chance nodes."""
        return False

    def get_player_to_move(self) -> None:
        """Terminal nodes have no player to move."""
        return None

    def get_legal_actions(self) -> list[str]:
        """Terminal nodes have no actions."""
        return []

    def get_child(self, action: str) -> GameNode:
        """Terminal nodes have no children."""
        raise RuntimeError("Cannot get child of terminal node")

    def payoff(self, player: int) -> float:
        """Return payoff for player."""
        if player >= len(self.payoffs):
            raise ValueError(f"Invalid player index: {player}")
        return self.payoffs[player]


class GameTree:
    """
    Complete game tree for poker variant.
    
    Manages root node and provides utility methods for traversal.
    """

    def __init__(self, root: GameNode, num_players: int) -> None:
        """
        Initialize game tree.
        
        Args:
            root: Root node of tree
            num_players: Number of players
        """
        self.root = root
        self.num_players = num_players
        self.node_count = 0
        self.infoset_count = 0

    def count_nodes(self, node: Optional[GameNode] = None) -> int:
        """Count total nodes in tree."""
        if node is None:
            node = self.root

        if node.is_terminal():
            return 1

        count = 1
        for action in node.get_legal_actions():
            child = node.get_child(action)
            count += self.count_nodes(child)

        return count

    def count_information_sets(self) -> int:
        """Count distinct information sets."""
        infosets = set()
        self._collect_infosets(self.root, infosets)
        return len(infosets)

    def _collect_infosets(self, node: GameNode, infosets: set) -> None:
        """Recursively collect information sets."""
        if isinstance(node, DecisionNode):
            infosets.add(node.infoset.get_key())

        if node.is_terminal():
            return

        for action in node.get_legal_actions():
            child = node.get_child(action)
            self._collect_infosets(child, infosets)

    def get_depth(self, node: Optional[GameNode] = None,
                 current_depth: int = 0) -> int:
        """Get maximum depth of tree."""
        if node is None:
            node = self.root

        if node.is_terminal():
            return current_depth

        max_depth = current_depth
        for action in node.get_legal_actions():
            child = node.get_child(action)
            depth = self.get_depth(child, current_depth + 1)
            max_depth = max(max_depth, depth)

        return max_depth
