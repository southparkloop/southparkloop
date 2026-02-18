"""
Baseline poker agents for benchmarking evaluation.

Implements:
- Random agent: All decisions uniformly random
- Calling station: Calls most decisions
- TAG (Tight Aggressive): GTO-ish tight ranges, aggressive postflop
- LAG (Loose Aggressive): Wide ranges, aggressive betting
- GTO approximation: Nash equilibrium approximation
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np


class Action(Enum):
    """Poker actions."""

    FOLD = "fold"
    CHECK = "check"
    CALL = "call"
    BET = "bet"
    RAISE = "raise"
    ALL_IN = "all_in"


class Position(Enum):
    """Table positions."""

    UNDER_GUN = "UTG"
    UNDER_GUN_PLUS_ONE = "UTG+1"
    MIDDLE_POSITION = "MP"
    HIJACK = "HJ"
    CUTOFF = "CO"
    BUTTON = "BTN"
    SMALL_BLIND = "SB"
    BIG_BLIND = "BB"


@dataclass(frozen=True)
class GameState:
    """Represents current game state."""

    hole_cards: tuple[str, str]
    board: tuple[str, ...]
    position: Position
    stack_size: float
    pot_size: float
    to_call: float
    opponent_count: int
    street: str  # "preflop", "flop", "turn", "river"


@dataclass(frozen=True)
class ActionDecision:
    """Agent's action decision."""

    action: Action
    amount: float
    confidence: float


class BaselineAgent(ABC):
    """Abstract base for baseline agents."""

    def __init__(self, agent_id: str) -> None:
        """Initialize agent."""
        self.agent_id = agent_id
        self.hand_count = 0
        self.total_profit = 0.0

    @abstractmethod
    def decide(self, state: GameState) -> ActionDecision:
        """
        Decide on action given game state.

        Args:
            state: Current game state

        Returns:
            Action decision with confidence
        """
        ...

    def update_stats(self, profit: float) -> None:
        """Update agent statistics."""
        self.hand_count += 1
        self.total_profit += profit

    def reset(self) -> None:
        """Reset agent statistics."""
        self.hand_count = 0
        self.total_profit = 0.0


class RandomAgent(BaselineAgent):
    """
    Random agent: Makes uniformly random decisions.

    Baseline for "worst case" performance.
    """

    def __init__(self, seed: Optional[int] = None) -> None:
        """Initialize random agent."""
        super().__init__("random")
        self.rng = np.random.RandomState(seed)

    def decide(self, state: GameState) -> ActionDecision:
        """Choose uniformly random action."""
        actions = [Action.FOLD, Action.CHECK, Action.CALL, Action.BET, Action.RAISE]

        if state.to_call == 0:
            actions = [Action.CHECK, Action.BET]
        elif state.to_call > 0:
            actions = [Action.FOLD, Action.CALL, Action.RAISE]

        action = self.rng.choice(actions)
        amount = state.pot_size if action == Action.BET else state.to_call
        confidence = 0.2

        return ActionDecision(action, amount, confidence)


class CallStation(BaselineAgent):
    """
    Calling station: Calls or checks most decisions.

    Baseline for "passive weak" play.
    """

    def decide(self, state: GameState) -> ActionDecision:
        """Prefer checking and calling."""
        if state.to_call == 0:
            return ActionDecision(Action.CHECK, 0.0, 0.9)

        # Call with 70% probability
        if np.random.random() < 0.7:
            return ActionDecision(Action.CALL, state.to_call, 0.8)

        # Fold occasionally
        return ActionDecision(Action.FOLD, 0.0, 0.7)


class TAGAgent(BaselineAgent):
    """
    TAG (Tight Aggressive): GTO-ish tight opening ranges.

    Aggressive postflop play with tight hand selection.
    """

    # Tight opening ranges by position
    OPENING_RANGES = {
        Position.UNDER_GUN: 0.08,
        Position.UNDER_GUN_PLUS_ONE: 0.10,
        Position.MIDDLE_POSITION: 0.12,
        Position.HIJACK: 0.14,
        Position.CUTOFF: 0.18,
        Position.BUTTON: 0.25,
        Position.SMALL_BLIND: 0.35,
        Position.BIG_BLIND: 0.50,
    }

    def decide(self, state: GameState) -> ActionDecision:
        """TAG decision logic."""
        if state.street == "preflop":
            return self._preflop_decision(state)
        else:
            return self._postflop_decision(state)

    def _preflop_decision(self, state: GameState) -> ActionDecision:
        """Preflop TAG decision."""
        range_width = self.OPENING_RANGES.get(state.position, 0.15)
        hand_strength = np.random.random()

        if hand_strength < range_width:
            return ActionDecision(Action.RAISE, state.pot_size * 3, 0.85)

        return ActionDecision(Action.FOLD, 0.0, 0.8)

    def _postflop_decision(self, state: GameState) -> ActionDecision:
        """Postflop TAG decision: aggressive."""
        if state.to_call == 0:
            return ActionDecision(Action.BET, state.pot_size * 0.6, 0.75)

        if state.to_call < state.pot_size * 0.25:
            return ActionDecision(Action.CALL, state.to_call, 0.7)

        return ActionDecision(Action.FOLD, 0.0, 0.65)


class LAGAgent(BaselineAgent):
    """
    LAG (Loose Aggressive): Wide opening ranges, aggressive betting.

    Baseline for "aggressive exploitative" play.
    """

    # Loose opening ranges by position
    OPENING_RANGES = {
        Position.UNDER_GUN: 0.15,
        Position.UNDER_GUN_PLUS_ONE: 0.20,
        Position.MIDDLE_POSITION: 0.25,
        Position.HIJACK: 0.35,
        Position.CUTOFF: 0.45,
        Position.BUTTON: 0.55,
        Position.SMALL_BLIND: 0.65,
        Position.BIG_BLIND: 0.70,
    }

    def decide(self, state: GameState) -> ActionDecision:
        """LAG decision logic."""
        if state.street == "preflop":
            return self._preflop_decision(state)
        else:
            return self._postflop_decision(state)

    def _preflop_decision(self, state: GameState) -> ActionDecision:
        """Preflop LAG decision: loose raises."""
        range_width = self.OPENING_RANGES.get(state.position, 0.40)
        hand_strength = np.random.random()

        if hand_strength < range_width:
            return ActionDecision(Action.RAISE, state.pot_size * 2.5, 0.70)

        if hand_strength < range_width + 0.15:
            return ActionDecision(Action.CALL, state.to_call, 0.60)

        return ActionDecision(Action.FOLD, 0.0, 0.65)

    def _postflop_decision(self, state: GameState) -> ActionDecision:
        """Postflop LAG decision: very aggressive."""
        if state.to_call == 0:
            # Always bet/raise
            return ActionDecision(Action.BET, state.pot_size * 0.8, 0.65)

        if state.to_call < state.pot_size * 0.5:
            # Aggressive raise with wide range
            return ActionDecision(Action.RAISE, state.to_call * 2, 0.55)

        return ActionDecision(Action.CALL, state.to_call, 0.50)


class GTOApproximation(BaselineAgent):
    """
    GTO Approximation: Simplified Nash equilibrium strategy.

    Uses mixed strategy approximations for balanced play.
    """

    # Simplified GTO ranges (preflop)
    GTO_RANGES = {
        Position.UNDER_GUN: {"raise": 0.06, "call": 0.02},
        Position.CUTOFF: {"raise": 0.12, "call": 0.04},
        Position.BUTTON: {"raise": 0.20, "call": 0.08},
        Position.SMALL_BLIND: {"raise": 0.25, "call": 0.10},
        Position.BIG_BLIND: {"raise": 0.00, "call": 0.25},
    }

    def decide(self, state: GameState) -> ActionDecision:
        """GTO-ish decision logic."""
        if state.street == "preflop":
            return self._preflop_decision(state)
        else:
            return self._postflop_decision(state)

    def _preflop_decision(self, state: GameState) -> ActionDecision:
        """Preflop GTO decision: mixed strategy."""
        ranges = self.GTO_RANGES.get(
            state.position, {"raise": 0.10, "call": 0.05}
        )
        hand_strength = np.random.random()

        raise_threshold = ranges["raise"]
        call_threshold = raise_threshold + ranges["call"]

        if hand_strength < raise_threshold:
            return ActionDecision(Action.RAISE, state.pot_size * 2.5, 0.80)
        elif hand_strength < call_threshold:
            return ActionDecision(Action.CALL, state.to_call, 0.75)

        return ActionDecision(Action.FOLD, 0.0, 0.80)

    def _postflop_decision(self, state: GameState) -> ActionDecision:
        """Postflop GTO decision: balanced frequencies."""
        if state.to_call == 0:
            # Check balanced range
            if np.random.random() < 0.35:
                return ActionDecision(Action.BET, state.pot_size * 0.5, 0.75)
            return ActionDecision(Action.CHECK, 0.0, 0.75)

        # Mixed calling/folding based on odds
        pot_odds = state.to_call / (state.pot_size + state.to_call)
        call_range = 0.4 + (0.4 * pot_odds)

        if np.random.random() < call_range:
            return ActionDecision(Action.CALL, state.to_call, 0.70)

        return ActionDecision(Action.FOLD, 0.0, 0.70)
