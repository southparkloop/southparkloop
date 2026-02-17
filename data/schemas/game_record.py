"""Data models for game records, hand histories, and training samples.

Uses Pydantic for automatic validation, serialization, and type safety
across training pipeline components.
"""

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from pydantic import BaseModel, Field, validator


class GameAction(str, Enum):
    """Enumeration of poker actions."""
    FOLD = "fold"
    CHECK = "check"
    CALL = "call"
    BET = "bet"
    RAISE = "raise"
    ALL_IN = "all_in"
    CHECK_RAISE = "check_raise"


class Street(str, Enum):
    """Poker betting streets."""
    PREFLOP = "preflop"
    FLOP = "flop"
    TURN = "turn"
    RIVER = "river"
    SHOWDOWN = "showdown"


class GameAction(BaseModel):
    """Single action in poker game.
    
    Attributes:
        street: Betting street when action occurred.
        actor: Player number (0-indexed) taking action.
        action: Type of action taken.
        amount: Bet/raise amount in cents.
        timestamp: When action occurred.
    """
    street: Street
    actor: int = Field(ge=0, le=8)
    action: GameAction
    amount: float = Field(ge=0)
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    
    class Config:
        frozen = True


class HandHistory(BaseModel):
    """Complete poker hand history.
    
    Records all actions and community cards for a single hand
    with optional chip stacks and pot information.
    
    Attributes:
        hand_id: Unique hand identifier.
        game_id: ID of game hand belongs to.
        button_position: Position of button (0-indexed).
        blinds: (small_blind, big_blind) amounts in cents.
        initial_stacks: List of starting chip stacks.
        player_count: Number of players.
        hole_cards: List of player hole cards (empty for folded players).
        community_cards: Flop, turn, river cards.
        actions: Chronological list of all actions.
        final_pots: Final pot distribution.
        winners: List of winner indices.
        payouts: Final chip amounts for each player.
        hand_length: Total moves in hand.
        timestamp: When hand occurred.
    """
    hand_id: str
    game_id: str
    button_position: int = Field(ge=0)
    blinds: Tuple[float, float] = Field(...)
    initial_stacks: List[float] = Field(...)
    player_count: int = Field(ge=2, le=9)
    hole_cards: List[Optional[Tuple[str, str]]] = Field(...)
    community_cards: Tuple[str, str, str, str, str] = Field(...)
    actions: List[GameAction] = Field(...)
    final_pots: Dict[int, float] = Field(default_factory=dict)
    winners: List[int] = Field(default_factory=list)
    payouts: List[float] = Field(...)
    hand_length: int = Field(ge=0)
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    
    @validator("payouts")
    def validate_payouts(cls, v, values):
        """Verify payouts length matches player count."""
        if "player_count" in values and len(v) != values["player_count"]:
            raise ValueError("payouts length must match player_count")
        return v
    
    @validator("hole_cards")
    def validate_hole_cards(cls, v, values):
        """Verify hole cards length matches player count."""
        if "player_count" in values and len(v) != values["player_count"]:
            raise ValueError("hole_cards length must match player_count")
        return v
    
    class Config:
        frozen = True


class TrainingSample(BaseModel):
    """Single training sample for model training.
    
    Represents state-action-value triple with optional metadata
    for prioritized experience replay and importance sampling.
    
    Attributes:
        state_features: Encoded game state features.
        legal_actions: Mask of legal actions (boolean array).
        action: Action index taken from state.
        policy_target: Target policy vector for supervised learning.
        value_target: Target value estimate (reward-to-go).
        advantage: Advantage estimate (policy gradient).
        importance_weight: Importance sampling weight (PER).
        td_error: Temporal difference error magnitude.
        hand_id: ID of source hand.
        iteration: Training iteration sample was generated.
        timestamp: When sample was created.
    """
    state_features: np.ndarray = Field(...)
    legal_actions: np.ndarray = Field(...)
    action: int = Field(ge=0)
    policy_target: np.ndarray = Field(...)
    value_target: float = Field(...)
    advantage: float = Field(...)
    importance_weight: float = Field(default=1.0, ge=0.0)
    td_error: float = Field(default=0.0, ge=0.0)
    hand_id: Optional[str] = None
    iteration: int = Field(ge=0)
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    
    @validator("legal_actions")
    def validate_legal_actions(cls, v):
        """Verify legal_actions is binary."""
        if not np.all((v == 0) | (v == 1)):
            raise ValueError("legal_actions must be binary (0 or 1)")
        return v
    
    @validator("policy_target")
    def validate_policy_target(cls, v):
        """Verify policy sums to 1."""
        if not np.isclose(v.sum(), 1.0, atol=1e-6):
            raise ValueError("policy_target must sum to 1")
        return v
    
    class Config:
        arbitrary_types_allowed = True
        frozen = True


class GameRecord(BaseModel):
    """Complete record of single poker game.
    
    Aggregates all hands, player information, and game metadata
    for a single game session.
    
    Attributes:
        game_id: Unique game identifier.
        session_id: Poker session identifier.
        game_type: Type of poker (e.g., "NLHE", "PLO").
        num_players: Number of players in game.
        hands: List of hand histories.
        player_types: List of player identifiers (e.g., agent IDs).
        starting_stacks: Initial chip stacks.
        final_stacks: Final chip counts.
        buy_in: Buy-in amount.
        game_duration: Duration in seconds.
        location: Physical or virtual location.
        timestamp: Game start time.
        tags: Arbitrary tags for filtering.
    """
    game_id: str
    session_id: str
    game_type: str
    num_players: int = Field(ge=2, le=9)
    hands: List[HandHistory] = Field(...)
    player_types: List[str] = Field(...)
    starting_stacks: List[float] = Field(...)
    final_stacks: List[float] = Field(...)
    buy_in: float = Field(ge=0)
    game_duration: float = Field(ge=0)
    location: str = Field(default="virtual")
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    tags: Dict[str, str] = Field(default_factory=dict)
    
    @validator("player_types")
    def validate_player_types(cls, v, values):
        """Verify player_types length matches num_players."""
        if "num_players" in values and len(v) != values["num_players"]:
            raise ValueError("player_types length must match num_players")
        return v
    
    @validator("starting_stacks", "final_stacks")
    def validate_stacks(cls, v, values):
        """Verify stack lengths match num_players."""
        if "num_players" in values and len(v) != values["num_players"]:
            raise ValueError("stack length must match num_players")
        if any(s < 0 for s in v):
            raise ValueError("stacks must be non-negative")
        return v
    
    def get_player_winnings(self, player_idx: int) -> float:
        """Calculate net winnings for a player.
        
        Args:
            player_idx: Player index (0-indexed).
            
        Returns:
            Net profit/loss in cents.
        """
        return self.final_stacks[player_idx] - self.starting_stacks[player_idx]
    
    def get_total_hands(self) -> int:
        """Get number of hands played."""
        return len(self.hands)
    
    def to_training_samples(self) -> List[TrainingSample]:
        """Convert game record to training samples.
        
        Extracts state-action-value triples from hand histories
        for model training.
        
        Returns:
            List of TrainingSample objects.
        """
        samples = []
        
        for hand_idx, hand in enumerate(self.hands):
            # Placeholder: actual sample extraction from hand
            pass
        
        return samples
    
    class Config:
        arbitrary_types_allowed = True
        frozen = True
