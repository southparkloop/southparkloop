"""
State-to-tensor encoding for neural network input.

Converts game state to tensor representation with card planes,
action history, position encoding, and pot/stack information.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from lisaloop.core.engine.card import Card, Rank, Suit
from lisaloop.core.engine.poker_engine import GameState, Street


class StateEncoder(nn.Module):
    """
    Encodes poker game state to tensor representation for neural networks.
    
    Creates multi-channel input planes representing:
    - Card planes (one-hot encoded)
    - Action history
    - Position encoding
    - Pot and stack ratios
    """

    def __init__(self, num_history_steps: int = 10,
                 embedding_dim: int = 64) -> None:
        """
        Initialize state encoder.
        
        Args:
            num_history_steps: Number of previous actions to encode
            embedding_dim: Dimension for position embeddings
        """
        super().__init__()
        self.num_history_steps = num_history_steps
        self.embedding_dim = embedding_dim
        
        # Position embedding
        self.position_embed = nn.Embedding(9, embedding_dim)  # 2 players * 4 streets + 1

    def forward(self, state: GameState, player_idx: int) -> torch.Tensor:
        """
        Encode game state to tensor.
        
        Args:
            state: Current game state
            player_idx: Perspective player index
            
        Returns:
            Encoded state tensor of shape (num_channels, height, width)
        """
        planes = []
        
        # Card planes (52 channels)
        planes.extend(self._encode_cards(state))
        
        # Action history planes
        planes.extend(self._encode_action_history(state))
        
        # Position and street encoding
        planes.extend(self._encode_position(state, player_idx))
        
        # Pot and stack encoding
        planes.extend(self._encode_pot_stack(state, player_idx))
        
        # Concatenate all planes
        output = torch.cat([p.flatten() for p in planes]).float()
        return output

    def _encode_cards(self, state: GameState) -> list[torch.Tensor]:
        """
        Encode card information in 52 planes (one per card).
        
        Each plane is a one-hot indicator for that card's presence
        in hole cards or community cards.
        """
        planes = []
        
        for rank in Rank:
            for suit in Suit:
                plane = torch.zeros(2, 4, dtype=torch.float32)
                
                card = Card(rank, suit)
                
                # Check community cards
                if card in state.community_cards:
                    plane[:, :] = 1.0
                
                # Check hole cards (not revealed to opponent)
                for p_idx, player in enumerate(state.players):
                    if card in player.hole_cards:
                        plane[p_idx, 0] = 1.0
                
                planes.append(plane)
        
        return planes

    def _encode_action_history(self, state: GameState) -> list[torch.Tensor]:
        """
        Encode recent action history as feature channels.
        
        Creates channels representing:
        - Last N actions (bet sizes, types)
        - Aggression metrics
        """
        planes = []
        
        # Action type planes (6 types)
        for _ in range(6):
            planes.append(torch.zeros(2, 4, dtype=torch.float32))
        
        # Encode last actions
        for i, (player_idx, action) in enumerate(state.action_history[-self.num_history_steps:]):
            plane = torch.zeros(2, 4, dtype=torch.float32)
            plane[player_idx, min(i, 3)] = 1.0
            planes.append(plane)
        
        return planes

    def _encode_position(self, state: GameState, player_idx: int) -> list[torch.Tensor]:
        """
        Encode position and street information.
        
        Returns channels for:
        - Player position (button, small blind, big blind)
        - Current street
        """
        planes = []
        
        # Street encoding (4 channels)
        street_plane = torch.zeros(2, 4, dtype=torch.float32)
        street_plane[:, state.street.value] = 1.0
        planes.append(street_plane)
        
        # Position encoding (3 channels for position types)
        for pos_idx in range(3):
            plane = torch.zeros(2, 4, dtype=torch.float32)
            if (state.button_idx + pos_idx) % 2 == player_idx:
                plane[:] = 1.0
            planes.append(plane)
        
        return planes

    def _encode_pot_stack(self, state: GameState, player_idx: int) -> list[torch.Tensor]:
        """
        Encode pot size and stack information normalized by big blind.
        
        Returns channels for:
        - Pot size ratio
        - Stack sizes (log-scaled)
        - Contribution ratios
        """
        planes = []
        
        # Calculate total pot
        total_pot = sum(pot.amount for pot in state.pots)
        bb = max(self.embedding_dim, 1)
        
        # Pot size plane (normalized)
        pot_plane = torch.full((2, 4), total_pot / bb, dtype=torch.float32)
        planes.append(pot_plane)
        
        # Stack size planes
        for p_idx, player in enumerate(state.players):
            stack_plane = torch.full((2, 4), player.stack / bb, dtype=torch.float32)
            planes.append(stack_plane)
        
        # Contribution planes
        for p_idx, player in enumerate(state.players):
            contrib_plane = torch.full((2, 4), player.contributed / max(total_pot, 1), 
                                       dtype=torch.float32)
            planes.append(contrib_plane)
        
        return planes


class PositionalEncoding(nn.Module):
    """
    Positional encoding for sequential action information.
    
    Uses sinusoidal position encoding to represent action sequence positions
    in a way that preserves relative distance information.
    """

    def __init__(self, d_model: int, max_seq_len: int = 100) -> None:
        """
        Initialize positional encoding.
        
        Args:
            d_model: Model dimension
            max_seq_len: Maximum sequence length
        """
        super().__init__()
        
        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(0, max_seq_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                            -(torch.log(torch.tensor(10000.0)) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Add positional encoding to input.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            
        Returns:
            Input with positional encoding added
        """
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len]


class ActionEmbedding(nn.Module):
    """
    Learned embedding for discrete action types and bet sizes.
    """

    def __init__(self, vocab_size: int, embedding_dim: int) -> None:
        """
        Initialize action embedding.
        
        Args:
            vocab_size: Number of distinct actions
            embedding_dim: Embedding dimension
        """
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

    def forward(self, action_indices: torch.Tensor) -> torch.Tensor:
        """
        Embed action indices.
        
        Args:
            action_indices: Tensor of action indices
            
        Returns:
            Embedded actions
        """
        return self.embedding(action_indices)
