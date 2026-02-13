"""
Neural network output heads for poker agent.

Provides specialized output heads for policy, value estimation,
and auxiliary learning tasks.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class PolicyHead(nn.Module):
    """
    Policy head for action probability distribution.
    
    Maps hidden representations to action probabilities with
    proper masking of illegal actions.
    """

    def __init__(self, input_dim: int, num_actions: int,
                 hidden_dim: int = 256) -> None:
        """
        Initialize policy head.
        
        Args:
            input_dim: Input feature dimension
            num_actions: Number of possible actions
            hidden_dim: Hidden layer dimension
        """
        super().__init__()
        
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 2, num_actions)
        )

    def forward(self, x: torch.Tensor, 
                action_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute action probabilities.
        
        Args:
            x: Hidden state from backbone
            action_mask: Binary mask for legal actions (optional)
            
        Returns:
            Action probabilities of shape (batch_size, num_actions)
        """
        logits = self.layers(x)
        
        if action_mask is not None:
            # Mask illegal actions
            logits = logits.masked_fill(~action_mask, float('-inf'))
        
        return torch.softmax(logits, dim=-1)


class ValueHead(nn.Module):
    """
    Value head for state value estimation.
    
    Estimates expected game outcome (return) from a state.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 256) -> None:
        """
        Initialize value head.
        
        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden layer dimension
        """
        super().__init__()
        
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Estimate state value.
        
        Args:
            x: Hidden state from backbone
            
        Returns:
            Value estimate of shape (batch_size, 1)
        """
        return self.layers(x)


class AuxiliaryValueHead(nn.Module):
    """
    Auxiliary value heads for multi-task learning.
    
    Predicts hand equity, expected value, and showdown probability
    to improve representation learning.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 128) -> None:
        """
        Initialize auxiliary value head.
        
        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden layer dimension
        """
        super().__init__()
        
        # Shared layers
        self.shared = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True)
        )
        
        # Equity head (0-1)
        self.equity_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
        
        # EV head (unbounded)
        self.ev_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        # Showdown probability head (0-1)
        self.showdown_prob_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Predict auxiliary values.
        
        Args:
            x: Hidden state from backbone
            
        Returns:
            Tuple of (equity, ev, showdown_prob)
        """
        shared_rep = self.shared(x)
        
        equity = self.equity_head(shared_rep)
        ev = self.ev_head(shared_rep)
        showdown_prob = self.showdown_prob_head(shared_rep)
        
        return equity, ev, showdown_prob


class DistributionalValueHead(nn.Module):
    """
    Distributional value head for categorical value distribution.
    
    Predicts value distribution instead of point estimate,
    enabling better risk-aware decision making.
    """

    def __init__(self, input_dim: int, num_atoms: int = 51,
                 hidden_dim: int = 256, v_min: float = -1.0,
                 v_max: float = 1.0) -> None:
        """
        Initialize distributional value head.
        
        Args:
            input_dim: Input feature dimension
            num_atoms: Number of atoms in value distribution
            hidden_dim: Hidden layer dimension
            v_min: Minimum value bound
            v_max: Maximum value bound
        """
        super().__init__()
        
        self.num_atoms = num_atoms
        self.v_min = v_min
        self.v_max = v_max
        
        # Register value supports
        supports = torch.linspace(v_min, v_max, num_atoms)
        self.register_buffer('supports', supports)
        
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 2, num_atoms)
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Predict value distribution.
        
        Args:
            x: Hidden state from backbone
            
        Returns:
            Tuple of (probabilities, atoms) for value distribution
        """
        logits = self.layers(x)
        probabilities = torch.softmax(logits, dim=-1)
        
        return probabilities, self.supports

    def compute_expected_value(self, probabilities: torch.Tensor) -> torch.Tensor:
        """
        Compute expected value from distribution.
        
        Args:
            probabilities: Distribution probabilities
            
        Returns:
            Expected value
        """
        return (probabilities * self.supports).sum(dim=-1, keepdim=True)


class RangeHead(nn.Module):
    """
    Range analysis head for predicting opponent hand ranges.
    
    Outputs probability distribution over hand categories
    or equity buckets.
    """

    def __init__(self, input_dim: int, num_hands: int = 169,
                 hidden_dim: int = 256) -> None:
        """
        Initialize range head.
        
        Args:
            input_dim: Input feature dimension
            num_hands: Number of distinct hand categories
            hidden_dim: Hidden layer dimension
        """
        super().__init__()
        
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 2, num_hands)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict opponent hand range.
        
        Args:
            x: Hidden state from backbone
            
        Returns:
            Hand range probabilities of shape (batch_size, num_hands)
        """
        logits = self.layers(x)
        return torch.softmax(logits, dim=-1)
