"""
Deep CFR: Neural network function approximation for CFR.

Uses neural networks to approximate advantage and strategy functions,
enabling efficient learning from fewer iterations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from lisaloop.core.game.information_set import InformationSet
from lisaloop.core.nn.network import PokerAgentNetwork


@dataclass
class AdvantageMemory:
    """
    Memory buffer for advantage learning.
    
    Stores information set features and target advantages
    for training advantage network.
    """
    infoset_features: list[torch.Tensor]
    advantages: list[torch.Tensor]
    weights: list[float]

    def add_sample(self, features: torch.Tensor,
                  advantage: torch.Tensor,
                  weight: float = 1.0) -> None:
        """Add advantage sample to memory."""
        self.infoset_features.append(features)
        self.advantages.append(advantage)
        self.weights.append(weight)

    def sample_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample batch from memory."""
        indices = torch.randperm(len(self.infoset_features))[:batch_size]
        features = torch.stack([self.infoset_features[i] for i in indices])
        advantages = torch.stack([self.advantages[i] for i in indices])
        return features, advantages


class AdvantageNetwork(nn.Module):
    """
    Neural network for approximating action advantages.
    
    Maps information sets to advantage vectors for each action.
    """

    def __init__(self, input_dim: int, num_actions: int,
                 hidden_dim: int = 256) -> None:
        """
        Initialize advantage network.
        
        Args:
            input_dim: Information set encoding dimension
            num_actions: Number of possible actions
            hidden_dim: Hidden layer dimension
        """
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_actions)
        )

    def forward(self, infoset_features: torch.Tensor) -> torch.Tensor:
        """
        Predict action advantages.
        
        Args:
            infoset_features: Encoded information set
            
        Returns:
            Advantages for each action
        """
        return self.network(infoset_features)


class StrategyNetwork(nn.Module):
    """
    Neural network for approximating action strategies.
    
    Maps information sets to strategy probabilities.
    """

    def __init__(self, input_dim: int, num_actions: int,
                 hidden_dim: int = 256) -> None:
        """
        Initialize strategy network.
        
        Args:
            input_dim: Information set encoding dimension
            num_actions: Number of possible actions
            hidden_dim: Hidden layer dimension
        """
        super().__init__()
        
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_actions)
        )

    def forward(self, infoset_features: torch.Tensor) -> torch.Tensor:
        """
        Predict action strategies.
        
        Args:
            infoset_features: Encoded information set
            
        Returns:
            Strategy probabilities for each action
        """
        logits = self.network(infoset_features)
        return torch.softmax(logits, dim=-1)


class DeepCFRSolver:
    """
    Deep CFR solver using neural function approximation.
    
    Trains advantage and strategy networks to approximate CFR solutions
    with fewer iterations.
    """

    def __init__(self, input_dim: int, num_actions: int,
                 device: str = 'cpu') -> None:
        """
        Initialize Deep CFR solver.
        
        Args:
            input_dim: Information set feature dimension
            num_actions: Number of possible actions
            device: Device to run networks on (cpu or cuda)
        """
        self.device = device
        self.num_actions = num_actions

        self.advantage_network = AdvantageNetwork(input_dim, num_actions).to(device)
        self.strategy_network = StrategyNetwork(input_dim, num_actions).to(device)

        self.advantage_optimizer = torch.optim.Adam(
            self.advantage_network.parameters(), lr=1e-3
        )
        self.strategy_optimizer = torch.optim.Adam(
            self.strategy_network.parameters(), lr=1e-3
        )

        self.advantage_memory = AdvantageMemory([], [], [])
        self.iteration = 0

    def compute_advantages(self, infoset_features: torch.Tensor,
                          regrets: torch.Tensor) -> torch.Tensor:
        """
        Compute advantages using network approximation.
        
        Args:
            infoset_features: Encoded information set
            regrets: Cumulative regrets (optional, for correction)
            
        Returns:
            Action advantages
        """
        advantages = self.advantage_network(infoset_features)
        return advantages

    def update_strategy(self, infoset_features: torch.Tensor,
                       regrets: torch.Tensor) -> torch.Tensor:
        """
        Update strategy based on regrets.
        
        Args:
            infoset_features: Encoded information set
            regrets: Current regrets
            
        Returns:
            Updated strategy probabilities
        """
        # Get strategy from network
        strategy = self.strategy_network(infoset_features)
        return strategy

    def train_advantage_network(self, batch_size: int = 32,
                               num_steps: int = 100) -> float:
        """
        Train advantage network on collected data.
        
        Args:
            batch_size: Batch size for training
            num_steps: Number of training steps
            
        Returns:
            Average training loss
        """
        total_loss = 0.0

        for _ in range(num_steps):
            if len(self.advantage_memory.infoset_features) < batch_size:
                break

            features, advantages = self.advantage_memory.sample_batch(batch_size)
            features = features.to(self.device)
            advantages = advantages.to(self.device)

            # Forward pass
            predictions = self.advantage_network(features)
            loss = torch.nn.functional.mse_loss(predictions, advantages)

            # Backward pass
            self.advantage_optimizer.zero_grad()
            loss.backward()
            self.advantage_optimizer.step()

            total_loss += loss.item()

        return total_loss / max(num_steps, 1)

    def train_strategy_network(self, infoset_features: list[torch.Tensor],
                              target_strategies: list[torch.Tensor],
                              batch_size: int = 32) -> float:
        """
        Train strategy network on target strategies.
        
        Args:
            infoset_features: List of encoded information sets
            target_strategies: Target strategy distributions
            batch_size: Batch size
            
        Returns:
            Training loss
        """
        dataset = list(zip(infoset_features, target_strategies))
        
        total_loss = 0.0
        num_batches = 0

        for i in range(0, len(dataset), batch_size):
            batch = dataset[i:i+batch_size]
            features = torch.stack([x[0] for x in batch]).to(self.device)
            targets = torch.stack([x[1] for x in batch]).to(self.device)

            # Forward pass
            predictions = self.strategy_network(features)
            loss = torch.nn.functional.kl_div(
                torch.log(predictions + 1e-10),
                targets,
                reduction='batchmean'
            )

            # Backward pass
            self.strategy_optimizer.zero_grad()
            loss.backward()
            self.strategy_optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        return total_loss / max(num_batches, 1)

    def get_strategy(self, infoset_features: torch.Tensor) -> torch.Tensor:
        """
        Get strategy for information set.
        
        Args:
            infoset_features: Encoded information set
            
        Returns:
            Strategy probability distribution
        """
        with torch.no_grad():
            infoset_features = infoset_features.to(self.device)
            return self.strategy_network(infoset_features).cpu()
