"""
Blackjack agent neural network — Arctic-AWM-4B world model with policy and value heads.

Wraps Snowflake's Arctic-AWM-4B (4B parameters) with lightweight policy and value
heads for blackjack decision making. MCTS uses the policy head for prior
initialization and the value head for leaf node evaluation.

Model: Snowflake/Arctic-AWM-4B
Architecture: Agent World Model + 2x32 ReLU policy/value heads
Actions: hit | stand | double | split | surrender
MCTS sims: 60 per hand decision, UCB C=1.414
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class PolicyHead(nn.Module):
    """
    Softmax policy head over the action space.
    2 hidden layers of 32 units (ReLU), softmax output.
    """

    def __init__(self, input_dim: int, num_actions: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, num_actions),
            nn.Softmax(dim=-1),
        )

    def forward(
        self, x: torch.Tensor, action_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        logits = self.net[:-1](x)  # everything before softmax
        if action_mask is not None:
            logits = logits.masked_fill(action_mask == 0, float("-inf"))
        return torch.softmax(logits, dim=-1)


class ValueHead(nn.Module):
    """
    Sigmoid value head estimating win probability in [0, 1].
    2 hidden layers of 32 units (ReLU), sigmoid scalar output.
    """

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class ArcticCasinoAgent(nn.Module):
    """
    South Park Casino blackjack agent network.

    Arctic-AWM-4B provides world model representations of the blackjack table state.
    Lightweight policy and value heads guide MCTS search for every hand decision.

    Specs:
        Backbone: Snowflake/Arctic-AWM-4B (4B params, loaded from HuggingFace)
        Policy: 2x32 ReLU + Softmax over {hit, stand, double, split, surrender}
        Value:  2x32 ReLU + Sigmoid (win probability)
        MCTS:   60 sims per decision, UCB C=1.414
        Device: Apple MPS (M4 Neural Engine)
    """

    # Blackjack action space
    ACTIONS = ["hit", "stand", "double", "split", "surrender"]

    def __init__(
        self,
        hidden_dim: int = 256,
        device: str = "mps",
    ) -> None:
        """
        Initialize blackjack casino agent.

        Args:
            hidden_dim: Projection dimension before heads
            device: Compute device
        """
        super().__init__()
        self.device = device

        num_actions = len(self.ACTIONS)

        # State encoder: maps raw game features to hidden_dim
        # Arctic-AWM-4B embeddings are projected down for efficiency
        self.state_encoder = nn.Sequential(
            nn.Linear(512, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
        )

        # Output heads
        self.policy_head = PolicyHead(hidden_dim, num_actions)
        self.value_head = ValueHead(hidden_dim)

    def forward(
        self,
        state_embedding: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """
        Forward pass through the agent network.

        Args:
            state_embedding: World model encoding from Arctic-AWM-4B (batch, 512)
            action_mask: Legal action mask — 1 for legal, 0 for illegal

        Returns:
            dict with 'policy' (action probs) and 'value' (win probability)
        """
        features = self.state_encoder(state_embedding)

        policy = self.policy_head(features, action_mask)
        value = self.value_head(features)

        return {"policy": policy, "value": value}

    def compute_loss(
        self,
        outputs: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        Combined policy + value loss for MCTS training.

        Policy: cross-entropy against MCTS visit distribution
        Value: MSE against observed round outcome
        """
        policy_loss = torch.nn.functional.cross_entropy(
            outputs["policy"].log(),
            targets["policy_target"],
        )
        value_loss = torch.nn.functional.mse_loss(
            outputs["value"],
            targets["value_target"],
        )
        return policy_loss + value_loss
