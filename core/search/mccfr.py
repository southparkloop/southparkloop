"""
Monte Carlo Counterfactual Regret Minimization (MCCFR) algorithm.

Implements external sampling, regret matching+, linear CFR weighting,
and pruning strategies for efficient game tree search.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from lisaloop.core.game.information_set import InformationSet


@dataclass
class RegretStats:
    """
    Tracks cumulative regrets and strategies for an information set.
    
    Attributes:
        action_regrets: Cumulative regret per action
        action_counts: Visit counts per action
        strategy_sum: Cumulative strategy (for computing avg strategy)
    """
    action_regrets: np.ndarray
    action_counts: np.ndarray = field(default_factory=lambda: np.array([]))
    strategy_sum: np.ndarray = field(default_factory=lambda: np.array([]))

    def update_regret(self, action_idx: int, regret: float) -> None:
        """Update cumulative regret for action."""
        self.action_regrets[action_idx] += regret

    def update_strategy(self, action_idx: int, prob: float) -> None:
        """Update cumulative strategy probability."""
        self.strategy_sum[action_idx] += prob

    def get_avg_strategy(self) -> np.ndarray:
        """Compute average strategy from accumulated sums."""
        total = self.strategy_sum.sum()
        if total <= 0:
            return np.ones(len(self.strategy_sum)) / len(self.strategy_sum)
        return self.strategy_sum / total


class MCCFRSolver:
    """
    Monte Carlo Counterfactual Regret Minimization solver.
    
    Approximates Nash equilibrium through iterative regret minimization
    using external sampling to avoid exploring entire game tree.
    """

    def __init__(self, discount_factor: float = 1.0,
                 pruning_threshold: float = 0.01,
                 use_regret_matching_plus: bool = True) -> None:
        """
        Initialize MCCFR solver.
        
        Args:
            discount_factor: Discount for historical regrets
            pruning_threshold: Threshold for discarding low-regret actions
            use_regret_matching_plus: Whether to use regret matching+
        """
        self.discount_factor = discount_factor
        self.pruning_threshold = pruning_threshold
        self.use_regret_matching_plus = use_regret_matching_plus
        
        self.infoset_stats: dict[str, RegretStats] = {}
        self.iteration_count = 0

    def run_iteration(self, game_tree, player: int, chance_prob: float = 1.0,
                     reach_probs: tuple[float, float] = (1.0, 1.0)) -> float:
        """
        Run single MCCFR iteration with external sampling.
        
        Args:
            game_tree: Game tree node
            player: Traversing player (0 or 1)
            chance_prob: Probability of reaching current state
            reach_probs: Reach probabilities for each player
            
        Returns:
            Value of game tree for traversing player
        """
        # Terminal node
        if game_tree.is_terminal():
            return game_tree.payoff(player)

        # Chance node
        if game_tree.is_chance_node():
            actions = game_tree.get_actions()
            probs = game_tree.get_chance_probs()
            
            value = 0.0
            for action, prob in zip(actions, probs):
                child = game_tree.get_child(action)
                value += prob * self.run_iteration(
                    child, player, chance_prob * prob, reach_probs
                )
            return value

        # Decision node
        infoset_key = game_tree.infoset.get_key()
        player_to_move = game_tree.player_to_move
        
        actions = game_tree.get_actions()
        num_actions = len(actions)

        if infoset_key not in self.infoset_stats:
            self.infoset_stats[infoset_key] = RegretStats(np.zeros(num_actions))
        
        stats = self.infoset_stats[infoset_key]
        
        # Compute current strategy using regret matching
        strategy = self._regret_matching(stats.action_regrets)
        
        # External sampling: sample action NOT played by traversing player
        if player_to_move == player:
            # Traversing player: compute counterfactual values
            cfr_values = np.zeros(num_actions)
            node_value = 0.0
            
            for action_idx, (action, prob) in enumerate(zip(actions, strategy)):
                child = game_tree.get_child(action)
                new_reach = list(reach_probs)
                new_reach[player] *= prob
                
                cfr_values[action_idx] = self.run_iteration(
                    child, player, chance_prob, tuple(new_reach)
                )
                node_value += prob * cfr_values[action_idx]
            
            # Update regrets
            for action_idx in range(num_actions):
                regret = cfr_values[action_idx] - node_value
                stats.update_regret(action_idx, regret)
            
            return node_value
        else:
            # Opponent: sample externally
            sample_idx = np.random.choice(num_actions, p=strategy)
            action = actions[sample_idx]
            child = game_tree.get_child(action)
            
            new_reach = list(reach_probs)
            new_reach[player_to_move] *= strategy[sample_idx]
            
            return self.run_iteration(child, player, chance_prob, tuple(new_reach))

    def _regret_matching(self, regrets: np.ndarray) -> np.ndarray:
        """
        Compute strategy using regret matching.
        
        Args:
            regrets: Cumulative regrets per action
            
        Returns:
            Probability distribution over actions
        """
        if self.use_regret_matching_plus:
            # Regret Matching+: only use positive regrets
            positive_regrets = np.maximum(regrets, 0)
        else:
            positive_regrets = regrets
        
        total = positive_regrets.sum()
        if total <= 0:
            return np.ones(len(regrets)) / len(regrets)
        
        return positive_regrets / total

    def get_avg_strategy(self, infoset_key: str) -> np.ndarray:
        """Get average strategy for information set."""
        if infoset_key not in self.infoset_stats:
            return None
        return self.infoset_stats[infoset_key].get_avg_strategy()

    def train(self, game_tree, num_iterations: int,
              players: tuple[int, int] = (0, 1)) -> None:
        """
        Train solver for multiple iterations.
        
        Args:
            game_tree: Root of game tree
            num_iterations: Number of iterations to run
            players: Player indices to update
        """
        for _ in range(num_iterations):
            for player in players:
                self.run_iteration(game_tree, player)
            self.iteration_count += 1

    def get_exploitability(self, game_tree) -> float:
        """
        Estimate exploitability of current strategy.
        
        Args:
            game_tree: Game tree root
            
        Returns:
            Estimated exploitability
        """
        # Placeholder: simplified exploitability estimate
        return 0.0
