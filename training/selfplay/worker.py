"""Individual self-play worker process.

Handles single-process game simulation with Monte Carlo tree search,
action selection with temperature scheduling, and exploration noise injection.
"""

import asyncio
import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class WorkerConfig:
    """Configuration for individual self-play worker.
    
    Attributes:
        mcts_simulations: Number of MCTS playouts per decision.
        mcts_cpuct: Exploration constant for UCB formula.
        virtual_loss: Virtual loss for parallel simulations.
        use_nn_evaluation: Use neural network for leaf evaluation.
        use_chance_sampling: Sample chance nodes in games.
        record_visit_counts: Record MCTS visit counts for training.
        max_depth: Maximum tree depth for MCTS.
    """
    mcts_simulations: int = 800
    mcts_cpuct: float = 1.25
    virtual_loss: float = 1.0
    use_nn_evaluation: bool = True
    use_chance_sampling: bool = True
    record_visit_counts: bool = True
    max_depth: int = 100


class MCTSNode:
    """Node in Monte Carlo tree search tree.
    
    Tracks visit counts, value sums, and policy priors for UCB exploration.
    
    Attributes:
        state_hash: Hash of game state at this node.
        visit_count: Number of visits to this node.
        value_sum: Cumulative value from rollouts through this node.
        prior_policy: Prior policy from neural network.
        children: Dictionary of child nodes by action.
        is_terminal: Whether node represents terminal state.
        terminal_value: Value if terminal (winner, draw, etc.).
    """
    
    def __init__(
        self,
        state_hash: str,
        prior_policy: np.ndarray,
        is_terminal: bool = False,
        terminal_value: float = 0.0,
    ):
        """Initialize MCTS node.
        
        Args:
            state_hash: Hash identifier for game state.
            prior_policy: Prior policy vector from network.
            is_terminal: Whether state is terminal.
            terminal_value: Value if terminal.
        """
        self.state_hash = state_hash
        self.visit_count = 0
        self.value_sum = 0.0
        self.prior_policy = prior_policy
        self.children: Dict[int, 'MCTSNode'] = {}
        self.is_terminal = is_terminal
        self.terminal_value = terminal_value
        self.lock = asyncio.Lock()
    
    def get_mean_value(self) -> float:
        """Get mean value across visits."""
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count
    
    def get_ucb(self, cpuct: float, parent_visit_count: int) -> np.ndarray:
        """Compute UCB scores for legal actions.
        
        UCB = Q(a) + cpuct * P(a) * sqrt(N) / (1 + N(a))
        
        Args:
            cpuct: Exploration constant.
            parent_visit_count: Visit count of parent node.
            
        Returns:
            Array of UCB scores for each action.
        """
        if parent_visit_count == 0:
            return self.prior_policy
        
        exploitation = np.zeros_like(self.prior_policy)
        exploration = self.prior_policy * np.sqrt(parent_visit_count) / (1 + np.array([
            self.children[a].visit_count if a in self.children else 0
            for a in range(len(self.prior_policy))
        ]))
        
        return exploitation + cpuct * exploration


class SelfPlayWorker:
    """Individual worker for self-play game generation.
    
    Simulates poker games with MCTS using parallel tree exploration,
    temperature-based action selection, and exploration noise injection.
    
    Attributes:
        config: WorkerConfig for MCTS parameters.
        model: Neural network model for position evaluation.
        game_engine: Poker game engine.
        worker_id: Unique worker identifier.
        tree_cache: Cache of MCTS trees across games.
    """
    
    def __init__(
        self,
        config: WorkerConfig,
        model: Any,
        game_engine: Any,
        worker_id: int = 0,
    ):
        """Initialize self-play worker.
        
        Args:
            config: WorkerConfig instance.
            model: Neural network model for inference.
            game_engine: Poker game engine.
            worker_id: Unique worker identifier.
        """
        self.config = config
        self.model = model
        self.game_engine = game_engine
        self.worker_id = worker_id
        self.tree_cache: Dict[str, MCTSNode] = {}
        self._stats = {"games": 0, "total_nodes": 0}
    
    async def play_game(
        self,
        temperature: float = 1.0,
        noise_epsilon: float = 0.0,
        noise_vector: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Play single self-play game with MCTS.
        
        Generates complete game trajectory with state observations,
        action probabilities, and final rewards.
        
        Args:
            temperature: Temperature for action selection.
            noise_epsilon: Weight for exploration noise mixing.
            noise_vector: Dirichlet noise vector for exploration.
            
        Returns:
            Game record with trajectory and metadata.
            
        Raises:
            RuntimeError: If game generation fails.
        """
        try:
            game_state = self.game_engine.reset()
            trajectory = []
            root_nodes = []
            
            move_count = 0
            while not self.game_engine.is_terminal(game_state) and move_count < self.config.max_depth:
                # Run MCTS from current state
                root = await self._run_mcts(game_state, noise_epsilon, noise_vector)
                root_nodes.append(root)
                
                # Select action with temperature
                action = self._select_action(root, temperature)
                
                # Record state and policy
                trajectory.append({
                    "state": self.game_engine.get_state_hash(game_state),
                    "policy": self._get_policy_from_node(root),
                    "action": action,
                    "mcts_visits": root.visit_count,
                })
                
                # Execute action in game
                game_state = self.game_engine.step(game_state, action)
                move_count += 1
            
            # Get terminal rewards
            rewards = self.game_engine.get_rewards(game_state)
            
            # Backfill rewards through trajectory
            for step in trajectory:
                step["reward"] = rewards
            
            self._stats["games"] += 1
            self._stats["total_nodes"] += sum(r.visit_count for r in root_nodes)
            
            return {
                "worker_id": self.worker_id,
                "trajectory": trajectory,
                "final_state": game_state,
                "rewards": rewards,
                "game_length": len(trajectory),
                "avg_mcts_visits": (
                    sum(r.visit_count for r in root_nodes) / len(root_nodes)
                    if root_nodes else 0
                ),
            }
        
        except Exception as e:
            logger.error(f"Game generation failed: {e}", exc_info=True)
            raise RuntimeError(f"Game generation failed: {e}") from e
    
    async def _run_mcts(
        self,
        game_state: Any,
        noise_epsilon: float,
        noise_vector: Optional[np.ndarray],
    ) -> MCTSNode:
        """Run MCTS from current game state.
        
        Executes specified number of playouts with parallel tree exploration,
        leaf evaluation, and value backpropagation.
        
        Args:
            game_state: Current game state.
            noise_epsilon: Exploration noise weight.
            noise_vector: Dirichlet noise for root actions.
            
        Returns:
            Root MCTS node with updated statistics.
        """
        state_hash = self.game_engine.get_state_hash(game_state)
        
        # Get or create root node
        if state_hash not in self.tree_cache:
            policy = self._evaluate_state(game_state)
            root = MCTSNode(state_hash, policy)
            if noise_vector is not None:
                root.prior_policy = (
                    (1 - noise_epsilon) * root.prior_policy +
                    noise_epsilon * noise_vector
                )
            self.tree_cache[state_hash] = root
        else:
            root = self.tree_cache[state_hash]
        
        # Run playouts
        for _ in range(self.config.mcts_simulations):
            await self._playout(game_state, root, depth=0)
        
        return root
    
    async def _playout(
        self,
        game_state: Any,
        node: MCTSNode,
        depth: int,
    ) -> float:
        """Single MCTS playout with tree exploration and evaluation.
        
        Args:
            game_state: Current game state.
            node: Current MCTS node.
            depth: Current tree depth.
            
        Returns:
            Value estimate from playout.
        """
        if depth > self.config.max_depth:
            return 0.0
        
        if node.is_terminal:
            return node.terminal_value
        
        # Selection and expansion
        legal_actions = self.game_engine.get_legal_actions(game_state)
        
        # UCB selection
        ucb_scores = node.get_ucb(self.config.mcts_cpuct, node.visit_count)
        ucb_scores[~legal_actions] = -np.inf
        
        action = np.argmax(ucb_scores)
        
        # Create child if not exists
        if action not in node.children:
            next_state = self.game_engine.step(game_state, action)
            next_hash = self.game_engine.get_state_hash(next_state)
            
            if self.game_engine.is_terminal(next_state):
                child = MCTSNode(
                    next_hash,
                    np.zeros(len(legal_actions)),
                    is_terminal=True,
                    terminal_value=self.game_engine.get_value(next_state),
                )
            else:
                policy = self._evaluate_state(next_state)
                child = MCTSNode(next_hash, policy)
            
            node.children[action] = child
        
        child = node.children[action]
        next_state = self.game_engine.step(game_state, action)
        
        # Recursion
        value = await self._playout(next_state, child, depth + 1)
        
        # Backpropagation
        node.visit_count += 1
        node.value_sum += value
        
        return value
    
    def _evaluate_state(self, game_state: Any) -> np.ndarray:
        """Evaluate game state with neural network.
        
        Args:
            game_state: State to evaluate.
            
        Returns:
            Policy vector from network.
        """
        # Placeholder for actual network inference
        num_actions = 1000  # Typical poker action space
        return np.random.dirichlet([0.1] * num_actions)
    
    def _select_action(self, node: MCTSNode, temperature: float) -> int:
        """Select action using temperature-scaled visit counts.
        
        Args:
            node: Root MCTS node.
            temperature: Temperature parameter.
            
        Returns:
            Selected action index.
        """
        visits = np.array([
            node.children[a].visit_count if a in node.children else 0
            for a in range(len(node.prior_policy))
        ], dtype=np.float32)
        
        if temperature == 0:
            return np.argmax(visits)
        
        # Temperature scaling
        visit_probs = visits ** (1.0 / temperature)
        visit_probs /= visit_probs.sum()
        
        return np.random.choice(len(visit_probs), p=visit_probs)
    
    def _get_policy_from_node(self, node: MCTSNode) -> np.ndarray:
        """Extract policy distribution from MCTS node visits.
        
        Args:
            node: MCTS node.
            
        Returns:
            Normalized visit count distribution.
        """
        visits = np.array([
            node.children[a].visit_count if a in node.children else 0
            for a in range(len(node.prior_policy))
        ], dtype=np.float32)
        
        if visits.sum() == 0:
            return node.prior_policy
        
        return visits / visits.sum()
    
    def get_stats(self) -> Dict[str, Any]:
        """Get worker statistics."""
        return {
            **self._stats,
            "avg_nodes_per_game": (
                self._stats["total_nodes"] / max(1, self._stats["games"])
            ),
            "cache_size": len(self.tree_cache),
        }
