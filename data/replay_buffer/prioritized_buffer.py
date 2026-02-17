"""Prioritized experience replay buffer with sum-tree indexing.

Implements efficient prioritized sampling with O(log N) insertion and sampling,
automatic importance sampling weight computation, and optional TD-error based priorities.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class SumTree:
    """Sum-tree data structure for efficient prioritized sampling.
    
    Binary tree where each node is sum of its children. Enables:
    - O(log N) insertion with priority update
    - O(log N) sampling proportional to priorities
    - Efficient memory with pre-allocated arrays
    
    Attributes:
        capacity: Maximum number of leaf nodes (samples).
        tree: Internal node values (parent nodes, leaf priorities).
        data: Storage for actual sample data.
        write_idx: Current write position in circular buffer.
    """
    
    def __init__(self, capacity: int):
        """Initialize sum-tree.
        
        Args:
            capacity: Maximum number of samples to store.
            
        Raises:
            ValueError: If capacity is invalid.
        """
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        
        self.capacity = capacity
        # Tree nodes: [parent_nodes, leaf_nodes]
        # Tree size = 2*capacity-1 (all internal + leaf nodes)
        self.tree = np.zeros(2 * capacity - 1, dtype=np.float64)
        self.data = np.empty(capacity, dtype=object)
        self.write_idx = 0
        self._max_priority = 1.0
    
    def add(self, priority: float, sample: Any) -> None:
        """Add sample with given priority.
        
        Args:
            priority: Priority value for sample (usually TD-error).
            sample: Sample data to store.
        """
        if priority <= 0:
            priority = self._max_priority
        else:
            self._max_priority = max(self._max_priority, priority)
        
        # Calculate leaf index
        leaf_idx = self.capacity - 1 + self.write_idx
        
        # Store data
        self.data[self.write_idx] = sample
        self.write_idx = (self.write_idx + 1) % self.capacity
        
        # Update priority and propagate changes up tree
        self._update_priority(leaf_idx, priority)
    
    def sample(self, batch_size: int) -> Tuple[List[int], np.ndarray, List[Any]]:
        """Sample batch proportional to priorities.
        
        Args:
            batch_size: Number of samples to draw.
            
        Returns:
            Tuple of (indices, priorities, samples).
        """
        if self.get_total_priority() <= 0:
            raise RuntimeError("No samples in replay buffer")
        
        indices = []
        priorities = []
        samples = []
        
        segment_size = self.get_total_priority() / batch_size
        
        for i in range(batch_size):
            left_bound = segment_size * i
            right_bound = segment_size * (i + 1)
            sample_value = np.random.uniform(left_bound, right_bound)
            
            idx, priority, sample = self._retrieve_leaf(sample_value)
            indices.append(idx)
            priorities.append(priority)
            samples.append(sample)
        
        return indices, np.array(priorities, dtype=np.float32), samples
    
    def update_priority(self, leaf_idx: int, priority: float) -> None:
        """Update priority for existing sample.
        
        Args:
            leaf_idx: Leaf node index (0 to capacity-1).
            priority: New priority value.
        """
        if priority <= 0:
            priority = self._max_priority
        
        tree_idx = self.capacity - 1 + leaf_idx
        self._update_priority(tree_idx, priority)
    
    def get_total_priority(self) -> float:
        """Get sum of all priorities (root node)."""
        return self.tree[0]
    
    def _update_priority(self, tree_idx: int, priority: float) -> None:
        """Update priority and propagate changes up tree."""
        delta = priority - self.tree[tree_idx]
        self.tree[tree_idx] = priority
        
        # Propagate change upward
        while tree_idx != 0:
            tree_idx = (tree_idx - 1) // 2
            self.tree[tree_idx] += delta
    
    def _retrieve_leaf(self, sample_value: float) -> Tuple[int, float, Any]:
        """Retrieve leaf node containing value in sum range.
        
        Args:
            sample_value: Sampled value from [0, total_priority).
            
        Returns:
            Tuple of (leaf_index, priority, sample).
        """
        tree_idx = 0
        
        while tree_idx < self.capacity - 1:
            left_child = 2 * tree_idx + 1
            right_child = 2 * tree_idx + 2
            
            if sample_value < self.tree[left_child]:
                tree_idx = left_child
            else:
                sample_value -= self.tree[left_child]
                tree_idx = right_child
        
        leaf_idx = tree_idx - (self.capacity - 1)
        priority = self.tree[tree_idx]
        sample = self.data[leaf_idx]
        
        return leaf_idx, priority, sample


class PrioritizedReplayBuffer:
    """Prioritized experience replay with importance sampling.
    
    Samples more important experiences (high TD-error) more frequently,
    with automatic importance sampling weight adjustment to correct bias.
    
    Attributes:
        capacity: Maximum buffer capacity.
        alpha: Prioritization exponent (0=uniform, 1=full prioritization).
        beta: Importance sampling exponent (0=no correction, 1=full correction).
        sum_tree: Underlying sum-tree data structure.
        iteration_count: Total samples added.
    """
    
    def __init__(
        self,
        capacity: int,
        alpha: float = 0.6,
        beta: float = 0.4,
        beta_increment: float = 0.001,
    ):
        """Initialize prioritized replay buffer.
        
        Args:
            capacity: Maximum number of samples.
            alpha: Prioritization exponent (0-1).
            beta: Importance sampling exponent (0-1).
            beta_increment: Linear beta schedule increment.
            
        Raises:
            ValueError: If parameters are invalid.
        """
        if not (0 <= alpha <= 1):
            raise ValueError("alpha must be in [0, 1]")
        if not (0 <= beta <= 1):
            raise ValueError("beta must be in [0, 1]")
        
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment
        self.sum_tree = SumTree(capacity)
        self.iteration_count = 0
        self._max_td_error = 1.0
    
    def add(
        self,
        sample: Any,
        td_error: Optional[float] = None,
    ) -> None:
        """Add sample with priority based on TD-error.
        
        Args:
            sample: Sample data (state, action, reward, etc.).
            td_error: Temporal difference error (1.0 if None, indicates new sample).
        """
        if td_error is None:
            td_error = self._max_td_error
        else:
            self._max_td_error = max(self._max_td_error, abs(td_error))
        
        # Priority proportional to TD-error
        priority = (abs(td_error) + 1e-6) ** self.alpha
        self.sum_tree.add(priority, sample)
        self.iteration_count += 1
    
    def sample(
        self,
        batch_size: int,
    ) -> Tuple[List[int], np.ndarray, List[Any]]:
        """Sample batch with importance sampling weights.
        
        Args:
            batch_size: Number of samples to draw.
            
        Returns:
            Tuple of (indices, importance_weights, samples).
        """
        indices, priorities, samples = self.sum_tree.sample(batch_size)
        
        # Compute importance sampling weights
        total_priority = self.sum_tree.get_total_priority()
        min_priority = np.min(priorities)
        max_weight = (self.capacity * min_priority / total_priority) ** (-self.beta)
        
        weights = np.power(
            self.capacity * priorities / total_priority,
            -self.beta
        ) / max_weight
        
        # Increment beta (annealing)
        self.beta = min(1.0, self.beta + self.beta_increment)
        
        return indices, weights, samples
    
    def update_priorities(
        self,
        indices: List[int],
        td_errors: np.ndarray,
    ) -> None:
        """Update priorities for sampled indices.
        
        Args:
            indices: Indices to update.
            td_errors: New TD-errors for samples.
        """
        for idx, td_error in zip(indices, td_errors):
            priority = (abs(td_error) + 1e-6) ** self.alpha
            self.sum_tree.update_priority(idx, priority)
            self._max_td_error = max(self._max_td_error, abs(td_error))
    
    def get_size(self) -> int:
        """Get current buffer size."""
        return min(self.iteration_count, self.capacity)
    
    def is_ready(self, min_samples: int = 1000) -> bool:
        """Check if buffer has sufficient samples for training.
        
        Args:
            min_samples: Minimum required samples.
            
        Returns:
            True if buffer size >= min_samples.
        """
        return self.get_size() >= min_samples
