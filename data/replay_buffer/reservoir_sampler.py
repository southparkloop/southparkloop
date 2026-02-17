"""Reservoir sampling for streaming data without fixed capacity.

Implements Algorithm R with weighted sampling for counterfactual regret
minimization (CFR) advantage and strategy memories in Deep CFR training.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class WeightedReservoir:
    """Weighted reservoir for Algorithm A-Res sampling.
    
    Maintains fixed-size reservoir of samples with weights that evolve
    based on importance. Used for tracking strategy and advantage memories
    in Deep CFR training.
    
    Attributes:
        capacity: Maximum samples to retain.
        samples: Reservoir storage.
        weights: Associated sample weights.
        keys: Exponential variates for weighted sampling.
        total_weight: Sum of weights in reservoir.
    """
    
    def __init__(self, capacity: int):
        """Initialize weighted reservoir.
        
        Args:
            capacity: Maximum samples to store.
            
        Raises:
            ValueError: If capacity is invalid.
        """
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        
        self.capacity = capacity
        self.samples: List[Any] = []
        self.weights: np.ndarray = np.zeros(capacity, dtype=np.float32)
        self.keys: np.ndarray = np.zeros(capacity, dtype=np.float64)
        self.total_weight = 0.0
        self._size = 0
    
    def add(self, sample: Any, weight: float = 1.0) -> None:
        """Add sample with weight to reservoir.
        
        Algorithm A-Res: weighted sampling using exponential variates.
        
        Args:
            sample: Sample to add.
            weight: Weight/importance of sample.
        """
        if weight <= 0:
            return
        
        # Generate key: exp(log(u) / weight) where u ~ Uniform(0,1)
        u = np.random.random()
        key = np.log(u) / weight if weight > 0 else -np.inf
        
        if self._size < self.capacity:
            # Reservoir not full, add directly
            self.samples.append(sample)
            self.weights[self._size] = weight
            self.keys[self._size] = key
            self.total_weight += weight
            self._size += 1
        else:
            # Reservoir full, replace if new key is larger than minimum
            min_key_idx = np.argmin(self.keys[:self._size])
            if key > self.keys[min_key_idx]:
                old_weight = self.weights[min_key_idx]
                self.samples[min_key_idx] = sample
                self.weights[min_key_idx] = weight
                self.keys[min_key_idx] = key
                self.total_weight = self.total_weight - old_weight + weight
    
    def sample(self, batch_size: int) -> Tuple[List[Any], np.ndarray]:
        """Sample batch from reservoir with normalized weights.
        
        Args:
            batch_size: Number of samples to draw.
            
        Returns:
            Tuple of (samples, normalized_weights).
        """
        if self._size == 0:
            raise RuntimeError("Empty reservoir")
        
        batch_size = min(batch_size, self._size)
        
        # Sample indices with probability proportional to weight
        weights_normalized = self.weights[:self._size] / self.total_weight
        indices = np.random.choice(
            self._size,
            size=batch_size,
            p=weights_normalized,
            replace=True,
        )
        
        samples = [self.samples[i] for i in indices]
        weights = weights_normalized[indices]
        
        return samples, weights
    
    def get_size(self) -> int:
        """Get current reservoir size."""
        return self._size


class ReservoirSampler:
    """Manages multiple reservoirs for stratified sampling.
    
    Maintains separate reservoirs for different information sets or game states,
    enabling stratified sampling of advantage and strategy memories during
    Deep CFR training.
    
    Attributes:
        capacity_per_reservoir: Capacity for each reservoir.
        reservoirs: Dictionary of weighted reservoirs by information set.
        total_samples: Total samples across all reservoirs.
    """
    
    def __init__(self, capacity_per_reservoir: int = 10000):
        """Initialize reservoir sampler.
        
        Args:
            capacity_per_reservoir: Capacity for each information set reservoir.
        """
        self.capacity_per_reservoir = capacity_per_reservoir
        self.reservoirs: Dict[str, WeightedReservoir] = {}
        self.total_samples = 0
    
    def add_to_infoset(
        self,
        infoset_key: str,
        sample: Any,
        weight: float = 1.0,
    ) -> None:
        """Add sample to reservoir for information set.
        
        Args:
            infoset_key: Information set hash/identifier.
            sample: Sample data.
            weight: Sample weight/importance.
        """
        if infoset_key not in self.reservoirs:
            self.reservoirs[infoset_key] = WeightedReservoir(
                self.capacity_per_reservoir
            )
        
        old_size = self.reservoirs[infoset_key].get_size()
        self.reservoirs[infoset_key].add(sample, weight)
        new_size = self.reservoirs[infoset_key].get_size()
        
        self.total_samples += (new_size - old_size)
    
    def sample_infoset(
        self,
        infoset_key: str,
        batch_size: int,
    ) -> Tuple[List[Any], np.ndarray]:
        """Sample from specific information set reservoir.
        
        Args:
            infoset_key: Information set identifier.
            batch_size: Number of samples.
            
        Returns:
            Tuple of (samples, weights).
            
        Raises:
            KeyError: If information set not found.
        """
        if infoset_key not in self.reservoirs:
            raise KeyError(f"Information set not found: {infoset_key}")
        
        return self.reservoirs[infoset_key].sample(batch_size)
    
    def sample_stratified(
        self,
        batch_size: int,
        min_infosets: int = 1,
    ) -> List[Tuple[str, List[Any], np.ndarray]]:
        """Sample uniformly from available information sets.
        
        Ensures diverse sampling across information sets for stable training.
        
        Args:
            batch_size: Total samples to draw.
            min_infosets: Minimum information sets to sample from.
            
        Returns:
            List of (infoset_key, samples, weights) tuples.
        """
        if len(self.reservoirs) < min_infosets:
            raise RuntimeError(
                f"Insufficient information sets: "
                f"{len(self.reservoirs)} < {min_infosets}"
            )
        
        results = []
        
        # Sample uniformly from available infosets
        infoset_keys = list(self.reservoirs.keys())
        samples_per_infoset = batch_size // len(infoset_keys)
        
        for infoset_key in infoset_keys:
            try:
                samples, weights = self.reservoirs[infoset_key].sample(
                    samples_per_infoset
                )
                results.append((infoset_key, samples, weights))
            except RuntimeError:
                # Skip empty reservoirs
                logger.warning(f"Empty reservoir for infoset: {infoset_key}")
        
        return results
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about reservoirs.
        
        Returns:
            Dictionary with size and coverage information.
        """
        sizes = [r.get_size() for r in self.reservoirs.values()]
        
        return {
            "total_samples": self.total_samples,
            "num_infosets": len(self.reservoirs),
            "avg_infoset_size": np.mean(sizes) if sizes else 0.0,
            "min_infoset_size": np.min(sizes) if sizes else 0,
            "max_infoset_size": np.max(sizes) if sizes else 0,
        }
    
    def clear_old_reservoirs(self, max_infosets: int) -> None:
        """Remove least recently used reservoirs if exceeding max.
        
        Args:
            max_infosets: Maximum information sets to keep.
        """
        if len(self.reservoirs) > max_infosets:
            num_to_remove = len(self.reservoirs) - max_infosets
            infosets_to_remove = list(self.reservoirs.keys())[:num_to_remove]
            
            for infoset_key in infosets_to_remove:
                self.total_samples -= self.reservoirs[infoset_key].get_size()
                del self.reservoirs[infoset_key]
            
            logger.info(
                f"Cleared {num_to_remove} old reservoirs, "
                f"keeping {max_infosets} most recent"
            )
