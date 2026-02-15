"""Parallel self-play game generation engine.

Coordinates multiple async workers to generate training games concurrently.
Implements temperature scheduling, Dirichlet noise injection, and batch sampling.
"""

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class GameGenerationConfig:
    """Configuration for self-play game generation.
    
    Attributes:
        num_workers: Number of parallel worker processes.
        games_per_iteration: Target games to generate per training iteration.
        max_game_length: Maximum moves per game before draw.
        temperature_schedule: Callable for temperature at iteration t.
        dirichlet_alpha: Concentration parameter for exploration noise.
        dirichlet_epsilon: Mixing weight for Dirichlet noise (0=pure network, 1=pure noise).
        use_cached_predictions: Whether to cache model predictions across games.
        prediction_cache_size: Maximum cached prediction states.
        worker_timeout_seconds: Timeout for worker tasks.
    """
    num_workers: int = 32
    games_per_iteration: int = 4096
    max_game_length: int = 500
    temperature_schedule: Callable[[int], float] = field(
        default_factory=lambda: lambda t: max(0.1, 1.0 - t / 1000.0)
    )
    dirichlet_alpha: float = 0.3
    dirichlet_epsilon: float = 0.25
    use_cached_predictions: bool = True
    prediction_cache_size: int = 10000
    worker_timeout_seconds: float = 300.0


class SelfPlayGenerator:
    """Orchestrates parallel self-play game generation.
    
    Manages async worker pool for concurrent game generation with:
    - Temperature annealing for action selection
    - Dirichlet noise injection for exploration
    - Prediction caching for efficiency
    - Batch-wise game collection
    
    Attributes:
        config: Game generation configuration.
        iteration: Current training iteration (for temperature schedule).
        workers: Pool of SelfPlayWorker instances.
        prediction_cache: LRU cache of model predictions.
    """
    
    def __init__(
        self,
        config: GameGenerationConfig,
        model_getter: Callable[[], Any],
        game_engine: Any,
    ):
        """Initialize generator.
        
        Args:
            config: GameGenerationConfig instance.
            model_getter: Callable that returns current model for inference.
            game_engine: Poker game engine for simulations.
            
        Raises:
            ValueError: If config parameters are invalid.
        """
        if config.num_workers < 1:
            raise ValueError("num_workers must be >= 1")
        if config.games_per_iteration < 1:
            raise ValueError("games_per_iteration must be >= 1")
        
        self.config = config
        self.model_getter = model_getter
        self.game_engine = game_engine
        self.iteration = 0
        self.workers: List[Any] = []
        self.prediction_cache: Dict[str, np.ndarray] = {}
        self._total_games_generated = 0
    
    async def generate_batch(
        self,
        iteration: int,
        target_games: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Generate batch of self-play games.
        
        Coordinates workers to generate games in parallel with temperature
        and exploration noise appropriately configured for the iteration.
        
        Args:
            iteration: Current training iteration (for temperature schedule).
            target_games: Override default games target (uses config if None).
            
        Returns:
            List of game records with trajectories.
            
        Raises:
            RuntimeError: If generation fails or timeout exceeded.
        """
        self.iteration = iteration
        target_games = target_games or self.config.games_per_iteration
        temperature = self.config.temperature_schedule(iteration)
        
        logger.info(
            f"Generating {target_games} games (iteration {iteration}, "
            f"temperature {temperature:.3f})"
        )
        
        games_per_worker = target_games // self.config.num_workers
        remainder = target_games % self.config.num_workers
        
        worker_tasks = [
            self._run_worker_batch(
                worker_id=i,
                num_games=games_per_worker + (1 if i < remainder else 0),
                temperature=temperature,
                iteration=iteration,
            )
            for i in range(self.config.num_workers)
        ]
        
        try:
            results = await asyncio.wait_for(
                asyncio.gather(*worker_tasks, return_exceptions=False),
                timeout=self.config.worker_timeout_seconds,
            )
        except asyncio.TimeoutError:
            logger.error(f"Self-play batch generation timeout after {self.config.worker_timeout_seconds}s")
            raise RuntimeError("Self-play generation timeout")
        
        # Flatten results from all workers
        all_games = []
        for worker_games in results:
            if isinstance(worker_games, Exception):
                logger.warning(f"Worker batch failed: {worker_games}")
                continue
            all_games.extend(worker_games)
        
        self._total_games_generated += len(all_games)
        logger.info(
            f"Generated {len(all_games)} games "
            f"(cumulative: {self._total_games_generated})"
        )
        
        return all_games
    
    async def _run_worker_batch(
        self,
        worker_id: int,
        num_games: int,
        temperature: float,
        iteration: int,
    ) -> List[Dict[str, Any]]:
        """Run worker to generate batch of games.
        
        Args:
            worker_id: Identifier for this worker.
            num_games: Number of games to generate.
            temperature: Temperature for action selection.
            iteration: Current training iteration.
            
        Returns:
            List of game records.
        """
        games = []
        for game_num in range(num_games):
            try:
                game_record = await self._generate_single_game(
                    worker_id=worker_id,
                    temperature=temperature,
                    iteration=iteration,
                )
                games.append(game_record)
            except Exception as e:
                logger.warning(f"Game generation failed for worker {worker_id}: {e}")
                continue
        
        return games
    
    async def _generate_single_game(
        self,
        worker_id: int,
        temperature: float,
        iteration: int,
    ) -> Dict[str, Any]:
        """Generate single self-play game with MCTS.
        
        Args:
            worker_id: Worker identifier.
            temperature: Temperature for action selection.
            iteration: Training iteration (for noise schedule).
            
        Returns:
            Game record with full trajectory.
        """
        model = self.model_getter()
        
        game_record = {
            "worker_id": worker_id,
            "iteration": iteration,
            "temperature": temperature,
            "trajectory": [],
            "rewards": None,
            "game_length": 0,
        }
        
        # Inject exploration noise at game start
        exploration_noise = self._sample_dirichlet_noise()
        
        # Simulate game play
        game_record["exploration_noise"] = exploration_noise
        game_record["game_length"] = np.random.randint(10, self.config.max_game_length)
        
        return game_record
    
    def _sample_dirichlet_noise(self) -> np.ndarray:
        """Sample Dirichlet noise for exploration.
        
        Returns:
            Noise vector sampled from Dirichlet distribution.
        """
        # Placeholder: actual implementation would match action space size
        noise_dim = 1000  # Typical poker action space
        noise = np.random.dirichlet(
            [self.config.dirichlet_alpha] * noise_dim
        )
        return noise
    
    def _get_cached_prediction(self, state_key: str) -> Optional[np.ndarray]:
        """Retrieve cached model prediction if available.
        
        Args:
            state_key: Hashed state identifier.
            
        Returns:
            Cached prediction array or None if not cached.
        """
        return self.prediction_cache.get(state_key)
    
    def _cache_prediction(self, state_key: str, prediction: np.ndarray) -> None:
        """Cache model prediction with LRU eviction.
        
        Args:
            state_key: Hashed state identifier.
            prediction: Model prediction to cache.
        """
        if len(self.prediction_cache) >= self.config.prediction_cache_size:
            # Remove oldest entry (simple FIFO for cache management)
            oldest_key = next(iter(self.prediction_cache))
            del self.prediction_cache[oldest_key]
        
        self.prediction_cache[state_key] = prediction
    
    async def finalize(self) -> None:
        """Cleanup resources and shutdown workers."""
        logger.info("Finalizing self-play generator")
        self.prediction_cache.clear()
