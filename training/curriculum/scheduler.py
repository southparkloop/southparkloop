"""Curriculum learning scheduler for progressive training difficulty.

Manages adaptive difficulty progression with stake scaling, opponent strength
adaptation, and complexity scheduling based on agent performance.
"""

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class GameComplexity(Enum):
    """Enumeration of game complexity levels."""
    HEADS_UP_2_PLAYER = 0
    THREE_PLAYER = 1
    SIX_PLAYER = 2
    NINE_PLAYER = 3


@dataclass
class CurriculumStage:
    """Configuration for single curriculum learning stage.
    
    Attributes:
        stage_id: Unique stage identifier.
        name: Human-readable stage name.
        min_stakes: Minimum blind level (small blind in cents).
        max_stakes: Maximum blind level.
        game_complexity: Number of players and game format.
        opponent_skill_level: Baseline opponent skill (0-1).
        games_per_iteration: Target games to play at this stage.
        performance_threshold: Min win rate to advance to next stage.
        min_iterations: Minimum iterations before stage advancement.
        max_iterations: Maximum iterations at this stage (auto-advance if exceeded).
        use_self_play: Whether to use self-play or baselines.
        use_opponent_pool: Use multiple opponent types.
    """
    stage_id: int
    name: str
    min_stakes: float
    max_stakes: float
    game_complexity: GameComplexity
    opponent_skill_level: float
    games_per_iteration: int
    performance_threshold: float
    min_iterations: int = 10
    max_iterations: int = 100
    use_self_play: bool = True
    use_opponent_pool: bool = False


class CurriculumScheduler:
    """Manages curriculum learning progression.
    
    Tracks agent performance across curriculum stages and adaptively adjusts
    difficulty based on win rate, convergence criteria, and time constraints.
    
    Attributes:
        stages: List of curriculum stages.
        current_stage_id: Index of current stage.
        stage_metrics: Performance metrics per stage.
        iteration_count: Iterations at current stage.
    """
    
    def __init__(self, stages: List[CurriculumStage]):
        """Initialize curriculum scheduler.
        
        Args:
            stages: List of CurriculumStage configurations ordered by difficulty.
            
        Raises:
            ValueError: If stages are not properly ordered.
        """
        if not stages:
            raise ValueError("Must provide at least one curriculum stage")
        
        self.stages = stages
        self.current_stage_id = 0
        self.stage_metrics: Dict[int, Dict[str, float]] = {
            stage.stage_id: {
                "total_games": 0,
                "total_wins": 0,
                "total_draws": 0,
                "total_losses": 0,
                "avg_win_rate": 0.0,
                "iterations_completed": 0,
            }
            for stage in stages
        }
        self.iteration_count = 0
    
    @property
    def current_stage(self) -> CurriculumStage:
        """Get current curriculum stage."""
        return self.stages[self.current_stage_id]
    
    @property
    def current_stakes(self) -> Dict[str, float]:
        """Get current stake configuration."""
        stage = self.current_stage
        return {
            "small_blind": stage.min_stakes,
            "big_blind": stage.min_stakes * 2,
            "max_stakes": stage.max_stakes,
        }
    
    @property
    def opponent_config(self) -> Dict[str, Any]:
        """Get opponent configuration for current stage."""
        stage = self.current_stage
        return {
            "skill_level": stage.opponent_skill_level,
            "complexity": stage.game_complexity.name,
            "num_players": self._complexity_to_num_players(stage.game_complexity),
            "use_pool": stage.use_opponent_pool,
        }
    
    def update_metrics(
        self,
        num_games: int,
        wins: int,
        draws: int,
        losses: int,
    ) -> None:
        """Update performance metrics for current stage.
        
        Args:
            num_games: Total games played.
            wins: Number of games won.
            draws: Number of draws.
            losses: Number of games lost.
        """
        stage_id = self.current_stage.stage_id
        metrics = self.stage_metrics[stage_id]
        
        metrics["total_games"] += num_games
        metrics["total_wins"] += wins
        metrics["total_draws"] += draws
        metrics["total_losses"] += losses
        metrics["iterations_completed"] += 1
        
        # Update win rate (draws count as 0.5 win)
        total_scored = wins + 0.5 * draws
        metrics["avg_win_rate"] = total_scored / max(1, metrics["total_games"])
        
        logger.info(
            f"Stage {stage_id} ({self.current_stage.name}): "
            f"Win rate = {metrics['avg_win_rate']:.3f} "
            f"(Games: {metrics['total_games']}, "
            f"W-D-L: {wins}-{draws}-{losses})"
        )
        
        self.iteration_count += 1
    
    def should_advance(self) -> bool:
        """Determine if agent should advance to next curriculum stage.
        
        Considers win rate threshold, minimum iterations, and maximum iterations.
        
        Returns:
            True if advancement criteria met.
        """
        if self.current_stage_id >= len(self.stages) - 1:
            logger.info("Already at final curriculum stage")
            return False
        
        stage = self.current_stage
        metrics = self.stage_metrics[stage.stage_id]
        iterations = metrics["iterations_completed"]
        
        # Check minimum iterations requirement
        if iterations < stage.min_iterations:
            logger.info(
                f"Not enough iterations for advancement: "
                f"{iterations} < {stage.min_iterations}"
            )
            return False
        
        # Check performance threshold
        if metrics["avg_win_rate"] >= stage.performance_threshold:
            logger.info(
                f"Performance threshold met: "
                f"{metrics['avg_win_rate']:.3f} >= {stage.performance_threshold}"
            )
            return True
        
        # Check maximum iterations (force advancement after max)
        if iterations >= stage.max_iterations:
            logger.warning(
                f"Maximum iterations reached at stage {stage.stage_id}, "
                f"advancing despite performance threshold not met "
                f"({metrics['avg_win_rate']:.3f} < {stage.performance_threshold})"
            )
            return True
        
        return False
    
    def advance_stage(self) -> None:
        """Advance to next curriculum stage.
        
        Raises:
            RuntimeError: If already at final stage.
        """
        if self.current_stage_id >= len(self.stages) - 1:
            raise RuntimeError("Already at final curriculum stage")
        
        current_name = self.current_stage.name
        self.current_stage_id += 1
        next_name = self.current_stage.name
        
        logger.info(
            f"Advancing curriculum from stage {self.current_stage_id - 1} "
            f"({current_name}) to stage {self.current_stage_id} ({next_name})"
        )
        
        # Log advancement metrics
        stage_metrics = self.stage_metrics[self.stages[self.current_stage_id - 1].stage_id]
        logger.info(
            f"Completed stage with {stage_metrics['total_games']} games, "
            f"final win rate: {stage_metrics['avg_win_rate']:.3f}"
        )
    
    def get_difficulty_scale(self) -> float:
        """Get normalized difficulty scale (0=easiest, 1=hardest).
        
        Returns:
            Float between 0 and 1 representing difficulty.
        """
        return self.current_stage_id / max(1, len(self.stages) - 1)
    
    def get_stage_config(self) -> Dict[str, Any]:
        """Get complete configuration for current stage.
        
        Returns:
            Dictionary with all relevant configuration.
        """
        stage = self.current_stage
        return {
            "stage_id": stage.stage_id,
            "name": stage.name,
            "stakes": self.current_stakes,
            "opponent": self.opponent_config,
            "games_per_iteration": stage.games_per_iteration,
            "performance_threshold": stage.performance_threshold,
            "use_self_play": stage.use_self_play,
            "difficulty_scale": self.get_difficulty_scale(),
        }
    
    def get_metrics(self) -> Dict[int, Dict[str, Any]]:
        """Get all stage metrics."""
        return {
            stage_id: {
                **metrics,
                "stage_name": next(
                    (s.name for s in self.stages if s.stage_id == stage_id),
                    "unknown"
                ),
            }
            for stage_id, metrics in self.stage_metrics.items()
        }
    
    @staticmethod
    def create_default_curriculum() -> List[CurriculumStage]:
        """Create default curriculum progression.
        
        Progressive difficulty: HU 2-player -> Multiplayer, low stakes -> high stakes.
        
        Returns:
            List of CurriculumStage objects.
        """
        return [
            CurriculumStage(
                stage_id=0,
                name="Heads-Up (Blind: $0.01/$0.02)",
                min_stakes=0.01,
                max_stakes=0.02,
                game_complexity=GameComplexity.HEADS_UP_2_PLAYER,
                opponent_skill_level=0.3,
                games_per_iteration=2048,
                performance_threshold=0.55,
                min_iterations=5,
                max_iterations=50,
            ),
            CurriculumStage(
                stage_id=1,
                name="Heads-Up (Blind: $0.05/$0.10)",
                min_stakes=0.05,
                max_stakes=0.10,
                game_complexity=GameComplexity.HEADS_UP_2_PLAYER,
                opponent_skill_level=0.5,
                games_per_iteration=2048,
                performance_threshold=0.55,
                min_iterations=10,
                max_iterations=100,
            ),
            CurriculumStage(
                stage_id=2,
                name="3-Player (Blind: $0.05/$0.10)",
                min_stakes=0.05,
                max_stakes=0.10,
                game_complexity=GameComplexity.THREE_PLAYER,
                opponent_skill_level=0.4,
                games_per_iteration=4096,
                performance_threshold=0.35,
                min_iterations=20,
                max_iterations=150,
            ),
            CurriculumStage(
                stage_id=3,
                name="6-Player (Blind: $0.05/$0.10)",
                min_stakes=0.05,
                max_stakes=0.10,
                game_complexity=GameComplexity.SIX_PLAYER,
                opponent_skill_level=0.4,
                games_per_iteration=4096,
                performance_threshold=0.25,
                min_iterations=30,
                max_iterations=200,
                use_opponent_pool=True,
            ),
        ]
    
    @staticmethod
    def _complexity_to_num_players(complexity: GameComplexity) -> int:
        """Convert complexity enum to number of players."""
        return {
            GameComplexity.HEADS_UP_2_PLAYER: 2,
            GameComplexity.THREE_PLAYER: 3,
            GameComplexity.SIX_PLAYER: 6,
            GameComplexity.NINE_PLAYER: 9,
        }[complexity]
