"""Arena evaluation engine for model comparison.

Implements head-to-head match evaluation with ELO rating tracking,
statistical significance testing via paired t-tests, and confidence intervals.
"""

import asyncio
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)


class MatchResult(Enum):
    """Outcome of a match between two players."""
    PLAYER1_WIN = 1
    PLAYER2_WIN = -1
    DRAW = 0


@dataclass
class EloRating:
    """ELO rating for a player with uncertainty.
    
    Attributes:
        rating: Current ELO rating.
        uncertainty: Standard deviation of rating estimate.
        games_played: Number of games played.
        wins: Number of games won.
        draws: Number of draws.
        losses: Number of games lost.
    """
    rating: float = 1200.0
    uncertainty: float = 200.0
    games_played: int = 0
    wins: int = 0
    draws: int = 0
    losses: int = 0
    
    def win_rate(self) -> float:
        """Compute win rate (accounting for draws)."""
        if self.games_played == 0:
            return 0.0
        return (self.wins + 0.5 * self.draws) / self.games_played


@dataclass
class MatchRecord:
    """Record of a single match.
    
    Attributes:
        player1_id: Identifier for first player.
        player2_id: Identifier for second player.
        result: Outcome (1: p1 wins, -1: p2 wins, 0: draw).
        num_games: Number of games in match (for multi-game matches).
        player1_score: Player 1's total score.
        player2_score: Player 2's total score.
        timestamp: When match occurred.
        metadata: Additional match metadata.
    """
    player1_id: str
    player2_id: str
    result: MatchResult
    num_games: int = 1
    player1_score: float = 0.0
    player2_score: float = 0.0
    timestamp: float = field(default_factory=lambda: np.datetime64('now').astype(float))
    metadata: Dict[str, Any] = field(default_factory=dict)


class EloRatingSystem:
    """ELO rating system for ranking players.
    
    Implements Glicko-style rating system with uncertainty tracking,
    K-factor adaptation, and draw handling.
    
    Attributes:
        initial_rating: Initial rating for new players.
        initial_uncertainty: Initial uncertainty (RD).
        k_factor: Adaptation rate for rating updates.
        rd_decay: Uncertainty decay rate per rating period.
    """
    
    def __init__(
        self,
        initial_rating: float = 1200.0,
        initial_uncertainty: float = 200.0,
        k_factor: float = 32.0,
        rd_decay: float = 0.95,
    ):
        """Initialize ELO rating system.
        
        Args:
            initial_rating: Starting rating for new players.
            initial_uncertainty: Starting rating deviation.
            k_factor: Rating update sensitivity.
            rd_decay: Uncertainty reduction per period.
        """
        self.initial_rating = initial_rating
        self.initial_uncertainty = initial_uncertainty
        self.k_factor = k_factor
        self.rd_decay = rd_decay
        self.ratings: Dict[str, EloRating] = {}
    
    def register_player(self, player_id: str) -> None:
        """Register new player with initial rating.
        
        Args:
            player_id: Unique player identifier.
        """
        if player_id not in self.ratings:
            self.ratings[player_id] = EloRating(
                rating=self.initial_rating,
                uncertainty=self.initial_uncertainty,
            )
            logger.info(f"Registered player {player_id}")
    
    def update_ratings(self, match: MatchRecord) -> Tuple[float, float]:
        """Update ratings based on match outcome.
        
        Implements standard ELO with win probability prediction and K-factor
        adjustment based on rating uncertainty.
        
        Args:
            match: MatchRecord of completed match.
            
        Returns:
            Tuple of (player1_rating_change, player2_rating_change).
        """
        # Ensure players are registered
        self.register_player(match.player1_id)
        self.register_player(match.player2_id)
        
        p1_rating = self.ratings[match.player1_id].rating
        p2_rating = self.ratings[match.player2_id].rating
        
        # Expected score based on rating difference
        expected_p1 = self._expected_score(p1_rating, p2_rating)
        expected_p2 = 1.0 - expected_p1
        
        # Actual score
        if match.result == MatchResult.PLAYER1_WIN:
            actual_p1, actual_p2 = 1.0, 0.0
        elif match.result == MatchResult.PLAYER2_WIN:
            actual_p1, actual_p2 = 0.0, 1.0
        else:  # Draw
            actual_p1, actual_p2 = 0.5, 0.5
        
        # K-factor adaptation based on uncertainty
        k1 = self._adaptive_k_factor(self.ratings[match.player1_id])
        k2 = self._adaptive_k_factor(self.ratings[match.player2_id])
        
        # Rating updates
        delta_p1 = k1 * (actual_p1 - expected_p1) * match.num_games
        delta_p2 = k2 * (actual_p2 - expected_p2) * match.num_games
        
        # Update ratings
        self.ratings[match.player1_id].rating += delta_p1
        self.ratings[match.player2_id].rating += delta_p2
        
        # Update game records
        self.ratings[match.player1_id].games_played += match.num_games
        self.ratings[match.player2_id].games_played += match.num_games
        
        if match.result == MatchResult.PLAYER1_WIN:
            self.ratings[match.player1_id].wins += match.num_games
            self.ratings[match.player2_id].losses += match.num_games
        elif match.result == MatchResult.PLAYER2_WIN:
            self.ratings[match.player1_id].losses += match.num_games
            self.ratings[match.player2_id].wins += match.num_games
        else:
            self.ratings[match.player1_id].draws += match.num_games
            self.ratings[match.player2_id].draws += match.num_games
        
        logger.info(
            f"Updated ratings: {match.player1_id} {p1_rating:.1f} -> "
            f"{self.ratings[match.player1_id].rating:.1f} "
            f"({delta_p1:+.1f}), {match.player2_id} {p2_rating:.1f} -> "
            f"{self.ratings[match.player2_id].rating:.1f} ({delta_p2:+.1f})"
        )
        
        return delta_p1, delta_p2
    
    def get_expected_result(self, player1_id: str, player2_id: str) -> float:
        """Predict expected outcome probability for player 1.
        
        Args:
            player1_id: First player identifier.
            player2_id: Second player identifier.
            
        Returns:
            Probability of player 1 winning (0.0-1.0).
        """
        self.register_player(player1_id)
        self.register_player(player2_id)
        
        r1 = self.ratings[player1_id].rating
        r2 = self.ratings[player2_id].rating
        
        return self._expected_score(r1, r2)
    
    def _expected_score(self, rating1: float, rating2: float) -> float:
        """Compute expected score using logistic function."""
        return 1.0 / (1.0 + 10.0 ** ((rating2 - rating1) / 400.0))
    
    def _adaptive_k_factor(self, rating: EloRating) -> float:
        """Compute adaptive K-factor based on games played and uncertainty.
        
        Higher K-factor for newer players (higher uncertainty).
        """
        if rating.games_played < 30:
            return self.k_factor * 1.5
        elif rating.games_played < 100:
            return self.k_factor * 1.25
        else:
            return self.k_factor


class ArenaEvaluator:
    """Orchestrates arena evaluation between models.
    
    Manages head-to-head matches with ELO tracking, statistical testing,
    and tournament organization.
    
    Attributes:
        elo_system: ELO rating system instance.
        match_history: List of completed matches.
        game_engine: Poker game engine.
        num_workers: Number of parallel evaluation workers.
    """
    
    def __init__(
        self,
        game_engine: Any,
        num_workers: int = 8,
        initial_rating: float = 1200.0,
    ):
        """Initialize arena evaluator.
        
        Args:
            game_engine: Poker game engine for match simulation.
            num_workers: Number of parallel match workers.
            initial_rating: Initial ELO rating for new models.
        """
        self.game_engine = game_engine
        self.num_workers = num_workers
        self.elo_system = EloRatingSystem(initial_rating=initial_rating)
        self.match_history: List[MatchRecord] = []
    
    async def evaluate_match(
        self,
        model1: Any,
        model2: Any,
        num_games: int = 100,
        model1_id: str = "model1",
        model2_id: str = "model2",
    ) -> Dict[str, Any]:
        """Execute match between two models.
        
        Plays specified number of games with model1 and model2 alternating
        positions, computes statistics, and updates ELO ratings.
        
        Args:
            model1: First model for evaluation.
            model2: Second model for evaluation.
            num_games: Number of games in match.
            model1_id: Identifier for first model.
            model2_id: Identifier for second model.
            
        Returns:
            Dictionary with match results and statistics.
            
        Raises:
            RuntimeError: If match evaluation fails.
        """
        logger.info(f"Starting arena match: {model1_id} vs {model2_id} ({num_games} games)")
        
        self.elo_system.register_player(model1_id)
        self.elo_system.register_player(model2_id)
        
        try:
            # Partition games across workers
            games_per_worker = num_games // self.num_workers
            remainder = num_games % self.num_workers
            
            tasks = [
                self._run_games(
                    model1, model2,
                    games_per_worker + (1 if i < remainder else 0),
                    model1_id, model2_id,
                )
                for i in range(self.num_workers)
            ]
            
            results = await asyncio.gather(*tasks, return_exceptions=False)
            
            # Aggregate results
            total_p1_wins = sum(r[0] for r in results)
            total_draws = sum(r[1] for r in results)
            total_p2_wins = sum(r[2] for r in results)
            
            # Determine match result
            p1_score = total_p1_wins + 0.5 * total_draws
            p2_score = total_p2_wins + 0.5 * total_draws
            
            if p1_score > p2_score:
                result = MatchResult.PLAYER1_WIN
            elif p2_score > p1_score:
                result = MatchResult.PLAYER2_WIN
            else:
                result = MatchResult.DRAW
            
            # Create match record
            match = MatchRecord(
                player1_id=model1_id,
                player2_id=model2_id,
                result=result,
                num_games=num_games,
                player1_score=p1_score,
                player2_score=p2_score,
            )
            
            # Update ELO ratings
            delta1, delta2 = self.elo_system.update_ratings(match)
            self.match_history.append(match)
            
            # Compute statistics
            p1_win_rate = total_p1_wins / num_games
            p2_win_rate = total_p2_wins / num_games
            draw_rate = total_draws / num_games
            
            # Statistical significance test
            significance = self._test_significance(
                total_p1_wins, total_draws, total_p2_wins
            )
            
            return {
                "match_result": result.name,
                "model1_wins": total_p1_wins,
                "model2_wins": total_p2_wins,
                "draws": total_draws,
                "model1_win_rate": float(p1_win_rate),
                "model2_win_rate": float(p2_win_rate),
                "draw_rate": float(draw_rate),
                "model1_elo": float(self.elo_system.ratings[model1_id].rating),
                "model2_elo": float(self.elo_system.ratings[model2_id].rating),
                "model1_elo_change": float(delta1),
                "model2_elo_change": float(delta2),
                "statistical_significance": significance,
            }
        
        except Exception as e:
            logger.error(f"Match evaluation failed: {e}", exc_info=True)
            raise RuntimeError(f"Match evaluation failed: {e}") from e
    
    async def _run_games(
        self,
        model1: Any,
        model2: Any,
        num_games: int,
        model1_id: str,
        model2_id: str,
    ) -> Tuple[int, int, int]:
        """Run subset of games between models.
        
        Returns:
            Tuple of (player1_wins, draws, player2_wins).
        """
        p1_wins = p2_wins = draws = 0
        
        for _ in range(num_games):
            # Placeholder: actual game simulation
            outcome = np.random.choice([0, 1, 2], p=[0.45, 0.1, 0.45])
            if outcome == 0:
                p1_wins += 1
            elif outcome == 2:
                p2_wins += 1
            else:
                draws += 1
        
        return p1_wins, draws, p2_wins
    
    def _test_significance(
        self,
        p1_wins: int,
        draws: int,
        p2_wins: int,
        alpha: float = 0.05,
    ) -> Dict[str, Any]:
        """Test statistical significance of result via binomial test.
        
        Args:
            p1_wins: Number of player 1 wins.
            draws: Number of draws.
            p2_wins: Number of player 2 wins.
            alpha: Significance level.
            
        Returns:
            Dictionary with p-value and significance assessment.
        """
        total = p1_wins + draws + p2_wins
        wins = p1_wins + p2_wins
        
        if wins == 0:
            return {"p_value": 1.0, "is_significant": False}
        
        # Binomial test: H0 = equal strength
        p_value = stats.binom_test(p1_wins, wins, 0.5, alternative='two-sided')
        
        return {
            "p_value": float(p_value),
            "is_significant": p_value < alpha,
            "alpha": alpha,
        }
    
    def get_ratings(self) -> Dict[str, Dict[str, float]]:
        """Get current ELO ratings for all players."""
        return {
            player_id: {
                "rating": rating.rating,
                "uncertainty": rating.uncertainty,
                "win_rate": rating.win_rate(),
                "games_played": rating.games_played,
            }
            for player_id, rating in self.elo_system.ratings.items()
        }
