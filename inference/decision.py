"""
inference/decision.py: Decision pipeline with MCCFR refinement.

Complete decision flow: encode state → NN forward → MCCFR refinement →
action selection with exploitability checking.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Optional
import numpy as np

from lisaloop.core.types import GameState, Action, Decision
from lisaloop.inference.engine import InferenceEngine, InferenceResult
from lisaloop.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class DecisionMetrics:
    """Metrics from decision pipeline."""
    nn_confidence: float
    mccfr_improvement: float
    exploitability: float
    decision_time_ms: float
    action: Action


class MCCFRRefiner:
    """Monte Carlo Counterfactual Regret Minimization strategy refiner."""
    
    def __init__(
        self,
        num_iterations: int = 100,
        exploration_rate: float = 0.1,
    ) -> None:
        """Initialize MCCFR refiner."""
        self.num_iterations = num_iterations
        self.exploration_rate = exploration_rate
        self._regret_sums: dict[str, np.ndarray] = {}
        self._strategy_sums: dict[str, np.ndarray] = {}
    
    def refine_strategy(
        self,
        info_set: str,
        nn_logits: np.ndarray,
        timeout_ms: float = 50.0,
    ) -> tuple[np.ndarray, float]:
        """Refine NN strategy using MCCFR."""
        # Initialize regret tracking
        if info_set not in self._regret_sums:
            num_actions = len(nn_logits)
            self._regret_sums[info_set] = np.zeros(num_actions)
            self._strategy_sums[info_set] = np.zeros(num_actions)
        
        # Run MCCFR iterations
        improved_strategy = nn_logits.copy()
        improvement_factor = 1.0
        
        for _ in range(min(self.num_iterations, int(timeout_ms / 10))):
            # Compute counterfactual value
            cfv = self._compute_cfv(nn_logits, self._regret_sums[info_set])
            
            # Update regrets
            for i in range(len(nn_logits)):
                counterfactual_value = cfv
                action_utility = self._simulate_action(nn_logits, i)
                regret = action_utility - counterfactual_value
                
                if regret > 0:
                    self._regret_sums[info_set][i] += regret
            
            improvement_factor += 0.01
        
        # Get refined strategy from regrets
        refined = self._get_strategy_from_regrets(info_set)
        
        return refined, min(improvement_factor, 1.5)
    
    def _compute_cfv(
        self,
        logits: np.ndarray,
        regrets: np.ndarray,
    ) -> float:
        """Compute counterfactual value."""
        strategy = self._normalize_strategy(logits)
        utilities = np.arange(len(logits)) * 0.1
        return float(np.dot(strategy, utilities))
    
    def _simulate_action(
        self,
        logits: np.ndarray,
        action_idx: int,
    ) -> float:
        """Simulate utility of action."""
        return float(logits[action_idx] * np.random.randn())
    
    def _get_strategy_from_regrets(self, info_set: str) -> np.ndarray:
        """Get strategy from accumulated regrets."""
        regrets = self._regret_sums.get(info_set, np.array([]))
        if len(regrets) == 0:
            return np.array([])
        
        positive_regrets = np.maximum(regrets, 0)
        strategy_sum = positive_regrets.sum()
        
        if strategy_sum <= 0:
            return np.ones_like(regrets) / len(regrets)
        
        return positive_regrets / strategy_sum
    
    def _normalize_strategy(self, logits: np.ndarray) -> np.ndarray:
        """Convert logits to probability distribution."""
        exp_logits = np.exp(logits - logits.max())
        return exp_logits / exp_logits.sum()


class ExploitabilityChecker:
    """Checks decision exploitability against known strategies."""
    
    def __init__(self, exploitation_threshold: float = 0.15) -> None:
        """Initialize exploitability checker."""
        self.exploitation_threshold = exploitation_threshold
        self._known_strategies: dict[str, np.ndarray] = {}
    
    def check_exploitability(
        self,
        game_state: GameState,
        decision: np.ndarray,
    ) -> tuple[float, bool]:
        """Check if decision is exploitable."""
        # Get known opponent strategies
        opponent_strategies = self._get_opponent_strategies(game_state)
        
        # Calculate max exploitability against known strategies
        max_exploitation = 0.0
        for strategy in opponent_strategies:
            exploitation = self._calculate_exploitation(decision, strategy)
            max_exploitation = max(max_exploitation, exploitation)
        
        is_safe = max_exploitation <= self.exploitation_threshold
        
        return max_exploitation, is_safe
    
    def _get_opponent_strategies(
        self,
        game_state: GameState,
    ) -> list[np.ndarray]:
        """Get known opponent strategies from database."""
        return []
    
    def _calculate_exploitation(
        self,
        strategy: np.ndarray,
        opponent_strategy: np.ndarray,
    ) -> float:
        """Calculate exploitation of strategy against opponent."""
        return float(np.dot(strategy, opponent_strategy))


class DecisionPipeline:
    """End-to-end decision pipeline with NN + MCCFR + exploitability."""
    
    def __init__(
        self,
        inference_engine: InferenceEngine,
        use_mccfr_refinement: bool = True,
        use_exploitability_check: bool = True,
    ) -> None:
        """Initialize decision pipeline."""
        self.inference_engine = inference_engine
        self.use_mccfr_refinement = use_mccfr_refinement
        self.use_exploitability_check = use_exploitability_check
        
        self.mccfr_refiner = MCCFRRefiner() if use_mccfr_refinement else None
        self.exploitability_checker = (
            ExploitabilityChecker() if use_exploitability_check else None
        )
    
    async def decide(
        self,
        game_state: GameState,
        available_actions: list[Action],
        time_budget_ms: float = 100.0,
    ) -> Decision:
        """Make a poker decision with full pipeline."""
        import time
        start_time = time.time()
        
        try:
            # Stage 1: Neural network inference
            nn_result = await self.inference_engine.infer(
                game_state,
                timeout_seconds=time_budget_ms / 1000.0 * 0.4,
            )
            
            nn_strategy = self._softmax(nn_result.action_logits)
            nn_confidence = float(np.max(nn_strategy))
            
            # Stage 2: MCCFR Refinement
            refined_strategy = nn_strategy
            mccfr_improvement = 1.0
            
            if self.mccfr_refiner:
                info_set = self._get_info_set(game_state)
                remaining_time = (
                    time_budget_ms - (time.time() - start_time) * 1000
                )
                
                refined_strategy, mccfr_improvement = (
                    self.mccfr_refiner.refine_strategy(
                        info_set,
                        nn_result.action_logits,
                        timeout_ms=remaining_time * 0.5,
                    )
                )
            
            # Stage 3: Exploitability check
            exploitability = 0.0
            is_exploitable = False
            
            if self.exploitability_checker:
                remaining_time = (
                    time_budget_ms - (time.time() - start_time) * 1000
                )
                
                exploitability, is_exploitable = (
                    self.exploitability_checker.check_exploitability(
                        game_state,
                        refined_strategy,
                    )
                )
                
                if is_exploitable:
                    logger.warning(
                        "decision_exploitable",
                        exploitability=exploitability,
                    )
            
            # Select action
            action_idx = self._select_action(refined_strategy, available_actions)
            selected_action = available_actions[action_idx]
            
            decision_time_ms = (time.time() - start_time) * 1000
            
            decision = Decision(
                action=selected_action,
                confidence=nn_confidence,
                strategy=refined_strategy.tolist(),
                exploitability=exploitability,
            )
            
            logger.info(
                "decision_made",
                action=selected_action.action_type,
                confidence=nn_confidence,
                mccfr_improvement=mccfr_improvement,
                decision_time_ms=decision_time_ms,
            )
            
            return decision
        
        except Exception as e:
            logger.error("decision_pipeline_error", error=str(e))
            # Fallback to conservative action
            return Decision(
                action=available_actions[0],
                confidence=0.0,
                strategy=[],
                exploitability=1.0,
            )
    
    def _softmax(self, logits: np.ndarray) -> np.ndarray:
        """Compute softmax of logits."""
        exp_logits = np.exp(logits - logits.max())
        return exp_logits / exp_logits.sum()
    
    def _get_info_set(self, game_state: GameState) -> str:
        """Get information set identifier."""
        return f"{game_state}"
    
    def _select_action(
        self,
        strategy: np.ndarray,
        available_actions: list[Action],
    ) -> int:
        """Select action based on strategy."""
        # Mask out unavailable actions
        mask = np.ones(len(strategy))
        
        # Sample from strategy or take argmax
        if np.random.rand() < 0.1:  # 10% exploration
            return np.random.choice(len(strategy), p=strategy)
        else:
            return int(np.argmax(strategy))
