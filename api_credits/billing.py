"""
api_credits/billing.py: Billing calculations and cost tracking.

Calculates per-operation costs, computes tax from winnings, allocates
budgets, and provides cost estimation for API operations.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class OperationType(Enum):
    """Types of billable operations."""
    INFERENCE_STANDARD = "inference_standard"
    INFERENCE_LARGE = "inference_large"
    INFERENCE_ULTRA = "inference_ultra"
    TABLE_QUERY = "table_query"
    HAND_HISTORY = "hand_history"
    METRICS_UPDATE = "metrics_update"
    ACTION_EXECUTION = "action_execution"


@dataclass
class BillingRate:
    """Billing rate for an operation."""
    operation: OperationType
    base_cost: float
    per_unit_cost: float = 0.0
    unit: str = "unit"


class BillingCalculator:
    """Calculates API costs and manages billing."""
    
    # Base costs per operation
    OPERATION_COSTS: dict[OperationType, float] = {
        OperationType.INFERENCE_STANDARD: 0.01,
        OperationType.INFERENCE_LARGE: 0.05,
        OperationType.INFERENCE_ULTRA: 0.20,
        OperationType.TABLE_QUERY: 0.001,
        OperationType.HAND_HISTORY: 0.002,
        OperationType.METRICS_UPDATE: 0.0005,
        OperationType.ACTION_EXECUTION: 0.001,
    }
    
    # Tax rate on winnings
    WINNINGS_TAX_RATE = 0.20  # 20% of winnings
    
    def __init__(self) -> None:
        """Initialize billing calculator."""
        self._total_billed = 0.0
        self._total_tax = 0.0
    
    def get_inference_cost(
        self,
        batch_size: int = 1,
        model_tier: str = "standard",
    ) -> float:
        """Get cost for neural network inference."""
        tier_costs = {
            "standard": OperationType.INFERENCE_STANDARD,
            "large": OperationType.INFERENCE_LARGE,
            "ultra": OperationType.INFERENCE_ULTRA,
        }
        
        operation = tier_costs.get(model_tier, OperationType.INFERENCE_STANDARD)
        base_cost = self.OPERATION_COSTS[operation]
        
        # Batch discount: 5% per additional item after first
        if batch_size > 1:
            total_cost = base_cost + (batch_size - 1) * base_cost * 0.95
        else:
            total_cost = base_cost
        
        self._total_billed += total_cost
        return total_cost
    
    def get_platform_api_cost(self, operation: str) -> float:
        """Get cost for platform API operation."""
        operation_map = {
            "table_query": OperationType.TABLE_QUERY,
            "hand_history": OperationType.HAND_HISTORY,
            "metrics_update": OperationType.METRICS_UPDATE,
            "action": OperationType.ACTION_EXECUTION,
        }
        
        op_type = operation_map.get(operation, OperationType.TABLE_QUERY)
        cost = self.OPERATION_COSTS.get(op_type, 0.001)
        
        self._total_billed += cost
        return cost
    
    def calculate_session_tax(self, session_profit: float) -> float:
        """Calculate tax owed on session winnings."""
        if session_profit <= 0:
            return 0.0
        
        tax = session_profit * self.WINNINGS_TAX_RATE
        self._total_tax += tax
        
        return tax
    
    def allocate_budget(
        self,
        total_budget: float,
        daily_cap: bool = False,
    ) -> dict[OperationType, float]:
        """Allocate budget across operation types."""
        allocation = {}
        
        # Default allocation: 60% inference, 30% API calls, 10% misc
        inference_budget = total_budget * 0.60
        api_budget = total_budget * 0.30
        misc_budget = total_budget * 0.10
        
        allocation[OperationType.INFERENCE_STANDARD] = inference_budget * 0.7
        allocation[OperationType.INFERENCE_LARGE] = inference_budget * 0.2
        allocation[OperationType.INFERENCE_ULTRA] = inference_budget * 0.1
        
        allocation[OperationType.TABLE_QUERY] = api_budget * 0.5
        allocation[OperationType.HAND_HISTORY] = api_budget * 0.3
        allocation[OperationType.METRICS_UPDATE] = api_budget * 0.2
        
        allocation[OperationType.ACTION_EXECUTION] = misc_budget
        
        return allocation
    
    def estimate_session_cost(
        self,
        estimated_hands: int,
        model_tier: str = "standard",
        table_updates_per_hour: int = 60,
        session_hours: float = 4.0,
    ) -> float:
        """Estimate total cost for a session."""
        # Inference costs: one per decision (roughly 2-3 per hand)
        inference_calls = estimated_hands * 2.5
        inference_cost = self.get_inference_cost(
            batch_size=1,
            model_tier=model_tier,
        ) * inference_calls
        
        # API call costs
        total_updates = int(table_updates_per_hour * session_hours)
        api_cost = self.get_platform_api_cost("metrics_update") * total_updates
        
        # Add overhead
        overhead = (inference_cost + api_cost) * 0.1
        
        total = inference_cost + api_cost + overhead
        
        return total
    
    def get_cost_breakdown(
        self,
        total_cost: float,
    ) -> dict[str, float]:
        """Get breakdown of costs by category."""
        return {
            "inference": total_cost * 0.60,
            "platform_api": total_cost * 0.30,
            "overhead": total_cost * 0.10,
        }
    
    @property
    def total_billed(self) -> float:
        """Get total amount billed."""
        return self._total_billed
    
    @property
    def total_tax(self) -> float:
        """Get total tax owed."""
        return self._total_tax
    
    def reset_tracking(self) -> None:
        """Reset billing tracking."""
        self._total_billed = 0.0
        self._total_tax = 0.0
