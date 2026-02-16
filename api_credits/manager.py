"""
api_credits/manager.py: API credit account management.

Manages credit balance, consumption tracking, burn rate calculation,
refill logic, transaction logging, and emergency shutdown triggers.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Optional
from uuid import uuid4

from lisaloop.api_credits.billing import BillingCalculator
from lisaloop.utils.logging import get_logger

logger = get_logger(__name__)


class TransactionType(Enum):
    """Types of credit transactions."""
    INFERENCE = "inference"
    PLATFORM_API = "platform_api"
    DATA_FETCH = "data_fetch"
    REFILL = "refill"
    ADJUSTMENT = "adjustment"


@dataclass
class Transaction:
    """Record of a credit transaction."""
    transaction_id: str
    type: TransactionType
    amount: float
    balance_before: float
    balance_after: float
    description: str
    timestamp: datetime = field(default_factory=datetime.utcnow)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class BurnRateMetrics:
    """Metrics on credit consumption."""
    credits_per_second: float
    credits_per_hour: float
    estimated_depletion_hours: float
    last_updated: datetime = field(default_factory=datetime.utcnow)


class CreditManager:
    """Manages API credits with balance tracking and alerts."""
    
    # Default credit costs
    DEFAULT_INFERENCE_COST = 0.01
    DEFAULT_API_CALL_COST = 0.001
    
    # Alert thresholds
    LOW_BALANCE_THRESHOLD = 10.0
    CRITICAL_BALANCE_THRESHOLD = 1.0
    EMERGENCY_SHUTDOWN_THRESHOLD = 0.1
    
    def __init__(
        self,
        initial_balance: float,
        billing_calculator: Optional[BillingCalculator] = None,
    ) -> None:
        """Initialize credit manager."""
        self.initial_balance = initial_balance
        self.current_balance = initial_balance
        self.billing_calculator = billing_calculator or BillingCalculator()
        
        # Transaction tracking
        self._transactions: list[Transaction] = []
        self._transaction_lock = asyncio.Lock()
        
        # Burn rate tracking
        self._consumption_window: list[tuple[datetime, float]] = []
        self._burn_rate_metrics: Optional[BurnRateMetrics] = None
        
        # Alerts
        self._alert_callbacks: list[callable] = []
        self._is_emergency_shutdown = False
    
    async def consume(
        self,
        amount: float,
        transaction_type: TransactionType,
        description: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> bool:
        """Consume credits."""
        async with self._transaction_lock:
            if amount > self.current_balance:
                logger.warning(
                    "insufficient_credits",
                    required=amount,
                    available=self.current_balance,
                )
                return False
            
            if self._is_emergency_shutdown:
                logger.critical("emergency_shutdown_active")
                return False
            
            # Record transaction
            transaction = Transaction(
                transaction_id=str(uuid4()),
                type=transaction_type,
                amount=amount,
                balance_before=self.current_balance,
                balance_after=self.current_balance - amount,
                description=description,
                metadata=metadata or {},
            )
            
            self.current_balance -= amount
            self._transactions.append(transaction)
            
            # Update consumption window
            now = datetime.utcnow()
            self._consumption_window.append((now, amount))
            
            # Prune old entries (keep last hour)
            cutoff = now - timedelta(hours=1)
            self._consumption_window = [
                (ts, amt) for ts, amt in self._consumption_window
                if ts >= cutoff
            ]
            
            logger.info(
                "credits_consumed",
                type=transaction_type.value,
                amount=amount,
                balance_after=self.current_balance,
            )
            
            # Check thresholds
            await self._check_balance_thresholds()
            
            return True
    
    async def refill(self, amount: float) -> bool:
        """Refill credits."""
        async with self._transaction_lock:
            transaction = Transaction(
                transaction_id=str(uuid4()),
                type=TransactionType.REFILL,
                amount=amount,
                balance_before=self.current_balance,
                balance_after=self.current_balance + amount,
                description="Credit refill",
            )
            
            self.current_balance += amount
            self._transactions.append(transaction)
            
            # Clear emergency shutdown if balance recovered
            if (
                self._is_emergency_shutdown
                and self.current_balance > self.CRITICAL_BALANCE_THRESHOLD
            ):
                self._is_emergency_shutdown = False
                logger.info("emergency_shutdown_cleared")
            
            logger.info(
                "credits_refilled",
                amount=amount,
                balance_after=self.current_balance,
            )
            
            return True
    
    async def adjust(
        self,
        amount: float,
        reason: str,
    ) -> bool:
        """Manually adjust balance."""
        async with self._transaction_lock:
            transaction = Transaction(
                transaction_id=str(uuid4()),
                type=TransactionType.ADJUSTMENT,
                amount=amount,
                balance_before=self.current_balance,
                balance_after=self.current_balance + amount,
                description=f"Adjustment: {reason}",
            )
            
            self.current_balance += amount
            self._transactions.append(transaction)
            
            logger.warning(
                "credits_adjusted",
                amount=amount,
                reason=reason,
                balance_after=self.current_balance,
            )
            
            return True
    
    async def consume_inference(
        self,
        batch_size: int = 1,
        model_tier: str = "standard",
    ) -> bool:
        """Consume credits for neural network inference."""
        cost = self.billing_calculator.get_inference_cost(
            batch_size=batch_size,
            model_tier=model_tier,
        )
        
        return await self.consume(
            cost,
            TransactionType.INFERENCE,
            f"Inference: batch_size={batch_size}, tier={model_tier}",
            metadata={"batch_size": batch_size, "model_tier": model_tier},
        )
    
    async def consume_platform_api(
        self,
        operation: str,
        cost_override: Optional[float] = None,
    ) -> bool:
        """Consume credits for platform API call."""
        if cost_override is not None:
            cost = cost_override
        else:
            cost = self.billing_calculator.get_platform_api_cost(operation)
        
        return await self.consume(
            cost,
            TransactionType.PLATFORM_API,
            f"Platform API: {operation}",
            metadata={"operation": operation},
        )
    
    def get_burn_rate(self) -> Optional[BurnRateMetrics]:
        """Calculate current burn rate."""
        if not self._consumption_window:
            return None
        
        time_span = (
            self._consumption_window[-1][0] - self._consumption_window[0][0]
        )
        total_consumed = sum(amt for _, amt in self._consumption_window)
        
        if time_span.total_seconds() == 0:
            return None
        
        credits_per_second = total_consumed / time_span.total_seconds()
        credits_per_hour = credits_per_second * 3600
        
        if credits_per_second > 0:
            estimated_hours = self.current_balance / credits_per_second / 3600
        else:
            estimated_hours = float("inf")
        
        metrics = BurnRateMetrics(
            credits_per_second=credits_per_second,
            credits_per_hour=credits_per_hour,
            estimated_depletion_hours=estimated_hours,
        )
        
        self._burn_rate_metrics = metrics
        return metrics
    
    def register_alert_callback(self, callback: callable) -> None:
        """Register callback for balance alerts."""
        self._alert_callbacks.append(callback)
    
    def get_transaction_history(
        self,
        limit: int = 100,
        transaction_type: Optional[TransactionType] = None,
    ) -> list[Transaction]:
        """Get transaction history."""
        transactions = self._transactions
        
        if transaction_type:
            transactions = [
                t for t in transactions
                if t.type == transaction_type
            ]
        
        return transactions[-limit:]
    
    async def _check_balance_thresholds(self) -> None:
        """Check balance and trigger alerts."""
        if self.current_balance <= self.EMERGENCY_SHUTDOWN_THRESHOLD:
            self._is_emergency_shutdown = True
            logger.critical(
                "emergency_shutdown_triggered",
                balance=self.current_balance,
            )
            await self._trigger_alert("emergency_shutdown")
        
        elif self.current_balance <= self.CRITICAL_BALANCE_THRESHOLD:
            logger.critical(
                "critical_balance_threshold",
                balance=self.current_balance,
            )
            await self._trigger_alert("critical_balance")
        
        elif self.current_balance <= self.LOW_BALANCE_THRESHOLD:
            logger.warning(
                "low_balance_threshold",
                balance=self.current_balance,
            )
            await self._trigger_alert("low_balance")
    
    async def _trigger_alert(self, alert_type: str) -> None:
        """Trigger registered alert callbacks."""
        for callback in self._alert_callbacks:
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(alert_type, self.current_balance)
                else:
                    callback(alert_type, self.current_balance)
            except Exception as e:
                logger.error("alert_callback_error", error=str(e))
