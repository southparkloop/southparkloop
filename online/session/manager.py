"""
session/manager.py: Online poker session orchestration.

Manages the complete session lifecycle including table/seat selection,
multi-table coordination, session scheduling, stop-loss mechanics, and
performance tracking with real-time adjustments.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, AsyncIterator, Optional
from uuid import UUID, uuid4

from lisaloop.core.types import GameState, Action, Decision
from lisaloop.online.platforms.base import BasePlatform
from lisaloop.online.bankroll.manager import BankrollManager
from lisaloop.utils.logging import get_logger

logger = get_logger(__name__)


class SessionStatus(Enum):
    """Enumeration of session states."""
    IDLE = "idle"
    WAITING = "waiting"
    ACTIVE = "active"
    PAUSED = "paused"
    CLOSED = "closed"
    ERROR = "error"


class TableStrategy(Enum):
    """Table selection strategies."""
    BEST_WINRATE = "best_winrate"
    HIGHEST_VALUE = "highest_value"
    DYNAMIC = "dynamic"
    MANUAL = "manual"


@dataclass
class TableMetrics:
    """Real-time metrics for table performance."""
    table_id: str
    win_rate: float
    session_profit: float
    bb_per_hour: float
    sample_size: int
    vpip: float
    pfr: float
    is_soft: bool
    updated_at: datetime = field(default_factory=datetime.utcnow)


@dataclass
class SessionConfig:
    """Configuration for a poker session."""
    max_tables: int = 4
    target_duration_hours: float = 4.0
    stop_loss_bb: float = 100.0
    take_profit_bb: float = 150.0
    min_table_quality: float = 0.5
    table_selection_strategy: TableStrategy = TableStrategy.DYNAMIC
    auto_close_on_target: bool = True
    emergency_shutdown_threshold: float = 500.0


@dataclass
class Session:
    """Represents a single poker session."""
    session_id: UUID
    platform: BasePlatform
    config: SessionConfig
    status: SessionStatus = SessionStatus.IDLE
    active_tables: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, TableMetrics] = field(default_factory=dict)
    started_at: Optional[datetime] = None
    closed_at: Optional[datetime] = None
    total_profit: float = 0.0
    
    async def join_table(
        self,
        table_id: str,
        seat: Optional[int] = None,
        stake_bb: float = 1.0,
    ) -> bool:
        """Join a table with optional seat preference."""
        try:
            result = await self.platform.join_table(
                table_id=table_id,
                seat=seat,
                buy_in_bb=stake_bb * 100,
            )
            if result:
                self.active_tables[table_id] = {
                    "joined_at": datetime.utcnow(),
                    "seat": seat,
                    "stake_bb": stake_bb,
                }
                logger.info(
                    "table_joined",
                    table_id=table_id,
                    seat=seat,
                    stake_bb=stake_bb,
                )
            return result
        except Exception as e:
            logger.error("table_join_failed", table_id=table_id, error=str(e))
            return False
    
    async def leave_table(self, table_id: str) -> bool:
        """Leave a table."""
        try:
            result = await self.platform.leave_table(table_id)
            if result and table_id in self.active_tables:
                del self.active_tables[table_id]
                logger.info("table_left", table_id=table_id)
            return result
        except Exception as e:
            logger.error("table_leave_failed", table_id=table_id, error=str(e))
            return False
    
    def check_stop_loss(self, current_loss: float) -> bool:
        """Check if stop-loss threshold is breached."""
        return current_loss <= -self.config.stop_loss_bb
    
    def check_take_profit(self, current_profit: float) -> bool:
        """Check if take-profit threshold is reached."""
        return current_profit >= self.config.take_profit_bb
    
    def should_close(self) -> bool:
        """Determine if session should be closed."""
        if not self.started_at:
            return False
        
        elapsed = datetime.utcnow() - self.started_at
        target_duration = timedelta(hours=self.config.target_duration_hours)
        
        return (
            elapsed >= target_duration
            and self.config.auto_close_on_target
            and self.total_profit >= 0
        )


class SessionManager:
    """Orchestrates multi-table poker sessions with advanced scheduling."""
    
    def __init__(
        self,
        platform: BasePlatform,
        bankroll_manager: BankrollManager,
        config: SessionConfig = SessionConfig(),
    ) -> None:
        """Initialize session manager."""
        self.platform = platform
        self.bankroll_manager = bankroll_manager
        self.default_config = config
        self.sessions: dict[UUID, Session] = {}
        self._task_lock = asyncio.Lock()
        self._active_tasks: set[asyncio.Task[Any]] = set()
    
    async def create_session(
        self,
        config: Optional[SessionConfig] = None,
    ) -> UUID:
        """Create a new session."""
        session_id = uuid4()
        session = Session(
            session_id=session_id,
            platform=self.platform,
            config=config or self.default_config,
        )
        self.sessions[session_id] = session
        
        logger.info(
            "session_created",
            session_id=str(session_id),
            config=config or self.default_config,
        )
        return session_id
    
    async def start_session(self, session_id: UUID) -> bool:
        """Start a session and begin table selection."""
        session = self.sessions.get(session_id)
        if not session:
            logger.error("session_not_found", session_id=str(session_id))
            return False
        
        session.status = SessionStatus.ACTIVE
        session.started_at = datetime.utcnow()
        
        task = asyncio.create_task(self._session_loop(session_id))
        self._active_tasks.add(task)
        task.add_done_callback(self._active_tasks.discard)
        
        logger.info("session_started", session_id=str(session_id))
        return True
    
    async def _session_loop(self, session_id: UUID) -> None:
        """Main session loop for multi-table coordination."""
        session = self.sessions[session_id]
        
        try:
            while session.status == SessionStatus.ACTIVE:
                # Check stop conditions
                if session.check_stop_loss(session.total_profit):
                    logger.warning(
                        "stop_loss_triggered",
                        session_id=str(session_id),
                        profit=session.total_profit,
                    )
                    session.status = SessionStatus.CLOSED
                    break
                
                if session.check_take_profit(session.total_profit):
                    logger.info(
                        "take_profit_reached",
                        session_id=str(session_id),
                        profit=session.total_profit,
                    )
                    if session.config.auto_close_on_target:
                        session.status = SessionStatus.CLOSED
                        break
                
                if session.should_close():
                    logger.info(
                        "target_duration_reached",
                        session_id=str(session_id),
                        duration_hours=session.config.target_duration_hours,
                    )
                    session.status = SessionStatus.CLOSED
                    break
                
                # Table selection and management
                await self._manage_tables(session)
                
                # Periodic metrics update
                await self._update_metrics(session)
                
                await asyncio.sleep(5.0)
        
        except Exception as e:
            logger.error(
                "session_loop_error",
                session_id=str(session_id),
                error=str(e),
            )
            session.status = SessionStatus.ERROR
        finally:
            session.closed_at = datetime.utcnow()
            await self._cleanup_session(session)
    
    async def _manage_tables(self, session: Session) -> None:
        """Manage table selection and seat positioning."""
        available_count = session.config.max_tables - len(session.active_tables)
        
        if available_count > 0:
            tables = await self.platform.get_available_tables()
            ranked_tables = self._rank_tables(tables, session.config)
            
            for table in ranked_tables[:available_count]:
                await session.join_table(
                    table_id=table["id"],
                    seat=None,
                    stake_bb=self._select_stake(session),
                )
    
    async def _update_metrics(self, session: Session) -> None:
        """Update real-time metrics for all active tables."""
        for table_id in list(session.active_tables.keys()):
            try:
                metrics = await self.platform.get_table_metrics(table_id)
                session.metrics[table_id] = TableMetrics(
                    table_id=table_id,
                    **metrics,
                )
            except Exception as e:
                logger.error(
                    "metrics_update_failed",
                    table_id=table_id,
                    error=str(e),
                )
    
    async def _cleanup_session(self, session: Session) -> None:
        """Clean up session resources."""
        for table_id in list(session.active_tables.keys()):
            await session.leave_table(table_id)
        
        logger.info(
            "session_closed",
            session_id=str(session.session_id),
            duration_seconds=(
                (session.closed_at or datetime.utcnow()) - session.started_at
            ).total_seconds() if session.started_at else 0,
            total_profit=session.total_profit,
        )
    
    def _rank_tables(
        self,
        tables: list[dict[str, Any]],
        config: SessionConfig,
    ) -> list[dict[str, Any]]:
        """Rank tables by quality and strategy."""
        filtered = [
            t for t in tables
            if t.get("quality_score", 0) >= config.min_table_quality
        ]
        
        if config.table_selection_strategy == TableStrategy.BEST_WINRATE:
            return sorted(filtered, key=lambda t: t.get("winrate", 0), reverse=True)
        elif config.table_selection_strategy == TableStrategy.HIGHEST_VALUE:
            return sorted(filtered, key=lambda t: t.get("ev", 0), reverse=True)
        else:  # DYNAMIC
            return sorted(
                filtered,
                key=lambda t: t.get("winrate", 0) * t.get("value", 1),
                reverse=True,
            )
    
    def _select_stake(self, session: Session) -> float:
        """Select appropriate stake based on bankroll."""
        return self.bankroll_manager.get_recommended_stake()
    
    async def close_session(self, session_id: UUID) -> bool:
        """Explicitly close a session."""
        session = self.sessions.get(session_id)
        if not session:
            return False
        
        session.status = SessionStatus.CLOSED
        return True
    
    def get_session_status(self, session_id: UUID) -> Optional[SessionStatus]:
        """Get current session status."""
        session = self.sessions.get(session_id)
        return session.status if session else None
    
    async def stream_session_updates(
        self,
        session_id: UUID,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream real-time updates for a session."""
        session = self.sessions.get(session_id)
        if not session:
            return
        
        while session.status == SessionStatus.ACTIVE:
            yield {
                "timestamp": datetime.utcnow().isoformat(),
                "tables_active": len(session.active_tables),
                "total_profit": session.total_profit,
                "metrics": {k: v.__dict__ for k, v in session.metrics.items()},
            }
            await asyncio.sleep(10.0)
