"""
platforms/base.py: Abstract platform base class and Protocol.

Defines the interface that all poker platform implementations must follow,
enabling polymorphic access to different poker rooms.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional, Protocol, runtime_checkable

from lisaloop.core.types import GameState, Action


@dataclass
class TableInfo:
    """Information about a poker table."""
    table_id: str
    name: str
    limit_type: str  # "FIXED", "LIMIT", "POT_LIMIT", "NO_LIMIT"
    stakes: tuple[float, float]  # (sb, bb)
    seats: int
    seated: int
    players: list[dict[str, Any]]
    created_at: datetime


@dataclass
class HandHistory:
    """Hand history record."""
    hand_id: str
    table_id: str
    started_at: datetime
    players: list[str]
    actions: list[tuple[str, str, Optional[float]]]  # (player, action, amount)
    final_board: Optional[str]
    winner: Optional[str]


@runtime_checkable
class PlatformProtocol(Protocol):
    """Protocol for platform implementations."""
    
    async def connect(self) -> bool:
        """Establish connection to platform."""
        ...
    
    async def disconnect(self) -> bool:
        """Close connection."""
        ...
    
    async def get_available_tables(self) -> list[dict[str, Any]]:
        """Get list of available tables."""
        ...
    
    async def join_table(
        self,
        table_id: str,
        seat: Optional[int] = None,
        buy_in_bb: float = 100.0,
    ) -> bool:
        """Join a table."""
        ...
    
    async def leave_table(self, table_id: str) -> bool:
        """Leave a table."""
        ...
    
    async def take_action(
        self,
        table_id: str,
        action: Action,
        timeout_seconds: float = 10.0,
    ) -> bool:
        """Execute action on table."""
        ...
    
    async def get_game_state(self, table_id: str) -> GameState:
        """Get current game state for table."""
        ...


class BasePlatform(ABC):
    """Abstract base class for poker platform implementations."""
    
    def __init__(self, username: str, password: str) -> None:
        """Initialize platform with credentials."""
        self.username = username
        self.password = password
        self.is_connected = False
    
    @abstractmethod
    async def connect(self) -> bool:
        """Establish connection to platform."""
        pass
    
    @abstractmethod
    async def disconnect(self) -> bool:
        """Close connection."""
        pass
    
    @abstractmethod
    async def get_available_tables(self) -> list[dict[str, Any]]:
        """Get list of available tables with metrics."""
        pass
    
    @abstractmethod
    async def get_table_info(self, table_id: str) -> Optional[TableInfo]:
        """Get detailed info about a table."""
        pass
    
    @abstractmethod
    async def join_table(
        self,
        table_id: str,
        seat: Optional[int] = None,
        buy_in_bb: float = 100.0,
    ) -> bool:
        """Join a table at specified seat."""
        pass
    
    @abstractmethod
    async def leave_table(self, table_id: str) -> bool:
        """Leave a table."""
        pass
    
    @abstractmethod
    async def take_action(
        self,
        table_id: str,
        action: Action,
        timeout_seconds: float = 10.0,
    ) -> bool:
        """Execute action on table."""
        pass
    
    @abstractmethod
    async def get_game_state(self, table_id: str) -> GameState:
        """Get current game state for table."""
        pass
    
    @abstractmethod
    async def get_table_metrics(self, table_id: str) -> dict[str, Any]:
        """Get real-time metrics for table."""
        pass
    
    @abstractmethod
    async def get_hand_history(self, hand_id: str) -> Optional[HandHistory]:
        """Get hand history for a completed hand."""
        pass
    
    @abstractmethod
    async def parse_hand_history(self, raw_text: str) -> Optional[HandHistory]:
        """Parse hand history from raw text."""
        pass
    
    async def __aenter__(self) -> BasePlatform:
        """Async context manager entry."""
        await self.connect()
        return self
    
    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Async context manager exit."""
        await self.disconnect()
