"""
platforms: Casino platform integration layer.

Provides abstractions and implementations for connecting to Stake casino,
including round history parsing, action injection, and real-time table state
reading for blackjack.
"""

from lisaloop.online.platforms.base import BasePlatform, PlatformProtocol
from lisaloop.online.platforms.stake import StakePlatform

__all__ = [
    "BasePlatform",
    "PlatformProtocol",
    "StakePlatform",
]
