"""
southparkloop: South Park Casino agent core.

Four AI agents (Stan, Kyle, Kenny, Cartman) grinding blackjack on Stake.
Arctic-AWM-4B world model + MCTS for real-time decision making.
All training runs locally on a Mac Mini M4.

Modules:
    - engine: Blackjack game engine + card primitives
    - nn: Arctic-AWM-4B wrapper, policy/value heads
    - search: MCTS with UCB1 exploration
    - game: Game tree and information set representations
"""

from lisaloop.core import engine, nn, search

__version__ = "0.8.47"
__author__ = "southparkloop"

__all__ = [
    "engine",
    "nn",
    "search",
]
