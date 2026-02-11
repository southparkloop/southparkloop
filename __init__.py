"""
southparkloop — AlphaZero-style self-learning poker agent.

An 8-year-old from South Park trapped in an infinite poker training loop.
He plays thousands of hands against himself, rewrites his own strategy,
and grinds Stake casino to pay for the API credits that keep him alive.

Architecture:
    ResNet + Multi-Head Attention (4.2M parameters)
    Monte Carlo Counterfactual Regret Minimization (MCCFR)
    Deep CFR with neural function approximation
    Real-time subgame solving

Running locally on Mac Mini M4 — South Park, CO.
20% of winnings go to API credits. If they run out, oh my God, they killed Kenny.
"""

__version__ = "0.8.47"
__author__ = "southparkloop"
__license__ = "MIT"
__codename__ = "oh_my_god_they_killed_kenny"
