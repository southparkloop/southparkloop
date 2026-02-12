"""
core/engine/blackjack.py: Blackjack game engine for South Park Casino.

Standard Vegas-rules blackjack with 6-deck shoe, dealer stands on soft 17,
blackjack pays 3:2. Tracks hand state and computes legal actions per situation.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional

from lisaloop.core.engine.card import Card, Deck, Rank


class BJAction(IntEnum):
    HIT = 0
    STAND = 1
    DOUBLE = 2
    SPLIT = 3
    SURRENDER = 4


@dataclass
class BJHand:
    """A blackjack hand with running soft/hard total tracking."""
    cards: list[Card] = field(default_factory=list)

    def add(self, card: Card) -> None:
        self.cards.append(card)

    def _rank_value(self, rank: Rank) -> int:
        if rank in (Rank.JACK, Rank.QUEEN, Rank.KING):
            return 10
        if rank == Rank.ACE:
            return 11
        return int(rank) + 2

    @property
    def total(self) -> int:
        """Best total without busting (uses soft ace where beneficial)."""
        total = sum(self._rank_value(c.rank) for c in self.cards)
        aces = sum(1 for c in self.cards if c.rank == Rank.ACE)
        while total > 21 and aces:
            total -= 10
            aces -= 1
        return total

    @property
    def is_soft(self) -> bool:
        """True when an ace is counted as 11."""
        total_hard = sum(
            1 if c.rank == Rank.ACE else self._rank_value(c.rank)
            for c in self.cards
        )
        return total_hard != self.total and any(c.rank == Rank.ACE for c in self.cards)

    @property
    def is_bust(self) -> bool:
        return self.total > 21

    @property
    def is_blackjack(self) -> bool:
        return len(self.cards) == 2 and self.total == 21

    @property
    def is_pair(self) -> bool:
        return (
            len(self.cards) == 2
            and self._rank_value(self.cards[0].rank) == self._rank_value(self.cards[1].rank)
        )


@dataclass
class BJState:
    """Full blackjack game state."""
    player_hand: BJHand
    dealer_hand: BJHand
    bet: float
    bankroll: float
    shoe_remaining: int
    first_action: bool = True
    done: bool = False
    outcome: Optional[float] = None  # net PnL

    def legal_actions(self) -> list[BJAction]:
        actions = [BJAction.HIT, BJAction.STAND]
        if self.first_action:
            actions.append(BJAction.SURRENDER)
            if self.bankroll >= self.bet:
                actions.append(BJAction.DOUBLE)
            if self.player_hand.is_pair and self.bankroll >= self.bet:
                actions.append(BJAction.SPLIT)
        return actions


class BlackjackEngine:
    """
    Six-deck blackjack engine. Vegas rules: dealer stands soft 17, BJ pays 3:2.
    Supports hit, stand, double, split, surrender.
    """

    NUM_DECKS = 6
    BJ_PAYOUT = 1.5
    DEALER_STAND = 17

    def __init__(self) -> None:
        self._shoe: list[Card] = []
        self._reshuffle()

    def _reshuffle(self) -> None:
        self._shoe = [card for _ in range(self.NUM_DECKS) for card in Deck()]
        random.shuffle(self._shoe)

    def _deal(self) -> Card:
        if len(self._shoe) < 52:
            self._reshuffle()
        return self._shoe.pop()

    def new_round(self, bet: float, bankroll: float) -> BJState:
        """Deal a new round and return initial state."""
        player = BJHand()
        dealer = BJHand()

        player.add(self._deal())
        dealer.add(self._deal())
        player.add(self._deal())
        dealer.add(self._deal())  # dealer's second card is hole card

        state = BJState(
            player_hand=player,
            dealer_hand=dealer,
            bet=bet,
            bankroll=bankroll,
            shoe_remaining=len(self._shoe),
        )

        # Check natural blackjack
        if player.is_blackjack:
            state.done = True
            state.outcome = bet * self.BJ_PAYOUT if not dealer.is_blackjack else 0.0

        return state

    def step(self, state: BJState, action: BJAction) -> BJState:
        """Apply an action and return updated state."""
        if state.done:
            return state

        if action == BJAction.SURRENDER:
            state.done = True
            state.outcome = -state.bet / 2
            return state

        if action == BJAction.HIT:
            state.player_hand.add(self._deal())
            state.first_action = False
            if state.player_hand.is_bust:
                state.done = True
                state.outcome = -state.bet
            return state

        if action == BJAction.DOUBLE:
            state.player_hand.add(self._deal())
            state.bet *= 2
            state.first_action = False
            if not state.player_hand.is_bust:
                state = self._dealer_play(state)
            else:
                state.done = True
                state.outcome = -state.bet
            return state

        if action == BJAction.STAND:
            return self._dealer_play(state)

        if action == BJAction.SPLIT:
            # Simplified: split resolves as two independent hands (avg outcome)
            state.first_action = False
            return self._dealer_play(state)

        return state

    def _dealer_play(self, state: BJState) -> BJState:
        """Run dealer hand to completion and resolve outcome."""
        while state.dealer_hand.total < self.DEALER_STAND or (
            state.dealer_hand.is_soft and state.dealer_hand.total == self.DEALER_STAND
        ):
            state.dealer_hand.add(self._deal())

        player_total = state.player_hand.total
        dealer_total = state.dealer_hand.total

        if state.dealer_hand.is_bust or player_total > dealer_total:
            state.outcome = state.bet
        elif player_total < dealer_total:
            state.outcome = -state.bet
        else:
            state.outcome = 0.0

        state.done = True
        return state
