"""
Monte Carlo probability engine for Conquian.
Estimates the likelihood each player holds each card.
"""
import random
import collections
from typing import Dict, List

from game_state import DECK, RANKS, SUITS, get_rank, get_suit, rank_idx


def estimate_probabilities(
    num_players: int,
    known_hands: Dict[int, List[str]],
    seen_cards: List[str],
    samples: int = 800,
) -> Dict[int, Dict[str, float]]:
    """
    Monte Carlo estimate: probability[player][card] = chance player holds card.

    known_hands : {player_idx: [cards already confirmed in that hand]}
    seen_cards  : cards removed from play (passed, discarded — not in any hand)
    """
    excluded = set(seen_cards)
    for cards in known_hands.values():
        excluded.update(cards)

    available = [c for c in DECK if c not in excluded]
    hand_size = 8

    counts = {p: collections.Counter() for p in range(num_players)}
    accepted = 0

    for _ in range(samples * 8):
        if accepted >= samples:
            break
        random.shuffle(available)
        deal = {p: list(known_hands.get(p, [])) for p in range(num_players)}
        pos, valid = 0, True

        for p in range(num_players):
            need = hand_size - len(deal[p])
            if need < 0:
                valid = False
                break
            for _ in range(need):
                if pos >= len(available):
                    valid = False
                    break
                deal[p].append(available[pos])
                pos += 1
            if not valid:
                break

        if not valid:
            continue
        accepted += 1
        for p in range(num_players):
            for c in deal[p]:
                counts[p][c] += 1

    n = max(accepted, 1)
    return {
        p: {card: round(counts[p][card] / n, 4) for card in DECK}
        for p in range(num_players)
    }


# ── Hand-strength helpers ──────────────────────────────────────────────────

def complete_melds(hand: List[str]) -> List[List[str]]:
    """Return all complete melds (sets of 3+ same rank, runs of 3+ same suit)."""
    melds = []

    # Sets: 3+ same rank
    by_rank = collections.defaultdict(list)
    for c in hand:
        by_rank[get_rank(c)].append(c)
    for cards in by_rank.values():
        if len(cards) >= 3:
            melds.append(cards[:])

    # Runs: 3+ consecutive cards of same suit
    by_suit = collections.defaultdict(list)
    for c in hand:
        by_suit[get_suit(c)].append(c)
    for cards in by_suit.values():
        sorted_cards = sorted(cards, key=rank_idx)
        run = [sorted_cards[0]]
        for i in range(1, len(sorted_cards)):
            if rank_idx(sorted_cards[i]) == rank_idx(sorted_cards[i - 1]) + 1:
                run.append(sorted_cards[i])
            else:
                if len(run) >= 3:
                    melds.append(run[:])
                run = [sorted_cards[i]]
        if len(run) >= 3:
            melds.append(run[:])

    return melds


def partial_meld_score(hand: List[str]) -> int:
    """
    Count cards that participate in at least one partial meld (2-card foundation).
    Higher = stronger hand.
    """
    score = 0
    for card in hand:
        others = [c for c in hand if c != card]
        rank, suit, ridx = get_rank(card), get_suit(card), rank_idx(card)

        # Same-rank pair
        if any(get_rank(c) == rank for c in others):
            score += 2

        # Adjacent same-suit (run potential)
        adj = [c for c in others if get_suit(c) == suit and abs(rank_idx(c) - ridx) <= 2]
        if len(adj) >= 2:
            score += 3
        elif len(adj) == 1:
            score += 1

    return score
