"""
Rule-based Conquian advisor.

For each card in my hand it computes:
  - hand_value_after  : partial-meld score of remaining 7 cards
  - danger            : 0-1 risk that discarding helps an opponent
  - net_score         : hand_value_after - danger_penalty

Returns the best discard, risk level, Spanish explanation, and dangerous cards.
"""
import collections
from typing import Dict, List, Tuple, Optional

from game_state import (
    RANKS, SUITS, DECK, SUIT_NAMES, RANK_NAMES,
    get_rank, get_suit, rank_idx, card_name,
)
from probability_engine import complete_melds, partial_meld_score


# ── Danger analysis ────────────────────────────────────────────────────────

def _opponent_danger(
    card: str,
    other_known: Dict[int, List[str]],
    opp_probs: Dict[int, Dict[str, float]],
) -> Tuple[float, Optional[str]]:
    """
    Estimate how dangerous it is to discard `card`.
    Returns (danger 0-1, Spanish explanation or None).
    """
    rank, suit, ridx = get_rank(card), get_suit(card), rank_idx(card)
    max_danger = 0.0
    reasons: List[str] = []

    for p_idx, hand in other_known.items():
        pname = f"Jugador {p_idx + 1}"

        # ── Set danger: opponent has 2 of same rank ──────────────────────
        same = [c for c in hand if get_rank(c) == rank]
        if len(same) >= 2:
            max_danger = max(max_danger, 0.95)
            reasons.append(f"{pname} ya tiene {len(same)} {RANK_NAMES.get(rank, rank)}s — completaría juego")
        elif len(same) == 1:
            max_danger = max(max_danger, 0.40)
            reasons.append(f"{pname} tiene un {RANK_NAMES.get(rank, rank)}")

        # ── Run danger: opponent has cards adjacent in same suit ──────────
        suit_opp = [c for c in hand if get_suit(c) == suit]
        opp_ridxs = sorted(rank_idx(c) for c in suit_opp)

        for i in opp_ridxs:
            # card fits perfectly inside or extends a run
            if (ridx - 1) in opp_ridxs and (ridx + 1) in opp_ridxs:
                max_danger = max(max_danger, 0.98)
                reasons.append(f"{pname} tiene {SUIT_NAMES[suit]} {ridx - 1}º y {ridx + 1}º — CIERRA secuencia")
                break
            if abs(i - ridx) == 1 and any(abs(j - ridx) <= 2 and j != i for j in opp_ridxs):
                max_danger = max(max_danger, 0.75)
                reasons.append(f"{pname} tiene secuencia de {SUIT_NAMES[suit]} adyacente")
                break
            if abs(i - ridx) == 1:
                max_danger = max(max_danger, 0.30)

    # ── Probability-based danger for unknown opponents ────────────────────
    for p_idx, probs in opp_probs.items():
        if p_idx in other_known:
            continue
        p = probs.get(card, 0)
        if p > 0.6:
            max_danger = max(max_danger, 0.45)

    reason_str = reasons[0] if reasons else None
    return round(max_danger, 2), reason_str


# ── Hand evaluation ────────────────────────────────────────────────────────

def _card_own_value(card: str, hand: List[str]) -> int:
    """How many partial/complete melds does this card support in my hand?"""
    rank, suit, ridx = get_rank(card), get_suit(card), rank_idx(card)
    others = [c for c in hand if c != card]
    value = 0

    # Same-rank support
    sr = [c for c in others if get_rank(c) == rank]
    if len(sr) >= 2:
        value += 4   # completes a set
    elif len(sr) == 1:
        value += 2   # pair, one away from set

    # Same-suit sequence support
    sa = [c for c in others if get_suit(c) == suit and abs(rank_idx(c) - ridx) <= 2]
    if len(sa) >= 2:
        value += 4
    elif len(sa) == 1:
        value += 2

    return value


# ── Main advisor ───────────────────────────────────────────────────────────

def recommend_discard(
    my_hand: List[str],
    other_known: Dict[int, List[str]],
    opp_probs: Dict[int, Dict[str, float]],
    my_player_idx: int,
) -> dict:
    """
    Analyse each card in my_hand and return the safest, strongest discard.

    Returns
    -------
    {
      best_discard   : str | None
      risk_level     : 'low' | 'medium' | 'high'
      reason         : str (Spanish)
      dangerous_cards: list[str]
      all_options    : list[{card, risk_level, reason, danger, value_lost}]
      hand_melds     : list[list[str]]
    }
    """
    if not my_hand:
        return {
            'best_discard': None,
            'risk_level': 'low',
            'reason': 'No hay cartas en tu mano para analizar.',
            'dangerous_cards': [],
            'all_options': [],
            'hand_melds': [],
        }

    current_melds = complete_melds(my_hand)
    # Cards locked in complete melds should not be discarded
    locked = set(c for meld in current_melds for c in meld)

    options = []

    for card in my_hand:
        remaining = [c for c in my_hand if c != card]
        hand_val   = partial_meld_score(remaining)
        own_val    = _card_own_value(card, my_hand)
        danger, dreason = _opponent_danger(card, other_known, opp_probs)
        in_meld    = card in locked

        # Penalise discarding a card that completes a meld
        meld_penalty = 50 if in_meld else 0
        net = hand_val * 10 - danger * 80 - meld_penalty

        risk = 'high' if danger >= 0.65 else 'medium' if danger >= 0.30 else 'low'

        options.append({
            'card': card,
            'net': net,
            'hand_val': hand_val,
            'own_val': own_val,
            'danger': danger,
            'danger_reason': dreason,
            'in_meld': in_meld,
            'risk_level': risk,
        })

    options.sort(key=lambda x: x['net'], reverse=True)
    best = options[0]

    # Dangerous cards: any discard with danger >= 0.60
    dangerous = [o['card'] for o in options if o['danger'] >= 0.60]

    return {
        'best_discard': best['card'],
        'risk_level': best['risk_level'],
        'reason': _explain_es(best, my_hand, current_melds),
        'dangerous_cards': dangerous,
        'all_options': [_option_summary(o) for o in options],
        'hand_melds': [[c for c in m] for m in current_melds],
    }


def _explain_es(best: dict, my_hand: List[str], current_melds: List[List[str]]) -> str:
    card = best['card']
    cname = card_name(card)
    parts: List[str] = []

    if best['in_meld']:
        parts.append(f"⚠️ El {cname} forma parte de una combinación completa en tu mano — considera otra opción.")
    elif best['own_val'] == 0:
        parts.append(f"El {cname} está aislado en tu mano, no forma ninguna combinación.")
    elif best['own_val'] <= 2:
        parts.append(f"El {cname} tiene poco potencial — es tu mejor candidato para descartar.")
    else:
        parts.append(f"Aunque el {cname} tiene algo de potencial, es la opción que menos te perjudica.")

    if current_melds:
        meld_strs = [' + '.join(card_name(c) for c in m) for m in current_melds]
        parts.append(f"Tus combinaciones activas: {'; '.join(meld_strs)}.")

    if best['risk_level'] == 'high':
        parts.append(f"🔴 RIESGO ALTO: {best['danger_reason'] or 'puede darle una ventaja importante a un oponente'}.")
    elif best['risk_level'] == 'medium':
        reason = best['danger_reason'] or 'podría ayudar a algún jugador'
        parts.append(f"🟡 Riesgo moderado: {reason}.")
    else:
        parts.append("🟢 Bajo riesgo — es poco probable que ayude a tus oponentes.")

    return ' '.join(parts)


def _option_summary(o: dict) -> dict:
    return {
        'card': o['card'],
        'risk_level': o['risk_level'],
        'danger': o['danger'],
        'value_lost': o['own_val'],
        'reason': (o['danger_reason'] or ('Carta aislada' if o['own_val'] == 0 else 'Bajo potencial')),
    }
