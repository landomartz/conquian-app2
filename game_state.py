"""
Shared constants and card utilities for the Conquian advisor.
"""

RANKS = ['A', '2', '3', '4', '5', '6', '7', 'J', 'Q', 'K']
SUITS = ['C', 'D', 'H', 'S']
DECK  = [r + s for r in RANKS for s in SUITS]
RANK_ORDER = {r: i for i, r in enumerate(RANKS)}

SUIT_NAMES = {'H': 'Copas', 'D': 'Oros', 'S': 'Espadas', 'C': 'Bastos'}
RANK_NAMES = {
    'A': 'As', '2': '2', '3': '3', '4': '4', '5': '5',
    '6': '6', '7': '7', 'J': 'Jota', 'Q': 'Caballo', 'K': 'Rey',
}


def card_name(card: str) -> str:
    rank = card[:-1]
    suit = card[-1]
    return f"{RANK_NAMES.get(rank, rank)} de {SUIT_NAMES.get(suit, suit)}"


def get_rank(card: str) -> str:
    return card[:-1]


def get_suit(card: str) -> str:
    return card[-1]


def rank_idx(card: str) -> int:
    return RANK_ORDER[get_rank(card)]


def valid_card(card: str) -> bool:
    return len(card) >= 2 and card[:-1] in RANKS and card[-1] in SUITS


def parse_cards(text) -> list:
    """Accept a string 'AH,5C' or a list and return valid card list."""
    if isinstance(text, list):
        return [c.upper() for c in text if valid_card(c.upper())]
    tokens = []
    for part in str(text).replace(',', ' ').split():
        p = part.strip().upper()
        if valid_card(p):
            tokens.append(p)
    return tokens
