from flask import Flask, render_template, request, jsonify
import random
import itertools
import collections
import io
from PIL import Image
import pytesseract

from game_state import parse_cards as gc_parse
from probability_engine import estimate_probabilities
from advisor import recommend_discard

app = Flask(__name__)

RANKS = ['A','2','3','4','5','6','7','J','Q','K']
SUITS = ['C','D','H','S']
DECK = [r + s for r in RANKS for s in SUITS]

def parse_cards(text):
    # simple parser: tokens like AH, 5C, JD
    tokens = []
    for part in text.replace(',', ' ').split():
        p = part.strip().upper()
        if len(p) >= 2 and p[:1] in RANKS and p[1] in ''.join(SUITS):
            tokens.append(p)
        elif len(p) >= 2 and p[:2] in RANKS and p[2:3] in ''.join(SUITS):
            tokens.append(p[:3])
    return [t for t in tokens if t in DECK]

def sample_possibilities(num_players, known_by_player, passed_cards, bas_index, samples=2000):
    # Monte Carlo sampling of deals consistent with known cards
    # known_by_player: dict idx -> list of cards
    deck = set(DECK)
    known = set()
    for v in known_by_player.values():
        known.update(v)
    known.update(passed_cards)
    available = list(deck - known)

    counts = {p: collections.Counter() for p in range(num_players)}
    target_hand_size = 8

    # If bas has first 8 discarded, treat bas's hand as known if provided; else bas will get a special slice if unassigned
    tries = 0
    accepted = 0
    while accepted < samples and tries < samples*10:
        tries += 1
        random.shuffle(available)
        deal = {}
        idx = 0
        # assign known hands first
        for p in range(num_players):
            if p in known_by_player:
                deal[p] = list(known_by_player[p])[:]
        # fill remaining players
        pos = 0
        for p in range(num_players):
            have = len(deal.get(p, []))
            need = target_hand_size - have
            if need < 0:
                deal = None
                break
            deal.setdefault(p, [])
            for _ in range(need):
                if pos >= len(available):
                    deal = None
                    break
                deal[p].append(available[pos]); pos += 1
            if deal is None:
                break
        if deal is None:
            continue
        # simple consistency check: passed_cards and known already removed
        accepted += 1
        for p in range(num_players):
            for c in deal[p]:
                counts[p][c] += 1

    # convert counts to probabilities
    probs = {str(p): {} for p in range(num_players)}
    if accepted == 0:
        return probs
    for p in range(num_players):
        for card in DECK:
            probs[str(p)][card] = round(counts[p][card] / accepted, 4)
    return probs

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/compute', methods=['POST'])
def api_compute():
    data = request.json
    num_players = int(data.get('num_players', 4))
    bas_index = data.get('bas_index')
    passed = parse_cards(data.get('passed', ''))
    known = {}
    for k,v in (data.get('known', {}) or {}).items():
        try:
            pk = int(k)
        except:
            continue
        known[pk] = parse_cards(v)
    samples = int(data.get('samples', 2000))
    probs = sample_possibilities(num_players, known, passed, bas_index, samples=samples)
    return jsonify({'probs': probs, 'samples_used': samples})

@app.route('/advisor/analyze', methods=['POST'])
def advisor_analyze():
    data = request.json
    my_hand       = gc_parse(data.get('my_hand', []))
    num_players   = int(data.get('num_players', 4))
    my_player_idx = int(data.get('my_player_idx', 0))
    seen_cards    = gc_parse(data.get('seen_cards', []))
    raw_known     = data.get('other_known') or {}
    other_known   = {
        int(k): gc_parse(v)
        for k, v in raw_known.items()
        if int(k) != my_player_idx
    }
    all_known = dict(other_known)
    all_known[my_player_idx] = my_hand
    probs     = estimate_probabilities(num_players, all_known, seen_cards,
                                       int(data.get('samples', 500)))
    opp_probs = {p: probs[p] for p in probs if p != my_player_idx}
    rec       = recommend_discard(my_hand, other_known, opp_probs, my_player_idx)
    return jsonify({
        'recommendation': rec,
        'probs': {str(k): v for k, v in probs.items()},
    })


@app.route('/upload', methods=['POST'])
def upload():
    if 'image' not in request.files:
        return jsonify({'error': 'no image'}), 400
    f = request.files['image']
    img = Image.open(io.BytesIO(f.read())).convert('RGB')
    text = pytesseract.image_to_string(img)
    cards = parse_cards(text)
    return jsonify({'text': text, 'cards': cards})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5001)
