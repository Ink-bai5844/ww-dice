"""Badge-specific legal sets, scoring and expected value of another roll.

Only the current pick is committed. A fresh visible score supersedes any estimate.
Scoring references and the scope of the approximations are listed in README.md.
"""

from collections import Counter
from functools import lru_cache
from itertools import combinations, combinations_with_replacement
from math import factorial, prod

import numpy as np

from strategy import Decision, decide, decide_x, score, x_qualifies

ROCK = "深岩徽记"
ECHO = "聚响徽记"
DANCE = "共舞徽记"
SPECIAL = (ROCK, ECHO, DANCE)
PAIRS = {1: 350, 2: 100, 3: 120, 4: 150, 5: 200, 6: 250}
RUNS = {3: 600, 4: 750, 5: 900, 6: 1250}


def _groups(hand, badge):
    """Enumerate every valid group containing the smallest remaining die."""
    face = hand[0]
    n = hand.count(face)
    if face in (1, 5):
        yield (
            (face,),
            (150 if badge == ROCK else 100) // (1 if face == 1 else 2),
            "single",
        )
    if badge == ECHO and n >= 2:
        yield (face, face), PAIRS[face], "pair"
    if badge == ROCK:
        for size in range(3, min(n, 6) + 1):
            yield (
                (face,) * size,
                (1000 if face == 1 else face * 100) * 2 ** (size - 3),
                "kind",
            )
        if n >= 2 and len(hand) >= 6:
            others = [i for i in range(face + 1, 7) if hand.count(i) >= 2]
            for a, b in combinations(others, 2):
                yield (face, face, a, a, b, b), 1000, "triple_pair"
    for length in range(3 if badge == DANCE else 5, min(len(hand), 7 - face) + 1):
        run = tuple(range(face, face + length))
        if not all(value in hand for value in run):
            break
        value = (
            RUNS[length]
            if badge == DANCE
            else (1500 if length == 6 else 250 * (1 + face))
        )
        yield run, value, "run"


@lru_cache(maxsize=24000)
def _partitions(hand, badge, level):
    # Keep pair points separate until the entire pick is known. This prevents
    # repeated level-3 bonuses or a pair bonus applied to unrelated singles.
    if not hand:
        return ((0, 0, 0, False),)
    answers = set()
    for group, pts, kind in _groups(hand, badge):
        rest = list(hand)
        for v in group:
            rest.remove(v)
        if level >= 2 and (
            badge == DANCE and kind == "run" or badge == ROCK and len(group) >= 4
        ):
            pts = pts * 6 // 5
        for plain, pair_pts, pairs, qualifies in _partitions(tuple(rest), badge, level):
            if kind == "pair":
                answers.add((plain, pair_pts + pts, pairs + 1, True))
            else:
                bonus = kind == "triple_pair" or (kind == "kind" and len(group) >= 4)
                answers.add((plain + pts, pair_pts, pairs, qualifies or bonus))
    return tuple(answers)


@lru_cache(maxsize=24000)
def _best(hand, badge, level):
    best = (0, False)
    for base, points, count, qualifies in _partitions(hand, badge, level):
        if level >= 2 and count >= 2:
            points += points // 10
        if level >= 3 and count and count * 2 == len(hand):
            points += 50
        best = max(best, (base + points, qualifies))
    return best


def score_badge(values, badge, level=1):
    hand = tuple(sorted(values))
    if len(hand) > 8 or any(v not in range(1, 7) for v in hand):
        return 0
    if badge not in SPECIAL:
        return score(hand)
    return _best(hand, badge, level)[0]


def qualifies_badge(values, badge, level=1):
    if badge not in SPECIAL:
        return x_qualifies(values)
    return _best(tuple(sorted(values)), badge, level)[1]


@lru_cache(maxsize=24000)
def _choices(hand, badge, level, max_pick=None):
    result = {}
    limit = len(hand) if max_pick is None else min(len(hand), max_pick)
    for size in range(1, limit + 1):
        for take in set(combinations(hand, size)):
            pts, bonus = _best(take, badge, level)
            if not pts:
                continue
            key = size, bonus
            result[key] = max(result.get(key, (0, ())), (pts, take))
    return tuple((p, take, bonus) for (_, bonus), (p, take) in result.items())


@lru_cache(maxsize=72)
def _rolls(n, badge, level, max_pick=None):
    probs, gains = [], []
    for hand in combinations_with_replacement(range(1, 7), n):
        choices = _choices(hand, badge, level, max_pick)
        if not choices:
            continue
        probs.append(
            factorial(n) / (6**n * prod(factorial(i) for i in Counter(hand).values()))
        )
        payout = [0] * n
        for points, take, _ in choices:
            left = n - len(take)
            payout[left] = max(points, payout[left])
        gains.append(payout)
    return np.array(probs), np.array(gains)


def _combo(badge, level):
    return 450 if badge == ROCK and level == 3 else 0


@lru_cache(maxsize=24)
def _table(total, badge, level, goal, bust_damage, max_pick=None):
    # Expected value by dice count and bank, using equal face probabilities.
    # Round down to 25 points only in the future value lookup.
    limit = min(160, (goal + 24) // 25)
    ev = np.zeros((total + 1, limit + 1))
    rolls = []
    for n in range(1, total + 1):
        probs, gains = _rolls(n, badge, level, max_pick)
        combo = np.zeros(n, dtype=int)
        combo[0] = _combo(badge, level)
        rolls.append(
            (
                probs,
                gains,
                combo,
                np.array([total, *range(1, n)]),
                (1 - probs.sum()) * bust_damage,
            )
        )
    for idx in range(limit - 1, -1, -1):
        for n, (probs, gains, combo, left, penalty) in enumerate(rolls, 1):
            bank = idx * 25 + gains
            continuation = ev[left, np.minimum(limit, (bank + combo) // 25)]
            value = np.maximum(np.minimum(goal, bank), continuation)
            ev[n, idx] = (
                probs @ np.where(gains > 0, value, -np.inf).max(axis=1) - penalty
            )
    return ev


def decide_badge(
    values,
    badge,
    level=1,
    *,
    bank=0,
    enemy_hp=None,
    total_dice=6,
    bust_damage=0,
    bonus_available=False,
    final_phase=False,
    combo_active=False,
    abundance_x=False,
    max_pick=None,
):
    if max_pick is not None and (type(max_pick) is not int or max_pick < 1):
        return None
    if badge not in SPECIAL:
        # The three badges with dynamic state retain the basic scoring sets.
        # Do not invent a marked die, elixir face or flame from a past turn.
        if abundance_x:
            return decide_x(
                values,
                bank,
                enemy_hp,
                total_dice,
                bonus_available=bonus_available,
                final_phase=final_phase,
                combo_active=combo_active,
            )
        return decide(
            values,
            bank,
            enemy_hp,
            total_dice,
            bust_damage=bust_damage,
            max_pick=max_pick,
        )
    if not 1 <= len(values) <= 8 or any(v not in range(1, 7) for v in values):
        return None
    choices = _choices(tuple(sorted(values)), badge, level, max_pick)
    if not choices:
        return None
    total = max(len(values), min(total_dice, 8))
    goal = enemy_hp or 100000

    def rank(choice):
        points, take, qualifies = choice
        if abundance_x and bonus_available and qualifies:
            points += 100
        now = bank + points
        if now >= goal or now >= 4000:
            return now, points, False
        left = len(values) - len(take)
        future_bank = now
        if not left:
            future_bank += _combo(badge, level)
            if abundance_x and final_phase and not combo_active:
                future_bank = future_bank * 115 // 100
        ev = _table(total, badge, level, goal, bust_damage, max_pick)
        future = ev[left or total, min(ev.shape[1] - 1, future_bank // 25)]
        return max(now, future), points, bool(future > now + 1)

    best = max(choices, key=rank)
    _, points, reroll = rank(best)
    remaining = Counter(best[1])
    indices = []
    for idx, v in enumerate(values):
        if remaining[v]:
            indices.append(idx)
            remaining[v] -= 1
    return Decision(tuple(indices), points, reroll)
