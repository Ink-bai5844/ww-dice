"""Dice scoring and optimal stopping with a finite score horizon."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, product
from math import factorial, prod

import numpy as np


@dataclass(frozen=True)
class Decision:
    indices: tuple[int, ...]
    points: int
    reroll: bool


def score(values):
    """Best partition consuming every selected die, or zero if any would be invalid."""
    return _score(tuple(sorted(values)))


@lru_cache(None)
def _score(hand):
    if not hand:
        return 0
    counts = Counter(hand)
    result = 0
    for v, n in counts.items():
        if n >= 3 and n <= 6:
            result += (1000 if v == 1 else v * 100) * 2 ** (n - 3)
        elif v in (1, 5):
            result += n * (100 if v == 1 else 50)
        else:
            result = 0
            break
    runs = [((1, 2, 3, 4, 5), 500), ((2, 3, 4, 5, 6), 750), ((1, 2, 3, 4, 5, 6), 1500)]
    if len(hand) >= 6:
        pairs = [v for v in counts if counts[v] >= 2]
        runs.extend(((a, a, b, b, c, c), 1000) for a, b, c in combinations(pairs, 3))
    for pattern, pts in runs:
        if len(pattern) > len(hand) or any(v not in counts for v in pattern):
            continue
        rest = list(hand)
        for v in pattern:
            rest.remove(v)
        tail = _score(tuple(rest))
        if not rest or tail:
            result = max(result, pts + tail)
    return result


@lru_cache(None)
def _choices(hand, max_pick=None):
    # At fixed count a higher score always dominates a lower one.
    best = {}
    counts = Counter(hand)
    for sizes in product(*(range(n + 1) for n in counts.values())):
        if max_pick is not None and sum(sizes) > max_pick:
            continue
        take = tuple(v for v, n in zip(counts, sizes) for _ in range(n))
        points = _score(take)
        if points > best.get(len(take), (0,))[0]:
            best[len(take)] = points, take
    return tuple(best.values())


@lru_cache(None)
def _rolls(n, max_pick=None):
    rows = []
    for hand in combinations_with_replacement(range(1, 7), n):
        options = _choices(hand, max_pick)
        if not options:  # Bust probability is the missing mass in the returned weights.
            continue
        weight = factorial(n) / (
            6**n * prod(factorial(i) for i in Counter(hand).values())
        )
        rows.append((weight, {n - len(take): p for p, take in options}))
    payouts = np.array(
        [[opts.get(k, 0) for k in range(n)] for _, opts in rows], dtype=int
    )
    return np.array([w for w, _ in rows]), payouts


@lru_cache(24)
def _table(total, goal, bust_damage=0, max_pick=None):
    # Each successful choice raises the bank by >=50. Backward induction with
    # immediate settlement above 4000 bounds work even for very long hot streaks.
    horizon = min(80, (goal + 49) // 50)
    ev = np.zeros((total + 1, horizon + 1))
    rolls = []
    for n in range(1, total + 1):
        weights, pay = _rolls(n, max_pick)
        # A bust wipes the entire bank and costs HP once, regardless of how
        # many earlier rolls succeeded. Clearing the board restores all dice.
        penalty = (1.0 - weights.sum()) * bust_damage
        rolls.append((weights, pay, np.array([total, *range(1, n)]), penalty))
    for b in range(horizon - 1, -1, -1):
        for n, (weights, pay, left, penalty) in enumerate(rolls, 1):
            future = ev[left, np.minimum(horizon, b + pay // 50)]
            settle = np.minimum(goal, b * 50 + pay)
            best = np.where(pay > 0, np.maximum(settle, future), -np.inf).max(axis=1)
            ev[n, b] = weights @ best - penalty
    return ev


def decide(
    values, bank=0, enemy_hp=None, total_dice=6, bust_damage=0, *, max_pick=None
):
    """Maximize expected damage capped at enemy HP minus expected bust self-damage."""
    if not 1 <= len(values) <= 8 or any(v not in range(1, 7) for v in values):
        return None
    # 律令·III limits one pick. All rolled dice remain available for scoring
    # subsets, and clearing a smaller hand still restores the entire pool.
    if max_pick is not None and (type(max_pick) is not int or max_pick < 1):
        return None
    opts = _choices(tuple(sorted(values)), max_pick)
    if not opts:
        return None
    total = max(len(values), min(8, total_dice))
    goal = enemy_hp or 100000

    def rank(choice):
        pts, take = choice
        now = bank + pts
        remaining = len(values) - len(take) or total
        if now >= goal or now >= 4000:
            return now, pts, False
        future = _table(total, goal, bust_damage, max_pick)[remaining, now // 50]
        margin = (
            0 if bust_damage else 1
        )  # Retain the original normal-mode tie tolerance.
        return max(future, now), pts, bool(future > now + margin)

    picked = max(opts, key=rank)
    points, take = picked
    need = Counter(take)
    indices = []
    for i, v in enumerate(values):
        if need[v]:
            indices.append(i)
            need[v] -= 1
    return Decision(tuple(indices), points, rank(picked)[2])


def x_qualifies(values):
    """丰饶·X with normal scoring. Pairs of single 1s/5s are not a Pair hand."""
    hand = tuple(sorted(values))
    return (
        4 <= len(hand) <= 8
        and all(v in range(1, 7) for v in hand)
        and _x_qualifies(hand)
    )


@lru_cache(None)
def _x_qualifies(hand):
    best = _score(hand)
    if not best or len(hand) < 4:
        return False
    counts = Counter(hand)
    # The qualifying group must actually occur in a best-scoring partition.
    # For example, 11112345 scores as a straight plus a triple, not four 1s.
    for face, count in counts.items():
        if 4 <= count <= 6:
            rest = tuple(v for v in hand if v != face)
            if (not rest or _score(rest)) and _score((face,) * count) + _score(
                rest
            ) == best:
                return True
    for faces in combinations([v for v, count in counts.items() if count >= 2], 3):
        rest = tuple((counts - Counter({v: 2 for v in faces})).elements())
        if (not rest or _score(rest)) and 1000 + _score(rest) == best:
            return True
    return False


@lru_cache(None)
def _x_choices(hand):
    # Keep the best option for each (dice left, consumes the bonus) state.
    # A lower base payout may overtake another option after the first +100.
    best = {}
    counts = Counter(hand)
    for sizes in product(*(range(n + 1) for n in counts.values())):
        take = tuple(v for v, n in zip(counts, sizes) for _ in range(n))
        points = _score(take)
        if points:
            key = len(hand) - len(take), _x_qualifies(take)
            if key not in best or points > best[key][0]:
                best[key] = points, take
    return tuple(
        (left, qualifies, pts, take) for (left, qualifies), (pts, take) in best.items()
    )


@lru_cache(None)
def _x_rolls(n):
    # Merge rolls having identical payoffs. Omitted busts contribute zero.
    rows = Counter()
    for hand in combinations_with_replacement(range(1, 7), n):
        choices = _x_choices(hand)
        if not choices:
            continue
        payouts = [0] * (2 * n)
        for left, qualifies, points, _ in choices:
            payouts[2 * left + qualifies] = points
        rows[tuple(payouts)] += factorial(n) // prod(
            factorial(c) for c in Counter(hand).values()
        )
    pay = np.array(list(rows), dtype=int)
    columns = np.flatnonzero(pay.any(axis=0))
    return (
        np.array(list(rows.values())) / 6**n,
        pay[:, columns],
        columns // 2,
        columns % 2,
    )


@lru_cache(16)
def _x_table(total, goal, final_phase):
    """Net expected damage before a roll, indexed by bonus, combo, dice, bank.

    Grid step is 50 base points, i.e. 57.5 displayed points during a combo.
    On the first combo the base index stays fixed as the multiplier switches on.
    """
    horizon = min(80, (goal + 49) // 50)
    ev = np.zeros((2, 2, total + 1, horizon + 1))
    for available in (0, 1):
        for active in (1, 0) if final_phase else (0,):
            factor = 115 if active else 100
            rolls = []
            for n in range(1, total + 1):
                weights, pay, left, qualified = _x_rolls(n)
                remaining = np.where(left == 0, total, left)
                next_bonus = available * (1 - qualified)
                next_active = np.where((left == 0) & final_phase, 1, active)
                gain = pay + 100 * available * qualified
                rolls.append(
                    (weights, pay > 0, remaining, next_bonus, next_active, gain)
                )
            for b in range(horizon - 1, -1, -1):
                for n, (
                    weights,
                    valid,
                    remaining,
                    next_bonus,
                    next_active,
                    gain,
                ) in enumerate(rolls, 1):
                    future = ev[
                        next_bonus,
                        next_active,
                        remaining,
                        np.minimum(horizon, b + gain // 50),
                    ]
                    settle = np.minimum(goal, (50 * b + gain) * factor // 100)
                    best = np.where(valid, np.maximum(settle, future), 0).max(axis=1)
                    ev[available, active, n, b] = weights @ best
    return ev


def decide_x(
    values,
    bank=0,
    enemy_hp=None,
    total_dice=6,
    *,
    bonus_available=True,
    final_phase=False,
    combo_active=False,
):
    """Choose a legal 丰饶·X move. The observed bank already includes prior bonuses."""
    if not 1 <= len(values) <= 8 or any(v not in range(1, 7) for v in values):
        return None
    opts = _x_choices(tuple(sorted(values)))
    if not opts:
        return None
    total = max(len(values), min(8, total_dice))
    goal = enemy_hp or 100000
    active = final_phase and combo_active

    def rank(choice):
        left, qualifies, base, _ = choice
        gain = base + (100 if bonus_available and qualifies else 0)
        points = gain * 115 // 100 if active else gain
        now = bank + points
        if now >= goal or now >= 4000:
            return now, points, False
        # Clearing the pool alone is not a combo. Only the reroll branch
        # benefits, and an existing combo never multiplies the bank again.
        combo = active or (final_phase and not left)
        row = _x_table(total, goal, final_phase)[
            int(bonus_available and not qualifies), int(combo), left or total
        ]
        # Map a displayed score back to the grid, preserving non-50 bonuses.
        position = now / (57.5 if active else 50)
        future = float(np.interp(position, np.arange(len(row)), row))
        return max(now, future), points, future > now + 1

    choice = max(opts, key=rank)
    _, points, reroll = rank(choice)
    need = Counter(choice[3])
    indices = []
    for i, v in enumerate(values):
        if need[v]:
            indices.append(i)
            need[v] -= 1
    return Decision(tuple(indices), points, reroll)
