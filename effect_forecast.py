"""One-roll estimates over all unordered hands of one to eight fair dice."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations_with_replacement
from math import factorial, prod

from badge_strategy import SPECIAL, score_badge
from effect_score import evaluate


@dataclass(frozen=True)
class Forecast:
    # Bust and combo are unconditional. Gain includes zero on a bust.
    bust: float
    gain: float
    combo: float
    ones: float
    # Means of the highest-scoring legal pick, conditional on a non-bust.
    mean_pick: float
    sum_faces: float
    # Unconditional masses of successful picks, including legal zeroes.
    payouts: tuple[tuple[int, float], ...] = ()


@lru_cache(maxsize=16)
def _hands(n, convert):
    """Count ordered outcomes, including both sources of a converted 6."""
    rows = []
    faces = (1, 2, 3, 4, 6) if convert else range(1, 7)
    for hand in combinations_with_replacement(faces, n):
        counts = Counter(hand)
        weight = factorial(n) // prod(factorial(m) for m in counts.values())
        if convert:
            weight *= 2 ** counts[6]
        rows.append((hand, weight))
    return tuple(rows)


@lru_cache(maxsize=65536)
def _best(hand, badge, level, rule, stage, bonus):
    """Best subset and whether the whole hand scores, independent of its rank."""
    n = len(hand)
    if (rule == "倾覆·I" and n < 2) or (rule == "律令·III" and n > 4):
        points = 0
    elif rule in ("丰饶·I", "丰饶·II", "衡平·I", "衡平·X", "衡平·XII"):
        points = evaluate(hand, badge, level, rule, stage, bonus)
    else:
        points = score_badge(hand, badge, level)
    best = (points, n, sum(hand)) if points else (0, 0, 0)
    if n > 1:
        # Each strict subset is contained in some one-die deletion. Equal
        # faces share a subproblem, including across rolls of different sizes.
        for i, value in enumerate(hand):
            if i and value == hand[i - 1]:
                continue
            child = hand[:i] + hand[i + 1 :]
            best = max(best, _best(child, badge, level, rule, stage, bonus)[0])
    return best, points > 0


@lru_cache(maxsize=1024)
def _forecast(n, badge, level, rule, stage, bonus):
    total = 6**n
    hits = gain = combos = picks = faces = 0
    payouts = Counter()
    for hand, weight in _hands(n, rule == "衡平·VI"):
        (points, size, face_sum), can_clear = _best(
            hand, badge, level, rule, stage, bonus
        )
        # The zero-point exception depends on the actual roll size, so it
        # must never propagate to a singleton subset of a larger hand.
        if rule == "丰饶·IV" and hand in ((2,), (6,)):
            size, face_sum, can_clear = 1, hand[0], True
        if not size:
            continue
        hits += weight
        payouts[points] += weight
        gain += points * weight
        combos += can_clear * weight
        picks += size * weight
        faces += face_sum * weight
    return Forecast(
        (total - hits) / total,
        gain / total,
        combos / total,
        n / 6,
        picks / hits if hits else 0.0,
        faces / hits if hits else 0.0,
        tuple((value, count / total) for value, count in sorted(payouts.items())),
    )


def forecast(
    n: int,
    badge: str,
    level: int,
    rule: str,
    stage: int | None = None,
    bonus: bool = False,
) -> Forecast:
    """Predict the next roll. Settlement, healing and risk live in effect_policy."""
    if type(n) is not int or not 1 <= n <= 8:
        raise ValueError("投掷数量需为 1 至 8")
    if badge not in SPECIAL or rule == "倾覆·IV":
        badge, level = "命运徽记", 1
    # Turn number, prior picks and HP cannot affect these roll distributions.
    # Share the ordinary table when a bonus is spent or its stage is unknown.
    if not (
        rule in ("衡平·I", "衡平·VI", "倾覆·I", "律令·III")
        or (rule == "丰饶·IV" and n == 1)
        or (rule in ("丰饶·I", "丰饶·II") and bonus)
        or (rule == "衡平·X" and stage in (1, 2))
        or (rule == "衡平·XII" and stage == 2)
    ):
        rule = ""
    if rule not in ("衡平·X", "衡平·XII"):
        stage = None
    if rule not in ("丰饶·I", "丰饶·II"):
        bonus = False
    return _forecast(n, badge, level, rule, stage, bonus)
