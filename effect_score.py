"""Per-pick score estimates. Health, settlement and tracking turns live elsewhere."""

from functools import lru_cache

from badge_strategy import DANCE, ROCK, SPECIAL, _groups, qualifies_badge, score_badge
from strategy import score


@lru_cache(maxsize=16384)
def _splits(hand, badge):
    """Partition the entire sorted pick; keep group boundaries for local effects."""
    if not hand:
        return ((),)
    if badge is None and len(hand) > 6 and any(hand.count(v) > 6 for v in (1, 5)):
        # The baseline scorer treats seven or eight identical 1s/5s as
        # singles, not as a six-of-a-kind plus one or two leftover singles.
        if not score(hand):
            return ()
        return (tuple(("single", (v,), score((v,))) for v in hand),)
    answers = set()
    # Rock has the ordinary legal groups. For ordinary/dynamic badges restore
    # the normal point values, in particular the ordinary single 1 and 5.
    for group, points, kind in _groups(hand, badge or ROCK):
        if badge is None:
            points = score(group)
        rest = list(hand)
        for face in group:
            rest.remove(face)
        for tail in _splits(tuple(rest), badge):
            # e.g. single 1 then pair 11 is the same as pair 11 then single 1.
            answers.add(tuple(sorted(((kind, group, points), *tail))))
    return tuple(answers)


def _points(groups, badge, level, rule):
    ordinary = pairs = pair_count = 0
    for kind, group, points in groups:
        if level >= 2 and (
            (badge == DANCE and kind == "run") or (badge == ROCK and len(group) >= 4)
        ):
            points = points * 6 // 5
        if rule == "衡平·I":
            points = points * 2 if kind == "single" else points // 2
        elif rule == "衡平·X" and (1 in group or 5 in group):
            points = points * 4 // 5
        elif rule == "衡平·XII" and any(v % 2 == 0 for v in group):
            points = points * 11 // 10
        if kind == "pair":
            pairs += points
            pair_count += 1
        else:
            ordinary += points
    # Echo's multiplier applies only to pairs. Its flat pure-pair award is
    # once per pick and does not participate in the base-score multipliers.
    if level >= 2 and pair_count >= 2:
        pairs += pairs // 10
    if level >= 3 and pair_count == len(groups):
        pairs += 50
    return ordinary + pairs


@lru_cache(maxsize=32768)
def triggers(take: tuple, badge: str, level: int, rule: str) -> bool:
    """Check eligibility only. The caller knows the current stage and bonus use."""
    if rule not in ("丰饶·I", "丰饶·II", "衡平·XII"):
        return False
    base = score_badge(take, badge, level)
    if not base:
        return False
    if rule != "丰饶·II":
        return qualifies_badge(take, badge, level)
    # A run must occur in a best legal partition, not merely among the faces.
    return any(
        any(kind == "run" for kind, _, _ in groups)
        and _points(groups, badge, level, None) == base
        for groups in _splits(take, badge if badge in SPECIAL else None)
    )


@lru_cache(maxsize=65536)
def evaluate(
    take: tuple, badge: str, level: int, rule: str, stage: int | None, bonus: bool
) -> int:
    """Estimate a sorted pick; unknown stages receive no stage-specific modifiers."""
    base = score_badge(take, badge, level)
    if not base:
        return 0
    if rule in ("丰饶·I", "丰饶·II"):
        return base + (200 if bonus and triggers(take, badge, level, rule) else 0)
    if (
        rule == "衡平·I"
        or (rule == "衡平·X" and stage in (1, 2))
        or (rule == "衡平·XII" and stage == 2)
    ):
        return max(
            _points(groups, badge, level, rule)
            for groups in _splits(take, badge if badge in SPECIAL else None)
        )
    return base
