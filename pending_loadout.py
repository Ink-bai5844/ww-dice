"""Validate an interrupted edit against a fresh inventory, without touching the UI."""

from collections import Counter
from copy import deepcopy

from assistant_data import EFFECTS
from counter_plan import _check as _check_opponent
from equip_plan import _check
from planner import ITEMS


_WINDOW = 16
_TABS = {"dice": "die", "curios": "curio"}


def _validate_record(record, levels, slots):
    if (
        not isinstance(record, dict)
        or record.get("verified") is not False
        or record.get("restored") is not False
        or ("full_inventory" in record and record["full_inventory"] is not True)
    ):
        raise ValueError("没有可继续的未完成换装记录")
    if "rule" not in record or (
        record["rule"] is not None
        and (not isinstance(record["rule"], str) or record["rule"] not in EFFECTS)
    ):
        raise ValueError("未确认中断时的特殊效果")
    opponent = record.get("opponent")
    _check_opponent(opponent)
    if "level" not in opponent:
        raise ValueError("中断记录缺少对手徽记等级")
    if (
        type(slots) is not int
        or not 0 <= slots <= 3
        or type(record.get("slots")) is not int
        or record["slots"] != slots
    ):
        raise ValueError("收藏槽位与中断记录不符")
    for observed in (record.get("levels"), levels):
        if (
            not isinstance(observed, dict)
            or not observed
            or any(
                ITEMS.get(name, {}).get("kind") != "emblem"
                or type(level) is not int
                or not 1 <= level <= 3
                for name, level in observed.items()
            )
        ):
            raise ValueError("徽记名称或等级未确认")
    if levels != record["levels"]:
        raise ValueError("徽记或等级与中断记录不符")
    visible = record.get("visible")
    if not isinstance(visible, dict) or any(
        name not in ITEMS or type(qty) is not int or qty < 1
        for name, qty in visible.items()
    ):
        raise ValueError("中断记录的库存名称或数量不完整")
    badges = Counter({n: q for n, q in visible.items() if ITEMS[n]["kind"] == "emblem"})
    if badges != Counter(levels.keys()):
        raise ValueError("中断记录中的徽记库存与等级列表不符")
    for key in ("before", "target"):
        if not isinstance(record.get(key), dict):
            raise ValueError("中断记录缺少原方案或目标方案")
        # A newly revealed tail cannot supply missing items in an old plan.
        _check(record[key], visible, slots)


def _check_legacy(old, rows, actual, removed):
    """Only a full first page could have hidden additional physical cards."""
    if old.total() < _WINDOW:
        if old != actual:
            raise ValueError("未满首屏的库存与中断记录不符")
        return
    if old.total() != _WINDOW or not old <= actual:
        raise ValueError("全表无法核实中断记录的首屏库存")
    front = Counter(c.name for c in rows[:_WINDOW])
    lost, gained = old - front, front - old
    if not lost:
        return
    # Items formerly pinned by the equipped flag can fall below the fold.
    # Their replacements must occupy the newly exposed end of the first page.
    tail = Counter(c.name for c in rows[_WINDOW:] if not c.equipped)
    replacements = rows[_WINDOW - gained.total() : _WINDOW]
    if (
        not lost <= removed
        or not lost <= tail
        or gained != Counter(c.name for c in replacements if not c.equipped)
    ):
        raise ValueError("首屏库存变化无法由本次卸下物品和末尾补位解释")


def checked_pending(record, current, cards, levels, slots):
    """Return a detached, full-stock record only for an already assembled target."""
    _validate_record(record, levels, slots)
    if not isinstance(current, dict) or not isinstance(cards, dict):
        raise ValueError("当前装备或库存不完整")
    _check(current, record["visible"], slots)
    target = record["target"]
    if current["badge"] != target["badge"]:
        raise ValueError("当前徽记与中断目标不符")

    complete = Counter(levels.keys())
    for tab, kind in _TABS.items():
        rows = cards.get(tab)
        if not isinstance(rows, (list, tuple)):
            raise ValueError("未核实完整方块和收藏品列表")
        for i, card in enumerate(rows):
            name = getattr(card, "name", None)
            if (
                type(getattr(card, "index", None)) is not int
                or card.index != i
                or not isinstance(name, str)
                or ITEMS.get(name, {}).get("kind") != kind
                or type(getattr(card, "equipped", None)) is not bool
                or type(getattr(card, "blocked", None)) is not bool
                or (card.blocked and card.equipped)
            ):
                raise ValueError(f"库存第 {i + 1} 格的顺序、物品或标记不明确")
        worn = Counter(c.name for c in rows if c.equipped)
        if worn != Counter(current[tab]) or worn != Counter(target[tab]):
            raise ValueError("已装备物品、当前方案与中断目标不一致")
        actual = Counter(c.name for c in rows)
        if "full_inventory" not in record:
            old = Counter(
                {n: q for n, q in record["visible"].items() if ITEMS[n]["kind"] == kind}
            )
            _check_legacy(old, rows, actual, Counter(record["before"][tab]) - worn)
        complete.update(actual)
    if record.get("full_inventory") and complete != Counter(record["visible"]):
        raise ValueError("完整库存与中断记录不符")
    result = deepcopy(record)
    result.update(visible=dict(complete), full_inventory=True)
    return result
