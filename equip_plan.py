"""Build one validated slot-by-slot target from an already confirmed inventory."""

from collections import Counter
from collections.abc import Mapping
import unicodedata

from planner import ITEMS, recommend


def _effect(effect):
    if effect is None:
        return None
    from assistant_data import EFFECTS

    name = effect.get("name") if isinstance(effect, dict) else effect
    if not isinstance(name, str):
        raise ValueError("未确认本场效果")
    rule = EFFECTS.get(unicodedata.normalize("NFKC", name))
    if not rule:
        raise ValueError("未知的本场效果")
    if isinstance(effect, dict) and "side" in effect:
        if effect["side"] not in ("self", "enemy", "both", "varies"):
            raise ValueError("未确认效果生效方")
        return dict(rule, side=effect["side"])
    return rule


def _known(name, kind):
    return isinstance(name, str) and ITEMS.get(name, {}).get("kind") == kind


def _legendary(name):
    return "legendary" in ITEMS[name]["tags"]


def _check(loadout, stock, slots):
    badge = loadout.get("badge")
    dice = loadout.get("dice")
    curios = loadout.get("curios")
    if not _known(badge, "emblem"):
        raise ValueError("未确认徽记")
    if (
        not isinstance(dice, (list, tuple))
        or len(dice) != 6
        or not all(_known(name, "die") for name in dice)
    ):
        raise ValueError("需要核实全部六个方块槽位")
    if sum(map(_legendary, dice)) > 1:
        raise ValueError("同一方案最多装备一个传说方块")
    if (
        not isinstance(curios, (list, tuple))
        or len(curios) > slots
        or not all(_known(name, "curio") for name in curios)
        or len(set(curios)) != len(curios)
    ):
        raise ValueError("收藏品或已解锁槽位不明确")
    for name, qty in Counter([badge, *dice, *curios]).items():
        if qty > stock.get(name, 0):
            raise ValueError(f"已核实库存不足，{name} 需要 {qty} 件")


def _align(old, desired):
    """Keep the maximum multiset intersection, including nonadjacent duplicates."""
    remaining = list(desired)
    result = [None] * max(len(old), len(desired))
    for i, name in enumerate(old):
        if name in remaining:
            remaining.remove(name)
            result[i] = name
    # Replace a legendary in its own slot so that equipping in index order
    # never temporarily requires a second legendary.
    new_rare = next((name for name in remaining if _legendary(name)), None)
    if new_rare:
        for i, name in enumerate(old):
            if _legendary(name):
                result[i] = new_rare
                remaining.remove(new_rare)
                break
    for i, name in enumerate(result):
        if name is None:
            # A disabled or inapplicable curio need not be unequipped.
            result[i] = remaining.pop(0) if remaining else old[i]
    return result


def choose(
    current: dict,
    available: dict,
    effect=None,
    slots=1,
    badge=None,
    *,
    levels=None,
    opponent=None,
) -> dict:
    """Use the top inventory-constrained build. Raise ValueError on incomplete data.

    Counts include equipped items. Curios are in slot order with empty trailing
    slots omitted. When supplied, levels maps confirmed badge names to ranks
    1..3. Opponent items inform the ranking only and never enter stock.
    Never assume an unscanned rank. No arguments or live UI are modified.
    """
    if type(slots) is not int or not 0 <= slots <= 3:
        raise ValueError("收藏品槽位数应为 0 到 3")
    if (
        not isinstance(current, dict)
        or not isinstance(available, dict)
        or not available
    ):
        raise ValueError("缺少当前方案或已核实的库存")
    if any(
        name not in ITEMS or type(qty) is not int or qty < 0
        for name, qty in available.items()
    ):
        raise ValueError("库存中有未确认的名称或数量")
    _check(current, available, slots)
    if badge is not None and (not _known(badge, "emblem") or not available.get(badge)):
        raise ValueError("未确认指定徽记可用")
    if levels is not None:
        if not isinstance(levels, Mapping) or current["badge"] not in levels:
            raise ValueError("未确认当前徽记等级")
        if badge is not None and badge not in levels:
            raise ValueError("未确认指定徽记等级")
    rule = _effect(effect)
    if rule and rule["name"] == "倾覆·IV":
        badge = current["badge"]  # Emblems have no effect in this challenge.
    plans = recommend(
        effect=rule,
        inventory=available,
        slots=slots,
        emblem=badge,
        levels=levels,
        opponent=opponent,
    )
    if not plans:
        raise ValueError("已确认库存无法组成完整搭配")
    plan = plans[0]
    wanted = {"badge": plan["emblem"], "dice": plan["dice"], "curios": plan["curios"]}
    _check(wanted, available, slots)
    target = {
        "badge": wanted["badge"],
        "dice": _align(current["dice"], wanted["dice"]),
        "curios": _align(current["curios"], wanted["curios"]),
    }
    if rule and rule["name"] == "律令·IX":
        # An unmatched old healing curio helps the opponent even if no
        # replacement is owned. Leave this slot empty instead.
        target["curios"] = [
            name for name in target["curios"] if "heal" not in ITEMS[name]["tags"]
        ]
    _check(target, available, slots)
    return target
