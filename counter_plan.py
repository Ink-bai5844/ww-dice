"""Estimate opposing strengths from a confirmed loadout, without adding stock.

These are bounded priorities for the existing planner, not combat predictions.
"""

from collections import Counter
from collections.abc import Mapping
from planner import ITEMS, compatible, rule_sides


def _check(opponent):
    def known(name, kind):
        return isinstance(name, str) and ITEMS.get(name, {}).get("kind") == kind

    if not isinstance(opponent, Mapping) or not known(opponent.get("badge"), "emblem"):
        raise ValueError("未确认对手徽记")
    if "level" in opponent:
        level = opponent["level"]
        if type(level) is not int or not 1 <= level <= 3:
            raise ValueError("对手徽记等级应为 1 到 3，未知时应省略")
    dice, curios = opponent.get("dice"), opponent.get("curios")
    if (
        not isinstance(dice, (list, tuple))
        or len(dice) != 6
        or not all(known(n, "die") for n in dice)
    ):
        raise ValueError("需要确认对手的六颗方块")
    if (
        not isinstance(curios, (list, tuple))
        or len(curios) > 3
        or not all(known(n, "curio") for n in curios)
        or len(set(curios)) != len(curios)
    ):
        raise ValueError("对手收藏品不明确")


def _active_gear(opponent, rule):
    """Skip dormant passives and avoid assuming randomly exchanged dice stay put."""
    badge, dice, curios = opponent["badge"], opponent["dice"], opponent["curios"]
    plain = all(n == "苍白方块" for n in dice)
    extra = rule in ("丰饶·V", "丰饶·VII") or (
        plain and badge == "命运徽记" and "板状珊瑚" in curios
    )
    for name, count in Counter([*dice, *curios]).items():
        if name == "苍白方块" or not compatible(name, badge, rule):
            continue
        item = ITEMS[name]
        tags = set(item["tags"])
        if "dual" in tags and (count != 2 or rule == "衡平·IX"):
            continue
        if rule == "衡平·IV" and item["kind"] == "die" and "legendary" not in tags:
            continue
        if ("plain" in tags and not plain) or ("extra" in tags and not extra):
            continue
        yield name, tags, count


def _strengths(opponent, rule):
    badge = opponent["badge"]
    # Unknown ranks get the common passive only, never an assumed upgrade.
    rank = opponent.get("level", 1)
    pressure = growth = endurance = 0
    if badge == "灵药徽记":
        trait = "灵药直伤"
        pressure = rank + 1
    elif badge == "热焰徽记":
        trait = "我方每投两次也会给对手蓄能"
        growth = 2 + (rank == 3)
    elif badge == "不夜徽记":
        trait = "任务逐步解锁伤害和回血"
        growth = 2 + (rank == 3)
        if rule == "衡平·V":
            trait = "任务回血转为伤害"
            pressure = 2
        else:
            endurance = 1
    elif badge == "深岩徽记":
        trait = ("单1和5加分", "单骰和大组合加分", "连击另加450分")[rank - 1]
        if rank == 1 and rule == "衡平·VI":
            trait = "单1加分"
        pressure = rank
    elif badge == "聚响徽记":
        trait = "对子得分"
        pressure = rank + (rule in ("丰饶·I", "丰饶·X", "衡平·VI"))
    elif badge == "共舞徽记":
        if rule == "律令·III":
            rank = min(rank, 2)
        trait = "短顺子和五颗起的额外直伤" if rank == 3 else "三颗起的短顺子"
        pressure = rank + (rule == "丰饶·II")
    else:
        trait = "基础组合"

    sources = {"得分或伤害": [], "蓄能或标记": [], "续航": []}
    dice_effects = []
    for name, tags, count in _active_gear(opponent, rule):
        source = "得分或伤害"
        if "heal" in tags:
            if rule == "衡平·V":
                pressure += 2
            else:
                endurance += 2
                source = "续航"
        elif name in ("摹造星声", "噩梦裂隙"):
            endurance += 2
            source = "续航"
        elif tags & {"damage", "opening", "combo", "wild"}:
            pressure += 2
        elif "dual" in tags or name in ("暗金方块", "偏斜裂隙", "珠光贝母"):
            pressure += 2
        elif tags & {"heat", "mark"} & set(ITEMS[badge]["tags"]):
            growth += 1
            source = "蓄能或标记"
        elif tags & {
            "score",
            "one",
            "five",
            "kind",
            "straight",
            "elixir",
            "large",
            "bank",
            "extra",
        } or name in ("虹色糖果", "愚人之船", "噩梦泳圈", "晶体阵列"):
            pressure += 1
        else:
            continue
        label = name if count == 1 else f"{name}×{count}"
        if "dual" in tags or name in ("暗金方块", "晶体阵列"):
            dice_effects.append(label + "（" + ITEMS[name]["effect"] + "）")
        else:
            sources[source].append(label)
    details = [trait, *dice_effects] + [
        "、".join(names) + "强化" + category
        for category, names in sources.items()
        if names
    ]
    return details, min(pressure, 4), min(growth, 4), min(endurance, 4)


def opponent_response(opponent, effect=None):
    """Return tag adjustments and their explanation from the very same evidence."""
    _check(opponent)
    rule, enemy_rule = rule_sides(effect)
    details, pressure, growth, endurance = _strengths(opponent, enemy_rule)
    weights = Counter()
    advice = []
    if rule == "律令·I":
        # The four-turn deadline takes precedence over matching enemy HP.
        weights.update(opening=max(pressure, growth, endurance), damage=endurance)
        advice.append("在四回合内抢分")
    elif pressure or (growth and rule == "律令·IV"):
        # Prefer an HP cushion against burst and repeated direct hits. Healing
        # is not defensive under conversion, and mirrored healing helps the foe.
        strength = max(pressure, 2 if rule == "律令·IV" else 1)
        weights.update(hp=3 * strength, safety=strength)
        if rule not in ("律令·IX", "衡平·V"):
            weights["heal"] += 2 * strength
        if rule == "律令·IX":
            advice.append("优先增血上限，避免同步给对手回血")
        elif rule == "衡平·V":
            advice.append("优先增血上限，治疗只能转为伤害")
        else:
            advice.append("优先生存和稳定得分")
    if growth and rule not in ("律令·I", "律令·IV"):
        weights.update(opening=2 * growth)
        if rule not in ("倾覆·II", "衡平·VII"):
            weights.update(bank=growth, reroll=-growth)
        advice.append("优先前期抢分")
    if endurance and rule != "律令·I":
        if rule == "律令·VII":
            weights.update(damage=2 * endurance, bank=endurance)
            advice.append("分次造成伤害")
        elif rule == "焚燃·III":
            weights.update(bank=endurance, opening=endurance)
            advice.append("早结算，避免重投减分")
        else:
            weights.update(large=endurance, combo=2 * endurance)
            advice.append("用大组合或连击应对续航")
    if rule == "倾覆·IV":
        advice.insert(0, "仅调整方块")
    if not advice:
        advice.append("按本场规则和库存搭配")
    rank = f"{opponent['level']}级" if "level" in opponent else "等级未知"
    features = "，".join(details)
    return weights, f"{opponent['badge']}（{rank}）{features}。我方" + "，".join(advice)


def explain_opponent(opponent, effect=None) -> str:
    return opponent_response(opponent, effect)[1]
