"""Offline build suggestions. Weights rank synergies, not damage or win rates."""

import json
import unicodedata
from collections import Counter
from collections.abc import Mapping
from pathlib import Path


ITEMS = {
    row["name"]: row
    for row in json.loads(
        (Path(__file__).parent / "catalog_items.json").read_text("utf-8")
    )
}
_TAGS = {name: set(item["tags"]) for name, item in ITEMS.items()}
_PLAIN = "苍白方块"
_STYLES = {
    "深岩徽记": ("单点连击", "用单骰1和5稳定得分，大组合与连击随徽记升级增强"),
    "聚响徽记": ("对子连击", "优先成对取骰，避开失效的同点和三对"),
    "共舞徽记": ("短顺子", "从三连顺起步，尽量同取不同点数"),
    "灵药徽记": ("灵药直伤", "保留灵药点打直接伤害，单取灵药点不计分"),
    "热焰徽记": ("炽炎蓄能", "先攒灼热能量，炽炎期间利用点数和加分"),
    "不夜徽记": ("收益标记", "按顺序完成任务，解锁收益标记和2点奖励"),
    "命运徽记": ("基础组合", "按基础组合计分，保留1和5以降低空掷风险"),
}

# Relative priorities, in the same units as the gear weights below. Without
# a scan, preserve the existing catalogue ranking used by the offline UI.
_DEFAULT_PRIORITY = {"深岩徽记": 19, "聚响徽记": 12, "共舞徽记": 8, "命运徽记": -15}
_RANK_PRIORITY = {
    "命运徽记": (-15, -15, -15),  # No passive
    "深岩徽记": (10, 15, 24),  # Four or more dice, then combo bonus
    "聚响徽记": (8, 12, 20),  # Multiple pairs, then pure pairs
    "共舞徽记": (7, 14, 19),  # Straight bonus, then five-die damage
    "灵药徽记": (4, 11, 17),  # 75 x 3, 100 x 3, 100 x 4
    "热焰徽记": (3, 10, 18),  # Higher multiplier, then earlier ignition
    "不夜徽记": (3, 9, 16),  # Stronger tasks, then mark damage
}


def _passive(badge, level, rule):
    """Only score gear and rule synergies unlocked at the observed rank."""
    if rule == "倾覆·IV":
        return 0, _TAGS["命运徽记"]
    tags = _TAGS[badge]
    if level is None:
        return _DEFAULT_PRIORITY.get(badge, 0), tags
    if badge == "深岩徽记":
        if level < 2:
            tags = tags - {"large"}
        if level < 3:
            tags = tags - {"combo"}
    if badge == "共舞徽记":
        if rule == "律令·III":  # Cannot select five dice.
            level = min(level, 2)
        if level < 3:
            tags = tags - {"large", "damage"}
    priority = _RANK_PRIORITY[badge][level - 1]
    # These badges unlock a shorter scoring combination, making the first
    # matching pick easier even with few matching pieces of gear.
    if (badge == "聚响徽记" and rule in ("丰饶·I", "丰饶·X")) or (
        badge == "共舞徽记" and rule == "丰饶·II"
    ):
        priority += 12
    return priority, tags


# Reference loadouts seed the weights. The optimizer can replace each component
# independently and scores double-die effects only on complete sets.
_FAVORED = {
    "深岩徽记": ("暗金方块 黑曜方块 暗绿方块 翠蓝方块", "机兵模型 旧闹钟 气泡陷阱"),
    "聚响徽记": (
        "暗金方块 黑曜方块 铸铁方块·一 乌木方块 铅灰方块",
        "偏斜裂隙 旧闹钟 黄铜钥匙",
    ),
    "共舞徽记": (
        "星痕方块 紫晶方块·一 瑰盐方块·一 瑰盐方块·二 深紫方块",
        "珠光贝母 单车模型 黄铜钥匙",
    ),
    "灵药徽记": (
        "桂冠方块 翡翠方块·一 翡翠方块·二 青金方块·一 青金方块·二 浅绿方块",
        "流光暂星 赤红钥匙 虹色糖果",
    ),
    "热焰徽记": (
        "熔浆方块 灰岩方块·一 灰岩方块·二 玛瑙方块·一 变彩方块·一 暗绿方块",
        "静滞外壳 虹色糖果 噩梦泳圈",
    ),
    "不夜徽记": (
        "纯金方块 钻石方块·一 黄玉方块·一 卵石方块·一 黑曜方块",
        "燃灭引灯 赤红钥匙 自律机兵",
    ),
    "命运徽记": ("暗金方块 暗绿方块 黑曜方块 翠蓝方块", "机兵模型 仿制长剑 棱镜碎片"),
}

# Each context weights the matching tags on dice, curios and emblem alike.
# Negative preferences avoid effects made unhelpful by the current rule.
_RULES = {
    "丰饶·I": ("首组对子、三对或同点有加分", dict(pair=4, kind=2)),
    "丰饶·II": ("首组顺子有加分", dict(straight=6)),
    "丰饶·III": ("低分结算有补分", dict(bank=3, small=3)),
    "丰饶·IV": ("尾骰更易触发连击", dict(combo=5, reroll=2)),
    "丰饶·V": ("额外苍白骰有利于大组合", dict(large=4, kind=2)),
    "丰饶·VI": ("三次选取可触发结算回血", dict(reroll=5, small=2)),
    "丰饶·VII": ("尾骰连击能补骰", dict(combo=6, reroll=3)),
    "丰饶·VIII": ("受伤会反伤，重视血量", dict(heal=4, hp=5, damage=-3)),
    "丰饶·IX": ("首投可能转出5，优先强化单5", dict(five=7, odd=2)),
    "丰饶·X": ("优先三对或四至六同点，第二阶段重视连击", dict(pair=4, kind=3, combo=3)),
    "丰饶·XII": ("连击回血，后期第四投有加分", dict(combo=5, reroll=3)),
    "衡平·I": (
        "单骰增分，其他组合减分",
        dict(one=5, five=5, kind=-4, pair=-4, straight=-4),
    ),
    "衡平·II": ("行动结束会损血", dict(heal=5, opening=3)),
    "衡平·III": ("留血争取后段加成", dict(heal=4, hp=5)),
    "衡平·IV": ("普通骰可能换手，少依赖双骰", dict(dual=-10, legendary=5)),
    "衡平·V": ("治疗能转为伤害", dict(heal=7)),
    "衡平·VI": ("5会转为6，避开单5奖励", dict(five=-8, kind=4, pair=4)),
    "衡平·VII": ("未连击会扣分", dict(combo=7, pair=2)),
    "衡平·VIII": ("奇数回合空掷会自伤", dict(safety=5, heal=2, pair=2)),
    "衡平·IX": ("防止换骰拆散羁绊", dict(dual=-7, legendary=4)),
    "衡平·X": ("尽量覆盖不同点数", dict(straight=5, one=-2, five=-2)),
    "衡平·XII": ("对子和同点有自伤风险", dict(kind=-6, pair=-6, straight=5, even=2)),
    "衡平·XIV": ("连击可以回血", dict(combo=5)),
    "倾覆·I": ("每次至少选两颗", dict(pair=5, large=2)),
    "倾覆·II": ("必须连击才能击败对手", dict(combo=7, pair=2)),
    "倾覆·III": ("避免生命低于20%", dict(heal=6, hp=5)),
    "倾覆·V": ("少依赖单颗非传说骰", dict(legendary=4, large=-2)),
    "倾覆·VI": ("掷1会自伤", dict(one=-7, heal=4, even=3)),
    "倾覆·VII": (
        "偏向奇数颗选取",
        dict(odd_count=7, even_count=-8, pair=-6, straight=3),
    ),
    "焚燃·I": ("空掷自伤500，优先防空掷与生存", dict(safety=6, hp=6, heal=3, pair=2)),
    "焚燃·III": ("重投可能减分，偏向早结算", dict(bank=5, reroll=-5, combo=-3)),
    "焚燃·V": ("不足500分会被清空", dict(large=4, kind=3, combo=2)),
    "焚燃·VI": (
        "每次选取自伤，减少选取次数",
        dict(large=5, small=-4, heal=3, reroll=-4),
    ),
    "焚燃·VIII": ("避免只取一颗", dict(pair=4, large=3, heal=2)),
    "律令·I": ("四回合内抢分", dict(opening=7, damage=3)),
    "律令·III": ("最多同时选四颗", dict(pair=4, small=2)),
    "律令·IV": ("防止早期复活拖垮血量", dict(heal=4, hp=3)),
    "律令·VI": ("高点数多取可回血", dict(large=4, straight=3)),
    "律令·VII": ("单次伤害有上限，拆分伤害", dict(damage=7, bank=3)),
    "律令·IX": ("避免同步治疗对手", dict(heal=-12)),
    "律令·XI": ("考虑反伤，优先续航", dict(heal=4, hp=4, damage=-4)),
}


def _stock(inventory):
    counts = {}
    for name, item in ITEMS.items():
        tags = _TAGS[name]
        if inventory is None:
            if "unconfirmed" in tags:
                continue
            count = 2 if "dual" in tags or name == "暗绿方块" else 1
            if name == _PLAIN:
                count = 6
        else:
            count = inventory.get(name, 0)
        if isinstance(count, int) and count > 0:
            counts[name] = min(count, item.get("limit", 6))
    return counts


def _dice_options(stock, weights):
    # State: occupied slots, legendary equipped, exclusively pale dice.
    states = {(0, False, True): (0, ())}
    for name, count in stock.items():
        if name not in weights or ITEMS[name]["kind"] != "die":
            continue
        tags = _TAGS[name]
        legendary = "legendary" in tags
        updated = states.copy()
        for (size, used, plain), (value, dice) in states.items():
            if used and legendary:
                continue
            for qty in range(1, min(count, 6 - size) + 1):
                if "dual" in tags and qty != 2:
                    continue
                key = (size + qty, used or legendary, plain and name == _PLAIN)
                new = value + weights[name] * qty
                if key not in updated or new > updated[key][0]:
                    updated[key] = new, dice + (name,) * qty
        states = updated
    for (size, _, plain), (value, dice) in states.items():
        if size == 6:
            yield value, dice, plain


def compatible(name, badge, rule):
    """Check trigger requirements shared by both sides of a match."""
    tags = _TAGS[name]
    if (tags & {"heat", "mark", "elixir"}) - _TAGS[badge]:
        # These dice also have a stand-alone effect without the matching emblem.
        if name not in ("纯金方块", "桂冠方块", "熔浆方块") and not name.startswith(
            ("青金", "翡翠")
        ):
            return False
    if name == "板状珊瑚" and badge != "命运徽记":
        return False
    if name == "偏斜裂隙" and badge != "聚响徽记":
        return False
    if name == "便携燃料" and badge in ("聚响徽记", "共舞徽记"):
        return False
    if badge == "共舞徽记" and name.startswith(
        ("铸铁", "黑曜", "铅灰", "沉梦安瓿", "旧闹钟")
    ):
        return False
    if rule == "衡平·VI" and (
        name in ("仿制长剑", "翡翠方块·二")
        or (name in ("单车模型", "珠光贝母") and badge != "共舞徽记")
    ):
        return False
    if rule == "律令·III" and name in ("单车模型", "珠光贝母") and badge != "共舞徽记":
        return False
    return True


def _weight(name, badge, rule, prefs, favored, style):
    tags = _TAGS[name]
    if not compatible(name, badge, rule):
        return None
    if rule == "律令·IX" and "heal" in tags:
        return None
    base = 1 if name == _PLAIN else 3
    # 命运 has no passive. Its "plain" tag does not reward each ordinary die.
    base += 3 * len((tags & style) - {"plain"}) + 3 * ("legendary" in tags)
    if name == "深黄方块" and badge == "命运徽记":
        # Keeping an unselected, non-scoring face impedes an ordinary reroll.
        base -= 3
    base += 2 * name.endswith("·一") + 9 * (name in favored)
    if badge == "深岩徽记" and name in ("黑曜方块", "气泡陷阱"):
        base += 1
    base += sum(prefs.get(tag, 0) for tag in tags)
    if rule == "丰饶·IX" and name == "仿制长剑":
        base += 10
    if rule == "焚燃·I" and name in ("摹造星声", "噩梦泳圈"):
        base += 7
    return base


def _build(stock, badge, slots, rule, prefs, note, level=None):
    active = "命运徽记" if rule == "倾覆·IV" else badge
    priority, tags = _passive(badge, level, rule)
    favored = set(" ".join(_FAVORED[active]).split())
    weights = {}
    for name in stock:
        if ITEMS[name]["kind"] == "emblem":
            continue
        value = _weight(name, active, rule, prefs, favored, tags)
        if value is not None:
            weights[name] = value
    style, reason = _STYLES[badge]
    best = None
    for value, dice, plain in _dice_options(stock, weights):
        choices = {}
        for name, points in weights.items():
            if rule == "倾覆·IV" or ITEMS[name]["kind"] != "curio" or points <= 0:
                continue
            if "plain" in _TAGS[name] and not plain:
                continue
            if (
                "extra" in _TAGS[name]
                and name != "板状珊瑚"
                and rule not in ("丰饶·V", "丰饶·VII")
            ):
                continue
            if name == "旧闹钟" and "黑曜方块" in dice:
                points += 4
            if name == "棱镜碎片" and "翠蓝方块" in dice:
                points += 2
            if name == "晶体阵列" and "浅绿方块" in dice:
                points += 3
            choices[name] = points
        selected = sorted(choices, key=choices.get, reverse=True)[:slots]
        value += sum(choices[name] for name in selected)
        if best is None or value > best[0]:
            best = value, dice, selected
    if best is None:
        return None
    value, dice, selected = best
    value += priority + 3 * sum(prefs.get(tag, 0) for tag in tags)
    if rule == "倾覆·IV":
        reason = "对手无视徽记和收藏品，优先依靠骰子自身效果"
        style = "方块组合"
        selected = []
    elif level is not None:
        reason = f"{badge} {level}级，{reason}"
    if badge == "聚响徽记" and rule in ("丰饶·I", "丰饶·X"):
        note = "每回合先取对子触发加分" + (
            "，第二阶段重视连击" if rule == "丰饶·X" else ""
        )
    parts = [reason]
    if note:
        parts.append(note)
    linked = [
        name
        for name, qty in Counter(dice).items()
        if qty == 2 and "dual" in _TAGS[name]
    ]
    if linked:
        parts.append("、".join(linked) + "成双生效")
    return value, dict(
        emblem=badge,
        dice=list(dice),
        curios=selected,
        reason="。".join(parts) + "。",
        style=style,
    )


def rule_sides(effect):
    """Return the rule relevant to our build and to the enemy's own triggers."""
    effect = {"name": effect} if isinstance(effect, str) else effect or {}
    rule = unicodedata.normalize("NFKC", effect.get("name", ""))
    if effect.get("side") == "enemy" and rule not in {
        "律令·IV",
        "律令·VII",
        "律令·IX",
        "倾覆·II",
        "倾覆·IV",
    }:
        return "", rule
    return rule, "" if effect.get("side") == "self" else rule


def recommend(
    effect=None, inventory=None, slots=3, emblem=None, *, levels=None, opponent=None
):
    """Return up to three builds, restricted to confirmed ranks when supplied."""
    if levels is not None and (
        not isinstance(levels, Mapping)
        or any(
            name not in _STYLES or type(level) is not int or not 1 <= level <= 3
            for name, level in levels.items()
        )
    ):
        raise ValueError("徽记名称或等级未确认，等级应为 1 到 3")
    stock = _stock(inventory)
    rule, enemy_rule = rule_sides(effect)
    note, prefs = _RULES.get(rule, ("", {}))
    if enemy_rule and not rule:
        note = "效果仅作用于对手"
    if opponent is not None:
        from counter_plan import opponent_response

        adjust, summary = opponent_response(opponent, effect)
        # Never mutate _RULES or let an enemy bonus cancel a rule penalty.
        prefs = dict(prefs)
        for tag, bonus in adjust.items():
            if prefs.get(tag, 0) * bonus >= 0:
                prefs[tag] = prefs.get(tag, 0) + bonus
    candidates = []
    for badge in _STYLES:
        if badge not in stock or (emblem is not None and emblem != badge):
            continue
        if levels is not None and badge not in levels:
            continue
        level = levels[badge] if levels is not None else None
        result = _build(stock, badge, max(0, min(slots, 3)), rule, prefs, note, level)
        if result is not None:
            if opponent is not None:
                result[1]["reason"] += summary + "。"
            candidates.append(result)
    return [item for _, item in sorted(candidates, key=lambda p: -p[0])[:3]]
