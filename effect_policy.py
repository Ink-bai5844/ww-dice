"""Decisions for environmental effects using the next roll and observed HUD.

Points in the HUD are authoritative. Bonuses paid on End, risk and healing are
only used for ranking actions; never write these utility values into the bank.
"""

from dataclasses import dataclass
from itertools import combinations

from badge_strategy import ECHO, ROCK
from effect_forecast import forecast
from effect_score import evaluate, triggers
from strategy import Decision

# Existing policies (including 丰饶·X) keep their dedicated multi-roll planners.
PHASES = {
    "丰饶·X": 2,
    "丰饶·XII": 3,
    "律令·XI": 2,
    "衡平·X": 2,
    "衡平·XII": 2,
    "衡平·XIV": 2,
}
FIRST_BONUS = ("丰饶·I", "丰饶·II")
TURN_RULES = ("丰饶·XII", "律令·I", "律令·IV", "律令·XI", "衡平·III", "衡平·VIII")
POLICIES = {
    "丰饶·I": "首次对子、三对或四至六同点加 200，每回合只计一次",
    "丰饶·II": "首次顺子加 200，按徽记核对顺子长度",
    "丰饶·III": "低于 300 分结算另加 300，比较补分和重投收益",
    "丰饶·IV": "尾骰 2 或 6 可零分单取，利用连击重投",
    "丰饶·VI": "缺血时争取三次选取再结算，估算 30% 治疗",
    "丰饶·VII": "最后一颗触发连击时扩充本回合骰池，最多八颗",
    "丰饶·VIII": "计入 200 点反伤，少量生命时优先一次击败",
    "丰饶·XII": "前两回合折分，第二阶段起争取连击回血，第三阶段评估第四投奖励",
    "焚燃·III": "重投按 30% 概率累计分减半估值",
    "焚燃·V": "实得回合分不足 500 时不结算",
    "焚燃·VI": "每次选取自伤 200，减少额外选取",
    "律令·I": "按四回合期限追分，最后一回合争取击败",
    "律令·IV": "前三回合估计对手复活后的生命，比较压低血量和提前击败",
    "律令·VI": "按选取点数和估算回血，缺血时重视高点数",
    "律令·VII": "按当前阶段血量上限的 25% 估算单击上限，够分即结算",
    "律令·IX": "减少触发会给对手同步回血的装备组合",
    "律令·XI": "奇数回合折分，第二阶段起考虑 100 点反伤",
    "衡平·I": "单颗基础分翻倍，其余组合减半，重新比较拆分",
    "衡平·II": "估算回合结束损失的 10% 生命，残血时争取本回合击败",
    "衡平·III": "第五回合起提高新得分预估，前期兼顾生存",
    "衡平·IV": "非传说骰重新分配，按实际点数选取，降低对重投的依赖",
    "衡平·V": "按已核实的回血装备估算额外伤害，不把治疗计为续航",
    "衡平·VI": "等 5 变 6 后再选，后续重投按 6 的双倍概率计算",
    "衡平·VII": "未连击时结算打六折，计入连击时的 20% 奖励",
    "衡平·VIII": "奇数回合考虑空掷损血，偶数回合估算一次补投",
    "衡平·IX": "随机交换一颗骰子，按实得分和换骰风险判断重投",
    "衡平·X": "含 1 或 5 的组合折分，第二阶段另按不同点数结算",
    "衡平·XII": "考虑对子、三对和四至六同点自伤，第二阶段另算偶数加成",
    "衡平·XIV": "连击回血，第二阶段另考虑回合末双方回血",
    "倾覆·I": "每次至少选两颗，重投时避开只剩一颗",
    "倾覆·II": "击败对手前须连击，达到致命分数仍未连击时继续投",
    "倾覆·III": "按我方 20% 生命线判断是否需要冒险追分",
    "倾覆·V": "按随机减分风险估值，分数明显偏低时试一次其他组合",
    "倾覆·VI": "按下一投出现 1 的颗数估算每颗自伤 150",
    "倾覆·VII": "偶数颗自伤 444，优先比较奇数颗组合",
}


PLAY_NOTES = {
    **POLICIES,
    "丰饶·V": "按七颗骰子计算重投和连击后的完整骰池",
    "丰饶·IX": "每回合首投等点数转换完成，按画面实际结果选取",
    "丰饶·X": "每回合首次指定组合加 100，第二阶段另算连击后 15% 加成",
    "焚燃·I": "评估重投时计入空掷自伤 500 的风险",
    "焚燃·VIII": "单取自伤 300，有合法多颗组合时优先避免单取",
    "律令·III": "每次最多选 4 颗，超出时先撤回多选，确认正分再提交",
    "倾覆·IV": "忽略徽记与收藏品加成，按基础组合选骰",
}


@dataclass(frozen=True)
class Context:
    rule: str
    badge: str
    level: int = 1
    total: int = 6
    bank: int = 0
    enemy: int | None = None
    enemy_max: int | None = None
    own: int | None = None
    own_max: int | None = None
    stage: int | None = None
    turn: int | None = None
    roll: int | None = None
    keeps: int = 0
    combo: bool = False
    bonus: bool = False
    faces: frozenset = frozenset()
    gear: tuple = ()
    rescue_available: bool = True

    @property
    def missing(self):
        if not self.own or not self.own_max:
            return None
        return max(0, self.own_max - self.own)

    @property
    def multiplier(self):
        if not self.turn:
            return 1.0
        if self.rule == "衡平·III" and self.turn >= 5:
            return 1.30
        if self.rule == "律令·XI" and self.turn % 2:
            return 0.85
        if self.rule == "丰饶·XII" and self.turn <= 2:
            return 0.70
        return 1.0

    def heal_value(self, amount):
        # Utility in point equivalents. Unknown missing HP gets a partial weight.
        if self.missing is None:
            return amount * 0.35
        weight = 1 if self.own * 2 <= self.own_max else 0.6
        return min(self.missing, amount) * weight


def tail_free(rule, n, take):
    return rule == "丰饶·IV" and n == 1 and take in ((2,), (6,))


def estimate(c, take):
    """New points from a pick, before any End-only modifier."""
    if c.rule == "倾覆·I" and len(take) < 2:
        return 0
    points = evaluate(take, c.badge, c.level, c.rule, c.stage, c.bonus)
    return round(points * c.multiplier)


def _gear_heal(c, take):
    # The equipped gear is verified. Exact die identity isn't visible in the
    # diamonds, so a die's participation is weighted, never assumed for a kill.
    groups = 0
    if c.badge == ECHO:
        groups = sum(take.count(v) // 2 for v in set(take))
    elif c.badge != "共舞徽记":
        groups = sum(take.count(v) >= 3 for v in set(take))
    known = 100 * groups * c.gear.count("沉梦安瓿")
    if groups:
        known += 100 * c.gear.count("铅灰方块") * len(take) / c.total
    if len(set(take)) == len(take):
        known += 100 * c.gear.count("深紫方块") * len(take) / c.total
    return known


def _cost(c, take):
    if c.rule == "焚燃·VI":
        return 200
    if c.rule == "倾覆·VII" and len(take) % 2 == 0:
        return 444
    if c.rule == "衡平·XII" and triggers(take, c.badge, c.level, c.rule):
        return 100
    return 0


def settlement(c, take, score, combo, keeps):
    """Estimate damage on End. In particular do not add these to a reroll."""
    if c.rule == "焚燃·V" and score < 500:
        return 0
    if c.rule == "丰饶·III" and score < 300:
        score += 300
    elif c.rule == "衡平·VII" and not combo:
        score = score * 60 // 100
    elif c.rule == "衡平·X" and c.stage == 2:
        score += len(c.faces.union(take)) * 75
    elif c.rule == "律令·VII" and c.enemy_max:
        score = min(score, c.enemy_max // 4)
    elif c.rule == "倾覆·II" and not combo and c.enemy:
        score = min(score, c.enemy - 1)
    return score


def _risk(c, f, n, score):
    """Expected cost beyond loss of unbanked points on a future bust."""
    r = c.rule
    if r == "倾覆·VI":
        return 150 * f.ones * (2 if c.own and c.own <= 300 else 1)
    if r == "衡平·VIII":
        # Unobserved parity on resume never grants a free rescue.
        return 500 * f.bust if not c.turn or c.turn % 2 else 0
    if r == "焚燃·VI":
        return 200 * (1 - f.bust)
    if r == "衡平·IV":
        # Swaps break the equipped distribution. Discount only the uncertain
        # marginal gain, more strongly on a full reshuffle than a single swap.
        return f.gain * 0.22
    if r == "衡平·IX":
        return f.gain / c.total
    if r == "倾覆·V":
        return f.gain * 0.70 * min(1, f.mean_pick / c.total)
    if r == "律令·IX":
        return 0.15 * score * f.bust
    if r == "衡平·V":
        return 0.10 * score * f.bust
    return 0


def _threat(c):
    """Should we press for the win now, even with a less favorable roll?"""
    if c.rule == "律令·I":
        return c.turn is not None and c.turn >= 4
    if c.rule == "衡平·II":
        return bool(c.own and c.own_max and c.own <= c.own_max * 0.11)
    if c.rule == "倾覆·III":
        return bool(c.own and c.own_max and c.own <= c.own_max * 0.30)
    if c.rule == "丰饶·VIII":
        return bool(c.own and c.own <= 200)
    if c.rule == "律令·XI" and c.stage == 2:
        return bool(c.own and c.own <= 100)
    return False


def _damage_value(c, points):
    if c.enemy and points >= c.enemy:
        if c.rule == "律令·IV" and c.turn and c.turn <= 3:
            return c.enemy - (c.enemy_max or c.enemy) * 0.5
        return c.enemy
    return points


def _compare(c, take, left, score):
    """Return (utility, reroll, reason). Compare one more roll against End."""
    rule = c.rule
    combo = left == 0  # A full pick triggers the combo only by rerolling.
    n = left or c.total
    if rule == "丰饶·VII" and combo and len(take) == 1:
        n = min(8, n + 1)
    end = settlement(c, take, score, c.combo, c.keeps + 1)
    cost = _cost(c, take)
    if c.own and c.own <= cost:
        cost += 100000
    heal = 0
    if rule == "律令·VI":
        heal = c.heal_value(15 * sum(take))
    elif rule == "衡平·V":
        heal = _gear_heal(c, take)
    elif rule == "律令·IX":
        heal = -min(
            _gear_heal(c, take), max(0, (c.enemy_max or 100000) - (c.enemy or 0))
        )
    utility = heal - cost
    revives = rule == "律令·IV" and c.turn and c.turn <= 3
    if (
        c.enemy
        and end >= c.enemy
        and not revives
        and not (rule == "律令·IX" and end + heal < c.enemy)
    ):
        return 50000 + utility, False, "本次结算预计可击败当前阶段"
    if rule == "律令·VII" and c.enemy_max and end >= c.enemy_max // 4:
        return 40000 + utility, False, "已达单次承伤上限"
    # Very high scores never force a pointless extra roll unless a hard
    # condition (minimum bank, combo or deadline) still prevents a win.
    available = c.bonus and not triggers(take, c.badge, c.level, rule)
    f = forecast(n, c.badge, c.level, rule, c.stage, available)
    bust = f.bust
    extra = f.gain * c.multiplier
    if rule == "衡平·VIII" and c.turn and c.turn % 2 == 0 and c.rescue_available:
        extra *= 1 + bust
        bust *= bust
    carry = score
    if rule == "焚燃·III":
        carry *= 0.85
    if combo and rule == "衡平·VII":
        carry *= 1.2
    if combo and c.badge == ROCK and c.level == 3:
        carry += 450
    if rule == "丰饶·XII" and c.stage == 3 and c.roll == 3:
        carry += 300
    success = max(1e-9, 1 - bust)
    projected = carry + extra / success
    next_end = settlement(c, take, projected, c.combo or combo, c.keeps + 2)
    now = _damage_value(c, end)
    # These payouts have discontinuities. In particular, the average face
    # value does not tell us how often the opponent would revive.
    if f.payouts and rule in ("律令·IV", "律令·VII", "丰饶·III", "焚燃·V", "焚燃·III"):
        carries = (
            ((score, 0.7), (score // 2, 0.3)) if rule == "焚燃·III" else ((carry, 1),)
        )
        future = sum(
            weight
            * prob
            * _damage_value(
                c, settlement(c, take, base + payout, c.combo or combo, c.keeps + 2)
            )
            for base, weight in carries
            for payout, prob in f.payouts
        )
    else:
        future = success * _damage_value(c, next_end)
    future -= _risk(c, f, n, score)
    # A next roll that can clear the table opens a further chance to score.
    future += f.combo * min(200, max(0, extra))
    if rule == "丰饶·VI":
        if c.keeps >= 2:
            now += c.heal_value(score * 0.3)
        if c.keeps >= 1:
            future += success * c.heal_value(projected * 0.3)
        else:
            future += success * c.heal_value(projected * 0.15)
    elif rule == "律令·VI":
        future += success * c.heal_value(15 * f.sum_faces)
    elif rule == "衡平·XIV":
        if combo:
            future += c.heal_value(300)
        if c.stage == 2:
            recovery = c.heal_value((c.own_max or 0) * 0.05)
            enemy_heal = (c.enemy_max or 0) * 0.05
            now += recovery - min(enemy_heal, end)
            future += recovery - success * min(enemy_heal, next_end)
    elif rule == "丰饶·XII" and (c.stage or 0) >= 2 and combo:
        future += c.heal_value(500)
    elif rule == "衡平·X" and c.stage == 2:
        future += success * min(f.mean_pick, 6 - len(c.faces.union(take))) * 37.5
    elif rule == "丰饶·VII" and n == 1 and left == 1 and c.total < 8:
        future += f.combo * 100
    elif rule == "律令·I":
        # Unknown turn during takeover still uses the four-turn pace.
        turns_left = max(1, 5 - (c.turn or 1))
        if c.enemy and end < c.enemy / turns_left:
            future += 0.25 * (c.enemy / turns_left - end)
    elif rule == "衡平·II":
        # The turn ends on both paths. Winning before the loss matters when
        # health is critical, but rolling again never waives the HP cost.
        loss = (c.own_max or 0) * 0.1
        now -= loss
        future -= loss
    elif rule == "倾覆·III":
        if c.own and c.own_max:
            future -= bust * max(0, c.own - c.own_max * 0.2) * 0.1
        else:
            future -= bust * score * 0.15
    elif rule == "丰饶·VIII":
        now -= 200
        future -= success * 200
    elif rule == "律令·XI" and c.stage == 2:
        now -= 100
        future -= success * 100
    elif rule == "衡平·III" and c.turn and c.turn < 5:
        future -= bust * score * 0.15
    elif rule == "倾覆·II" and not c.combo and combo:
        future += min(400, (c.enemy or 2000) * 0.2)

    force = None
    if rule == "焚燃·V" and score < 500:
        force = "不足 500 分，结算会清零"
    elif rule == "倾覆·II" and not c.combo and c.enemy and score >= c.enemy:
        force = "击败前需要先触发连击"
    elif rule == "丰饶·IV" and score == 0:
        force = "尾骰零分连击"
    elif _threat(c) and c.enemy and end < c.enemy:
        force = "期限或生命危急，争取本回合击败"
    if force:
        return future + utility, True, force
    if rule == "焚燃·VI" and c.own and c.own <= 400:
        return now + utility, False, "避免下一次选取自伤"
    if future > now + 1 and score < 4000:
        return future + utility, True, "重投预估更有利"
    return now + utility, False, "保留当前收益"


def select(c, hand, *, excluded=(), avoid=()):
    """Pick from the entire row. Alternative sets omit a rejected face pattern."""
    if not 1 <= len(hand) <= 8 or any(v not in range(1, 7) for v in hand):
        return None
    if c.rule == "衡平·VI" and 5 in hand:
        return None
    best = None
    seen = set()
    for size in range(2 if c.rule == "倾覆·I" else 1, len(hand) + 1):
        for indices in combinations(range(len(hand)), size):
            if avoid and any(i in avoid for i in indices):
                continue
            take = tuple(sorted(hand[i] for i in indices))
            if take in seen or take == excluded:
                continue
            seen.add(take)
            pts = estimate(c, take)
            if not pts and not tail_free(c.rule, len(hand), take):
                continue
            value, reroll, _ = _compare(c, take, len(hand) - size, c.bank + pts)
            if c.rule == "倾覆·V":
                if c.enemy and c.bank + pts * 3 // 10 >= c.enemy:
                    value += 10000
                else:
                    value -= pts * 0.7 * size / c.total
            rank = value, pts, -size
            if best is None or rank > best[0]:
                best = rank, Decision(indices, pts, reroll)
    return best[1] if best else None


def confirm(c, take, left, actual):
    """Re-evaluate the fixed pick against the client's actual preview."""
    _, reroll, reason = _compare(c, take, left, actual)
    return reroll, reason
