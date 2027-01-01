"""One click at a time. Keep the choice fixed while a combination is being assembled."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

from dice import read_dice
from hud import enemy_hp, enemy_lives, round_score, player_hp, player_ratio, enemy_ratio
from effect_policy import POLICIES, estimate, select, confirm, tail_free
from effect_state import History
from strategy import Decision, decide, decide_x, score, x_qualifies
from badge_icons import DEFAULT
from badge_strategy import ROCK, decide_badge, qualifies_badge, score_badge
from vision import (
    ABUNDANCE_IX,
    ABUNDANCE_V,
    BANK,
    BURN_I,
    REROLL,
    ROLL,
    START,
    Target,
    scene,
)

ABUNDANCE_X = "丰饶·X"
BURN_VIII = "焚燃·VIII"
ORDER_III = "律令·III"
ORDER_LIMIT = 4


@dataclass(frozen=True)
class Board:
    phase: Target | str | None
    dice: tuple = ()
    hp: int | None = None
    points: int | None = None
    lives: int | None = None
    own_hp: int | None = None
    own_ratio: float | None = None
    hp_ratio: float | None = None

    @property
    def values(self):
        return tuple(d.value for d in self.dice)

    @property
    def selected(self):
        return tuple(i for i, d in enumerate(self.dice) if d.selected or d.invalid)

    @property
    def key(self):
        return (
            self.phase,
            self.values,
            self.selected,
            tuple(d.invalid for d in self.dice),
            self.lives,
            self.hp,
            self.points,
            self.own_hp,
            round(self.own_ratio, 2) if self.own_ratio is not None else None,
            round(self.hp_ratio, 2) if self.hp_ratio is not None else None,
        )

    @property
    def description(self):
        if self.phase != "pick":
            if self.phase == ROLL and self.lives:
                return f"投掷   对手 {self.hp or '?'}   剩余血条 {self.lives}"
            if isinstance(self.phase, Target):
                return self.phase.name
            return "对局结果页" if self.phase == "finished" else "未识别到可操作的棋盘"
        row = " ".join(
            f"[{d.value}]" if i in self.selected else str(d.value)
            for i, d in enumerate(self.dice)
        )
        life = f"   剩余血条 {self.lives}" if self.lives else ""
        return f"点数 {row}   回合分 {self.points if self.points is not None else '?'}   对手 {self.hp or '?'}{life}"


def observe(frame):
    phase = scene(frame)
    if phase == "pick":
        return Board(
            phase,
            read_dice(frame),
            enemy_hp(frame),
            round_score(frame),
            enemy_lives(frame),
            player_hp(frame),
            player_ratio(frame),
            enemy_ratio(frame),
        )
    if phase == ROLL:
        return Board(
            phase,
            hp=enemy_hp(frame),
            lives=enemy_lives(frame),
            own_hp=player_hp(frame),
            own_ratio=player_ratio(frame),
            hp_ratio=enemy_ratio(frame),
        )
    return Board(phase)


class Player:
    def __init__(self):
        self.badge = DEFAULT
        self.badge_level = 1
        self.gear = ()
        self.set_effect(None)

    def set_badge(self, badge, level):
        self.badge, self.badge_level = badge, level
        self.new_turn()

    @property
    def active_badge(self):
        return DEFAULT if self.effect == "倾覆·IV" else self.badge

    def qualifies(self, values):
        if self.active_badge == DEFAULT:
            return x_qualifies(values)
        return qualifies_badge(values, self.active_badge, self.badge_level)

    def set_effect(self, effect):
        self.effect = effect
        self.lives = None
        self.history = History(effect)
        self.new_turn()

    @property
    def bust_damage(self):
        return 500 if self.effect == BURN_I else 0

    def new_turn(self):
        self.history.reset_rolls()
        self.total = 7 if self.effect == ABUNDANCE_V else 6
        self.awaiting_conversion = False
        self.bank = 0
        self.hand = ()
        self.plan = None
        self.retried_pick = False
        self.probe = None
        self.reason = ""
        self.bonus_available = True
        self.combo_active = False
        self.seen_roll = False

    def update_lives(self, board):
        # The counter shows bars remaining. A blank frame is not a phase change.
        if board.lives not in (1, 2, 3) or board.lives == self.lives:
            return
        if self.lives and self.lives > board.lives:
            self.new_turn()
        self.lives = board.lives

    def plan_hand(self, board):
        if self.effect in POLICIES:
            return select(self.history.context(self, board), self.hand)
        if self.effect == ORDER_III and (
            len(board.selected) > ORDER_LIMIT
            or (
                len(board.selected) == ORDER_LIMIT
                and board.points
                and not any(d.invalid for d in board.dice)
            )
        ):
            # Resume an overfilled row by undoing its tail when the original
            # four form a complete scoring group. Confirm with the live HUD.
            prefix = board.selected[:ORDER_LIMIT]
            points = self._pick_points(prefix)
            if points:
                return Decision(prefix, points, False)
        plan = self._standard_plan(board)
        if self.effect != BURN_VIII or not plan or len(plan.indices) != 1:
            return plan
        # The 300 damage costs HP, never points. When an alternative exists,
        # bank the highest scoring legal multi-die pick instead of risking a
        # further forced single. Keep an unavoidable single legal.
        return self._best_bank(2, len(self.hand)) or plan

    def _pick_points(self, indices):
        return score_badge(
            tuple(self.hand[i] for i in indices), self.active_badge, self.badge_level
        )

    def _best_bank(self, minimum, maximum, exclude=()):
        best = None
        for size in range(minimum, min(maximum, len(self.hand)) + 1):
            for indices in combinations(range(len(self.hand)), size):
                if exclude and tuple(sorted(self.hand[i] for i in indices)) == exclude:
                    continue
                points = self._pick_points(indices)
                if points and (best is None or points > best.points):
                    best = Decision(indices, points, False)
        return best

    def _standard_plan(self, board):
        max_pick = ORDER_LIMIT if self.effect == ORDER_III else None
        if self.active_badge != DEFAULT:
            return decide_badge(
                self.hand,
                self.active_badge,
                self.badge_level,
                bank=self.bank,
                enemy_hp=board.hp,
                total_dice=self.total,
                bust_damage=self.bust_damage,
                bonus_available=self.bonus_available,
                final_phase=self.lives == 1,
                combo_active=self.combo_active,
                abundance_x=self.effect == ABUNDANCE_X,
                max_pick=max_pick,
            )
        if self.effect == ABUNDANCE_X:
            return decide_x(
                self.hand,
                self.bank,
                board.hp,
                self.total,
                bonus_available=self.bonus_available,
                final_phase=self.lives == 1,
                combo_active=self.combo_active,
            )
        return decide(
            self.hand,
            self.bank,
            board.hp,
            self.total,
            bust_damage=self.bust_damage,
            max_pick=max_pick,
        )

    def action(self, board):
        self.update_lives(board)
        self.history.observe(board)
        if isinstance(board.phase, Target):
            return board.phase
        if board.phase != "pick" or not board.dice:
            return None
        # The client converts one die. Only accept its visible result. An all-one
        # roll has no eligible die and is the only valid first roll without a 5.
        if (
            self.awaiting_conversion
            and 5 not in board.values
            and any(v != 1 for v in board.values)
        ):
            return None
        if board.values != self.hand:
            self.total = max(self.total, len(board.dice))
            if board.points is not None:
                selected = tuple(board.values[i] for i in board.selected)
                if self.effect in POLICIES:
                    preview = estimate(
                        self.history.context(self, board), tuple(sorted(selected))
                    )
                else:
                    preview = (
                        score(selected)
                        if self.active_badge == DEFAULT
                        else score_badge(selected, self.active_badge, self.badge_level)
                    )
                if (
                    self.effect == ABUNDANCE_X
                    and self.bonus_available
                    and preview
                    and self.qualifies(selected)
                ):
                    preview += 100
                if board.points >= preview:
                    self.bank = board.points - preview
            if (
                self.effect == ABUNDANCE_X
                and not self.seen_roll
                and (self.bank or len(board.dice) < self.total)
            ):
                # F8 can take over halfway through a turn with an unknown history.
                self.bonus_available = False
            self.hand = board.values
            self.retried_pick = False
            self.probe = None
            self.reason = ""
            self.plan = self.plan_hand(board)
        plan = self.plan
        if self.effect in POLICIES and plan and board.selected == plan.indices:
            target = self._confirm_pick(board, plan)
            if self.plan == plan or target is not None:
                return target
            plan = self.plan
        if self.effect == ORDER_III:
            if plan and len(plan.indices) > ORDER_LIMIT:
                return None
            if len(board.selected) > ORDER_LIMIT:
                keep = plan.indices if plan else ()
                i = next(i for i in reversed(board.selected) if i not in keep)
                d = board.dice[i]
                return Target(f"取消第{i + 1}颗", d.x, d.y)
            if plan and board.selected == plan.indices:
                if board.points is None:
                    return None
                # A red partial pair is normal. Only replace a complete pick
                # after the HUD settles, at most once per roll.
                if board.points == 0 or any(d.invalid for d in board.dice):
                    if self.retried_pick:
                        return None
                    rejected = tuple(sorted(self.hand[i] for i in plan.indices))
                    self.retried_pick = True
                    self.plan = plan = self._best_bank(1, ORDER_LIMIT, rejected)
        if not plan or not plan.indices:
            return None
        # A selected die may be red until the final member of a triple/straight is added.
        for i in board.selected:
            if i not in plan.indices:
                d = board.dice[i]
                return Target(f"取消第{i + 1}颗", d.x, d.y)
        for i in plan.indices:
            if i not in board.selected:
                d = board.dice[i]
                return Target(f"选第{i + 1}颗（{d.value}）", d.x, d.y)
        if any(d.invalid for d in board.dice) or board.points == 0:
            return None
        if board.hp and board.points is not None and board.points >= board.hp:
            return BANK
        return REROLL if plan.reroll else BANK

    def _confirm_pick(self, board, plan):
        """Commit only a stable, complete pick. Limit correction to one trial."""
        if board.points is None:
            return None
        c = self.history.context(self, board)
        take = tuple(sorted(self.hand[i] for i in plan.indices))
        free = tail_free(self.effect, len(self.hand), take)
        invalid = any(d.invalid for d in board.dice) or (board.points == 0 and not free)
        if self.probe is not None:
            original, before = self.probe
            self.probe = None
            if invalid or board.points < before:
                self.plan = original
                return None
        if invalid:
            if not self.retried_pick:
                self.retried_pick = True
                self.plan = select(c, self.hand, excluded=take)
            return None
        # A random non-legendary die can be marked. Never guess its identity.
        # If the displayed gain is heavily reduced, compare one disjoint pick.
        if self.effect == "倾覆·V" and not self.retried_pick:
            gain = board.points - self.bank
            if 0 <= gain < 0.6 * plan.points and (
                not board.hp or board.points < board.hp
            ):
                other = select(c, self.hand, avoid=plan.indices)
                if other and other.points > gain:
                    self.retried_pick = True
                    self.probe = plan, board.points
                    self.plan = other
                    return None
        reroll, self.reason = confirm(c, take, len(self.hand) - len(take), board.points)
        return REROLL if reroll else BANK

    def clicked(self, target, board):
        if target == START:
            self.set_effect(None)
        elif target in (BURN_I, ABUNDANCE_V, ABUNDANCE_IX):
            if self.effect != target:
                self.set_effect(target)
            self.hand, self.plan = (), None
        elif target in (ROLL, BANK):
            self.new_turn()
            if target == ROLL:
                self.history.first_roll()
            self.seen_roll = target == ROLL
            self.awaiting_conversion = target == ROLL and self.effect == ABUNDANCE_IX
        elif target == REROLL:
            self.bank = (
                board.points
                if board.points is not None
                else (self.bank + self.plan.points)
            )
            if self.effect in POLICIES:
                self.history.reroll(self, board)
            if (
                self.active_badge == ROCK
                and self.badge_level == 3
                and len(board.selected) == len(board.dice)
            ):
                self.bank += 450
            if self.effect == ABUNDANCE_X:
                self.seen_roll = True
                selected = tuple(board.values[i] for i in board.selected)
                if self.qualifies(selected):
                    self.bonus_available = False
                if (
                    self.lives == 1
                    and len(selected) == len(board.dice)
                    and not self.combo_active
                ):
                    self.combo_active = True
                    # Fallback only. The next displayed score replaces this estimate.
                    self.bank = self.bank * 115 // 100
            self.hand, self.plan = (), None
        elif target.name.startswith("教学"):
            self.hand, self.plan = (), None
        # REROLL is also used for a full-pool combo within the same turn.
        if board.phase == "pick" or target == REROLL:
            self.awaiting_conversion = False
