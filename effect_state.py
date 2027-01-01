"""Match-local observations. No state from a different match or scan is reused."""

from effect_policy import Context, PHASES, FIRST_BONUS
from effect_score import triggers


def _maximum(value, ratio, known):
    if value and ratio and 0.12 <= ratio <= 1:
        # A sloped bar tip is a few pixels wide. Prefer a previously observed
        # full bar to a more uncertain extrapolation from a short one.
        if known is None or ratio == 1 or value > known:
            return max(value, round(value / ratio))
    return known


class History:
    def __init__(self, rule):
        self.rule = rule
        self.turn = 0
        self.stage = 1 if rule in PHASES else None
        self.own_max = self.enemy_max = None
        self.reset_rolls()

    def resume(self):
        # A visible roll button alone cannot establish odd/even turn parity.
        self.turn = self.stage = self.roll = None
        self.bonus = False
        self.rescue_available = False

    def reset_rolls(self):
        self.keeps = 0
        self.roll = None
        self.faces = frozenset()
        self.bonus = True
        self.combo = False
        self.rescue_available = True

    def first_roll(self):
        if self.turn is not None:
            self.turn += 1
        self.roll = 1

    def observe(self, board):
        if self.rule in PHASES and board.lives in (1, 2, 3):
            stage = PHASES[self.rule] + 1 - board.lives
            if stage > (self.stage or 0):
                self.next_stage(stage)
        self.own_max = _maximum(board.own_hp, board.own_ratio, self.own_max)
        self.enemy_max = _maximum(board.hp, board.hp_ratio, self.enemy_max)

    def next_stage(self, stage):
        self.stage = stage
        self.enemy_max = None

    def context(self, p, board):
        return Context(
            self.rule,
            p.active_badge,
            p.badge_level,
            p.total,
            p.bank,
            enemy=board.hp,
            enemy_max=self.enemy_max,
            own=board.own_hp,
            own_max=self.own_max,
            stage=self.stage,
            turn=self.turn or None,
            roll=self.roll,
            keeps=self.keeps,
            combo=self.combo,
            bonus=self.bonus,
            faces=self.faces,
            gear=p.gear,
            rescue_available=self.rescue_available,
        )

    def reroll(self, p, board):
        if self.rule == "衡平·VIII":
            # No reliable indicator of an automatic retry during the roll.
            # Budget it for at most one reroll, never again until a new turn.
            self.rescue_available = False
        take = tuple(sorted(board.values[i] for i in board.selected))
        if self.rule in FIRST_BONUS and triggers(
            take, p.active_badge, p.badge_level, self.rule
        ):
            self.bonus = False
        self.keeps += 1
        self.faces = self.faces.union(take)
        if self.roll is not None:
            self.roll += 1
        if len(take) == len(board.dice):
            self.combo = True
            if self.rule == "丰饶·VII" and len(take) == 1:
                p.total = min(8, p.total + 1)
            if self.rule == "衡平·VII":
                p.bank = p.bank * 120 // 100
        # The next clear row's HUD corrects estimates, including halved scores.
