"""Regression for effect dispatch, screen-score overrides and match boundaries."""

from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

import main
from assistant_data import EFFECTS
from badge_icons import DEFAULT
from badge_strategy import ECHO
from dice import Die
from effect_policy import POLICIES, Context, confirm, select
from player import Board, Player
from vision import BANK, REROLL, ROLL


def row(values, selected=(), points=0, **kwargs):
    dice = tuple(
        Die(v, i * 10, 656, i in selected, False) for i, v in enumerate(values)
    )
    return Board("pick", dice, points=points, **kwargs)


def roll(p, **kwargs):
    board = Board(ROLL, **kwargs)
    p.clicked(p.action(board), board)


class EffectFlow(TestCase):
    def setUp(self):
        self.p = Player()

    def test_entire_catalog_has_a_live_route(self):
        self.assertEqual(len(EFFECTS), 42)
        self.assertEqual(set(EFFECTS), set(main.STRATEGIES))
        self.assertEqual(set(EFFECTS), set(main.PLAY_NOTES))
        with patch.object(main, "record_scan"):
            for name in EFFECTS:
                logs = []
                main.apply_rule(self.p, name, logs.append)
                self.assertIsNotNone(self.p.effect, name)
                self.assertIn(name, logs[-1])
                self.assertNotIn("常规组合", logs[-1])
                if name in POLICIES:
                    self.assertIn(POLICIES[name], logs[-1])
                    roll(self.p)
                    start = row((1, 1, 1, 1, 1, 1), hp=900)
                    t = self.p.action(start)
                    self.assertEqual(t, self.p.action(start))
                    self.assertTrue(t.name.startswith("选"), name)
                    done = row(start.values, self.p.plan.indices, 2200, hp=900)
                    self.assertIn(self.p.action(done), (BANK, REROLL))
                    self.assertTrue(self.p.reason)
            main.apply_rule(self.p, None, logs.append)
            self.assertIsNone(self.p.effect)
            self.assertFalse(self.p.history.faces)

    def test_bonus_consumed_once_per_turn_and_ocr_correction(self):
        p = self.p
        p.set_effect("丰饶·I")
        p.set_badge(ECHO, 2)
        roll(p)
        self.assertEqual(p.history.turn, 1)
        p.action(row((2, 2)))
        self.assertEqual(p.plan.points, 300)
        done = row((2, 2), (0, 1), 310)
        p.clicked(REROLL, done)
        self.assertFalse(p.history.bonus)
        self.assertEqual(p.history.keeps, 1)
        p.action(row((2, 2), points=325))
        self.assertEqual((p.bank, p.plan.points), (325, 100))
        p.clicked(BANK, done)
        roll(p)
        self.assertEqual((p.history.turn, p.history.roll, p.history.keeps), (2, 1, 0))
        self.assertTrue(p.history.bonus)
        p.set_effect("丰饶·II")
        roll(p)
        p.clicked(REROLL, row((1, 2, 3, 4, 5), range(5), 700))
        self.assertFalse(p.history.bonus)

    def test_phase_three_preserves_known_roll_count_and_health(self):
        p = self.p
        p.set_effect("丰饶·XII")
        roll(p, own_hp=1800, own_ratio=1, hp=4000, hp_ratio=1)
        self.assertEqual(p.history.stage, 1)
        roll(p, lives=2, hp=900, hp_ratio=0.5)
        self.assertEqual(
            (p.history.stage, p.history.turn, p.history.enemy_max), (2, 2, 1800)
        )
        roll(p, lives=1, hp=3000, hp_ratio=1)
        self.assertEqual(
            (p.history.stage, p.history.enemy_max, p.history.own_max), (3, 3000, 1800)
        )
        for i in range(1, 4):
            b = row((1,), (0,), 100 * i, lives=1)
            p.action(b)
            p.clicked(REROLL, b)
        self.assertEqual((p.history.roll, p.history.turn), (4, 3))
        p.action(row((1, 2), points=600, lives=1))
        self.assertEqual(p.bank, 600)
        self.assertEqual(p.plan.points, 100)

    def test_resume_marks_history_unknown_and_rechecks_visible_life(self):
        p = self.p
        p.set_effect("衡平·X")
        p.history.resume()
        p.action(row((1, 2), points=400, lives=1))
        self.assertEqual(p.history.stage, 2)
        self.assertIsNone(p.history.turn)
        self.assertFalse(p.history.bonus)
        self.assertFalse(p.history.rescue_available)
        p.clicked(REROLL, row((1, 2), (0,), 480, lives=1))
        self.assertEqual(p.history.faces, {1})
        self.assertFalse(p.history.combo)
        p.clicked(REROLL, row((1, 5), range(2), 600, lives=1))
        self.assertEqual(p.history.faces, {1, 5})
        self.assertTrue(p.history.combo)
        roll(p, lives=1)
        self.assertEqual(p.history.roll, 1)
        self.assertIsNone(p.history.turn)
        self.assertEqual(p.history.faces, set())

    def test_half_score_rebases_from_actual_hud(self):
        p = self.p
        p.set_effect("焚燃·III")
        roll(p)
        p.clicked(REROLL, row((1, 2), (0,), 800))
        p.action(row((1, 2), points=400))
        self.assertEqual(p.bank, 400)
        self.assertIsNone(p.action(row((1, 2), (0,), None)))

    def test_low_score_overrides_prediction_even_if_it_would_kill(self):
        p = self.p
        p.set_effect("焚燃·V")
        roll(p)
        p.action(row((1, 2), points=400, hp=110))
        self.assertEqual(p.action(row((1, 2), (0,), 499, hp=110)), REROLL)
        self.assertEqual(p.action(row((1, 2), (0,), 500, hp=110)), BANK)

    def test_zero_only_for_explicit_tail_and_never_for_unreadable_score(self):
        p = self.p
        p.set_effect("丰饶·IV")
        roll(p)
        self.assertEqual(p.action(row((2,))).x, 0)
        self.assertIsNone(p.action(row((2,), (0,), None)))
        self.assertEqual(p.action(row((2,), (0,), 0)), REROLL)
        p.clicked(REROLL, row((2,), (0,), 0))
        self.assertTrue(p.history.combo)
        self.assertEqual(p.bank, 0)
        self.assertIsNone(p.action(row((2, 3))))
        p.set_effect("倾覆·I")
        self.assertIsNone(p.action(row((1, 2))))
        p.set_effect("衡平·VI")
        self.assertIsNone(p.action(row((1, 5))))
        self.assertIsNotNone(p.action(row((1, 6))))

    def test_roll_expansion_only_when_a_singleton_clears(self):
        p = self.p
        p.set_effect("丰饶·VII")
        roll(p)
        p.clicked(REROLL, row((1, 2), (0,), 100))
        self.assertEqual(p.total, 6)
        for n in (7, 8, 8):
            p.clicked(REROLL, row((1,), (0,), 150))
            self.assertEqual(p.total, n)
        roll(p)
        self.assertEqual(p.total, 6)

    def test_no_kill_until_reroll_triggers_combo(self):
        p = self.p
        p.set_effect("倾覆·II")
        roll(p)
        b = row((1,), (0,), 100, hp=30)
        self.assertEqual(p.action(b), REROLL)
        p.clicked(REROLL, b)
        self.assertTrue(p.history.combo)
        next_row = row((1, 2), (0,), 200, hp=30)
        self.assertEqual(p.action(next_row), BANK)
        p.clicked(BANK, next_row)
        self.assertFalse(p.history.combo)

    def test_mark_discount_rechecks_one_alternative_then_restores_better(self):
        p = self.p
        p.set_effect("倾覆·V")
        roll(p)
        hand = (1, 1, 2, 3, 5, 6)
        self.assertEqual(p.action(row(hand)).x, 0)
        self.assertEqual(p.action(row(hand, (0,), 30)).name, "取消第1颗")
        self.assertEqual(p.action(row(hand)).x, 10)
        self.assertEqual(p.action(row(hand, (1,), 20)).name, "取消第2颗")
        self.assertEqual(p.action(row(hand)).x, 0)
        self.assertIn(p.action(row(hand, (0,), 30)), (REROLL, BANK))
        self.assertIsNone(p.probe)
        c = Context("倾覆·V", DEFAULT, enemy=100)
        self.assertEqual(select(c, (1, 1, 1, 1, 2, 3)).indices, (0, 1, 2, 3))

    def test_bust_insurance_budget_does_not_repeat(self):
        p = self.p
        p.set_effect("衡平·VIII")
        roll(p)
        roll(p)
        b = row((1, 2), (0,), 100)
        self.assertEqual(p.history.turn, 2)
        self.assertEqual(p.action(b), REROLL)
        p.clicked(REROLL, b)
        self.assertFalse(p.history.rescue_available)
        self.assertFalse(confirm(p.history.context(p, b), (1,), 1, 100)[0])
        roll(p)
        self.assertTrue(p.history.rescue_available)

    def test_cap_revive_and_end_cost(self):
        c = Context("律令·VII", ECHO, 2, bank=300, enemy=1600, enemy_max=1600)
        plan = select(c, (1, 2, 3, 4, 5, 6))
        self.assertFalse(plan.reroll)
        self.assertGreaterEqual(plan.points, 100)
        c = Context("律令·IV", DEFAULT, turn=2, enemy=200, enemy_max=3000)
        self.assertFalse(confirm(c, (1,), 2, 100)[0])
        other = replace(c, rule="衡平·II", enemy=2000, own=1500, own_max=1500)
        self.assertFalse(confirm(other, (1,), 1, 200)[0])
