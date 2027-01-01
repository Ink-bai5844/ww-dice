"""Offline 焚燃·VIII checks. The penalty is damage, never a score deduction."""

import unittest

from badge_icons import DEFAULT
from badge_strategy import DANCE, ECHO, ROCK, decide_badge
from dice import Die
from player import BURN_VIII, Board, Player
from strategy import Decision
from vision import BANK, REROLL


def row(values, selected=(), points=0, hp=2000):
    return Board(
        "pick",
        tuple(Die(v, i * 10, 50, i in selected, False) for i, v in enumerate(values)),
        hp,
        points,
    )


class BurnEight(unittest.TestCase):
    def setUp(self):
        self.player = Player()
        self.player.set_effect(BURN_VIII)

    def test_substitute_legal_pick_using_current_badge(self):
        hand = (1, 2, 2, 2, 3, 6)
        for badge, indices, points in (
            (DEFAULT, (0, 1, 2, 3), 300),
            (ROCK, (0, 1, 2, 3), 350),
            (ECHO, (0, 1, 2), 200),
            (DANCE, (0, 1, 4), 720),
        ):
            with self.subTest(badge=badge):
                standard = decide_badge(hand, badge, 2, enemy_hp=2000)
                self.assertEqual(standard.indices, (0,))
                self.player.set_badge(badge, 2)
                self.player.action(row(hand))
                self.assertEqual(self.player.plan, Decision(indices, points, False))
                self.assertEqual(self.player.action(row(hand, indices, points)), BANK)

    def test_single_remains_legal_and_does_not_lose_points(self):
        hand = (1, 2, 3, 4)
        self.player.action(row(hand))
        self.assertEqual(self.player.plan, Decision((0,), 100, True))
        self.assertEqual(self.player.action(row(hand, (0,), 100, hp=90)), BANK)
        self.player.clicked(REROLL, row(hand, (0,), points=None))
        self.assertEqual(self.player.bank, 100)
        self.assertIsNone(self.player.action(row((2, 3, 4), points=100)))

    def test_keep_multi_die_reroll_and_displayed_kill(self):
        hand = (1, 5)
        self.player.action(row(hand))
        self.assertEqual(self.player.plan, Decision((0, 1), 150, True))
        self.assertEqual(self.player.action(row(hand, (0, 1), 150)), REROLL)
        self.assertEqual(self.player.action(row(hand, (0, 1), 210, hp=200)), BANK)

    def test_keep_partial_plan_and_reset_on_effect_change(self):
        hand = (1, 5, 2, 4, 6)
        self.assertEqual(self.player.action(row(hand, (0,), 100)).x, 10)
        self.assertEqual(self.player.action(row(hand, (0, 1), 150)), BANK)
        self.player.set_effect(None)
        self.player.action(row(hand))
        self.assertEqual(self.player.plan, Decision((0,), 100, True))
