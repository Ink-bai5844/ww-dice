"""Offline 丰饶·X checks for the normal 命运徽记 scoring rules."""

import unittest
from itertools import combinations_with_replacement

import numpy as np

from strategy import Decision, _table, _x_table, decide, decide_x, score, x_qualifies


class AbundanceX(unittest.TestCase):
    def test_qualifying_groups_only(self):
        for text in ("112233", "665511", "2222", "55555", "666666", "144445"):
            with self.subTest(text=text):
                self.assertTrue(x_qualifies(tuple(map(int, text))))
        for text in (
            "",
            "22",
            "11",
            "55",
            "111",
            "222",
            "555",
            "222333",
            "11112345",
            "123456",
        ):
            with self.subTest(text=text):
                self.assertFalse(x_qualifies(tuple(map(int, text))))
        self.assertIsNone(decide_x((2, 2)))
        self.assertIsNone(decide_x((2, 3, 3, 4, 6)))
        self.assertEqual(decide_x((1, 1)).points, 200)
        self.assertEqual(decide_x((5, 5)).points, 100)
        self.assertEqual(decide_x((2, 2, 2)).points, 200)

    def test_bonus_and_lethal(self):
        hand = (1, 1, 2, 2, 3, 3)
        for phase in (False, True):
            plan = decide_x(hand, 150, 1250, final_phase=phase)
            self.assertEqual(plan, Decision(tuple(range(6)), 1100, False))
            spent = decide_x(hand, 150, 1250, bonus_available=False, final_phase=phase)
            self.assertEqual(spent.points, 1000)
        # A single selection with two qualifying combinations earns +100 only once.
        self.assertEqual(decide_x((2, 2, 2, 2, 3, 3, 3, 3), enemy_hp=1100).points, 1100)

    def test_clearing_is_not_a_combo_until_rerolled(self):
        hand = (1, 2, 3, 4, 5, 6)
        self.assertEqual(
            decide_x(hand, 0, 1560, final_phase=True),
            Decision(tuple(range(6)), 1500, True),
        )
        self.assertFalse(decide_x(hand, 0, 1500, final_phase=True).reroll)
        self.assertEqual(decide_x(hand, 0, 1500, combo_active=True).points, 1500)

    def test_active_multiplier_only_applies_to_new_points(self):
        flags = dict(final_phase=True, combo_active=True)
        # Multiplying the bank again would falsely conclude that 1300 HP is lethal.
        self.assertEqual(decide_x((1,), 1150, 1300, **flags), Decision((0,), 115, True))
        self.assertEqual(
            decide_x((1,), 1150, 1265, **flags), Decision((0,), 115, False)
        )
        self.assertEqual(decide_x((5,), 1150, 1207, **flags).points, 57)
        self.assertEqual(decide_x((2,) * 4, 1150, 1725, **flags).points, 575)

    def test_probability_and_combo_value(self):
        # One die has four bust faces even when the first bonus is available.
        self.assertAlmostEqual(_x_table(6, 100, True)[1, 0, 1, 1], 100 / 3)
        hand = (1, 5, 5, 6)
        self.assertFalse(decide_x(hand, 150, 2000).reroll)
        self.assertTrue(decide_x(hand, 150, 2000, final_phase=True).reroll)

    def test_normal_mode_unchanged(self):
        np.testing.assert_allclose(_x_table(6, 2000, False)[0, 0], _table(6, 2000))
        self.assertEqual(decide((2,) * 4, 0, 500), Decision((0, 1, 2, 3), 400, True))

    def test_every_six_die_hand_scores_legally(self):
        for hand in combinations_with_replacement(range(1, 7), 6):
            plan = decide_x(hand, 200, 1000, final_phase=True)
            if plan is None:
                self.assertIsNone(decide(hand))
                continue
            take = tuple(hand[i] for i in plan.indices)
            self.assertGreater(score(take), 0)
            self.assertEqual(plan.points, score(take) + 100 * x_qualifies(take))
            if 200 + plan.points >= 1000:
                self.assertFalse(plan.reroll)
