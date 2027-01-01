"""Offline checks for the 500 HP bust cost in 焚燃·I."""

import unittest

import numpy as np

from strategy import Decision, _table, decide


class BurnStrategyTests(unittest.TestCase):
    def test_zero_cost_and_mode_switch(self):
        hand = (1, 2, 3, 4)
        basic = Decision((0,), 100, True)
        self.assertEqual(decide(hand, 0, 2000), basic)
        self.assertEqual(decide(hand, 0, 2000, bust_damage=500), Decision((0,), 100, False))
        self.assertEqual(decide(hand, 0, 2000, bust_damage=0), basic)
        np.testing.assert_array_equal(_table(6, 2000, 0), _table(6, 2000))

    def test_bust_is_negative_and_erases_the_bank(self):
        # At 50 bank both successful faces kill. Four failures pay -500 each.
        ev = _table(6, 100, bust_damage=500)
        self.assertAlmostEqual(ev[1, 1], (2 * 100 - 4 * 500) / 6)
        # Two dice: 12 lethal rolls, 8 lone fives, 16 busts. Continuing
        # after a lone five has negative expectation, so bank the 50.
        self.assertAlmostEqual(ev[2, 0], (12 * 100 + 8 * 50 - 16 * 500) / 36)
        self.assertIsNone(decide((2, 4, 6), bust_damage=500))

    def test_optimal_selection_changes(self):
        hand = (1, 5, 2, 4, 6)
        self.assertEqual(decide(hand, 150, 2000), Decision((0,), 100, True))
        self.assertEqual(
            decide(hand, 150, 2000, bust_damage=500), Decision((0, 1), 150, False)
        )

    def test_hot_dice_restore_full_pool(self):
        ev = _table(6, 2000, bust_damage=500)
        # Both successes clear the last die. Their continuation values use
        # all six dice at the new bank. Each bust incurs the penalty once.
        self.assertAlmostEqual(ev[1, 0], (ev[6, 1] + ev[6, 2] - 4 * 500) / 6)
        self.assertTrue(decide((5,), 0, 2000, total_dice=6, bust_damage=500).reroll)
        self.assertFalse(decide((5,), 0, 2000, total_dice=2, bust_damage=500).reroll)

    def test_lethal_overrides_hot_dice(self):
        self.assertEqual(decide((5,), 950, 1000, bust_damage=500), Decision((0,), 50, False))
