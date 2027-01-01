"""律令·III: limit the current pick and every future pick, never the dice pool."""

from itertools import combinations, combinations_with_replacement
import unittest

from strategy import Decision, _rolls, decide, score


class OrderBasicTests(unittest.TestCase):
    def test_late_dice_still_selectable_and_lethal_banks(self):
        plan = decide((2, 2, 4, 4, 4, 4), enemy_hp=800, max_pick=4)
        self.assertEqual(plan, Decision((2, 3, 4, 5), 800, False))
        self.assertEqual(
            decide((1,) * 6, enemy_hp=2000, max_pick=4),
            Decision((0, 1, 2, 3), 2000, False),
        )

    def test_no_large_groups_or_cache_leak_to_normal_rules(self):
        hand = (2, 2, 3, 3, 4, 4)
        standard = decide(hand)
        self.assertEqual(standard.points, 1000)
        self.assertIsNone(decide(hand, max_pick=4))
        self.assertEqual(decide(hand), standard)
        for run in ((1, 2, 3, 4, 5), (1, 2, 3, 4, 5, 6)):
            self.assertLessEqual(decide(run, max_pick=4).points, 150)
            self.assertEqual(decide(run).points, score(run))

    def test_only_future_rolls_can_change_this_choice(self):
        # One legal single now. The restriction first matters after a hot roll.
        hand = (1, 2)
        self.assertTrue(decide(hand, 150, 2000).reroll)
        self.assertFalse(decide(hand, 150, 2000, max_pick=4).reroll)
        self.assertTrue(decide(hand, 150, 2000).reroll)
        _, payouts = _rolls(6, max_pick=4)
        self.assertEqual(payouts.shape[1], 6)
        self.assertFalse(payouts[:, :2].any())  # Cannot leave zero or one.
        self.assertTrue(payouts[:, 2].any())

    def test_clearing_last_die_restores_the_actual_pool(self):
        self.assertTrue(decide((5,), 1000, 2000, 6, max_pick=4).reroll)
        self.assertFalse(decide((5,), 1000, 2000, 4, max_pick=4).reroll)

    def test_every_six_die_hand_uses_a_legal_subset_or_has_none(self):
        for hand in combinations_with_replacement(range(1, 7), 6):
            plan = decide(hand, enemy_hp=2000, max_pick=4)
            if plan is None:
                self.assertFalse(
                    any(
                        score(take)
                        for n in range(1, 5)
                        for take in combinations(hand, n)
                    ),
                    hand,
                )
                continue
            self.assertTrue(1 <= len(plan.indices) <= 4, hand)
            self.assertEqual(len(set(plan.indices)), len(plan.indices), hand)
            self.assertGreater(plan.points, 0, hand)
            self.assertEqual(plan.points, score(hand[i] for i in plan.indices), hand)
