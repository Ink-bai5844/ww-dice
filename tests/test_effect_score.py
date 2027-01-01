"""Offline checks for group-specific score modifiers and one-use bonuses."""

from itertools import combinations_with_replacement
import unittest

from badge_icons import DEFAULT
from badge_strategy import DANCE, ECHO, ROCK, score_badge
from effect_score import evaluate, triggers


class EffectScoreTests(unittest.TestCase):
    def test_first_matching_pair_kind_or_three_pairs(self):
        for badge, hand, expected in (
            (DEFAULT, (1, 1), False),
            (ECHO, (1, 1), True),
            (ECHO, (2, 2, 4, 4), True),
            (DEFAULT, (4, 4, 4), False),
            (ROCK, (4, 4, 4, 4), True),
            (DEFAULT, (2, 2, 3, 3, 4, 4), True),
            (DANCE, (2, 2, 3, 3, 4, 4), False),
            # The fourth 1 belongs to a straight in the legal partition.
            (DEFAULT, (1, 1, 1, 1, 2, 3, 4, 5), False),
        ):
            with self.subTest(hand=hand, badge=badge):
                base = score_badge(hand, badge, 2)
                self.assertEqual(triggers(hand, badge, 2, "丰饶·I"), expected)
                self.assertEqual(triggers(hand, badge, 2, "衡平·XII"), expected)
                self.assertEqual(evaluate(hand, badge, 2, "丰饶·I", None, False), base)
                self.assertEqual(
                    evaluate(hand, badge, 2, "丰饶·I", None, True),
                    base + (200 if expected else 0),
                )

    def test_straight_requires_complete_partition_and_pays_only_once(self):
        rule = "丰饶·II"
        two_runs = (2, 2, 3, 3, 4, 4)
        self.assertFalse(triggers(two_runs, DEFAULT, 2, rule))
        self.assertTrue(triggers(two_runs, DANCE, 2, rule))
        self.assertEqual(evaluate(two_runs, DANCE, 2, rule, None, True), 1440 + 200)
        self.assertEqual(evaluate(two_runs, DANCE, 2, rule, None, False), 1440)
        self.assertEqual(evaluate((1, 2, 3, 4, 5, 5), DEFAULT, 1, rule, 1, True), 750)
        self.assertFalse(triggers((2, 3, 4, 6), DANCE, 1, rule))
        self.assertEqual(evaluate((2, 3, 4, 6), DANCE, 1, rule, 1, True), 0)

    def test_reoptimize_instead_of_scaling_the_best_normal_total(self):
        rule = "衡平·I"
        # 111 scores more as three doubled singles than as a halved triple.
        self.assertEqual(evaluate((1, 1, 1), DEFAULT, 1, rule, None, False), 600)
        self.assertEqual(evaluate((1, 1, 1, 1), DEFAULT, 1, rule, None, False), 1000)
        self.assertEqual(evaluate((1, 1), ECHO, 3, rule, None, False), 400)
        self.assertEqual(evaluate((1, 1, 2, 2), ECHO, 2, rule, None, False), 450)
        # Dance scores 1 + 234 + 5 over the longer, halved run.
        self.assertEqual(evaluate((1, 2, 3, 4, 5), DANCE, 2, rule, None, False), 660)
        self.assertEqual(evaluate((1, 2, 2, 2, 5), ROCK, 1, rule, None, False), 550)

    def test_low_face_reduction_carries_over_without_counting_bank_bonus(self):
        rule = "衡平·X"
        for stage in (1, 2):
            with self.subTest(stage=stage):
                # Only the single 1 and 5 lose points, not the triple 2.
                self.assertEqual(
                    evaluate((1, 2, 2, 2, 5), DEFAULT, 1, rule, stage, False), 320
                )
                # A single group containing both faces is reduced just once.
                self.assertEqual(
                    evaluate((1, 2, 3, 4, 5), DEFAULT, 1, rule, stage, True), 400
                )
                self.assertEqual(
                    evaluate((1, 1, 2, 2), ECHO, 3, rule, stage, False), 468
                )
                self.assertEqual(
                    evaluate((1, 2, 3, 4, 5), ROCK, 2, rule, stage, False), 480
                )

    def test_even_group_boost_and_separate_damage_trigger(self):
        rule = "衡平·XII"
        hand = (1, 1, 2, 2)
        self.assertTrue(triggers(hand, ECHO, 3, rule))
        self.assertEqual(evaluate(hand, ECHO, 3, rule, 1, False), 545)
        # (350 + 100 * 1.1) * 1.1 + 50. No HP loss in this estimate.
        self.assertEqual(evaluate(hand, ECHO, 3, rule, 2, False), 556)
        self.assertEqual(evaluate((1, 2, 2, 2, 5), DEFAULT, 1, rule, 2, True), 370)
        self.assertEqual(evaluate((2, 3, 4), DANCE, 2, rule, 2, False), 792)
        self.assertFalse(triggers((2, 3, 4), DANCE, 2, rule))

    def test_no_bonus_for_invalid_or_incomplete_picks(self):
        for rule in ("丰饶·I", "丰饶·II", "衡平·I", "衡平·X", "衡平·XII"):
            for hand in ((), (0,), (7,), (2, 2, 3), (1,) * 9):
                with self.subTest(rule=rule, hand=hand):
                    self.assertFalse(triggers(hand, ECHO, 2, rule))
                    self.assertEqual(evaluate(hand, ECHO, 2, rule, 2, True), 0)

    def test_unknown_stage_and_other_rules_use_unchanged_scorer(self):
        for badge in (DEFAULT, ROCK, ECHO, DANCE, "灵药徽记"):
            for hand in combinations_with_replacement(range(1, 7), 6):
                base = score_badge(hand, badge, 2)
                for rule in ("衡平·X", "衡平·XII", "丰饶·X", "律令·III"):
                    self.assertEqual(evaluate(hand, badge, 2, rule, None, True), base)
        self.assertEqual(evaluate((1,) * 7, DEFAULT, 1, "衡平·X", 2, False), 560)
