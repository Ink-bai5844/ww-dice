"""Independent ordered-roll checks for one-step effect forecasts."""

from collections import Counter
from itertools import combinations, product
import unittest

from badge_strategy import DANCE, ECHO, ROCK, score_badge
from effect_forecast import Forecast, forecast
from effect_score import evaluate


DEFAULT = "命运徽记"


class EffectForecastTests(unittest.TestCase):
    def test_single_die_and_zero_point_combo(self):
        regular = forecast(1, DEFAULT, 1, "")
        gains = ((50, 1 / 6), (100, 1 / 6))
        self.assertEqual(regular, Forecast(4 / 6, 25, 2 / 6, 1 / 6, 1, 3, gains))
        self.assertEqual(
            forecast(1, DEFAULT, 1, "丰饶·IV"),
            Forecast(2 / 6, 25, 4 / 6, 1 / 6, 1, 3.5, ((0, 2 / 6), *gains)),
        )
        # A free 2 or 6 applies only to the last die, never a sub-hand.
        pair = forecast(2, DEFAULT, 1, "")
        self.assertEqual(forecast(2, DEFAULT, 1, "丰饶·IV"), pair)
        self.assertEqual(forecast(2, DEFAULT, 1, "丰饶·VII").combo, 4 / 36)
        self.assertEqual(forecast(1, DEFAULT, 1, "丰饶·VII"), regular)

    def test_minimum_two_and_maximum_four(self):
        single = forecast(1, ECHO, 3, "倾覆·I")
        self.assertEqual(single, Forecast(1, 0, 0, 1 / 6, 0, 0))
        pair = forecast(2, DEFAULT, 1, "倾覆·I")
        gains = ((100, 1 / 36), (150, 2 / 36), (200, 1 / 36))
        self.assertEqual(pair, Forecast(32 / 36, 600 / 36, 4 / 36, 2 / 6, 2, 6, gains))
        full = forecast(6, ECHO, 2, "律令·III")
        self.assertEqual(full.combo, 0)
        self.assertLessEqual(full.mean_pick, 4)
        self.assertLess(full.gain, forecast(6, ECHO, 2, "").gain)

    def test_conversion_stage_and_first_bonus(self):
        self.assertEqual(
            forecast(1, DEFAULT, 1, "衡平·VI"),
            Forecast(5 / 6, 100 / 6, 1 / 6, 1 / 6, 1, 1, ((100, 1 / 6),)),
        )
        self.assertEqual(forecast(1, DEFAULT, 1, "衡平·I").gain, 50)
        self.assertEqual(forecast(1, DEFAULT, 1, "衡平·X").gain, 25)
        for stage in (1, 2):
            self.assertEqual(forecast(1, DEFAULT, 1, "衡平·X", stage).gain, 20)
        base = forecast(2, ECHO, 1, "丰饶·I").gain
        self.assertAlmostEqual(
            forecast(2, ECHO, 1, "丰饶·I", bonus=True).gain, base + 200 / 6
        )
        self.assertEqual(forecast(2, ECHO, 1, "丰饶·I").gain, base)
        self.assertEqual(forecast(2, ECHO, 3, "倾覆·IV"), forecast(2, DEFAULT, 1, ""))

    def test_compare_all_ordered_three_die_rolls_and_all_subsets(self):
        for badge, rule in (
            (DANCE, "丰饶·II"),
            (ECHO, "丰饶·I"),
            (ROCK, "衡平·VI"),
            (ECHO, "衡平·XII"),
            (DEFAULT, "倾覆·I"),
        ):
            count = gain = combos = picks = faces = 0
            payouts = Counter()
            for hand in product(range(1, 7), repeat=3):
                if rule == "衡平·VI":
                    hand = tuple(6 if v == 5 else v for v in hand)
                options = []
                for n in range(2 if rule == "倾覆·I" else 1, 4):
                    for take in combinations(hand, n):
                        pts = evaluate(tuple(sorted(take)), badge, 2, rule, 2, True)
                        if pts:
                            options.append((pts, n, sum(take)))
                if options:
                    pts, size, val = max(options)
                    count += 1
                    payouts[pts] += 1
                    gain += pts
                    picks += size
                    faces += val
                    combos += score_badge(hand, badge, 2) > 0
            expected = Forecast(
                (216 - count) / 216,
                gain / 216,
                combos / 216,
                0.5,
                picks / count,
                faces / count,
                tuple((v, w / 216) for v, w in sorted(payouts.items())),
            )
            self.assertEqual(forecast(3, badge, 2, rule, 2, True), expected, rule)

    def test_payout_distribution_omits_only_busts(self):
        for badge in (DEFAULT, ECHO, ROCK, DANCE):
            for rule in ("焚燃·V", "丰饶·IV", "丰饶·III", "倾覆·I", "律令·IV"):
                for n in range(1, 9):
                    f = forecast(n, badge, 2, rule)
                    self.assertAlmostEqual(sum(p for _, p in f.payouts), 1 - f.bust)
                    self.assertAlmostEqual(sum(v * p for v, p in f.payouts), f.gain)

    def test_valid_pool_range_and_shared_unmodified_scoring(self):
        for n in (0, -1, 9, 2.5, True):
            with self.assertRaises(ValueError):
                forecast(n, ECHO, 2, "")
        seven = forecast(7, DEFAULT, 1, "丰饶·VII")
        eight = forecast(8, DEFAULT, 1, "丰饶·VII")
        self.assertGreater(eight.gain, seven.gain)
        self.assertEqual(eight.ones, 8 / 6)
        self.assertIs(eight, forecast(8, "灵药徽记", 3, "焚燃·V", 2, True))
        self.assertIs(eight, forecast(8, DEFAULT, 1, "衡平·XII", 1))
