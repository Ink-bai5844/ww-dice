"""Offline checks for 丰饶·IX, including the earlier 丰饶·V with the same icon."""

from itertools import combinations_with_replacement
from pathlib import Path
import unittest

import cv2
import numpy as np

from dice import Die
from player import Board, Player, observe
from strategy import decide
from vision import ABUNDANCE_IX, ABUNDANCE_V, BANK, BURN_I, REROLL, ROLL, START


def image(path):
    raw = (Path(__file__).resolve().parents[1] / path).read_bytes()
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


def row(values, selected=False, points=0):
    dice = tuple(Die(v, i, 656, selected, False) for i, v in enumerate(values))
    return Board("pick", dice, 2000, points)


def first_roll():
    p = Player()
    p.clicked(ABUNDANCE_IX, Board(ABUNDANCE_IX))
    p.clicked(ROLL, Board(ROLL))
    return p


class Abundance(unittest.TestCase):
    def test_popup_and_earlier_level(self):
        ix = image("tests/frames/abundance_ix.png")
        self.assertEqual(observe(ix).phase, ABUNDANCE_IX)
        # The old capture contains only the center. Reuse the shared title and footer.
        v = ix.copy()
        v[557:1100, 810:1750] = image("evidence/rules/detail.jpg")
        for popup, target in [(v, ABUNDANCE_V), (ix, ABUNDANCE_IX)]:
            for n in (160, 120, 80):
                small = cv2.resize(popup, (16 * n, 9 * n), interpolation=cv2.INTER_AREA)
                self.assertEqual(observe(cv2.resize(small, (2560, 1440))).phase, target)
        v[839:910, 1140:1420] = ix[839:910, 1140:1420]
        self.assertIsNone(observe(v).phase)

    def test_incomplete_rule_does_not_click(self):
        raw = image("tests/frames/abundance_ix.png")
        for x, y, w, h in (
            (1153, 41, 250, 78),
            (1165, 841, 233, 67),
            (1148, 916, 260, 56),
            (563, 1010, 408, 52),
            (985, 1010, 274, 52),
            (1365, 1010, 233, 52),
            (1150, 1310, 260, 44),
        ):
            f = raw.copy()
            f[y : y + h, x : x + w] = 0
            self.assertIsNone(Player().action(observe(f)))

    def test_initial_and_converted_rows(self):
        p = first_roll()
        # 1 is already worth points, but a non-1/5 must still change.
        self.assertIsNone(p.action(row((1, 2, 2, 3, 4, 6))))
        self.assertIsNone(p.plan)
        converted = row((2, 3, 3, 4, 5, 6))
        self.assertIsNotNone(p.action(converted))
        self.assertEqual(p.hand, converted.values)
        self.assertEqual(p.plan.points, 750)
        self.assertEqual(p.plan.indices, (0, 1, 3, 4, 5))

    def test_every_possible_first_roll(self):
        # Any eligible die might be chosen. No assumption on the tie-breaking rule.
        results = set()
        for hand in combinations_with_replacement(range(1, 7), 6):
            eligible = set(hand) - {1, 5}
            if not eligible:
                results.add(hand)
            for value in eligible:
                changed = list(hand)
                changed[changed.index(value)] = 5
                results.add(tuple(sorted(changed)))
        self.assertEqual(len(results), 253)
        for values in results:
            p = first_roll()
            self.assertIsNotNone(p.action(row(values)), values)
            self.assertEqual(p.plan, decide(values, enemy_hp=2000), values)

    def test_combo_is_not_a_new_turn(self):
        p = first_roll()
        clear = row((1, 2, 3, 4, 5, 5), True, 550)
        self.assertEqual(p.action(clear), REROLL)
        p.clicked(REROLL, clear)
        no_five = row((1, 2, 2, 3, 4, 6), points=550)
        self.assertIsNotNone(p.action(no_five))
        self.assertEqual(p.plan.points, 100)
        p.clicked(BANK, no_five)
        p.clicked(ROLL, Board(ROLL))
        self.assertIsNone(p.action(no_five))
        self.assertIsNotNone(p.action(row((1,) * 6)))

    def test_rules_are_scoped_to_challenge(self):
        p = Player()
        for effect, total, damage in (
            (BURN_I, 6, 500),
            (ABUNDANCE_V, 7, 0),
            (ABUNDANCE_IX, 6, 0),
        ):
            p.clicked(effect, Board(effect))
            p.clicked(ROLL, Board(ROLL))
            self.assertEqual((p.total, p.bust_damage), (total, damage))
            self.assertEqual(p.awaiting_conversion, effect == ABUNDANCE_IX)
        p.clicked(START, Board(START))
        self.assertIsNone(p.effect)
        self.assertFalse(p.awaiting_conversion)
