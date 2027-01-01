"""Replay a real inventory scroll without counting overlapping rows twice."""

import unittest

import cv2
import numpy as np

from gear_grid import grid
from gear_scroll import travel

if __package__:
    from .test_blocked_grid import SIZES
    from .test_gear_grid import fixture
else:
    from test_blocked_grid import SIZES
    from test_gear_grid import fixture


def top():
    return fixture("scroll_top", 110, 280)  # reorder_probe/001


def bottom():
    return fixture("scroll_down", 110, 280)  # reorder_probe/017


def _normalized(frame, size):
    return cv2.resize(cv2.resize(frame, size), (2560, 1440))


class ScrollGridTests(unittest.TestCase):
    def test_travel_in_both_directions(self):
        first, last = top(), bottom()
        for size in SIZES:
            with self.subTest(size=size):
                before = _normalized(first, size)
                after = _normalized(last, size)
                self.assertAlmostEqual(travel(before, after), 384, delta=1)
                self.assertAlmostEqual(travel(after, before, down=False), 384, delta=1)
                self.assertEqual(travel(after, after), 0)
                self.assertIsNone(travel(after, before))

    def test_tail_keeps_global_indices_and_every_duplicate(self):
        first, last = top(), bottom()
        for size in SIZES:
            with self.subTest(size=size):
                upper = grid(_normalized(first, size))
                tail = grid(_normalized(last, size), "dice", offset=384, start=16)
                self.assertEqual([c.index for c in tail], list(range(16, 24)))
                self.assertEqual([c.index for c in upper + tail], list(range(24)))
                self.assertEqual(upper[-1].name, "暗绿方块")
                self.assertEqual(
                    [c.name for c in tail], ["暗绿方块", "深紫方块"] + ["苍白方块"] * 6
                )
                # The hover rim on 深紫方块 does not mean it is equipped.
                self.assertFalse(any(c.equipped or c.blocked for c in tail))

    def test_repeated_rows_and_single_visible_column_are_ambiguous(self):
        first, last = top(), bottom()
        repeated = np.zeros_like(first)
        repeated[290:1195, 123:808] = np.tile(first[730:948, 123:808], (5, 1, 1))[:905]
        self.assertIsNone(travel(repeated, repeated))
        first[:, 290:] = 0
        last[:, 290:] = 0
        self.assertIsNone(travel(first, last))
