"""Check 赝作星声 on both the dark and bright areas of a real rival list."""

import unittest
from itertools import chain, repeat
from unittest.mock import patch

import numpy as np

import opponent
from vision import template

if __package__:
    from .test_opponent_reader import HEADERS, _crop, _normalized
else:
    from test_opponent_reader import HEADERS, _crop, _normalized


SIZES = ((2560, 1440), (1920, 1080), (1600, 900), (1366, 768), (1280, 720))
TOP = (
    ("共舞徽记", 1),
    ("单车模型", 1),
    ("赝作星声", 1),
    ("星痕方块", 1),
    ("紫晶方块·一", 2),
)
BOTTOM = TOP[2:] + (("紫晶方块·二", 2), ("深紫方块", 1))


def _panel(name):
    frame = np.zeros((1440, 2560, 3), np.uint8)
    for key, x, y in (*HEADERS, ("gear_close", 2378, 51)):
        part = template(key)
        h, w = part.shape
        frame[y : y + h, x : x + w] = part[..., None]
    frame[585:1300, 140:930] = _crop(name)
    return frame


class RivalStarTests(unittest.TestCase):
    def test_three_overlapping_rows_and_two_numbered_variants(self):
        top, bottom = _panel("star"), _panel("star_bottom")
        expected = {
            "badge": "共舞徽记",
            "curios": ["单车模型", "赝作星声"],
            "dice": [
                "星痕方块",
                "紫晶方块·一",
                "紫晶方块·一",
                "紫晶方块·二",
                "紫晶方块·二",
                "深紫方块",
            ],
        }
        for size in SIZES:
            with self.subTest(size=size):
                lower = _normalized(bottom, size)
                self.assertEqual(opponent.thumb(lower), (744, 1284))
                self.assertIn(opponent.row_centers(lower, bottom=True)[0], (737, 738))
                first = opponent.read_rows(_normalized(top, size))
                last = opponent.read_rows(lower, bottom=True)
                self.assertEqual(first, TOP)
                self.assertEqual(last, BOTTOM)
                self.assertEqual(opponent.merge_rows(first, last), expected)

    def test_missing_first_character_on_bright_book(self):
        frame = _panel("star_bottom")
        frame[709:767, 298:330] = frame[709:767, 290:291]
        for size in SIZES:
            with self.subTest(size=size):
                lower = _normalized(frame, size)
                y = opponent.row_centers(lower, bottom=True)[0]
                self.assertIsNone(opponent.row_name(lower, y))

    def test_conflicting_high_confidence_curio(self):
        # A fourth crop identifying the other 星声 curio must veto an
        # otherwise strong consensus, even with all four glyphs visible.
        for fixture, y in (("star", 913), ("star_bottom", 737)):
            frame = _panel(fixture)
            for text in ("作星声", "赝作星声"):
                reads = [(text, 0.98)] * 3 + [("摹造星声", 0.99)]
                with (
                    self.subTest(fixture=fixture, text=text),
                    patch.object(
                        opponent, "line", side_effect=chain(reads, repeat((text, 0.98)))
                    ),
                ):
                    self.assertIsNone(opponent.row_name(frame, y))

    def test_icon_and_partial_name_cannot_confirm_curio(self):
        # Keep the star icon and all unaffected glyphs intact. 星声 alone
        # is also the suffix of a different curio, 摹造星声.
        for label, left, right in (
            ("作星声", 298, 330),
            ("赝 星声", 330, 362),
            ("赝作 声", 362, 393),
            ("星声", 298, 362),
        ):
            frame = _panel("star")
            frame[884:942, left:right] = frame[884:942, 290:291]
            for size in SIZES:
                with self.subTest(label=label, size=size):
                    self.assertIsNone(opponent.row_name(_normalized(frame, size), 913))

    def test_wrong_first_character_with_intact_suffix(self):
        frame = _panel("star")
        # Replace 赝 with 紫 from the fifth row of the same panel.
        frame[884:942, 298:330] = frame[1142:1200, 298:330]
        for size in SIZES:
            with self.subTest(size=size):
                self.assertIsNone(opponent.row_name(_normalized(frame, size), 913))
