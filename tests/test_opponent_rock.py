"""A seven-row rival with 摹造星声 over the bright book background."""

import unittest
from itertools import chain, repeat
from unittest.mock import patch

import opponent
from vision import template

if __package__:
    from .test_opponent_reader import _crop, _normalized, _page
else:
    from test_opponent_reader import _crop, _normalized, _page


SIZES = ((2560, 1440), (1920, 1080), (1600, 900), (1366, 768), (1280, 720))
TOP = (
    ("深岩徽记", 1),
    ("摹造星声", 1),
    ("星痕方块", 1),
    ("翠蓝方块", 1),
    ("烟色方块", 2),
)
BOTTOM = TOP[2:] + (("铅灰方块", 1), ("深紫方块", 1))


def top():
    return _page("rock_top")  # rivalfix/initial


def bottom():
    return _page("rock_bottom")  # rock_check1/010


def info():
    frame = top()
    frame[200:1290, 905:1105] = _crop("rock_info")  # rock_check1/004
    part = template("opponent_badge_info")
    h, w = part.shape
    frame[473 : 473 + h, 930 : 930 + w] = part[..., None]
    return frame


class RockOpponentTests(unittest.TestCase):
    def test_low_contrast_curio_and_three_row_overlap(self):
        self.assertEqual(opponent.thumb(top()), (604, 1145))
        self.assertEqual(opponent.thumb(bottom()), (744, 1284))
        expected = {
            "badge": "深岩徽记",
            "curios": ["摹造星声"],
            "dice": "星痕方块 翠蓝方块 烟色方块 烟色方块 铅灰方块 深紫方块".split(),
        }
        for size in SIZES:
            with self.subTest(size=size):
                first = opponent.read_rows(_normalized(top(), size))
                last = opponent.read_rows(_normalized(bottom(), size), bottom=True)
                self.assertEqual(first, TOP)
                self.assertEqual(last, BOTTOM)
                self.assertEqual(opponent.merge_rows(first, last), expected)

    def test_rock_badge_popup(self):
        for size in SIZES:
            with self.subTest(size=size):
                frame = _normalized(info(), size)
                self.assertEqual(opponent.read_badge_info(frame), ("深岩徽记", 1))

    def test_same_curio_after_reopening_the_list(self):
        frame = top()
        frame[755:813, 275:590] = _crop("rock_curio")  # rock_check1/003
        for size in SIZES:
            with self.subTest(size=size):
                changed = _normalized(frame, size)
                self.assertEqual(opponent.row_name(changed, 784), "摹造星声")

    def test_other_curio_on_the_same_background(self):
        frame = top()
        frame[755:813, 275:590] = _page("top")[755:813, 275:590]
        for size in SIZES:
            with self.subTest(size=size):
                changed = _normalized(frame, size)
                self.assertEqual(opponent.row_name(changed, 784), "晶体阵列")

    def test_unrelated_caption(self):
        frame = top()
        for key in ("opponent_badge_info", "opponent_loadout"):
            with self.subTest(key=key):
                caption = template(key)
                h, w = caption.shape
                y = 784 - h // 2
                frame[755:813, 275:590] = 0
                frame[y : y + h, 290 : 290 + w] = caption[..., None]
                self.assertIsNone(opponent.row_name(frame, 784))

    def test_matching_suffix_with_missing_or_different_first_character(self):
        frame = top()
        for label, first in (
            ("造星声", 0),
            ("晶造星声", _page("top")[755:813, 295:330]),
        ):
            frame[755:813, 295:330] = first
            for size in SIZES:
                with self.subTest(label=label, size=size):
                    self.assertIsNone(opponent.row_name(_normalized(frame, size), 784))

    def test_uncertain_or_conflicting_ocr_cannot_confirm_a_curio(self):
        weak = ("摹造星声", 0.84)
        confirmed = ("摹造星声", 0.97)
        different = ("晶体阵列", 0.98)
        missing = ("", 0.0)
        for raw, processed in (
            ([("募造星声", 0.85)] * 4, [confirmed] * 4),
            ([weak] * 4, [confirmed, missing, missing, missing]),
            ([weak] * 4, [confirmed, different, confirmed, confirmed]),
            ([weak] * 4, [confirmed, confirmed, missing, missing, different]),
            ([weak] * 4, [different] * 4),
        ):
            with (
                self.subTest(raw=raw, processed=processed),
                patch.object(
                    opponent, "line", side_effect=chain(raw, processed, repeat(missing))
                ),
            ):
                self.assertIsNone(opponent.row_name(top(), 784))
