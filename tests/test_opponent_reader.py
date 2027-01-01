"""Offline rival equipment checks using only the list strips and badge text."""

from pathlib import Path
import unittest

import cv2
import numpy as np

import opponent
from vision import template


HEADERS = (
    ("gear_panel", 65, 44),
    ("opponent_loadout", 154, 530),
    ("opponent_emblem", 2270, 222),
    ("opponent_curios", 2185, 622),
)
SIZES = ((2560, 1440), (1920, 1080), (1280, 720))
ROWS = (
    ("聚响徽记", 1),
    ("晶体阵列", 1),
    ("暗金方块", 1),
    ("黑曜方块", 2),
    ("烟色方块", 2),
    ("铅灰方块", 1),
)
TOP, BOTTOM = ROWS[:5], ROWS[1:]


def _crop(name):
    path = Path(__file__).parent / "gear" / f"opponent_{name}.png"
    return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)


def _page(name):
    frame = np.zeros((1440, 2560, 3), np.uint8)
    for key, x, y in (*HEADERS, ("gear_close", 2378, 51)):
        part = template(key)
        h, w = part.shape
        frame[y : y + h, x : x + w] = part[..., None]
    # Keep the scroll thumb, the clipped edge row and the real hover offset.
    frame[585:1300, 275:925] = _crop(name)
    return frame


def top():
    return _page("top")  # opponent_now/003


def bottom():
    return _page("bottom")  # opponent_scroll/003


def info():
    frame = bottom()
    frame[200:1290, 905:1105] = _crop("info")  # opponent_badge2/002
    part = template("opponent_badge_info")
    h, w = part.shape
    frame[473 : 473 + h, 930 : 930 + w] = part[..., None]
    return frame


def _normalized(frame, size):
    return cv2.resize(cv2.resize(frame, size), (2560, 1440))


class OpponentReaderTests(unittest.TestCase):
    def test_requires_every_header_and_normalized_size(self):
        self.assertTrue(opponent.opponent_page(top()))
        self.assertFalse(opponent.opponent_page(top()[:-1]))
        for key, x, y in HEADERS:
            with self.subTest(key=key):
                frame = top()
                h, w = template(key).shape
                frame[y : y + h, x : x + w] = 0
                self.assertFalse(opponent.opponent_page(frame))
                self.assertIsNone(opponent.read_rows(frame))

    def test_scroll_endpoints_and_popup_obstruction(self):
        self.assertEqual(opponent.thumb(top()), (604, 1240))
        self.assertEqual(opponent.thumb(bottom()), (637, 1273))
        self.assertIsNone(opponent.thumb(info()))
        self.assertTrue(opponent.closable_opponent(bottom()))
        self.assertFalse(opponent.closable_opponent(info()))
        self.assertIsNone(opponent.read_rows(top(), bottom=True))
        self.assertIsNone(opponent.read_rows(bottom()))

    def test_real_rows_with_hover_and_clipped_edge(self):
        expected = {
            "badge": "聚响徽记",
            "dice": "暗金方块 黑曜方块 黑曜方块 烟色方块 烟色方块 铅灰方块".split(),
            "curios": ["晶体阵列"],
        }
        for size in SIZES:
            with self.subTest(size=size):
                first = opponent.read_rows(_normalized(top(), size))
                last = opponent.read_rows(_normalized(bottom(), size), bottom=True)
                self.assertEqual(first, TOP)
                self.assertEqual(last, BOTTOM)
                self.assertEqual(opponent.merge_rows(first, last), expected)

    def test_missing_name_or_count_digit_cannot_be_skipped(self):
        for left, right in ((275, 590), (808, 838), (839, 872)):
            with self.subTest(left=left):
                frame = top()
                frame[1012:1072, left:right] = 0  # 黑曜方块 ×2
                self.assertIsNone(opponent.read_rows(frame))

    def test_badge_popup_requires_title_and_level(self):
        for size in SIZES:
            with self.subTest(size=size):
                frame = _normalized(info(), size)
                self.assertEqual(opponent.read_badge_info(frame), ("聚响徽记", 1))
        self.assertIsNone(opponent.read_badge_info(bottom()))
        for y, end in ((200, 270), (473, 505), (515, 560)):
            with self.subTest(y=y):
                frame = info()
                frame[y:end, 920:1190] = 0
                self.assertIsNone(opponent.read_badge_info(frame))


class MergeRowsTests(unittest.TestCase):
    def test_complete_single_page(self):
        self.assertEqual(
            opponent.merge_rows((ROWS[0], ("苍白方块", 6))),
            {"badge": "聚响徽记", "dice": ["苍白方块"] * 6, "curios": []},
        )

    def test_full_ten_rows_have_no_overlap(self):
        curios = ["晶体阵列", "旧闹钟", "仿制长剑"]
        dice = "暗金方块 黑曜方块 烟色方块 铅灰方块 苍白方块 深空方块".split()
        rows = tuple((item, 1) for item in ["聚响徽记", *curios, *dice])
        self.assertEqual(
            opponent.merge_rows(rows[:5], rows[5:]),
            {"badge": "聚响徽记", "dice": dice, "curios": curios},
        )

    def test_incomplete_or_inconsistent_scroll(self):
        for problem, tail in (
            ("five dice", ()),
            ("missing final die", BOTTOM[:-1]),
            ("skipped middle row", BOTTOM[:1] + BOTTOM[2:]),
            ("reordered overlap", BOTTOM[1::-1] + BOTTOM[2:]),
            ("different curio", (("机兵模型", 1),) + BOTTOM[1:]),
            ("different count", BOTTOM[:2] + (("黑曜方块", 1),) + BOTTOM[3:]),
        ):
            with self.subTest(problem=problem), self.assertRaises(ValueError):
                opponent.merge_rows(TOP, tail)

    def test_invalid_items_even_with_six_dice(self):
        dice = (("苍白方块", 6),)
        for rows in (
            dice,
            (("聚响徽记", 2),) + dice,
            (ROWS[0], ("未知方块", 6)),
            (ROWS[0], ("晶体阵列", 2)) + dice,
            (ROWS[0], ROWS[1], ROWS[1]) + dice,
            (ROWS[0], ("苍白方块", 7)),
            (ROWS[0], ("铅灰方块", 0)) + dice,
        ):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                opponent.merge_rows(rows)
