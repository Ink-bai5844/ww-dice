"""Offline tests for short inventory captions and their hover states."""

import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from gear_grid import Card, grid

NAMES = (
    "旧闹钟 机兵模型 仿制长剑 单车模型 赤红钥匙 晶体阵列 "
    "便携炊具 噩梦泳圈 自律机兵 烹饪声骸 气泡陷阱 摹造星声"
).split()


def page(hover_last=False):
    # Only 12 captions and a second view of the final caption are stored.
    data = (Path(__file__).parent / "gear" / "curio_labels.png").read_bytes()
    strips = np.vsplit(cv2.imdecode(np.frombuffer(data, np.uint8), 1), 13)
    frame = np.zeros((1440, 2560, 3), np.uint8)
    for i in range(12):
        row, col = divmod(i, 4)
        x, y = 202 + 175 * col, 397 + 218 * row
        strip = strips[12] if hover_last and i == 11 else strips[i]
        frame[y + 46 : y + 101, x - 83 : x + 83] = strip
    return frame


def sixth_slot(index=1):
    # Move a known first-row test card to index 5 without changing its state.
    data = (Path(__file__).parent / "gear" / "curios.png").read_bytes()
    panel = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    left = 90 + 175 * index
    frame = np.zeros((1440, 2560, 3), np.uint8)
    frame[505:725, 290:464] = panel[7:227, left - 87 : left + 87]
    return frame


class CurioLabels(unittest.TestCase):
    def test_complete_static_inventory(self):
        frame = page()
        for size in ((2560, 1440), (1920, 1080), (1600, 900), (1366, 768)):
            with self.subTest(size=size):
                im = cv2.resize(cv2.resize(frame, size), (2560, 1440))
                cards = grid(im, "curios")
                self.assertEqual([c.index for c in cards], list(range(12)))
                self.assertEqual([c.name for c in cards], NAMES)

    def test_720p_requires_hover_instead_of_correcting_an_ambiguous_glyph(self):
        for hover in (False, True):
            with self.subTest(hover=hover):
                im = cv2.resize(cv2.resize(page(hover), (1280, 720)), (2560, 1440))
                cards = grid(im, "curios")
                self.assertEqual([c.index for c in cards], list(range(12)))
                self.assertEqual([c.name for c in cards[:11]], NAMES[:11])
                self.assertEqual(cards[11].name, "摹造星声" if hover else None)

    def test_background_mark_does_not_become_part_of_the_name(self):
        for index, expected in enumerate(("机兵模型", "仿制长剑", "气泡陷阱")):
            frame = sixth_slot(index)
            # Simulate a bright background mark in the label's unused margin.
            frame[676:701, 312:330] = (84, 168, 195)
            for size in ((2560, 1440), (1920, 1080), (1600, 900), (1280, 720)):
                with self.subTest(index=index, size=size):
                    im = cv2.resize(cv2.resize(frame, size), (2560, 1440))
                    self.assertEqual(
                        grid(im, "curios"), [Card(377, 615, expected, index == 0, 5)]
                    )

    def test_low_first_score_needs_two_confident_reads(self):
        first = ("仿制长剑", 0.76)
        correct = ("仿制长剑", 0.99)
        for check, expected in (
            (correct, "仿制长剑"),
            (("仿制长剑", 0.83), None),
            (("机兵模型", 0.98), None),
        ):
            with (
                self.subTest(check=check),
                patch("gear_grid.line", side_effect=[first, correct, check]),
            ):
                self.assertEqual(grid(sixth_slot(), "curios")[0].name, expected)

    def test_conflicts_incomplete_names_and_wrong_kind_stay_unknown(self):
        for first, retry in (
            ("气泡陷阱", "仿制长剑"),
            ("仿制长…", "仿制长剑"),
            ("仿制长...", "仿制长剑"),
            ("", "旧闹钟"),  # Three characters cannot explain four visible glyphs.
            ("", "翠蓝方块"),
            ("", "仿制长枪"),
        ):
            with (
                self.subTest(first=first, retry=retry),
                patch(
                    "gear_grid.line", side_effect=[(first, 0.8)] + [(retry, 0.99)] * 2
                ),
            ):
                self.assertIsNone(grid(sixth_slot(), "curios")[0].name)
