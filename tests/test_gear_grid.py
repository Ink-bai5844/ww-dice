import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from gear_grid import equipped, grid
from vision import similarity


def fixture(filename, x=112, y=280, frame=None):
    """Restore only the cropped inventory panel, never a full game capture."""
    if frame is None:
        frame = np.zeros((1440, 2560, 3), np.uint8)
    path = Path(__file__).parent / "gear" / (filename + ".png")
    crop = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), 1)
    h, w = crop.shape[:2]
    frame[y : y + h, x : x + w] = crop
    return frame


class GridTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((1440, 2560, 3), np.uint8)

    def test_empty(self):
        self.assertEqual([], grid(self.frame))
        self.assertFalse(equipped(self.frame, -1))
        self.assertFalse(equipped(self.frame, 16))

    def test_hover_plus_and_minus(self):
        im = self.frame
        im[320:470, 118:121] = 238
        self.assertFalse(equipped(im, 0))  # highlight alone
        im[307:314, 258:282] = 244
        self.assertTrue(equipped(im, 0))
        self.assertFalse(equipped(im, 1))
        im[294:327, 258:282] = 215
        self.assertFalse(equipped(im, 0))  # solid 'new' badge

    def test_unknown_and_partial_labels(self):
        for x in (202, 377, 552, 727):
            self.frame[446:453, x - 70 : x + 70] = 147
            self.frame[466:477, x - 20 : x + 20] = 230
        labels = [
            ("铸铁方块...", 0.98),
            ("乌木方块", 0.64),
            ("机兵模型", 0.99),
            ("翠蓝方块", 0.998),
        ]
        with patch("gear_grid.line", side_effect=labels):
            cards = grid(self.frame)
        self.assertEqual([None, None, None, "翠蓝方块"], [c.name for c in cards])
        self.assertEqual((3, 727, 397), (cards[3].index, cards[3].x, cards[3].y))

    def test_card_names_and_states_after_resizing(self):
        for kind, names, active in (
            (
                "dice",
                ["翠蓝方块"]
                + ["苍白方块"] * 5
                + ["靛青方块", "乌木方块", None, None, "深黄方块", "苍白方块"],
                6,
            ),
            ("curios", ["机兵模型", "仿制长剑", "气泡陷阱"], 1),
        ):
            original = fixture(kind)
            for size in ((2560, 1440), (1920, 1080), (1280, 720)):
                with self.subTest(kind=kind, size=size):
                    im = cv2.resize(cv2.resize(original, size), (2560, 1440))
                    cards = grid(im, kind)
                    self.assertEqual(names, [c.name for c in cards])
                    self.assertEqual(list(range(len(names))), [c.index for c in cards])
                    self.assertEqual(
                        list(range(active)), [c.index for c in cards if c.equipped]
                    )

    def test_hover_rim_and_dimmed_minus(self):
        # Hovering over a loose die lights up the frame without equipping it.
        im = fixture("dice")
        self.assertFalse(equipped(im, 9))
        self.assertFalse(equipped(im, 10))  # 'new' marker
        # The pointer can dim a real minus. The click guard can still see it.
        fixture("hover_minus", 290, 500, im)
        self.assertGreater(similarity(im, "gear_minus", 426, 511, 12), 0.80)

    def test_swapped_duplicate_keeps_its_own_state(self):
        im = fixture("swap", 290, 500, fixture("dice"))
        cards = grid(im)
        self.assertEqual([0, 1, 2, 3, 4, 6], [c.index for c in cards if c.equipped])
        self.assertEqual(
            [1, 2, 3, 4, 5, 11], [c.index for c in cards if c.name == "苍白方块"]
        )
        self.assertEqual("靛青方块", cards[6].name)

    def test_empty_cell_does_not_renumber_the_rest(self):
        im = fixture("curios")
        im[280:500, 290:464] = 0
        self.assertEqual(
            [(0, "机兵模型"), (2, "气泡陷阱")],
            [(c.index, c.name) for c in grid(im, "curios")],
        )
