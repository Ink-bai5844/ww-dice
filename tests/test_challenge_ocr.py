import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from assistant_data import EFFECTS
from challenge_ocr import read_preview


def fixture(name):
    data = (Path(__file__).parent / "frames" / name).read_bytes()
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


class PreviewTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((1440, 2560, 3), np.uint8)
        # The only stored part of the positive screenshot is the rule caption.
        self.strip = self.frame[114:153, 1780:2010]
        self.strip[:] = fixture("preview_ix.png")

    def test_real_label(self):
        for size in [(2560, 1440), (1920, 1080), (1280, 720)]:
            with self.subTest(size=size):
                image = cv2.resize(cv2.resize(self.frame, size), (2560, 1440))
                self.assertEqual("丰饶·IX", read_preview(image))

    def test_no_effect(self):
        self.assertIsNone(read_preview(fixture("001.png")))
        self.assertIsNone(read_preview(self.strip))

    def test_damaged_or_uncertain(self):
        with patch("challenge_ocr.line", return_value=("丰饶", 0.65)):
            self.assertIsNone(read_preview(self.frame))
        self.strip[:, 124:132] = 0  # missing first I in IX
        self.assertIsNone(read_preview(self.frame))
        self.strip[:, 101:115] = 0  # missing separator
        self.assertIsNone(read_preview(self.frame))

    def _simulate_stems(self, *positions):
        # Simulated preview, not a screenshot of II. Reuse the narrow I from
        # preview_ix. The centred I in preview_order_i is 31 px beyond the dot.
        # The popup's II pitch (16 px at 38 px tall) scales to ~10 px here.
        stroke = fixture("preview_ix.png")[:, 126:131]
        self.strip[:, 118:] = 0
        for x in positions:
            self.strip[:, x : x + 5] = stroke

    def test_simulated_centered_two(self):
        self._simulate_stems(133, 143)
        for width in (2560, 1920, 1600, 1366, 1280):
            with self.subTest(width=width):
                scaled = cv2.resize(self.frame, (width, round(width * 9 / 16)))
                image = cv2.resize(scaled, (2560, 1440))
                self.assertEqual(read_preview(image), "丰饶·II")
                with patch("challenge_ocr.line", return_value=("衡平", 0.99)):
                    self.assertEqual(read_preview(image), "衡平·II")
        for family, confidence in (("衡平", 0.70), ("律令", 0.99)):
            with patch("challenge_ocr.line", return_value=(family, confidence)):
                self.assertIsNone(read_preview(self.frame))

    def test_simulated_two_requires_intact_strokes_at_both_thresholds(self):
        for x in (133, 143):
            for top, bottom, color in ((0, 39, 0), (15, 22, 0), (8, 32, 160)):
                with self.subTest(x=x, top=top, color=color):
                    self._simulate_stems(133, 143)
                    self.strip[top:bottom, x : x + 5] = color
                    self.assertIsNone(read_preview(self.frame))

    def test_simulated_three_missing_a_stroke_is_not_two(self):
        for positions in ((128, 138), (128, 148), (138, 148)):
            with self.subTest(positions=positions):
                self._simulate_stems(*positions)
                self.assertIsNone(read_preview(self.frame))

    def test_catalog_levels_with_generated_glyphs(self):
        # Exercise the actual Roman segmentation with an isolated family OCR stub.
        for name in [*EFFECTS, "焚燃·IX"]:
            family, level = name.split("·")
            self.strip[:, 118:] = 0
            x = 126
            for ch in level:
                if ch == "I":
                    self.strip[8:31, x : x + 4] = 239
                    x += 8
                    continue
                for start in (1, 19):
                    end = 10 if ch == "V" else 20 - start
                    cv2.line(self.strip, (x + start, 9), (x + end, 30), (239,) * 3, 3)
                x += 26
            with (
                self.subTest(name=name),
                patch("challenge_ocr.line", return_value=(family, 0.99)),
            ):
                self.assertEqual(
                    name if name in EFFECTS else None, read_preview(self.frame)
                )
