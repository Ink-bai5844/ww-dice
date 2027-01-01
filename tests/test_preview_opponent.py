"""Offline checks for the compact VIII on the opponent preview."""

import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from challenge_ocr import read_preview


class OpponentPreviewTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((1440, 2560, 3), np.uint8)
        self.label = self.frame[114:153, 1780:2010]
        path = Path(__file__).parent / "gear" / "preview_burn_viii.png"
        self.label[:] = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), 1)

    def test_real_burn_viii(self):
        for size in [(2560, 1440), (1920, 1080), (1600, 900), (1280, 720)]:
            with self.subTest(size=size):
                image = cv2.resize(cv2.resize(self.frame, size), (2560, 1440))
                self.assertEqual(read_preview(image), "焚燃·VIII")

    def test_centered_order_one(self):
        path = Path(__file__).parent / "gear" / "preview_order_i.png"
        original = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), 1)
        self.label[:] = original
        for size in [(2560, 1440), (1920, 1080), (1600, 900), (1366, 768), (1280, 720)]:
            with self.subTest(size=size):
                image = cv2.resize(cv2.resize(self.frame, size), (2560, 1440))
                self.assertEqual(read_preview(image), "律令·I")
        for x, end, top, bottom in [
            (136, 141, 14, 22),
            (105, 110, 0, 39),
            (136, 141, 0, 39),
        ]:
            self.label[:] = original
            self.label[top:bottom, x:end] = 0
            self.assertIsNone(read_preview(self.frame))
        self.label[:] = original
        self.label[8:31, 145:149] = 230
        self.assertIsNone(read_preview(self.frame))

    def test_missing_or_damaged_strokes(self):
        original = self.label.copy()
        for x, end in [(105, 110), (124, 136), (137, 140), (143, 146), (149, 152)]:
            for top, bottom in [(0, 39), (16, 22)]:
                with self.subTest(x=x, top=top):
                    self.label[:] = original
                    self.label[top:bottom, x:end] = 0
                    self.assertIsNone(read_preview(self.frame))

    def test_reject_incomplete_contrast_consensus(self):
        self.label[8:31, 149:152] = 160  # Last I survives only the low threshold.
        self.assertIsNone(read_preview(self.frame))

    def test_reject_uncertain_or_conflicting_family(self):
        for check in [("焚燃", 0.87), ("丰饶", 0.99)]:
            with (
                self.subTest(check=check),
                patch("challenge_ocr.line", side_effect=[("焚燃", 0.82), check]),
            ):
                self.assertIsNone(read_preview(self.frame))
