"""Regression for closely spaced V and I in the actual challenge label."""

import unittest
from pathlib import Path

import cv2
import numpy as np

from challenge_ocr import read_preview


class ViiPreviewTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((1440, 2560, 3), np.uint8)
        self.label = self.frame[114:153, 1780:2010]
        path = Path(__file__).parent / "frames" / "preview_vii.png"
        self.label[:] = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), 1)

    def test_real_vii_and_rescaled_labels(self):
        for size in [(2560, 1440), (1920, 1080), (1600, 900), (1280, 720)]:
            with self.subTest(size=size):
                frame = cv2.resize(cv2.resize(self.frame, size), (2560, 1440))
                self.assertEqual(read_preview(frame), "倾覆·VII")

    def test_noisy_vii(self):
        noise = np.random.default_rng(3).normal(0, 4, self.label.shape)
        self.label[:] = np.clip(self.label + noise, 0, 255)
        self.assertEqual(read_preview(self.frame), "倾覆·VII")

    def test_damaged_i_does_not_reduce_level(self):
        self.label[16:22, 140:146] = 0
        self.assertIsNone(read_preview(self.frame))
