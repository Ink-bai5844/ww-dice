"""The real 衡平·II dialog with unrelated screen regions masked out."""

import unittest
from pathlib import Path

import cv2
import numpy as np

from assistant_data import _roman, analyze, popup_problem, title_rule
from main import popup_rule


def load(name):
    data = (Path(__file__).parent / "frames" / (name + ".png")).read_bytes()
    return cv2.imdecode(np.frombuffer(data, np.uint8), 1)


class EquilibriumPopup(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.popup = load("equilibrium_ii")
        cls.strip = cls.popup[839:907, 1040:1520]

    def test_real_capture_and_normalized_scales(self):
        self.assertEqual(analyze(self.popup)["effect"], "衡平·II")
        for width in (2560, 1920, 1600, 1366, 1280):
            with self.subTest(width=width):
                small = cv2.resize(self.popup, (width, round(width * 9 / 16)))
                frame = cv2.resize(small, (2560, 1440))
                self.assertEqual(title_rule(frame), "衡平·II")
                self.assertEqual(popup_rule(frame), "衡平·II")

    def test_broken_two_cannot_become_one(self):
        self.assertEqual(_roman(load("burn")[839:907, 1040:1520]), "I")
        for x in (303, 319):
            for start, end, color in ((0, 68, 0), (30, 36, 0), (18, 24, 170)):
                with self.subTest(x=x, start=start):
                    strip = self.strip.copy()
                    strip[start:end, x : x + 11] = color
                    self.assertEqual(_roman(strip), "")

    def test_two_needs_correct_center_and_pitch(self):
        # An outer or middle stroke missing from III must not turn into II.
        for a, b in ((297, 313), (313, 329), (297, 329), (307, 319)):
            with self.subTest(a=a, b=b):
                strip = self.strip.copy()
                strip[:, 290:] = 0
                for x in (a, b):
                    strip[:, x : x + 7] = self.strip[:, 305:312]
                self.assertEqual(_roman(strip), "")

    def test_full_popup_evidence_required(self):
        for area in (
            np.s_[41:119, 1153:1403],
            np.s_[1310:1354, 1150:1410],
            np.s_[916:972, 1148:1408],
            np.s_[1007:1068, 702:1010],
            np.s_[1007:1068, 1370:1470],
            np.s_[1007:1068, 1650:1830],
        ):
            with self.subTest(area=area):
                frame = self.popup.copy()
                frame[area] = 0
                self.assertIsNone(popup_rule(frame))

    def test_missing_family_diagnosed_separately(self):
        frame = self.popup.copy()
        frame[839:907, 1140:1295] = 0
        self.assertIsNone(popup_rule(frame))
        self.assertIn("等级 II 已读出", popup_problem(frame))
