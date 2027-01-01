"""Damage and UI sparkle regression tests for non-template popup recognition."""

from pathlib import Path
import unittest

import cv2
import numpy as np

from assistant_data import _roman, title_rule
from main import popup_rule


class PopupTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).parent / "frames" / "abundance_ix.png"
        self.frame = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), 1)
        self.strip = self.frame[839:907, 1040:1520]

    def test_sparks_do_not_move_family_crop(self):
        self.strip[10:15, 32:36] = 255
        self.strip[26:32, 391:397] = 255
        self.assertEqual(title_rule(self.frame), "丰饶·IX")

    def test_missing_or_damaged_first_stroke_is_not_x(self):
        self.strip[34:39, 294:303] = 0
        self.assertIsNone(title_rule(self.frame))
        self.strip[:, 294:303] = 0
        self.assertIsNone(title_rule(self.frame))

    def test_non_template_multiple_i(self):
        # Reuse the original typeface, not a template of an entire effect.
        stroke = self.strip[:, 294:303].copy()
        self.strip[:, 290:] = 0
        for left in (294, 309, 324):
            self.strip[:, left : left + 9] = stroke
        self.assertEqual(title_rule(self.frame), "丰饶·III")
        self.strip[31:39, 309:318] = 0
        self.assertEqual(_roman(self.strip), "")
        self.assertIsNone(title_rule(self.frame))

    def test_intact_x_and_xii(self):
        cross = self.strip[:, 306:342].copy()
        stroke = self.strip[:, 294:303].copy()
        self.strip[:, 290:] = 0
        self.strip[:, 293:329] = cross
        self.assertEqual(title_rule(self.frame), "丰饶·X")
        self.strip[:, 333:342] = stroke
        self.strip[:, 348:357] = stroke
        self.assertEqual(title_rule(self.frame), "丰饶·XII")


class AbundanceOneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).parent / "frames" / "abundance_i.png"
        cls.frame = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), 1)

    def test_narrow_separator_real_popup(self):
        for width in (2560, 1920, 1600, 1366, 1280):
            with self.subTest(width=width):
                small = cv2.resize(self.frame, (width, round(width * 9 / 16)))
                full = cv2.resize(small, (2560, 1440))
                self.assertEqual(title_rule(full), "丰饶·I")
                self.assertEqual(popup_rule(full), "丰饶·I")

    def test_ambiguous_single_i_requires_position_and_intact_stroke(self):
        strip = self.frame[839:907, 1040:1520]
        for dx in (-8, 8):
            changed = strip.copy()
            changed[:, 302:336] = 0
            changed[:, 313 + dx : 320 + dx] = strip[:, 313:320]
            self.assertEqual(_roman(changed), "")
        for area in (np.s_[30:39, 312:321], np.s_[:, 276:291], np.s_[:, 312:322]):
            changed = strip.copy()
            changed[area] = 0
            self.assertEqual(_roman(changed), "")

    def test_missing_trigger_amount_or_scope_is_not_accepted(self):
        for area in (
            np.s_[916:972, 1148:1410],
            np.s_[1007:1068, 470:700],
            np.s_[1007:1068, 720:850],
            np.s_[1007:1068, 1440:1461],
            np.s_[1007:1068, 1461:1483],
            np.s_[1007:1068, 1483:1506],
            np.s_[1310:1354, 1150:1410],
        ):
            with self.subTest(area=area):
                frame = self.frame.copy()
                frame[area] = 0
                self.assertIsNone(popup_rule(frame))


class CompactEightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).parent / "frames" / "burn_viii.png"
        cls.frame = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), 1)

    def test_real_eight_at_normalized_scales(self):
        for width in [2560, 1920, 1600, 1366, 1280]:
            with self.subTest(width=width):
                scaled = cv2.resize(self.frame, (width, round(width * 9 / 16)))
                popup = cv2.resize(scaled, (2560, 1440))
                self.assertEqual(title_rule(popup), "焚燃·VIII")
                self.assertEqual(popup_rule(popup), "焚燃·VIII")

    def test_incomplete_compact_numerals_are_never_downgraded(self):
        for left, right in [(292, 313), (313, 321), (322, 331), (332, 340)]:
            with self.subTest(left=left):
                strip = self.frame[839:907, 1040:1520].copy()
                strip[:, left:right] = 0
                self.assertEqual(_roman(strip), "")
        strip = self.frame[839:907, 1040:1520].copy()
        strip[18:22, 309:317] = 255
        self.assertEqual(_roman(strip), "")
        strip = self.frame[839:907, 1040:1520].copy()
        strip[32:42, 322:331] = 0
        self.assertEqual(_roman(strip), "")

    def test_full_heading_scope_damage_and_prompt_required(self):
        for x, y, w, h in [
            (1153, 41, 250, 78),
            (1148, 916, 260, 56),
            (1184, 1010, 16, 55),
            (1451, 1010, 20, 55),
            (1470, 1010, 20, 55),
            (1490, 1010, 20, 55),
            (1150, 1310, 260, 44),
        ]:
            with self.subTest(x=x):
                broken = self.frame.copy()
                broken[y : y + h, x : x + w] = 0
                self.assertIsNone(popup_rule(broken))
