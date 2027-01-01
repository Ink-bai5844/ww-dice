"""Exercise rival identity checks without storing any additional names."""

from pathlib import Path
import unittest

import cv2
import numpy as np

from rival_title import same_title


def _list_area(title):
    # The equipment page uses a darker background and a different origin.
    area = np.full((118, 648), 30, np.uint8)
    area[39:87, 36:444] = np.where(title > 128, title, 30)
    return area


class RivalTitleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).parent / "frames" / "challenge_ix.png"
        frame = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), 0)
        cls.reference = frame[675:723, 1642:2050]
        cls.return_area = frame[669:729, 1636:2056]

    def test_return_and_shifted_list_across_scales(self):
        for area in (self.return_area, _list_area(self.reference)):
            h, w = area.shape
            for scale in (1, 0.75, 0.625, 0.5):
                with self.subTest(shape=area.shape, scale=scale):
                    small = cv2.resize(area, None, fx=scale, fy=scale)
                    self.assertTrue(
                        same_title(self.reference, cv2.resize(small, (w, h)))
                    )

    def test_one_changed_character_including_long_suffix(self):
        # Extend the fixture to six characters. Its final character reaches
        # beyond the old 245 px crop and contributes little to the line score.
        original = self.reference.copy()
        original[:, 188:282] = original[:, :94]
        self.assertTrue(same_title(original, _list_area(original)))
        for start in (0, 47, 94, 141, 188, 235):
            with self.subTest(start=start):
                changed = original.copy()
                source = 94 if start != 94 else 0
                changed[:, start : start + 47] = original[:, source : source + 47]
                self.assertFalse(same_title(original, _list_area(changed)))
                returned = self.return_area.copy()
                returned[6:54, 6:414] = changed
                self.assertFalse(same_title(original, returned))

    def test_extra_and_missing_characters(self):
        short = self.reference.copy()
        short[:, 141:] = 65
        self.assertFalse(same_title(short, _list_area(self.reference)))
        self.assertFalse(same_title(self.reference, _list_area(short)))
        # A substring can be a perfect template match in the wider search area.
        suffix = np.full_like(short, 65)
        suffix[:, :141] = self.reference[:, 47:188]
        self.assertFalse(same_title(suffix, _list_area(self.reference)))

    def test_blank_and_partial_inputs(self):
        for value in (0, 255):
            blank = np.full_like(self.reference, value)
            self.assertFalse(same_title(blank, blank))
            self.assertFalse(same_title(self.reference, blank))
        self.assertFalse(same_title(self.reference, self.reference[:, :-1]))
        self.assertFalse(same_title(self.reference[1:], self.return_area))
