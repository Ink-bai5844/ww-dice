"""The stage introduction has its own confirmation button, never a start action."""

import unittest
from pathlib import Path

import cv2
import numpy as np

from vision import START, STAGE_TUTORIAL, scene


def fixture(name):
    data = (Path(__file__).parent / "frames" / (name + ".png")).read_bytes()
    return cv2.imdecode(np.frombuffer(data, np.uint8), 1)


class StageTutorialTests(unittest.TestCase):
    def setUp(self):
        self.frame = fixture("stage_tutorial")

    def test_original_and_downsampled(self):
        self.assertEqual((STAGE_TUTORIAL.x, STAGE_TUTORIAL.y), (1280, 1315))
        self.assertNotEqual(STAGE_TUTORIAL, START)
        for size in ((2560, 1440), (1920, 1080), (1600, 900), (1280, 720)):
            with self.subTest(size=size):
                f = cv2.resize(cv2.resize(self.frame, size), (2560, 1440))
                self.assertEqual(scene(f), STAGE_TUTORIAL)

    def test_hover_outline_and_cursor(self):
        f = self.frame
        cv2.rectangle(f, (1080, 1274), (1480, 1357), (90, 220, 246), 6)
        arrow = np.array([(1280, 1315), (1287, 1347), (1296, 1331), (1312, 1325)])
        cv2.fillConvexPoly(f, arrow, (25, 25, 25))
        cv2.polylines(f, [arrow], True, (255, 255, 255), 2)
        self.assertEqual(scene(f), STAGE_TUTORIAL)

    def test_each_required_region(self):
        for box in (
            (172, 424, 440, 497),  # title
            (204, 626, 362, 673),  # life stage
            (1234, 1290, 1326, 1343),  # confirm text
            (1060, 1250, 1232, 1375),  # button left
            (1328, 1250, 1500, 1375),  # button right
        ):
            with self.subTest(box=box):
                x, y, right, bottom = box
                f = self.frame.copy()
                f[y:bottom, x:right] = 0
                self.assertIsNone(scene(f))

    def test_different_pages(self):
        for name in ("001", "combo", "burn", "abundance_ix", "challenge_ix"):
            with self.subTest(name=name):
                self.assertNotEqual(scene(fixture(name)), STAGE_TUTORIAL)
