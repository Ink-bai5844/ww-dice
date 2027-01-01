from pathlib import Path
import unittest

import cv2
import numpy as np

from hud import enemy_lives


def crop(name):
    path = Path(__file__).parent / "frames" / f"{name}.png"
    return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)


def read(heart):
    frame = np.zeros((428, 1833, 3), np.uint8)
    frame[364:428, 1769:1833] = heart
    return enemy_lives(frame)


class Lives(unittest.TestCase):
    def test_game_and_tutorial_icons(self):
        two, one = np.hsplit(crop("heart_tutorial"), 2)
        for icon, lives in ((crop("heart_one"), 1), (one, 1), (two, 2)):
            for side in (64, 48, 32):
                small = cv2.resize(icon, (side, side), interpolation=cv2.INTER_AREA)
                self.assertEqual(read(cv2.resize(small, (64, 64))), lives)
            self.assertIsNone(read(cv2.GaussianBlur(icon, (0, 0), 2)))
            self.assertIsNone(read(icon // 3))

    def test_unknown_count_is_not_a_plain_heart(self):
        for digit in "13456789":
            icon = crop("heart_one")
            cv2.putText(icon, digit, (24, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30,) * 3, 2, cv2.LINE_AA)
            self.assertIsNone(read(icon))

    def test_tutorial_icon_at_board_scale(self):
        two = crop("heart_tutorial")[:, :64]
        for zoom in (1.05, 1.10):
            matrix = cv2.getRotationMatrix2D((31.5, 31.5), 0, zoom)
            icon = cv2.warpAffine(two, matrix, (64, 64))
            for side in (64, 48, 32):
                small = cv2.resize(icon, (side, side), interpolation=cv2.INTER_AREA)
                self.assertEqual(read(cv2.resize(small, (64, 64))), 2)

    def test_missing_icon(self):
        two = crop("heart_tutorial")[:, :64]
        empty = np.zeros_like(two)
        self.assertIsNone(read(empty))
        empty[16:40, 23:40] = two[16:40, 23:40]
        self.assertIsNone(read(empty))
        self.assertIsNone(enemy_lives(crop("health_875")))
