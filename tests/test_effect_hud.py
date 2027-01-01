"""Replay masked board digits and model the two opposing health gauges."""

import unittest
from pathlib import Path

import cv2
import numpy as np

from hud import enemy_ratio, player_hp, player_ratio


SIZES = ((2560, 1440), (1920, 1080), (1600, 900), (1366, 768), (1280, 720))


def image(name):
    data = (Path(__file__).parent / "frames" / (name + ".png")).read_bytes()
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def board(name="003", skip=0):
    # The checked-in frames retain the enemy digits only. Use that same font
    # on the other side and move the player's heart with the number width.
    frame = image(name)
    heart = image("heart_one")
    frame[364:428, 1769:1833] = heart
    left = (670 if name == "003" else 694) + 24 * skip
    source = 1830 + 24 * skip
    frame[1228:1292, left - 61 : left + 3] = heart
    frame[1232:1280, left:779] = frame[371:419, source : source + 779 - left]
    return frame


def gauge(fraction):
    # A synthetic gauge, independent of the number. The edge slopes inward
    # above and below the tip, like the observed filled bar.
    strip = np.full((23, 405, 3), 45, np.uint8)
    strip[:2] = strip[-2:] = 190
    for row in range(5, 18):
        width = round(405 * fraction) - abs(11 - row)
        strip[row, :width] = 225
    return strip


class EffectHudTests(unittest.TestCase):
    def test_right_aligned_player_digits(self):
        for name, skip, value in (
            ("003", 0, 1600),
            ("015", 0, 750),
            ("five", 0, 475),
            ("five", 1, 75),
            ("five", 2, 5),
        ):
            source = board(name, skip)
            for size in SIZES:
                with self.subTest(value=value, size=size):
                    frame = cv2.resize(cv2.resize(source, size), (2560, 1440))
                    self.assertEqual(player_hp(frame), value)

    def test_missing_heart_or_digit_is_not_a_smaller_number(self):
        for x, end in ((609, 673), (677, 699), (700, 724), (748, 775)):
            with self.subTest(x=x):
                frame = board()
                frame[1228:1280, x:end] = 0
                frame[1283:1306, 378:783] = gauge(0.5)
                self.assertIsNone(player_hp(frame))
                self.assertIsNone(player_ratio(frame))

    def test_fill_starts_at_opposite_ends(self):
        for own, rival in ((1, 1), (0.306, 0.4375), (0.75, 0.2)):
            source = board()
            source[1283:1306, 378:783] = gauge(own)
            source[420:443, 1775:2180] = gauge(rival)[:, ::-1]
            for size in SIZES:
                with self.subTest(own=own, rival=rival, size=size):
                    frame = cv2.resize(cv2.resize(source, size), (2560, 1440))
                    self.assertAlmostEqual(player_ratio(frame), own, delta=0.01)
                    self.assertAlmostEqual(enemy_ratio(frame), rival, delta=0.01)

    def test_occluded_or_discontinuous_gauges(self):
        for damage in ("rim", "gap", "extra", "covered"):
            with self.subTest(damage=damage):
                frame = board()
                strip = gauge(0.5)
                if damage == "rim":
                    strip[:2, 80:120] = 0
                elif damage == "gap":
                    strip[5:18, 80:120] = 45
                elif damage == "extra":
                    strip[5:18, 300:330] = 220
                else:
                    strip[:, :] = 230
                frame[1283:1306, 378:783] = strip
                frame[420:443, 1775:2180] = strip[:, ::-1]
                self.assertEqual(player_hp(frame), 1600)
                self.assertIsNone(player_ratio(frame))
                self.assertIsNone(enemy_ratio(frame))

    def test_missing_cropped_or_masked_hud(self):
        blank = np.zeros((1440, 2560, 3), np.uint8)
        for frame in (None, blank, blank[:, :, 0], image("health_875"), image("003")):
            self.assertIsNone(player_hp(frame))
            self.assertIsNone(player_ratio(frame))
            self.assertIsNone(enemy_ratio(frame))
