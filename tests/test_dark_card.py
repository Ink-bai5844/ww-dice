"""Inventory regression for the magenta rarity line on 深空方块."""

import unittest

import cv2

from gear_grid import grid

if __package__:
    from .test_gear_grid import fixture
else:
    from test_gear_grid import fixture


class DarkDieTests(unittest.TestCase):
    def setUp(self):
        # Only the seventh visible card comes from the newer inventory.
        self.frame = fixture("dark_die", 465, 505, fixture("dice"))

    def test_dark_and_plain_dice_are_both_found(self):
        for size in ((2560, 1440), (1920, 1080), (1600, 900), (1280, 720)):
            with self.subTest(size=size):
                frame = cv2.resize(cv2.resize(self.frame, size), (2560, 1440))
                cards = {c.index: c for c in grid(frame)}
                self.assertEqual(set(cards), set(range(12)))
                self.assertEqual(cards[6].name, "深空方块")
                self.assertFalse(cards[6].equipped)
                self.assertEqual(cards[5].name, "苍白方块")
                self.assertTrue(cards[5].equipped)
                self.assertEqual(cards[7].name, "乌木方块")

    def test_missing_dark_die_does_not_shift_following_slot(self):
        self.frame[505:720, 465:640] = 0
        cards = {c.index: c for c in grid(self.frame)}
        self.assertEqual(set(cards), set(range(12)) - {6})
        self.assertEqual(cards[7].name, "乌木方块")
