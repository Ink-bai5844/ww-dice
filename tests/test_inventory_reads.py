"""Inventory identity checks must retry reads, never mouse actions."""

from collections import Counter
import unittest
from unittest.mock import Mock, patch

import numpy as np

from gear_grid import Card
import equipment as eq


class InventoryReads(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((1440, 2560, 3), np.uint8)
        self.session = eq.Session(Mock(), Mock(), Mock(), Mock())
        self.session.switch = Mock(return_value=self.frame)
        self.session.screen.grab.return_value = self.frame
        self.session.hover = Mock(side_effect=AssertionError("unexpected hover"))
        self.cards = [
            Card(202, 397, "苍白方块", True, 0),
            Card(377, 397, "深空方块", False, 1),
            Card(552, 397, "苍白方块", False, 2),
        ]
        self.session.stock["dice"] = Counter({"苍白方块": 2, "深空方块": 1})
        for context in (
            patch("equipment.time.sleep"),
            patch.dict(eq.TABS, {"dice": lambda im: True}),
            patch("equipment.marked", return_value=False),
        ):
            context.start()
            self.addCleanup(context.stop)

    def tearDown(self):
        self.session.game.point.assert_not_called()
        self.session.game.click.assert_not_called()
        self.session.switch.assert_called_once_with("dice")

    def test_initial_gap_and_unstable_last_card(self):
        self.session.stock.clear()
        gap = self.cards[::2]
        with patch(
            "equipment.grid", side_effect=[gap, self.cards[:-1], self.cards, self.cards]
        ) as scan:
            self.assertEqual(self.session.read("dice"), self.cards)
        self.assertEqual(scan.call_count, 4)

    def test_stable_count_after_brief_mismatch(self):
        with patch(
            "equipment.grid",
            side_effect=[
                self.cards[:-1],
                self.cards,
                self.cards[:-1],
                self.cards,
                self.cards,
            ],
        ) as scan:
            self.assertEqual(self.session.read("dice"), self.cards)
        self.assertEqual(scan.call_count, 5)

    def test_different_item_same_count_stops(self):
        wrong = list(self.cards)
        wrong[1] = Card(377, 397, "翠蓝方块", False, 1)
        with patch("equipment.grid", return_value=wrong):
            with self.assertRaisesRegex(eq.Stop, "深空方块.*翠蓝方块"):
                self.session.read("dice")

    def test_missing_index_stops_before_baseline(self):
        self.session.stock.clear()
        with patch("equipment.grid", return_value=self.cards[::2]):
            with self.assertRaisesRegex(eq.Stop, "第 2 格缺失"):
                self.session.read("dice")

    def test_focus_loss_during_retry(self):
        self.session.screen.grab.return_value = None
        with patch("equipment.grid", return_value=self.cards[:-1]):
            with self.assertRaisesRegex(eq.Stop, "失去焦点"):
                self.session.read("dice")
