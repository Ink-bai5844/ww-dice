"""Inventory scrolling on captured panels. All mouse and frame I/O is mocked."""

from collections import Counter
from dataclasses import replace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import equipment as eq
from gear_grid import Card, grid

if __package__:
    from .test_scroll_grid import bottom, top
else:
    from test_scroll_grid import bottom, top


class InventoryScrollSessionTests(unittest.TestCase):
    def setUp(self):
        self.first, self.last = top(), bottom()
        self.game, self.screen = Mock(), Mock()
        self.screen.grab.return_value = self.first
        self.game.click.side_effect = AssertionError("scrolling must never click")
        self.game.wheel_down.side_effect = lambda *_: self.show(self.last)
        self.game.wheel_up.side_effect = lambda *_: self.show(self.first)
        self.session = eq.Session(self.game, self.screen, Mock(), Mock())
        # The panel fixtures omit the tab headers and the two hover popups.
        for context in (
            patch.dict(eq.TABS, {"dice": lambda frame: True}),
            patch("equipment.time.sleep"),
        ):
            context.start()
            self.addCleanup(context.stop)
        titles = {6: "铸铁方块·二", 10: "瑰盐方块·二"}
        self.session.hover_title = Mock(
            side_effect=lambda card, kind: (self.first, titles[card.index])
        )
        self.session.toggle = Mock()

    def show(self, frame):
        self.screen.grab.return_value = frame
        return True

    def tearDown(self):
        self.game.click.assert_not_called()

    def test_full_read_counts_overlap_once_and_returns_to_top(self):
        cards = self.session.read("dice")
        self.assertEqual([c.index for c in cards], list(range(24)))
        self.assertEqual(
            [c.name for c in cards[16:]], ["暗绿方块", "深紫方块"] + ["苍白方块"] * 6
        )
        self.assertEqual(eq.counts(cards)["暗绿方块"], 2)
        self.assertEqual(eq.counts(cards)["桂冠方块"], 1)
        self.assertEqual(
            eq.counts(cards, True),
            Counter({"暗金方块": 1, "黑曜方块": 2, "乌木方块": 1, "铅灰方块": 2}),
        )
        self.assertIs(self.screen.grab.return_value, self.first)
        self.game.wheel_down.assert_called()
        self.game.wheel_up.assert_called()
        self.session.toggle.assert_not_called()

    def test_full_read_rejects_change_only_in_tail(self):
        # The first 16 cards still match, and even the total count is unchanged.
        stock = eq.counts(self.session.read("dice"))
        stock["深紫方块"] -= 1
        stock["苍白方块"] += 1
        self.session.stock["dice"] = +stock
        with self.assertRaises(eq.Stop):
            self.session.read("dice")
        self.session.toggle.assert_not_called()

    def test_reconcile_relocates_target_and_confirms_live_card_before_toggle(self):
        # Simulate restoring a sixth die after an interruption. The cached
        # coordinates belong to a different scroll offset and cannot be used.
        cached = Card(377, 1040, "深紫方块", False, 17)
        worn = [c for c in grid(self.first) if c.equipped and c.name != "乌木方块"]
        start = [c.name for c in worn]
        goal = start + [cached.name]
        self.session.read = Mock(
            side_effect=[[*worn, cached], [*worn, replace(cached, equipped=True)]]
        )
        self.session.identify = Mock(wraps=self.session.identify)

        def toggle(kind, live):
            self.assertIs(self.screen.grab.return_value, self.last)
            self.assertGreaterEqual(self.session.identify.call_count, 2)
            self.assertEqual(kind, "dice")
            self.assertEqual((live.name, live.index), ("深紫方块", 17))
            self.assertEqual(live.x, 377)
            self.assertAlmostEqual(live.y, 885, delta=1)
            self.assertFalse(live.blocked or live.equipped)

        self.session.toggle.side_effect = toggle
        self.session.reconcile("dice", start, goal)
        self.session.toggle.assert_called_once()
        self.assertIs(self.screen.grab.return_value, self.first)

    def test_changed_name_state_or_lock_stops_before_toggle(self):
        tail = grid(self.last, offset=384, start=16)
        target = tail[1]
        for override in ({"name": "暗绿方块"}, {"blocked": True}, {"equipped": True}):
            with self.subTest(override=override):
                self.show(self.first)
                changed = [tail[0], replace(target, **override), *tail[2:]]
                with patch("equipment.grid", return_value=changed):
                    with self.assertRaises(eq.Stop):
                        self.session.lower_rows("dice", self.first, target=target)
                self.session.toggle.assert_not_called()

    def test_unstable_or_missing_slot_never_authorizes_a_toggle(self):
        tail = grid(self.last, offset=384, start=16)
        changed = [tail[0], replace(tail[1], name="浅绿方块"), *tail[2:]]
        gap = [tail[0], *tail[2:]]
        for scans in ([tail, changed] * 4, [gap] * 8):
            with self.subTest(second_index=scans[1][1].index):
                self.show(self.first)
                with patch("equipment.grid", side_effect=scans):
                    with self.assertRaises(eq.Stop):
                        self.session.lower_rows("dice", self.first, target=tail[1])
                self.session.toggle.assert_not_called()

    def test_lost_overlap_stops_before_using_cached_position(self):
        target = Card(377, 885, "深紫方块", False, 17)
        unknown = np.zeros_like(self.last)
        self.game.wheel_down.side_effect = lambda *_: self.show(unknown)
        with self.assertRaises(eq.Stop):
            self.session.lower_rows("dice", self.first, target=target)
        self.session.toggle.assert_not_called()

    def test_failed_reset_does_not_return_a_clickable_inventory(self):
        unknown = np.zeros_like(self.first)
        self.game.wheel_up.side_effect = lambda *_: self.show(unknown)
        with self.assertRaises(eq.Stop):
            self.session.read("dice")
        self.game.wheel_up.assert_called()
        self.session.toggle.assert_not_called()
