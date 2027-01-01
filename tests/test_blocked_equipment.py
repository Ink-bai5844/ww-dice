"""Exercise temporary legendary restrictions with simulated frames and inputs."""

from collections import Counter
from dataclasses import replace
import unittest
from unittest.mock import Mock, call, patch

import numpy as np

import equipment as eq
from gear_grid import Card


DARK, CROWN = "暗金方块", "桂冠方块"
PURPLE, EBONY = "深紫方块", "乌木方块"
PLAIN = ["苍白方块"] * 4
BEFORE = [PURPLE, DARK, *PLAIN]
TARGET = [EBONY, CROWN, *PLAIN]


def cards(worn, loose, blocked=()):
    return [
        Card(
            202 + i % 4 * 175,
            397 + i // 4 * 218,
            name,
            i < len(worn),
            i,
            name in blocked,
        )
        for i, name in enumerate([*worn, *loose])
    ]


class BlockedEquipmentTests(unittest.TestCase):
    def setUp(self):
        self.session = eq.Session(Mock(), Mock(), Mock(), Mock())
        self.session.frame = Mock()
        self.session.hover_title = Mock()
        self.initial = cards(BEFORE, [EBONY, CROWN], [CROWN])
        self.waiting = cards([PURPLE, *PLAIN], [DARK, EBONY, CROWN], [CROWN])
        self.ready = cards([PURPLE, *PLAIN], [CROWN, DARK, EBONY])

    def test_owned_counts_stay_stable_while_availability_changes(self):
        owned = Counter([*BEFORE, EBONY, CROWN])
        for frame in (self.initial, self.waiting, self.ready):
            self.assertEqual(eq.counts(frame), owned)
        self.assertEqual(eq.counts(self.initial, True), Counter(BEFORE))
        self.assertEqual(eq.usable(self.initial), owned)
        self.assertEqual(eq.usable(self.waiting), owned - Counter([CROWN]))
        self.assertEqual(eq.usable(self.ready), owned)
        # Only a different active legendary explains a temporary restriction.
        extra = [Card(1, 1, n, False, i, True) for i, n in enumerate([DARK, EBONY], 8)]
        self.assertEqual(eq.usable(self.initial + extra), owned)
        self.assertEqual(
            eq.counts(self.initial + extra), owned + Counter([DARK, EBONY])
        )

    def test_reordered_second_read_unlocks_without_repeating_any_toggle(self):
        swapped = cards([CROWN, PURPLE, *PLAIN], [EBONY, DARK], [DARK])
        open_slot = cards([CROWN, *PLAIN], [EBONY, DARK, PURPLE], [DARK])
        final = cards(TARGET, [DARK, PURPLE], [DARK])
        session = self.session
        session.read = Mock(
            side_effect=[
                self.initial,
                self.waiting,
                self.ready,
                swapped,
                open_slot,
                final,
            ]
        )
        session.toggle = Mock()
        session.reconcile("dice", BEFORE, TARGET)
        self.assertEqual(
            session.toggle.call_args_list,
            [
                call("dice", self.initial[1]),  # remove dark first, despite list order
                call("dice", self.ready[5]),  # crown moved from slot 8 to slot 6
                call("dice", swapped[1]),
                call("dice", open_slot[5]),
            ],
        )
        self.assertEqual(session.read.call_count, 6)
        session.frame.assert_called_once()

    def test_persistent_lock_and_changed_equipment_stop_after_one_removal(self):
        changed = cards([EBONY, *PLAIN], [PURPLE, DARK, CROWN])
        for retry, message in ((self.waiting, "仍处于禁用"), (changed, "装备状态变化")):
            with self.subTest(message=message):
                session = self.session
                session.read = Mock(
                    side_effect=[self.initial, self.waiting] + [retry] * 3
                )
                session.toggle = Mock()
                with self.assertRaisesRegex(eq.Stop, message):
                    session.reconcile("dice", BEFORE, TARGET)
                session.toggle.assert_called_once_with("dice", self.initial[1])
                session.game.click.assert_not_called()

    def test_unrelated_blocked_target_stops_before_any_removal(self):
        session = self.session
        frame = cards(BEFORE, [EBONY, CROWN], [EBONY, CROWN])
        session.read = Mock(return_value=frame)
        session.toggle = Mock()
        with self.assertRaisesRegex(eq.Stop, "缺失或禁用"):
            session.reconcile("dice", BEFORE, TARGET)
        session.toggle.assert_not_called()

    def test_unclear_blocked_name_retries_without_hover(self):
        s = self.session
        s.switch = Mock()
        unclear = [*self.initial[:-1], replace(self.initial[-1], name=None)]
        with (
            patch.dict(eq.TABS, {"dice": lambda frame: True}),
            patch("equipment.grid", side_effect=[unclear, self.initial, self.initial]),
            patch("equipment.marked", return_value=False),
            patch("equipment.patch"),
        ):
            self.assertEqual(s.read("dice"), self.initial)
        s.hover_title.assert_not_called()
        s.game.click.assert_not_called()

    def test_partial_row_on_tab_return_needs_no_hover_until_complete(self):
        s = self.session
        s.switch = Mock()
        full = cards(BEFORE, [EBONY, DARK, CROWN] + PLAIN + [EBONY] * 3, [CROWN])
        s.stock["dice"] = eq.counts(full)
        s.lower_rows = Mock(return_value=[])
        partial = full[:13]
        partial[7] = replace(partial[7], name=None)
        with (
            patch.dict(eq.TABS, {"dice": lambda frame: True}),
            patch("equipment.grid", side_effect=[partial, full, full]),
            patch("equipment.marked", return_value=False),
            patch("equipment.patch"),
        ):
            self.assertEqual(s.read("dice"), full)
        s.hover_title.assert_not_called()
        s.game.click.assert_not_called()

    def test_inventory_check_in_existing_editor_never_saves_or_exits(self):
        s = self.session
        s.tap = Mock()
        s.read = Mock(side_effect=[self.initial, [], self.initial])
        with patch("equipment.can_change_badge", return_value=True):
            s.inspect_inventory()
        self.assertEqual(
            s.read.call_args_list, [call("dice"), call("curios"), call("dice")]
        )
        self.assertEqual(s.stock["dice"], eq.counts(self.initial))
        s.tap.assert_not_called()
        s.game.click.assert_not_called()

    def test_inventory_roundtrip_only_closes_its_own_editor(self):
        s = self.session
        s.tap = Mock()
        s.wait_detail = Mock()
        s.read = Mock(side_effect=[self.initial, [], self.initial])
        with (
            patch("equipment.Challenge") as challenge,
            patch("equipment.can_change_badge", side_effect=[False, True]),
            patch("equipment.closable_panel", return_value=True),
            patch("equipment.challenge", return_value=True),
        ):
            s.inspect_inventory()
        self.assertEqual(
            [c.args[1:3] for c in s.tap.call_args_list],
            [(220, 919), (2055, 1250), (2412, 86), (2412, 86)],
        )
        s.wait_detail.assert_called_once_with(
            challenge.return_value, s.tap.return_value
        )

    def test_no_hover_for_blocked_title_or_conflicting_marks(self):
        session = self.session
        card = self.initial[-1]
        with (
            patch("equipment.patch"),
            patch("equipment.marked", return_value=False) as mark,
        ):
            self.assertEqual(session.identify(None, [card], "dice"), [card])
            with self.assertRaisesRegex(eq.Stop, "禁用"):
                session.identify(None, [replace(card, name=None)], "dice")
            mark.return_value = True
            with self.assertRaisesRegex(eq.Stop, "标记冲突"):
                session.identify(None, [card], "dice")
        with self.assertRaisesRegex(eq.Stop, "禁用"):
            session.toggle("dice", card)
        session.hover_title.assert_not_called()
        session.game.point.assert_not_called()
        session.game.click.assert_not_called()

    def test_new_lock_after_pointer_moves_prevents_click(self):
        session = self.session
        card = self.ready[5]
        bright = np.full((1440, 2560, 3), 220, dtype=np.uint8)
        locked = bright.copy()
        session.hover_title.return_value = bright, CROWN
        # The first guard passes. The lock appears immediately before click
        # and persists through all subsequent frame-only checks.
        session.frame.side_effect = [bright] + [locked] * 4
        with (
            patch.dict(eq.TABS, {"dice": lambda frame: True}),
            patch(
                "gear_grid.blocked",
                side_effect=lambda frame, idx, offset: frame is locked,
            ),
            patch("equipment.marked", return_value=False),
            patch("equipment.equipped", return_value=False),
            patch("equipment.detail_name", return_value=CROWN),
        ):
            with self.assertRaisesRegex(eq.Stop, "点击前复核未通过"):
                session.toggle("dice", card)
        session.game.point.assert_called_once_with(
            session.screen.bounds, card.x, card.y
        )
        session.game.click.assert_not_called()
        self.assertFalse(session.changed)
        self.assertEqual(session.clicks, 0)
