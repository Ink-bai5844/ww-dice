"""Real card captions and scroll displacement, simulated selection markers and inputs."""

import unittest
from unittest.mock import Mock, patch

import equipment as eq
from gear_grid import _center

if __package__:
    from .test_scroll_grid import bottom, top
else:
    from test_scroll_grid import bottom, top


class BatchScrollReplay(unittest.TestCase):
    def setUp(self):
        self.top, self.bottom = top(), bottom()
        self.session = eq.Session(Mock(), Mock(), Mock(), Mock())
        self.screen = self.session.screen
        self.screen.grab.return_value = self.top
        self.worn = set(range(6))
        self.steps, self.actions = [], []

        def move(kind, down):
            self.assertEqual(kind, "dice")
            self.steps.append(down)
            self.screen.grab.return_value = self.bottom if down else self.top
            return self.screen.grab.return_value

        def click(kind, card):
            self.assertEqual(card.equipped, card.index in self.worn)
            offset = 384 if self.screen.grab.return_value is self.bottom else 0
            self.assertEqual((card.x, card.y), _center(card.index, offset))
            self.actions.append((card.name, card.index))
            self.worn.symmetric_difference_update({card.index})

        self.session.inventory_step = move
        self.session.toggle = click
        titles = {6: "铸铁方块·二", 10: "瑰盐方块·二"}
        self.session.hover_title = lambda c, _: (
            self.screen.grab.return_value,
            titles[c.index],
        )
        for context in (
            patch.dict(
                eq.TABS, {"dice": lambda im: im is self.top or im is self.bottom}
            ),
            patch("gear_grid.equipped", lambda im, i, offset: i in self.worn),
            patch("equipment.marked", lambda im, c: c.index in self.worn),
            patch("equipment.time.sleep"),
        ):
            context.start()
            self.addCleanup(context.stop)
        cards = self.session.read("dice")
        self.session.inventory_cards["dice"] = cards
        self.session.stock["dice"] = eq.counts(cards)
        self.original = [c.name for c in cards if c.equipped]
        self.steps.clear()

    def test_three_tail_copies_one_round_trip(self):
        self.session.reconcile(
            "dice", self.original, self.original[:3] + ["苍白方块"] * 3
        )
        self.assertEqual(self.steps, [True, False])
        self.assertEqual(self.actions[-3:], [("苍白方块", i) for i in (18, 19, 20)])
        self.assertEqual(self.worn, {0, 1, 2, 18, 19, 20})
        self.assertIs(self.screen.grab.return_value, self.top)

    def test_six_visible_edits_without_any_scroll(self):
        goal = self.original[:3] + ["靛青方块", "橙红方块", "暗绿方块"]
        self.session.reconcile("dice", self.original, goal)
        self.assertEqual(self.steps, [])
        self.assertEqual(len(self.actions), 6)
        self.assertEqual(self.worn, {0, 1, 2, 9, 14, 15})

    def test_partial_batch_restore_needs_exact_observed_interruption(self):
        goal = self.original[:3] + ["苍白方块"] * 3
        with patch.object(self.session, "inventory_step", side_effect=eq.Stop("暂停")):
            with self.assertRaisesRegex(eq.Stop, "暂停"):
                self.session.reconcile("dice", self.original, goal)
        stock = {**self.session.stock["dice"], eq.DEFAULT: 1}
        initial = dict(badge=eq.DEFAULT, dice=self.original, curios=[])
        interrupted = dict(initial, dice=self.original[:3])
        record = dict(
            before=initial,
            target=dict(initial, dice=goal),
            visible=stock,
            slots=1,
            verified=False,
        )
        with self.assertRaises(eq.Stop):
            eq.recovery_plan(record, interrupted, stock, 1)
        record["batch_partial"] = self.session.batch_partial
        self.assertEqual(eq.recovery_plan(record, interrupted, stock, 1), initial)
        with self.assertRaises(eq.Stop):
            eq.recovery_plan(
                record, dict(interrupted, dice=self.original[:4]), stock, 1
            )
        with self.assertRaises(eq.Stop):
            eq.recovery_plan(dict(record, verified=True), interrupted, stock, 1)
