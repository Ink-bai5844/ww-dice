"""Simulate longer inventories, including partial scroll positions and failed clicks."""

import unittest
from collections import Counter
from dataclasses import replace
from unittest.mock import Mock, patch

import equipment as eq
from gear_grid import Card, _center


class BatchGear(unittest.TestCase):
    def setup_inventory(self, kind, names, slots, blocked=()):
        self.kind = kind
        self.offset = 0
        self.steps, self.actions = [], []
        self.rows = [
            Card(*_center(i), n, i < slots, i, n in blocked)
            for i, n in enumerate(names)
        ]
        self.before = names[:slots]
        self.session = s = eq.Session(Mock(), Mock(), Mock(), Mock())
        s.stock[kind] = eq.counts(self.rows)
        s.inventory_cards[kind] = self.rows.copy()
        s.read = Mock(side_effect=AssertionError("full scan during batch"))
        s.switch = Mock(return_value=0)
        s.frame = lambda delay=0: self.offset
        s.inventory_step = self.move
        s.toggle = self.toggle
        s.identify = lambda im, cards, kind: cards
        for ctx in (
            patch.dict(eq.TABS, {kind: lambda im: im == self.offset}),
            patch("equipment.travel", side_effect=lambda a, b, down: abs(a - b)),
            patch("equipment.grid", side_effect=self.visible),
        ):
            ctx.start()
            self.addCleanup(ctx.stop)

    def move(self, kind, down):
        self.assertEqual(kind, self.kind)
        self.steps.append(down)
        self.offset += 301 if down else -301
        return self.offset

    def visible(self, im, kind, *, offset, start):
        self.assertEqual((im, kind, offset), (self.offset, self.kind, self.offset))
        return [
            replace(c, y=_center(c.index, offset)[1])
            for c in self.rows[start : start + 16]
            if 380 <= _center(c.index, offset)[1] <= 1125
        ]

    def toggle(self, kind, c):
        self.assertFalse(c.blocked)
        self.assertEqual(
            c, replace(self.rows[c.index], y=_center(c.index, self.offset)[1])
        )
        self.rows[c.index] = replace(self.rows[c.index], equipped=not c.equipped)
        self.actions.append((c.name, c.index, self.offset))

    def test_curios_at_two_depths_share_one_trip(self):
        names = [n for n, v in eq.ITEMS.items() if v["kind"] == "curio"][:28]
        self.setup_inventory("curios", names, 3)
        goal = [names[17], names[24], names[27]]
        self.session.reconcile("curios", self.before, goal)
        self.assertEqual(eq.counts(self.rows, True), Counter(goal))
        self.assertEqual(self.steps, [True, True, False, False])
        self.assertEqual(self.offset, 0)
        self.assertEqual(len(self.actions), 6)
        self.assertEqual([p for _, _, p in self.actions[-3:]], [301, 602, 602])

    def test_no_repeat_on_absent_click_feedback(self):
        self.setup_inventory(
            "dice",
            ["翠蓝方块"] + ["苍白方块"] * 5 + ["黑曜方块"] * 2 + ["暗绿方块"] * 20,
            6,
        )
        self.session.toggle = Mock()
        with self.assertRaisesRegex(eq.Stop, "未核实"):
            self.session.reconcile(
                "dice", self.before, ["黑曜方块"] * 2 + ["苍白方块"] * 4
            )
        self.assertEqual(self.session.toggle.call_count, 1)
        self.assertEqual(self.steps, [])

    def test_legendary_unlock_and_reorder(self):
        names = ["暗金方块"] + ["苍白方块"] * 5 + ["桂冠方块"] + ["深紫方块"] * 21
        self.setup_inventory("dice", names, 6, ["桂冠方块"])

        def reorder(kind, c):
            self.toggle(kind, c)
            if c.equipped:
                self.rows[6], self.rows[7] = (
                    replace(self.rows[7], index=6, x=_center(6)[0]),
                    replace(self.rows[6], index=7, x=_center(7)[0], blocked=False),
                )

        self.session.toggle = reorder
        self.session.reconcile("dice", self.before, ["桂冠方块"] + names[1:6])
        self.assertEqual(self.actions, [("暗金方块", 0, 0), ("桂冠方块", 7, 0)])
        self.assertEqual(self.steps, [])

    def test_lock_does_not_clear(self):
        names = ["暗金方块"] + ["苍白方块"] * 5 + ["桂冠方块"] + ["深紫方块"] * 21
        self.setup_inventory("dice", names, 6, ["桂冠方块"])
        with self.assertRaisesRegex(eq.Stop, "仍处于禁用"):
            self.session.reconcile("dice", self.before, ["桂冠方块"] + names[1:6])
        self.assertEqual(self.actions, [("暗金方块", 0, 0)])
        self.assertEqual(self.steps, [])

    def test_overlap_mismatch_stops_before_equip(self):
        names = [n for n, v in eq.ITEMS.items() if v["kind"] == "curio"][:28]
        self.setup_inventory("curios", names, 1)

        def move(kind, down):
            self.rows[12] = replace(self.rows[12], name=names[10])
            return self.move(kind, down)

        self.session.inventory_step = move
        with self.assertRaisesRegex(eq.Stop, "重叠行"):
            self.session.reconcile("curios", self.before, [names[17]])
        self.assertEqual(len(self.actions), 1)
        self.assertEqual(self.steps, [True])
