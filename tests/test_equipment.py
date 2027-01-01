"""Check on the filtered game UI regions without any real input."""

import unittest
from unittest.mock import Mock, patch as mock_patch
import numpy as np

import equipment as g
from equip_plan import choose


class EquipmentTests(unittest.TestCase):
    def test_shifted_edit_button_and_exact_suffix(self):
        from pathlib import Path
        import cv2

        im = np.zeros((1440, 2560, 3), np.uint8)

        def paste(name, x, y):
            data = (Path(__file__).parent / "gear" / (name + ".png")).read_bytes()
            crop = cv2.imdecode(np.frombuffer(data, np.uint8), 1)
            h, w = crop.shape[:2]
            im[y : y + h, x : x + w] = crop

        paste("header", 48, 40)
        paste("active", 1024, 160)
        self.assertFalse(g.panel(im))
        paste("edit_saved", 1940, 1160)
        self.assertTrue(g.panel(im))
        paste("iron_ii", 835, 193)
        self.assertEqual(g.detail_name(im, "dice"), "铸铁方块·二")
        self.assertIsNone(g.detail_name(im, "curios"))

    def test_non_equipment_is_never_clicked(self):
        game, screen, keys, log = Mock(), Mock(), Mock(), Mock()
        screen.grab.return_value = np.zeros((1440, 2560, 3), np.uint8)
        with mock_patch("equipment.time.sleep"):
            result = g.adjust(game, screen, keys, log)
        self.assertIn("请打开", result)
        game.point.assert_not_called()
        game.click.assert_not_called()

    def test_lost_focus_or_cancel(self):
        game, screen, keys, log = Mock(), Mock(), Mock(), Mock()
        screen.grab.return_value = None
        with mock_patch("equipment.time.sleep"):
            self.assertIn("失去焦点", g.adjust(game, screen, keys, log))
            keys.poll.return_value = False
            self.assertIn("暂停", g.adjust(game, screen, keys, log))
        game.point.assert_not_called()
        game.click.assert_not_called()

    def test_level_one(self):
        stock = dict.fromkeys(
            "命运徽记 翠蓝方块 靛青方块 乌木方块 铸铁方块·二 瑰盐方块·二 深黄方块 机兵模型 仿制长剑 气泡陷阱".split(),
            1,
        )
        stock["苍白方块"] = 6
        original = dict(
            badge="命运徽记", dice=["翠蓝方块"] + ["苍白方块"] * 5, curios=["机兵模型"]
        )
        target = choose(original, stock, "丰饶·IX", 1)
        self.assertEqual(target["curios"], ["仿制长剑"])
        self.assertCountEqual(
            target["dice"],
            "靛青方块 乌木方块 铸铁方块·二 瑰盐方块·二 苍白方块 翠蓝方块".split(),
        )
        self.assertEqual(choose(target, stock, "丰饶·IX", 1), target)
        record = dict(visible=stock, slots=1, before=original, target=target)
        self.assertEqual(g.recovery_plan(record, target, stock, 1), original)
        five = dict(target, dice=target["dice"][:-1])
        self.assertEqual(g.recovery_plan(record, five, stock, 1), original)
        with self.assertRaises(g.Stop):
            g.recovery_plan(record, dict(target, curios=["气泡陷阱"]), stock, 1)
        with self.assertRaises(g.Stop):
            g.recovery_plan(record, target, stock, 2)
        with self.assertRaises(g.Stop):
            g.recovery_plan(dict(record, restored=True), target, stock, 1)

    def test_reordered_inventory_and_recovery(self):
        from gear_grid import Card
        from dataclasses import replace

        session = g.Session(None, None, None, Mock())
        original = ["苍白方块"] * 5 + ["翠蓝方块"]
        goal = [
            "瑰盐方块·二",
            "靛青方块",
            "乌木方块",
            "铸铁方块·二",
            "苍白方块",
            "翠蓝方块",
        ]
        cards = [Card(1, 1, n, i < 6, i) for i, n in enumerate(original + goal[:4])]

        def toggle(kind, card):
            self.assertEqual(cards[card.index], card)
            cards[card.index] = replace(card, equipped=not card.equipped)
            cards.sort(key=lambda item: not item.equipped)
            cards[:] = [replace(c, index=i) for i, c in enumerate(cards)]

        session.read = Mock(side_effect=lambda _: list(cards))
        session.toggle = Mock(side_effect=toggle)
        session.reconcile("dice", original, goal)
        self.assertCountEqual([c.name for c in cards if c.equipped], goal)
        session.reconcile("dice", goal, original)
        self.assertCountEqual([c.name for c in cards if c.equipped], original)
        self.assertEqual(session.toggle.call_count, 16)

    def test_missing_click_stops_before_save(self):
        from gear_grid import Card

        session = g.Session(None, None, None, Mock())
        session.toggle = Mock()
        session.read = Mock(
            return_value=[
                Card(1, 1, "机兵模型", True, 0),
                Card(1, 1, "仿制长剑", False, 1),
            ]
        )
        session.finish = Mock()
        with self.assertRaises(g.Stop):
            session.reconcile("curios", ["机兵模型"], ["仿制长剑"])
        session.toggle.assert_called_once()
        session.finish.assert_not_called()
