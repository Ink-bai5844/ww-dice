"""All fixtures are in memory. Do not interact with a real equipment screen."""

from collections import Counter
from copy import deepcopy
import unittest

from equip_plan import choose
from planner import recommend


class EquipPlanTests(unittest.TestCase):
    def setUp(self):
        self.stock = {
            "命运徽记": 1,
            "深岩徽记": 1,
            "苍白方块": 6,
            "黑曜方块": 2,
            "暗绿方块": 2,
            "翠蓝方块": 1,
            "暗金方块": 1,
            "星痕方块": 1,
            "机兵模型": 1,
            "仿制长剑": 1,
            "旧闹钟": 1,
            "气泡陷阱": 1,
        }
        self.old = {
            "badge": "命运徽记",
            "dice": [
                "苍白方块",
                "星痕方块",
                "黑曜方块",
                "暗绿方块",
                "苍白方块",
                "暗绿方块",
            ],
            "curios": ["机兵模型"],
        }

    def test_matches_top_plan_with_minimum_replacements(self):
        original = deepcopy((self.old, self.stock))
        target = choose(self.old, self.stock, slots=3)
        best = recommend(inventory=self.stock, slots=3)[0]
        self.assertEqual(target["badge"], best["emblem"])
        for key in ("dice", "curios"):
            old, new = self.old[key], target[key]
            self.assertCountEqual(new, best[key])
            common = sum((Counter(old) & Counter(new)).values())
            self.assertEqual(sum(a == b for a, b in zip(old, new)), common)
        self.assertEqual(target["dice"][1], "暗金方块")
        self.assertEqual(target["curios"][0], "机兵模型")
        self.assertEqual((self.old, self.stock), original)
        self.assertEqual(choose(target, self.stock, slots=3), target)

    def test_effect_and_badge(self):
        for effect in ("丰饶·Ⅸ", {"name": "丰饶·IX", "side": "both"}):
            target = choose(self.old, self.stock, effect, badge="命运徽记")
            self.assertEqual(target["badge"], "命运徽记")
            self.assertEqual(target["curios"], ["仿制长剑"])
        disabled = choose(self.old, self.stock, "倾覆·IV")
        self.assertEqual(disabled["curios"], self.old["curios"])
        self.assertEqual(disabled["badge"], self.old["badge"])

    def test_zero_or_empty_slots(self):
        current = {"badge": "命运徽记", "dice": ["苍白方块"] * 6, "curios": []}
        stock = {"命运徽记": 1, "苍白方块": 6, "机兵模型": 1}
        self.assertEqual(choose(current, stock, slots=0), current)
        self.assertEqual(choose(current, stock, slots=3)["curios"], ["机兵模型"])
        with self.assertRaises(ValueError):
            choose(current, {**stock, "苍白方块": 5})

    def test_no_invented_inventory(self):
        for stock in (
            None,
            {},
            {**self.stock, "暗绿方块": 1},
            {**self.stock, "旧闹钟": True},
            {**self.stock, "未识别": 1},
            {**self.stock, "机兵模型": -1},
        ):
            with self.subTest(stock=stock), self.assertRaises(ValueError):
                choose(self.old, stock)
        for data in (
            dict(slots=4),
            dict(slots=0),
            dict(badge="共舞徽记"),
            dict(effect="丰饶·XV"),
            dict(effect={}),
        ):
            with self.subTest(data=data), self.assertRaises(ValueError):
                choose(self.old, self.stock, **data)

    def test_reject_incomplete_or_impossible_slots(self):
        for fields in (
            {"badge": "机兵模型"},
            {"dice": self.old["dice"][:-1]},
            {"dice": [None] + self.old["dice"][1:]},
            {"dice": ["暗金方块"] + self.old["dice"][1:]},
            {"curios": ["机兵模型", "机兵模型"]},
            {"curios": [None]},
        ):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                choose({**self.old, **fields}, self.stock, slots=2)

    def test_no_feasible_build(self):
        current = {
            "badge": "命运徽记",
            "dice": ["苍白方块"] * 5 + ["黑曜方块"],
            "curios": [],
        }
        stock = {"命运徽记": 1, "苍白方块": 5, "黑曜方块": 1}
        with self.assertRaises(ValueError):
            choose(current, stock)
