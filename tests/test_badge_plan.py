"""Badge planning from in-memory equipment scans. No game input."""

from copy import deepcopy
from types import MappingProxyType
import unittest

from equip_plan import choose
from planner import ITEMS, recommend


class BadgePlanTests(unittest.TestCase):
    def setUp(self):
        self.current = {"badge": "命运徽记", "dice": ["苍白方块"] * 6, "curios": []}
        self.levels = {k: 1 for k, item in ITEMS.items() if item["kind"] == "emblem"}
        self.stock = {**self.levels, "苍白方块": 6}

    def test_rank_changes_the_choice_without_changing_ownership(self):
        original = deepcopy((self.current, self.stock, self.levels))
        self.assertEqual(
            choose(self.current, self.stock, levels=self.levels)["badge"], "深岩徽记"
        )
        for badge in self.levels.keys() - {"命运徽记"}:
            with self.subTest(badge=badge):
                ranks = MappingProxyType({**self.levels, badge: 3})
                target = choose(self.current, self.stock, levels=ranks)
                self.assertEqual(target["badge"], badge)
                self.assertEqual(choose(target, self.stock, levels=ranks), target)
        self.assertEqual((self.current, self.stock, self.levels), original)

    def test_rule_uses_available_badge_and_gear(self):
        stock = {
            **self.stock,
            "黑曜方块": 2,
            "紫晶方块·一": 2,
            "偏斜裂隙": 1,
            "单车模型": 1,
        }
        for rule, badge, pair, curio in (
            ("丰饶·Ⅰ", "聚响徽记", "黑曜方块", "偏斜裂隙"),
            ("丰饶·X", "聚响徽记", "黑曜方块", "偏斜裂隙"),
            ("丰饶·II", "共舞徽记", "紫晶方块·一", "单车模型"),
        ):
            with self.subTest(rule=rule):
                target = choose(self.current, stock, rule, levels=self.levels)
                self.assertEqual(target["badge"], badge)
                self.assertEqual(target["dice"].count(pair), 2)
                self.assertEqual(target["curios"], [curio])

    def test_rank_gates_combo_and_direct_damage(self):
        # The deep-rock combo bonus and dance damage both unlock at rank 3.
        for rule, badge, other in (
            ("衡平·VII", "深岩徽记", "聚响徽记"),
            ("律令·VII", "共舞徽记", "灵药徽记"),
        ):
            for level, expected in ((2, other), (3, badge)):
                with self.subTest(rule=rule, level=level):
                    ranks = {"命运徽记": 1, badge: level, other: 1}
                    target = choose(self.current, self.stock, rule, levels=ranks)
                    self.assertEqual(target["badge"], expected)

    def test_scanned_badges_and_stock_must_both_confirm_ownership(self):
        ranks = {"命运徽记": 1, "共舞徽记": 3}
        stock = {**self.stock, "共舞徽记": 0}
        self.assertEqual(choose(self.current, stock, levels=ranks), self.current)
        for badge in ("共舞徽记", "聚响徽记"):
            with self.subTest(badge=badge), self.assertRaises(ValueError):
                choose(self.current, stock, badge=badge, levels=ranks)
        self.assertEqual(recommend(levels={}), [])

    def test_explicit_lock_and_disabled_badges(self):
        stock = {**self.stock, "机兵模型": 1, "偏斜裂隙": 1, "暗绿方块": 2}
        current = dict(self.current, badge="共舞徽记", curios=["机兵模型"])
        for rule, badge, curio in (
            ("丰饶·II", "聚响徽记", "偏斜裂隙"),
            ("倾覆·Ⅳ", "共舞徽记", "机兵模型"),
        ):
            with self.subTest(rule=rule):
                plan = choose(current, stock, rule, 1, "聚响徽记", levels=self.levels)
                self.assertEqual(plan["badge"], badge)
                self.assertEqual(plan["curios"], [curio])
                self.assertEqual(plan["dice"].count("暗绿方块"), 2)

    def test_no_guessed_level_when_scan_invalid(self):
        for ranks in (
            [],
            {},
            {"聚响徽记": 1},
            {**self.levels, "苍白方块": 1},
            {**self.levels, "未知徽记": 1},
            *({**self.levels, "聚响徽记": x} for x in (0, 4, None, True, 1.5, "2")),
        ):
            with self.subTest(ranks=ranks), self.assertRaises(ValueError):
                choose(self.current, self.stock, levels=ranks)
