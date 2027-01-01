import unittest
from collections import Counter

from planner import ITEMS, recommend


class PlannerTests(unittest.TestCase):
    def test_known_build(self):
        best = recommend()[0]
        self.assertEqual(best["emblem"], "深岩徽记")
        self.assertEqual(
            Counter(best["dice"]),
            {"暗金方块": 1, "暗绿方块": 2, "翠蓝方块": 1, "黑曜方块": 2},
        )
        self.assertEqual(set(best["curios"]), {"机兵模型", "旧闹钟", "气泡陷阱"})

    def test_catalog_constraints_for_each_emblem(self):
        for badge, item in ITEMS.items():
            if item["kind"] != "emblem":
                continue
            with self.subTest(badge=badge):
                (build,) = recommend(emblem=badge)
                self.assertEqual(build["emblem"], badge)
                self.assertEqual(len(build["dice"]), 6)
                self.assertLessEqual(
                    sum("legendary" in ITEMS[n]["tags"] for n in build["dice"]), 1
                )
                for name, qty in Counter(build["dice"]).items():
                    if "dual" in ITEMS[name]["tags"]:
                        self.assertEqual(qty, 2)
                    elif name != "苍白方块":
                        self.assertLessEqual(qty, 2 if name == "暗绿方块" else 1)
                self.assertEqual(len(set(build["curios"])), 3)
                for name in build["curios"]:
                    self.assertNotIn("unconfirmed", ITEMS[name]["tags"])
        self.assertEqual(len({b["emblem"] for b in recommend()}), 3)

    def test_rule_synergies(self):
        full = recommend({"name": "丰饶·Ⅸ", "side": "both"}, slots=1)[0]
        self.assertEqual(full["curios"], ["仿制长剑"])
        self.assertIn("5", full["reason"])
        self.assertEqual(recommend({"name": "丰饶·II"})[0]["emblem"], "共舞徽记")
        self.assertEqual(recommend({"name": "丰饶·I"})[0]["emblem"], "聚响徽记")
        burn = recommend({"name": "焚燃·Ⅰ", "side": "both"})[0]
        self.assertIn("摹造星声", burn["curios"])
        self.assertIn("噩梦泳圈", burn["curios"])
        for build in recommend({"name": "衡平·VI"}):
            self.assertNotIn("仿制长剑", build["curios"])
        enemy = recommend({"name": "丰饶·IX", "side": "enemy"})[0]
        self.assertEqual(enemy["curios"], recommend()[0]["curios"])
        self.assertNotIn("5会转", enemy["reason"])

    def test_effect_dependencies(self):
        (flame,) = recommend(emblem="热焰徽记")
        self.assertIn("灰岩方块·一", flame["dice"])
        self.assertIn("熔浆方块", flame["dice"])
        self.assertIn("静滞外壳", flame["curios"])
        stock = {
            "命运徽记": 1,
            "苍白方块": 6,
            "黑曜方块": 1,
            "静滞外壳": 1,
            "偏斜裂隙": 1,
            "燃灭引灯": 1,
            "流光暂星": 1,
            "机兵模型": 3,
        }
        (build,) = recommend(inventory=stock)
        self.assertEqual(build["curios"], ["机兵模型"])
        self.assertEqual(build["dice"], ["苍白方块"] * 6)
        self.assertEqual(recommend(inventory=stock, slots=0)[0]["curios"], [])

    def test_stock_limits(self):
        for stock in (
            {},
            {"苍白方块": 6},
            {"命运徽记": 1, "苍白方块": 5},
            {"热焰徽记": 1, "暗金方块": 3, "熔浆方块": 1, "苍白方块": 4},
        ):
            self.assertEqual(recommend(inventory=stock), [])
        stock = {
            "深岩徽记": 1,
            "暗绿方块": 1,
            "黑曜方块": 2,
            "翠蓝方块": 1,
            "机兵模型": 1,
            "旧闹钟": 1,
            "瑰盐方块·二": 1,
            "暗金方块": 1,
        }
        self.assertEqual(recommend(inventory=stock, emblem="命运徽记"), [])
        (build,) = recommend(inventory=stock, slots=1)
        self.assertEqual(len(build["curios"]), 1)
        self.assertEqual(len(build["dice"]), 6)
        self.assertLessEqual(Counter(build["dice"] + build["curios"]), Counter(stock))
