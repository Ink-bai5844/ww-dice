"""Compare plans without touching the game. Only the opposing item changes."""

from collections import Counter
from copy import deepcopy
import unittest

from counter_plan import explain_opponent
from equip_plan import choose
from planner import recommend


class CounterPlanTests(unittest.TestCase):
    def setUp(self):
        # Previously confirmed player stock, as recorded in auto-rock.log.
        self.levels = dict.fromkeys("命运徽记 深岩徽记 聚响徽记".split(), 1)
        self.current = {
            "badge": "命运徽记",
            "dice": "暗金方块 深空方块 靛青方块 乌木方块 翠蓝方块 暗绿方块".split(),
            "curios": ["机兵模型"],
        }
        self.stock = {
            **self.levels,
            **dict.fromkeys(self.current["dice"], 1),
            **dict.fromkeys(
                "铸铁方块·二 瑰盐方块·二 深黄方块 橙红方块 铅灰方块 机兵模型 仿制长剑 旧闹钟 气泡陷阱".split(),
                1,
            ),
            "苍白方块": 5,
        }
        self.enemy = {"badge": "命运徽记", "dice": ["苍白方块"] * 6, "curios": []}

    def plan(self, opponent, rule=None, badge=None):
        original = deepcopy((self.current, self.stock, self.levels, opponent))
        target = choose(
            self.current,
            self.stock,
            rule,
            1,
            badge,
            levels=self.levels,
            opponent=opponent,
        )
        self.assertEqual(original, (self.current, self.stock, self.levels, opponent))
        self.assertLessEqual(
            Counter([target["badge"], *target["dice"], *target["curios"]]),
            Counter(self.stock),
        )
        return target

    def test_only_enemy_badge_changes(self):
        self.assertEqual(self.plan(self.enemy), self.plan(None))
        flame = dict(self.enemy, badge="热焰徽记")
        self.assertEqual(self.plan(self.enemy)["curios"], ["机兵模型"])
        self.assertEqual(self.plan(flame)["curios"], ["气泡陷阱"])
        summary = explain_opponent(flame)
        self.assertIn("蓄能", summary)
        self.assertIn("等级未知", summary)
        self.assertIn(
            summary, recommend(inventory=self.stock, opponent=flame)[0]["reason"]
        )

    def test_only_enemy_dice_change(self):
        one = dict(self.enemy, dice=["黑曜方块"] + ["苍白方块"] * 5)
        two = dict(self.enemy, dice=["黑曜方块"] * 2 + ["苍白方块"] * 4)
        self.assertEqual(self.plan(one), self.plan(self.enemy))
        self.assertNotIn("铅灰方块", self.plan(one)["dice"])
        self.assertIn("铅灰方块", self.plan(two)["dice"])
        self.assertNotIn("黑曜方块", explain_opponent(two, "衡平·IV"))
        self.assertNotIn("黑曜方块", explain_opponent(two, "衡平·IX"))

    def test_only_enemy_curio_changes(self):
        durable = dict(self.enemy, curios=["摹造星声"])
        baseline = self.plan(self.enemy)
        self.assertEqual(baseline["badge"], "深岩徽记")
        response = self.plan(durable)
        self.assertEqual(response["badge"], "聚响徽记")
        self.assertEqual(response["curios"], ["旧闹钟"])
        self.assertEqual(self.plan(self.enemy), baseline)
        self.assertIn("分次", explain_opponent(durable, "律令·VII"))

    def test_inactive_effects_and_incompatible_sets(self):
        for item in ("偏斜裂隙", "燃灭引灯", "流光暂星", "静滞外壳", "蚀刻圆盘"):
            with self.subTest(item=item):
                enemy = dict(self.enemy, curios=[item])
                self.assertEqual(self.plan(enemy), self.plan(self.enemy))
                self.assertNotIn(item, explain_opponent(enemy))
        sword = dict(self.enemy, curios=["仿制长剑"])
        self.assertNotIn("仿制长剑", explain_opponent(sword, "衡平·Ⅵ"))
        dance = dict(self.enemy, badge="共舞徽记", level=3, curios=["旧闹钟"])
        self.assertNotIn("旧闹钟", explain_opponent(dance))
        self.assertIn("直伤", explain_opponent(dance))
        self.assertNotIn("直伤", explain_opponent(dance, "律令·III"))
        self.assertNotIn("直伤", explain_opponent(dict(dance, level=2)))

    def test_healing_lock_and_disabled_badges(self):
        enemy = dict(self.enemy, badge="灵药徽记", level=3)
        self.assertIn("铅灰方块", self.plan(enemy)["dice"])
        self.assertNotIn("铅灰方块", self.plan(enemy, "律令·IX")["dice"])
        self.assertEqual(self.plan(enemy, badge="聚响徽记")["badge"], "聚响徽记")
        off = self.plan(enemy, "倾覆·Ⅳ", "聚响徽记")
        self.assertEqual(off["badge"], self.current["badge"])
        self.assertEqual(off["curios"], self.current["curios"])
        with self.assertRaises(ValueError):
            self.plan(enemy, badge="灵药徽记")

    def test_effect_side_and_survival_rules(self):
        enemy = dict(self.enemy, badge="灵药徽记", level=3)
        self.assertIn("四回合", explain_opponent(enemy, "律令·I"))
        self.assertIn("治疗", explain_opponent(enemy, "衡平·V"))
        self.assertNotIn(
            "治疗", explain_opponent(enemy, {"name": "衡平·V", "side": "enemy"})
        )
        gear = dict(self.enemy, curios=["库洛洛模型"])
        stock = {"命运徽记": 1, "苍白方块": 6, "库洛洛模型": 1}
        self.assertEqual(choose(gear, stock, "律令·IX", opponent=enemy)["curios"], [])
        self.assertEqual(choose(gear, stock, "倾覆·IV", opponent=enemy), gear)

    def test_my_rank_still_matters(self):
        durable = dict(self.enemy, curios=["摹造星声"])
        self.assertEqual(self.plan(durable)["badge"], "聚响徽记")
        self.levels["深岩徽记"] = 3
        self.assertEqual(self.plan(durable)["badge"], "深岩徽记")

    def test_reject_incomplete_or_invalid_enemy(self):
        for override in (
            {"badge": "未知徽记"},
            {"badge": "暗金方块"},
            {"level": 0},
            {"level": 4},
            {"level": True},
            {"level": None},
            {"dice": ["苍白方块"] * 5},
            {"dice": ["旧闹钟"] * 6},
            {"curios": [None]},
            {"curios": ["旧闹钟"] * 2},
            {"curios": "旧闹钟 黄铜钥匙 机兵模型 仿制长剑".split()},
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                self.plan({**self.enemy, **override})
        for key in ("badge", "dice", "curios"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.plan({k: v for k, v in self.enemy.items() if k != key})
