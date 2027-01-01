"""F8 interrupted editor migration, using only in-memory inventory snapshots."""

from collections import Counter
from copy import deepcopy
from dataclasses import replace
import unittest

from gear_grid import Card
from pending_loadout import checked_pending


def _rows(names, worn):
    return [
        Card(0, 0, name, i < worn, i, name == "桂冠方块")
        for i, name in enumerate(names)
    ]


class PendingLoadoutTests(unittest.TestCase):
    def setUp(self):
        # 律令·VII: replacing 深紫 with 乌木 pushed 深紫 into slot 18.
        self.levels = {"聚响徽记": 2, "灵药徽记": 2, "深岩徽记": 2, "命运徽记": 1}
        equipped = "暗金方块 黑曜方块 黑曜方块 乌木方块 铅灰方块 铅灰方块".split()
        loose = (
            "铸铁方块·二 桂冠方块 深空方块 靛青方块 瑰盐方块·二 翠蓝方块 "
            "浅绿方块 深黄方块 橙红方块 暗绿方块 暗绿方块 深紫方块"
        ).split() + ["苍白方块"] * 6
        curios = (
            "旧闹钟 摹造星声 机兵模型 仿制长剑 单车模型 赤红钥匙 晶体阵列 "
            "便携炊具 噩梦泳圈 自律机兵 烹饪声骸 气泡陷阱"
        ).split()
        self.cards = {"dice": _rows(equipped + loose, 6), "curios": _rows(curios, 2)}
        self.current = dict(badge="聚响徽记", dice=equipped, curios=curios[:2])
        before = dict(
            badge="聚响徽记",
            curios=["旧闹钟"],
            dice="暗金方块 黑曜方块 黑曜方块 铅灰方块 铅灰方块 深紫方块".split(),
        )
        target = dict(
            self.current,
            dice="暗金方块 黑曜方块 黑曜方块 铅灰方块 铅灰方块 乌木方块".split(),
        )
        old_dice = before["dice"] + ["乌木方块"] + loose[:9]
        self.record = dict(
            rule="律令·VII",
            opponent=dict(
                badge="聚响徽记",
                level=2,
                curios=["黄铜钥匙", "噩梦泳圈"],
                dice="暗金方块 乌木方块 铸铁方块·二 烟色方块 烟色方块 暗绿方块".split(),
            ),
            before=before,
            target=target,
            visible=dict(Counter([*old_dice, *curios, *self.levels])),
            levels=self.levels.copy(),
            slots=2,
            verified=False,
            restored=False,
        )

    def check(self, **overrides):
        args = dict(
            record=self.record,
            current=self.current,
            cards=self.cards,
            levels=self.levels,
            slots=2,
        )
        return checked_pending(**{**args, **overrides})

    def test_migrate_real_reordering_preserving_original_restore_record(self):
        original = deepcopy((self.record, self.current, self.cards, self.levels))
        result = self.check()
        self.assertEqual(original, (self.record, self.current, self.cards, self.levels))
        self.assertIs(result["full_inventory"], True)
        self.assertIs(result["verified"], False)
        self.assertIs(result["restored"], False)
        self.assertEqual(result["before"], self.record["before"])
        self.assertEqual(result["target"], self.record["target"])
        self.assertEqual(
            result["visible"],
            {**self.record["visible"], "暗绿方块": 2, "苍白方块": 6},
        )
        self.assertEqual(result["visible"]["桂冠方块"], 1)  # blocked, still owned
        self.assertEqual(result["visible"]["聚响徽记"], 1)  # rank 2, one emblem
        self.assertEqual(self.check(record=result), result)
        result["before"]["dice"].clear()
        self.assertEqual(self.record, original[0])

    def test_no_preview_and_unchanged_full_first_page(self):
        old = self.record["visible"].copy()
        old.pop("深紫方块")
        old["暗绿方块"] = 1
        record = dict(self.record, visible=old, before=self.current, rule=None)
        self.assertEqual(self.check(record=record)["visible"]["暗绿方块"], 2)

    def test_full_record_requires_exact_physical_counts_even_in_tail(self):
        full = self.check()
        for tail in (
            [],
            [Card(0, 0, "苍白方块", False, 23), Card(0, 0, "浅绿方块", False, 24)],
            [Card(0, 0, "橙红方块", False, 23)],
        ):
            cards = dict(self.cards, dice=self.cards["dice"][:-1] + tail)
            with self.subTest(tail=tail), self.assertRaises(ValueError):
                self.check(record=full, cards=cards)

    def test_legacy_front_displacement_requires_exact_drop_and_tail_replacement(self):
        dice = self.cards["dice"]
        variants = []
        for a, b in ((6, 15), (6, 17)):
            # Moving the replacement to the middle or displacing an unrelated
            # loose die is not the expected scroll transition.
            rows = dice.copy()
            rows[a], rows[b] = (
                replace(dice[a], name=dice[b].name),
                replace(dice[b], name=dice[a].name),
            )
            variants.append(rows)
        variants.append(dice[:17] + [replace(dice[17], name="暗绿方块")] + dice[18:])
        for rows in variants:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.check(cards=dict(self.cards, dice=rows))

    def test_short_legacy_tab_cannot_gain_unseen_items(self):
        curios = self.cards["curios"] + [Card(0, 0, "黄铜钥匙", False, 12)]
        with self.assertRaises(ValueError):
            self.check(cards=dict(self.cards, curios=curios))

    def test_both_old_and_target_must_fit_old_stock(self):
        for key in ("before", "target"):
            record = deepcopy(self.record)
            record[key]["dice"][-1] = "暗绿方块"
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.check(record=record)
        for field, value in (("聚响徽记", 2), ("铅灰方块", 1), ("桂冠方块", True)):
            visible = {**self.record["visible"], field: value}
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.check(record=dict(self.record, visible=visible))

    def test_no_partial_target_or_mismatched_card_states(self):
        for fields in (
            {"badge": "深岩徽记"},
            {"curios": ["旧闹钟"]},
            {"dice": self.record["before"]["dice"]},
            {"dice": self.current["dice"][:-1]},
        ):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                self.check(current={**self.current, **fields})
        for fields in (
            {"equipped": False},
            {"blocked": True},
            {"index": 2},
            {"name": "旧闹钟"},
            {"name": None},
        ):
            dice = self.cards["dice"].copy()
            dice[0] = replace(dice[0], **fields)
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                self.check(cards=dict(self.cards, dice=dice))

    def test_only_exact_unfinished_challenge_record_is_accepted(self):
        for key in (
            "before",
            "target",
            "opponent",
            "rule",
            "levels",
            "slots",
            "visible",
            "verified",
            "restored",
        ):
            record = self.record.copy()
            del record[key]
            with self.subTest(missing=key), self.assertRaises(ValueError):
                self.check(record=record)
        for fields in (
            {"verified": True},
            {"restored": True},
            {"verified": 0},
            {"restored": None},
            {"full_inventory": 1},
            {"slots": 2.0},
            {"rule": "丰饶·XX"},
            {"levels": {**self.levels, "命运徽记": True}},
        ):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                self.check(record={**self.record, **fields})
        for key in ("badge", "level", "dice", "curios"):
            rival = self.record["opponent"].copy()
            del rival[key]
            with self.subTest(missing=key), self.assertRaises(ValueError):
                self.check(record=dict(self.record, opponent=rival))
        with self.assertRaises(ValueError):
            self.check(slots=1)
        with self.assertRaises(ValueError):
            self.check(levels={**self.levels, "深岩徽记": 3})
