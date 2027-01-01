"""Replay the rival preflight, including its guards and the return to gear."""

import unittest
from unittest.mock import Mock, patch

import equipment
import main
from vision import template

if __package__:
    from .test_opening import image, overview
    from .test_opponent_reader import bottom, info, top
else:
    from test_opening import image, overview
    from test_opponent_reader import bottom, info, top


class RivalFlow(unittest.TestCase):
    def setUp(self):
        self.detail = image("frames/challenge_ix")
        button = template("opponent_button")
        h, w = button.shape
        self.detail[898 : 898 + h, 2220 : 2220 + w] = button[..., None]
        self.first, self.badge, self.last = top(), info(), bottom()
        for frame in (self.first, self.badge, self.last):
            frame[170:218, 195:603] = self.detail[675:723, 1642:2050]
        self.game, self.screen, self.keys, self.log = Mock(), Mock(), Mock(), Mock()
        self.screen.grab.return_value = self.detail
        self.session = equipment.Session(self.game, self.screen, self.keys, self.log)
        self.session.run = Mock(return_value="已核对")
        self.actions = []
        self.frames = [
            self.first,
            self.badge,
            self.first,
            self.last,
            self.detail,
            overview(False),
            self.detail,
        ]

        def advance(bounds, x, y):
            self.actions.append((x, y))
            self.screen.grab.return_value = self.frames.pop(0)
            return True

        self.game.click.side_effect = self.game.wheel_down.side_effect = advance
        sleeper = patch("time.sleep")
        sleeper.start()
        self.addCleanup(sleeper.stop)

    def test_gear_is_opened_only_after_rival_has_been_verified(self):
        self.session.prepare(self.detail)
        self.assertEqual(
            self.actions,
            [
                (2315, 920),
                (420, 655),
                (1570, 1190),
                (710, 985),
                (2412, 86),
                (220, 919),
                (2412, 86),
            ],
        )
        self.game.wheel_down.assert_called_once()
        self.assertEqual(
            self.session.opponent,
            {
                "badge": "聚响徽记",
                "level": 1,
                "curios": ["晶体阵列"],
                "dice": "暗金方块 黑曜方块 黑曜方块 烟色方块 烟色方块 铅灰方块".split(),
            },
        )
        self.session.run.assert_called_once_with("丰饶·IX", False, False)

    def test_different_rival_stops_before_drilling_into_gear(self):
        self.first[170:218, 195:603] = 0
        with self.assertRaisesRegex(equipment.Stop, "同一对手"):
            self.session.prepare(self.detail)
        self.assertEqual(self.actions, [(2315, 920)])
        self.session.run.assert_not_called()

    def test_resume_inspection_from_failed_list(self):
        self.screen.grab.return_value = self.first
        self.frames.insert(0, self.detail)
        rival = self.session.inspect_opponent()
        self.assertEqual(self.actions[:2], [(2412, 86), (2315, 920)])
        self.assertEqual(self.actions[-1], (2412, 86))
        self.assertNotIn((220, 919), self.actions)
        self.assertEqual(rival["badge"], "聚响徽记")
        self.session.run.assert_not_called()

    def test_f8_from_list_rechecks_rival_before_opening_player_gear(self):
        self.screen.grab.return_value = self.first
        self.frames.insert(0, self.detail)
        with patch.object(
            equipment.Session, "run", side_effect=equipment.Stop("模拟暂停")
        ):
            reason = main.play(self.game, self.screen, self.keys, self.log, 60)
        self.assertEqual(reason, "模拟暂停")
        self.assertEqual(self.actions[:2], [(2412, 86), (2315, 920)])
        self.assertEqual(self.actions[-1], (220, 919))

    def test_f6_after_interruption_rejects_changed_name(self):
        self.first[170:218, 195:603] = 0
        self.screen.grab.return_value = self.first
        self.frames.insert(0, self.detail)
        with patch("time.monotonic", side_effect=range(50)):
            outcome = equipment.adjust(self.game, self.screen, self.keys, self.log)
        self.assertIn("未能核实同一对手", outcome)
        self.assertEqual(self.actions, [(2412, 86)])

    def test_diagnostic_names_the_unreadable_row(self):
        self.first[750:815, 275:590] = 0
        with self.assertRaisesRegex(equipment.Stop, "第 2 行名称未确认"):
            self.session.prepare(self.detail)
        self.assertEqual(self.actions, [(2315, 920)])
        self.session.run.assert_not_called()

    def test_no_button_never_falls_back_to_own_gear(self):
        self.detail[887:963, 2190:2480] = 0
        with self.assertRaisesRegex(equipment.Stop, "查看对手详情"):
            self.session.prepare(self.detail)
        self.assertEqual(self.actions, [])

    def test_scroll_without_progress_is_not_repeated(self):
        self.frames[3] = self.first
        with self.assertRaisesRegex(equipment.Stop, "滚动"):
            self.session.prepare(self.detail)
        self.game.wheel_down.assert_called_once()
        self.session.run.assert_not_called()

    def test_badge_mismatch_stops_before_adjusting(self):
        with (
            patch("equipment.read_badge_info", return_value=("深岩徽记", 1)),
            self.assertRaisesRegex(equipment.Stop, "徽记与说明不符"),
        ):
            self.session.prepare(self.detail)
        self.session.run.assert_not_called()
        self.assertEqual(self.actions, [(2315, 920), (420, 655)])

    def test_restore_does_not_depend_on_rival(self):
        self.frames = self.frames[-2:]
        self.session.prepare(self.detail, restore=True)
        self.assertEqual(self.actions, [(220, 919), (2412, 86)])
        self.session.run.assert_called_once_with("丰饶·IX", False, True)
        self.assertIsNone(self.session.opponent)

    def test_same_opponent_with_different_gear_is_rejected(self):
        self.detail[675:887, 2210:2422] = self.first[585:797, 275:487]
        after = self.detail.copy()
        after[675:887, 2210:2422] = 0
        identity = equipment.Challenge(self.detail)
        self.assertIn("徽记和收藏品", identity.mismatch(after))

    def test_short_list_with_two_pairs_and_two_singles(self):
        # Reassemble the five fully visible rows without a curio or scroll bar.
        self.first[590:1290, 911:919] = 0
        self.first[754:814, 275:885] = self.last[1235:1295, 275:885]
        self.frames.pop(3)
        self.session.prepare(self.detail)
        self.game.wheel_down.assert_not_called()
        self.assertEqual(self.session.opponent["curios"], [])
        self.assertEqual(
            self.session.opponent["dice"],
            "铅灰方块 暗金方块 黑曜方块 黑曜方块 烟色方块 烟色方块".split(),
        )

    def test_compare_plans_ignores_order_and_keeps_counts(self):
        base = dict(
            badge="聚响徽记", dice=["苍白方块"] * 4 + ["黑曜方块"] * 2, curios=[]
        )
        new = dict(base, dice=base["dice"][::-1])
        self.assertIn("相同", equipment.plan_difference(base, new))
        new["dice"][:2] = ["铅灰方块"] * 2
        self.assertEqual(
            equipment.plan_difference(base, new),
            "方块 黑曜方块、黑曜方块 → 铅灰方块、铅灰方块",
        )
