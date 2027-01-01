"""Expose only the final equipment of a successful, current session."""

from collections import Counter
from copy import deepcopy
import unittest
from unittest.mock import Mock, patch

import equipment as eq


class VerifiedGearTests(unittest.TestCase):
    def setUp(self):
        self.old = dict(badge="命运徽记", dice=["苍白方块"] * 6, curios=[])
        self.new = dict(
            badge="聚响徽记",
            dice=["铅灰方块"] * 2 + ["黑曜方块"] * 2 + ["暗金方块", "深紫方块"],
            curios=["旧闹钟", "摹造星声"],
        )
        self.goal = (*self.new["dice"], *self.new["curios"])
        self.stock = Counter([*self.old["dice"], *self.goal, "气泡陷阱"])
        self.levels = {"命运徽记": 1, "聚响徽记": 2}
        self.record = dict(
            before=self.old,
            target=self.new,
            visible=self.stock + Counter(self.levels.keys()),
            slots=2,
            levels=self.levels,
            verified=True,
            restored=False,
            rule="衡平·V",
            opponent={"badge": "灵药徽记"},
        )
        self.session = s = eq.Session(Mock(), Mock(), Mock(), Mock())
        self.assertEqual(s.verified_gear, ())
        self.start = self.old
        s.levels = self.levels
        s.frame = Mock()
        s.tap = Mock()
        s.back = Mock()
        s.wait_detail = Mock()
        s.inspect_opponent = Mock(return_value=self.record["opponent"])
        s.read_inventory = Mock(
            side_effect=lambda: (
                deepcopy(self.start),
                self.stock.copy(),
                self.stock.copy(),
            )
        )
        s.scan_badges = Mock()
        s.select_badge = Mock(side_effect=lambda name: setattr(s, "badge", name))
        s.reconcile = Mock(side_effect=lambda *_: setattr(s, "changed", True))
        s.verify = Mock(side_effect=lambda _: self.assertEqual(s.verified_gear, ()))
        s.finish = Mock(side_effect=lambda: self.assertEqual(s.verified_gear, ()))
        s.matches_edit = Mock(return_value=True)
        s.remember_badges = Mock()
        self.detail = Mock(rule=self.record["rule"])
        self.write = Mock()
        self.read = Mock(return_value=self.record)
        context = patch.multiple(
            eq,
            home=lambda _: False,
            panel=lambda _: False,
            editing=lambda _: True,
            can_change_badge=lambda _: True,
            locks=lambda _: 2,
            icon_area=Mock(),
            identify_icon=lambda *_: self.start["badge"],
            load_profile=lambda: {"emblem": None},
            choose=Mock(return_value=self.new),
            _json=self.read,
            _write=self.write,
            Challenge=Mock(return_value=self.detail),
        )
        context.start()
        self.addCleanup(context.stop)

    def test_prepare_exposes_equipped_copies_after_save_and_reopen(self):
        detail, message = self.session.prepare(object())
        self.assertIs(detail, self.detail)
        self.assertIn("已核对保存", message)
        self.assertEqual(self.session.finish.call_count, 2)
        self.assertEqual(self.session.verified_gear, self.goal)
        self.new["dice"].clear()
        self.assertEqual(self.session.verified_gear, self.goal)

    def test_unchanged_uses_this_live_build_and_ignores_stale_record(self):
        self.start = self.new
        self.read.return_value = dict(self.record, target=self.old)
        message = self.session.run(None)
        self.assertIn("无需更换", message)
        self.session.reconcile.assert_not_called()
        self.session.verify.assert_called_once_with(self.new)
        self.assertEqual(self.session.verified_gear, self.goal)
        self.write.assert_not_called()

    def test_restore_and_test_restore_expose_only_the_original(self):
        self.start = self.new
        self.session.run(None, restore=True)
        self.assertEqual(self.session.verified_gear, tuple(self.old["dice"]))
        self.start = self.old
        self.session.run(None, test_restore=True)
        self.assertEqual(self.session.verified_gear, tuple(self.old["dice"]))

    def test_failed_restore_does_not_publish_intermediate_target(self):
        self.session.finish.side_effect = [None, None, eq.Stop("恢复未保存")]
        with self.assertRaises(eq.Stop):
            self.session.run(None, test_restore=True)
        self.assertEqual(self.session.verified_gear, ())

    def test_resume_editor_requires_same_opponent_after_verification(self):
        s = self.session
        s.validate_pending = Mock(return_value=dict(self.record, verified=False))
        self.assertIs(s.resume_editor(object()), self.detail)
        self.assertEqual(s.verified_gear, self.goal)
        s.inspect_opponent.return_value = {"badge": "深岩徽记"}
        with self.assertRaises(eq.Stop):
            s.resume_editor(object())
        self.assertEqual(s.verified_gear, ())
        self.read.assert_not_called()

    def test_failure_cannot_reuse_an_earlier_success(self):
        self.session.run(None)
        self.assertEqual(self.session.verified_gear, self.goal)
        self.session.matches_edit.return_value = False
        with self.assertRaises(eq.Stop):
            self.session.run(None)
        self.assertEqual(self.session.verified_gear, ())
        self.assertEqual(self.read.call_count, 2)  # No fallback read on failure.

    def test_challenge_changed_after_save_does_not_publish_gear(self):
        self.session.wait_detail.side_effect = eq.Stop("挑战变化")
        with self.assertRaises(eq.Stop):
            self.session.prepare(object())
        self.assertEqual(self.session.verified_gear, ())
