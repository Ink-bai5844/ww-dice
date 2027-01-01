"""Exercise the live control loop with a fake game, clock and captured UI fragments."""

import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

import equipment
import main
from vision import DISMISS, ROLL, START


def image(name):
    p = Path(__file__).parent / (name + ".png")
    return cv2.imdecode(np.frombuffer(p.read_bytes(), np.uint8), cv2.IMREAD_COLOR)


def overview(hover):
    out = np.zeros((1440, 2560, 3), np.uint8)
    for name, x, y in (
        ("header", 48, 40),
        ("active", 1024, 160),
        ("edit_saved", 1940, 1160),
        ("close_hover" if hover else "close_normal", 2360, 40),
    ):
        crop = image("gear/" + name)
        h, w = crop.shape[:2]
        out[y : y + h, x : x + w] = crop
    return out


class Opening(unittest.TestCase):
    def setUp(self):
        # The preflight itself is replayed separately in test_opponent_flow.
        rival = patch.object(
            equipment.Session,
            "inspect_opponent",
            return_value={
                "badge": "命运徽记",
                "level": 1,
                "dice": ["苍白方块"] * 6,
                "curios": [],
            },
        )
        self.rival = rival.start()
        self.addCleanup(rival.stop)
        self.detail = image("frames/challenge_ix")
        self.menu = overview(False)
        self.result = image("frames/016")
        self.roll = image("frames/002")
        self.ix = image("frames/abundance_ix")
        self.game, self.screen, self.keys, self.log = Mock(), Mock(), Mock(), Mock()
        self.keys.poll.return_value = True
        self.game.foreground.return_value = True
        self.screen.grab.return_value = self.detail
        self.now = 0
        self.clicked = []

    def elapse(self, seconds):
        self.now += seconds
        if self.now > 160:
            self.fail("Loop did not stop")

    def test_startup_only_arms_on_challenge(self):
        with (
            patch.object(main, "win") as win,
            patch("time.sleep", self.elapse),
            patch("time.monotonic", lambda: self.now),
        ):
            win.game_window.return_value = self.game
            win.Screen.return_value = self.screen
            for frame in (self.menu, self.roll, self.ix, self.result, self.detail):
                self.screen.grab.return_value = frame
                self.assertEqual(
                    main.wait_for_challenge(self.keys, self.log), frame is self.detail
                )
            self.game.foreground.return_value = False
            self.assertFalse(main.wait_for_challenge(self.keys, self.log))
            self.keys.poll.return_value = False
            self.assertFalse(main.wait_for_challenge(self.keys, self.log))
        self.game.click.assert_not_called()

    def test_f8_from_pending_editor_requires_verified_save_and_same_rival(self):
        for failure in ("save", "rival", "effect", "ok"):
            with self.subTest(failure=failure):
                self.screen.grab.return_value = self.menu.copy()
                self.game.click.reset_mock()
                self.rival.reset_mock()
                rival = self.rival.return_value
                pending = dict(
                    target={},
                    opponent=dict(rival, level=2) if failure == "rival" else rival,
                    rule=None if failure == "effect" else "丰饶·IX",
                )

                def back():
                    self.screen.grab.return_value = self.detail
                    return self.detail

                def start(bounds, x, y):
                    self.assertEqual((x, y), (START.x, START.y))
                    self.screen.grab.return_value = self.result
                    return True

                self.game.click.side_effect = start
                self.now = 0
                with (
                    patch("time.sleep", self.elapse),
                    patch("time.monotonic", lambda: self.now),
                    patch.object(main, "closable_panel", return_value=False),
                    patch.object(main, "can_change_badge", return_value=True),
                    patch.object(
                        equipment.Session, "validate_pending", return_value=pending
                    ),
                    patch.object(equipment.Session, "save_verified") as save,
                    patch.object(equipment.Session, "remember_badges"),
                    patch.object(equipment.Session, "back", side_effect=back),
                    patch.object(equipment.Session, "prepare") as prepare,
                    patch.object(equipment, "_write") as write,
                ):
                    if failure == "save":
                        save.side_effect = equipment.Stop("核验失败")
                    reason = main.play(self.game, self.screen, self.keys, self.log, 15)
                save.assert_called_once_with(pending["target"])
                prepare.assert_not_called()
                if failure == "save":
                    write.assert_not_called()
                else:
                    self.assertTrue(write.call_args.args[1]["verified"])
                if failure == "ok":
                    self.assertEqual(reason, "已到对局结果页")
                    self.game.click.assert_called_once()
                    self.rival.assert_called_once()
                else:
                    self.game.click.assert_not_called()
                    self.assertIn(
                        "核验失败" if failure == "save" else "未开始挑战", reason
                    )

    def test_mismatch_blocks_start(self):
        detail = equipment.Challenge(self.detail)
        for x, y, w, h in (
            (1635, 670, 245, 63),
            (1610, 757, 568, 121),
            (1770, 101, 260, 55),
            (90, 879, 310, 90),
        ):
            changed = self.detail.copy()
            changed[y : y + h, x : x + w] = 0
            self.assertFalse(detail.matches(changed))
        self.assertTrue(equipment.closable_panel(self.menu))
        self.assertTrue(equipment.closable_panel(overview(True)))
        self.assertFalse(equipment.closable_panel(self.detail))

    def test_double_click_without_arguments_starts_only_one_match(self):
        self.keys.quit = self.keys.scan = self.keys.equip = False
        self.keys.registered = []
        self.keys.poll.side_effect = lambda: not self.keys.paused
        self.screen.bounds = (0, 0, 2560, 1440)
        frames = iter([self.menu, self.detail, self.ix, self.roll, self.result])

        def click(bounds, x, y):
            self.clicked.append((x, y))
            self.screen.grab.return_value = next(frames)
            return True

        self.game.click.side_effect = click
        with (
            patch.object(main, "win") as win,
            patch.object(main, "Record", return_value=self.log),
            patch.object(main, "record_scan"),
            patch.object(equipment.Session, "run", return_value="已核对") as equip,
            patch("sys.argv", ["WWDice.exe"]),
            patch("time.sleep", self.elapse),
            patch("time.monotonic", lambda: self.now),
        ):
            win.game_window.return_value = self.game
            win.Screen.return_value = self.screen
            win.Hotkeys.return_value = self.keys
            self.assertEqual(main.main(), 0)
        equip.assert_called_once_with("丰饶·IX", False, False)
        self.rival.assert_called_once()
        self.assertEqual(
            self.clicked, [(220, 919), (2412, 86), (1280, 1315), DISMISS, (2084, 1200)]
        )
        self.keys.close.assert_called_once()
        self.assertEqual(self.screen.close.call_count, 2)

    def simulate(self, popup=None, changed=False, blocked=False, hold=False):
        on_return = self.detail.copy()
        if changed:
            on_return[670:733, 1635:1880] = 0
        sequence = [self.menu, on_return]
        if hold:
            sequence.append(on_return)
        if popup is not None:
            sequence.append(popup)
        sequence.extend([self.roll, self.result])

        def click(bounds, x, y):
            self.clicked.append((x, y))
            self.screen.grab.return_value = sequence.pop(0)
            return True

        self.game.click.side_effect = click
        with (
            patch("time.sleep", self.elapse),
            patch("time.monotonic", lambda: self.now),
            patch.object(equipment.Session, "run", return_value="已核对") as equip,
            patch.object(main, "record_scan") as scan,
        ):
            if blocked:
                equip.side_effect = equipment.Stop("装备核验失败")
            outcome = main.play(
                self.game, self.screen, self.keys, self.log, 15, from_detail=True
            )
            self.equipped = equip.call_args.args[0]
            self.rule = scan.call_args.args[0]["effect"] if scan.called else None
        return outcome

    def test_change_gear_then_start_then_popup(self):
        self.assertEqual(self.simulate(self.ix), "已到对局结果页")
        self.assertEqual(
            self.clicked,
            [(220, 919), (2412, 86), (START.x, START.y), DISMISS, (ROLL.x, ROLL.y)],
        )
        self.assertEqual((self.equipped, self.rule), ("丰饶·IX", "丰饶·IX"))

    def test_no_popup_with_and_without_preview(self):
        self.assertEqual(self.simulate(), "已到对局结果页")
        self.assertEqual((self.equipped, self.rule), ("丰饶·IX", "丰饶·IX"))
        self.assertNotIn(DISMISS, self.clicked)
        self.assertEqual(self.clicked[-1], (ROLL.x, ROLL.y))

    def test_no_preview_no_popup(self):
        self.detail[101:156, 1770:2030] = 0
        self.assertEqual(self.simulate(), "已到对局结果页")
        self.assertEqual((self.equipped, self.rule), (None, None))
        self.assertEqual(
            self.clicked, [(220, 919), (2412, 86), (1280, 1315), (2084, 1200)]
        )

    def test_popup_overrides_preview(self):
        self.assertEqual(self.simulate(image("frames/burn")), "已到对局结果页")
        self.assertEqual((self.equipped, self.rule), ("丰饶·IX", "焚燃·I"))

    def test_non_template_popup(self):
        strip = self.ix[839:907, 1040:1520]
        single = strip[:, 294:303].copy()
        strip[:, 290:] = 0
        for x in (294, 309, 324):
            strip[:, x : x + 9] = single
        self.assertEqual(self.simulate(self.ix), "已到对局结果页")
        self.assertEqual(self.rule, "丰饶·III")
        self.assertEqual(self.clicked.count(DISMISS), 1)

    def test_no_start_after_unverified_gear(self):
        self.assertEqual(self.simulate(blocked=True), "装备核验失败")
        self.assertEqual(self.clicked, [(220, 919)])

    def test_no_start_on_opponent_change(self):
        self.assertIn("未开始挑战", self.simulate(changed=True))
        self.assertEqual(len(self.clicked), 2)

    def test_return_recovers_from_animation_and_requires_consecutive_frames(self):
        missing = self.detail.copy()
        missing[101:156, 1770:2030] = 0
        partial = self.detail.copy()
        partial[757:878, 1610:2178] = 0
        ref = equipment.Challenge(self.detail)
        self.assertIn("特殊效果", ref.mismatch(missing))
        self.assertIn("对方方块", ref.mismatch(partial))
        with (
            patch("time.sleep", self.elapse),
            patch("time.monotonic", lambda: self.now),
        ):
            session = equipment.Session(self.game, self.screen, self.keys, self.log)
            self.screen.grab.side_effect = [
                self.menu,
                self.detail,
                partial,
                self.detail,
                self.detail,
            ]
            session.wait_detail(ref, missing)
        self.assertEqual(self.screen.grab.call_count, 5)
        self.game.point.assert_not_called()
        self.game.click.assert_not_called()

    def test_return_obeys_pause_and_stops_on_persistent_effect_change(self):
        ref = equipment.Challenge(self.detail)
        with (
            patch("time.sleep", self.elapse),
            patch("time.monotonic", lambda: self.now),
        ):
            session = equipment.Session(self.game, self.screen, self.keys, self.log)
            with patch("equipment.read_preview", return_value="倾覆·VII"):
                with self.assertRaisesRegex(
                    equipment.Stop, "未开始挑战.*丰饶·IX.*倾覆·VII"
                ):
                    session.wait_detail(ref, self.detail)
            self.assertLess(self.now, 6.5)
            self.keys.poll.return_value = False
            with self.assertRaisesRegex(equipment.Stop, "暂停"):
                session.wait_detail(ref, self.menu)
        self.game.point.assert_not_called()
        self.game.click.assert_not_called()

    def test_hover_mismatch_only_retries_reads(self):
        ref = equipment.Challenge(self.detail)
        blocked = self.detail.copy()
        blocked[757:878, 1610:2178] = 0
        self.screen.grab.side_effect = [
            self.detail,
            blocked,
            self.detail,
            self.detail,
            self.roll,
        ]
        with (
            patch("time.sleep", self.elapse),
            patch("time.monotonic", lambda: self.now),
        ):
            session = equipment.Session(self.game, self.screen, self.keys, self.log)
            actual = session.tap(
                START.name, START.x, START.y, session.detail_guard(ref)
            )
        self.assertIs(actual, self.roll)
        self.game.point.assert_called_once()
        self.game.click.assert_called_once()

    def test_start_is_never_repeated(self):
        self.assertEqual(self.simulate(hold=True), "已返回挑战详情")
        self.assertEqual(self.clicked.count((START.x, START.y)), 1)

    def test_unreadable_popup_does_not_click_through(self):
        self.ix[830:915, 1040:1520] = 0
        self.assertIn("保留弹窗", self.simulate(self.ix))
        self.assertEqual(self.clicked[-1], (START.x, START.y))
