"""Offline control-loop and state transitions for the challenge tutorial and 丰饶·X."""

import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

import main
from dice import Die
from player import ABUNDANCE_X, Board, Player
from strategy import Decision
from vision import BANK, DISMISS, REROLL, ROLL, START, STAGE_TUTORIAL, template


def frame(name):
    raw = (Path(__file__).parent / "frames" / (name + ".png")).read_bytes()
    out = cv2.imdecode(np.frombuffer(raw, np.uint8), 1)
    if name in ("002", "015"):
        # The old test frames mask the player's badge. Restore just this UI region.
        icon = (Path(__file__).parent / "gear" / "hud_base.png").read_bytes()
        out[1110:1270, 181:341] = cv2.imdecode(np.frombuffer(icon, np.uint8), 1)
    return out


def example_popup():
    # Build X from the same font in the IX fixture. Not a genuine X capture.
    f = frame("abundance_ix")
    strip = f[839:907, 1040:1520]
    cross = strip[:, 306:342].copy()
    strip[:, 290:] = 0
    strip[:, 293:329] = cross
    return f


def with_label(f):
    text = template("effect_label")
    h, w = text.shape
    f[100 : 100 + h, 184 : 184 + w] = text[..., None]
    return f


def with_lives(f, n):
    two, one = np.hsplit(frame("heart_tutorial"), 2)
    f[364:428, 1769:1833] = two if n == 2 else one
    return f


def row(values, lives, points, *, selected=0, hp=3200):
    dice = tuple(
        Die(v, 900 + i * 135, 656, i < selected, False) for i, v in enumerate(values)
    )
    return Board("pick", dice, hp, points, lives)


class Turns(unittest.TestCase):
    def setUp(self):
        self.p = Player()
        self.p.set_effect(ABUNDANCE_X)

    def roll(self, lives):
        b = Board(ROLL, lives=lives)
        self.p.clicked(self.p.action(b), b)

    def test_first_bonus_once_and_bank_resets(self):
        p = self.p
        self.roll(2)
        a = row((2, 2, 3, 3, 4, 4), 2, 1100, selected=6)
        p.action(a)
        p.clicked(REROLL, a)
        self.assertEqual(
            (p.bank, p.bonus_available, p.combo_active), (1100, False, False)
        )
        b = row((2, 2, 3, 3, 4, 4), 2, 1100)
        p.action(b)
        self.assertEqual(p.plan.points, 1000)
        p.clicked(BANK, b)
        self.assertEqual((p.lives, p.bank, p.bonus_available), (2, 0, True))

    def test_final_phase_combo_then_use_actual_display(self):
        p = self.p
        self.roll(2)
        self.roll(1)
        a = row((1, 1, 2, 2, 3, 3), 1, 1100, selected=6, hp=5000)
        p.clicked(REROLL, a)
        self.assertEqual(
            (p.lives, p.combo_active, p.bonus_available, p.bank), (1, True, False, 1265)
        )
        b = row((1, 2, 3, 4, 6, 6), 1, 1290)
        p.action(b)
        self.assertEqual(p.bank, 1290)
        p.clicked(REROLL, row((5,), 1, 1350, selected=1))
        self.assertEqual(p.bank, 1350)
        self.roll(1)
        self.assertEqual((p.combo_active, p.bonus_available, p.bank), (False, True, 0))
        p.clicked(START, Board(START))
        self.assertIsNone(p.effect)
        self.assertIsNone(p.lives)

    def test_single_bar_change_drops_old_plan_without_ending_match(self):
        self.roll(2)
        self.p.action(row((5, 5, 5, 5), 2, 0))
        self.p.action(Board(None))
        self.assertEqual(self.p.lives, 2)
        plan = Decision((0, 1, 2, 3), 1100, False)
        with patch("player.decide_x", return_value=plan) as choose:
            self.p.action(row((5, 5, 5, 5), 1, 0))
            self.assertTrue(choose.call_args.kwargs["final_phase"])
        self.assertEqual(
            self.p.action(row((5, 5, 5, 5), 1, 1100, selected=4, hp=1100)), BANK
        )

    def test_rejoin_does_not_assume_prior_bonus_or_combo(self):
        self.p.action(row((5, 5, 5, 5), 1, 560))
        self.assertFalse(self.p.bonus_available)
        self.assertFalse(self.p.combo_active)
        self.assertEqual(self.p.plan.points, 1000)
        self.assertEqual(self.p.bank, 560)

    def test_estimate_never_overrides_lethal_display(self):
        self.roll(1)
        self.assertEqual(self.p.action(row((1,), 1, 125, selected=1, hp=105)), BANK)
        self.assertEqual(self.p.action(row((5,), 1, 0, selected=1, hp=45)), None)


class StageControl(unittest.TestCase):
    def play(self, frames):
        game, screen, keys, log = Mock(), Mock(), Mock(), Mock()
        clicks = []
        screen.grab.return_value = frames[0]

        def click(bounds, x, y):
            clicks.append((x, y))
            if len(clicks) < len(frames):
                screen.grab.return_value = frames[len(clicks)]
            return True

        game.click.side_effect = click
        clock = [0.0]

        def sleep(amount):
            clock[0] += amount
            if clock[0] > 40:
                self.fail("loop never finished")

        with (
            patch("time.monotonic", lambda: clock[0]),
            patch("time.sleep", sleep),
            patch.object(main, "record_scan"),
        ):
            reason = main.play(game, screen, keys, log, 12)
        return clicks, reason, [call.args[0] for call in log.call_args_list]

    def test_intro_only_once_and_after_popup(self):
        roll = with_label(frame("002"))
        clicks, end, logs = self.play(
            [example_popup(), frame("stage_tutorial"), roll, frame("016")]
        )
        self.assertEqual(end, "已到对局结果页")
        self.assertEqual(
            clicks, [DISMISS, (STAGE_TUTORIAL.x, STAGE_TUTORIAL.y), (ROLL.x, ROLL.y)]
        )
        self.assertTrue(any("专用策略" in s and ABUNDANCE_X in s for s in logs))

    def test_resume_from_real_burn_viii_popup(self):
        popup = frame("burn_viii")
        clicks, end, logs = self.play([popup, with_label(frame("002")), frame("016")])
        self.assertEqual(end, "已到对局结果页")
        self.assertEqual(clicks, [DISMISS, (ROLL.x, ROLL.y)])
        self.assertTrue(any("焚燃·VIII" in text and "300" in text for text in logs))
        popup[1011:1061, 1444:1524] = 0
        clicks, end, _ = self.play([popup])
        self.assertEqual(clicks, [])
        self.assertIn("保留弹窗", end)

    def test_abundance_one_direct_and_reopened_popup(self):
        popup, roll = frame("abundance_i"), with_label(frame("002"))
        for start in ([], [roll]):
            with self.subTest(on_board=bool(start)):
                clicks, end, logs = self.play(start + [popup, roll, frame("016")])
                prior = [(246, 63)] if start else []
                self.assertEqual(clicks, prior + [DISMISS, (ROLL.x, ROLL.y)])
                self.assertEqual(end, "已到对局结果页")
                self.assertTrue(any("丰饶·I " in s and "200" in s for s in logs))
        popup[1019:1050, 1440:1506] = 0
        clicks, end, _ = self.play([popup])
        self.assertEqual(clicks, [])
        self.assertIn("保留弹窗", end)

    def test_resume_equilibrium_two_from_popup_or_board(self):
        roll, popup = with_label(frame("002")), frame("equilibrium_ii")
        for already_on_board in (False, True):
            with self.subTest(already_on_board=already_on_board):
                start = [roll] if already_on_board else []
                clicks, end, logs = self.play(start + [popup, roll, frame("016")])
                expected = [(246, 63)] if already_on_board else []
                self.assertEqual(clicks, expected + [DISMISS, (ROLL.x, ROLL.y)])
                self.assertEqual(end, "已到对局结果页")
                self.assertTrue(any("衡平·II" in s and "10%" in s for s in logs))

    def test_unconfirmed_equilibrium_two_never_clicks(self):
        for damage, reason in (
            (np.s_[1007:1068, 1370:1470], "正文"),
            (np.s_[839:907, 1342:1355], "罗马数字"),
        ):
            popup = frame("equilibrium_ii")
            popup[damage] = 0
            clicks, end, _ = self.play([popup])
            self.assertEqual(clicks, [])
            self.assertIn("保留弹窗", end)
            self.assertIn(reason, end)

    def test_resume_from_tutorial_without_prior_record(self):
        roll = with_label(frame("002"))
        clicks, end, logs = self.play(
            [frame("stage_tutorial"), roll, example_popup(), roll, frame("016")]
        )
        self.assertEqual(end, "已到对局结果页")
        self.assertEqual(clicks, [(1280, 1315), (246, 63), DISMISS, (2084, 1200)])
        self.assertTrue(any("接管时核实" in s and ABUNDANCE_X in s for s in logs))

    def test_missing_effect_dialog_never_rolls(self):
        clicks, end, _ = self.play([with_label(frame("002"))])
        self.assertIn("未投掷", end)
        self.assertEqual(clicks, [(246, 63)])

    def test_unknown_badge_never_rolls_on_resume(self):
        roll = frame("002")
        roll[1110:1270, 181:341] = 0
        clicks, end, _ = self.play([roll])
        self.assertIn("未识别我方徽记", end)
        self.assertEqual(clicks, [])

    def test_after_bank_recheck_same_rule_then_roll_next_bar(self):
        first = with_lives(frame("015"), 2)
        last = with_lives(frame("002"), 1)
        clicks, end, logs = self.play(
            [example_popup(), first, example_popup(), last, frame("016")]
        )
        self.assertEqual(end, "已到对局结果页")
        self.assertEqual(clicks, [DISMISS, (BANK.x, BANK.y), DISMISS, (ROLL.x, ROLL.y)])
        self.assertTrue(any("第一阶段" in s for s in logs))
        self.assertTrue(any("第二阶段" in s for s in logs))
        self.assertTrue(any("最后一条血" in s for s in logs))

    def test_after_bank_conflicting_tier_stops(self):
        first = with_lives(frame("015"), 2)
        clicks, end, _ = self.play([example_popup(), first, frame("abundance_ix")])
        self.assertIn("弹窗发生变化", end)
        self.assertEqual(clicks, [DISMISS, (BANK.x, BANK.y)])

    def test_three_stage_policy_confirms_only_after_each_bank(self):
        # The 3-heart numeral and XII title are simulated. Exercise the
        # actual game loop with two distinct stage changes and a final roll.
        first = frame("015")
        second = with_lives(frame("015"), 2)
        last = with_lives(frame("002"), 1)
        read = main.observe

        def observe(im):
            board = read(im)
            return replace(board, lives=3) if im is first else board

        dialog = example_popup()
        with (
            patch.object(main, "observe", observe),
            patch.object(
                main, "popup_rule", lambda im: "丰饶·XII" if im is dialog else None
            ),
        ):
            clicks, end, logs = self.play(
                [dialog, first, dialog, second, dialog, last, frame("016")]
            )
            self.assertEqual(end, "已到对局结果页")
            self.assertEqual(
                clicks,
                [
                    DISMISS,
                    (BANK.x, BANK.y),
                    DISMISS,
                    (BANK.x, BANK.y),
                    DISMISS,
                    (ROLL.x, ROLL.y),
                ],
            )
            self.assertEqual(sum("复核阶段效果" in log for log in logs), 2)
            self.assertTrue(any("第 3 阶段" in log for log in logs))
            clicks, end, _ = self.play([dialog, first, dialog, dialog])
            self.assertIn("弹窗发生变化", end)
            self.assertEqual(clicks, [DISMISS, (BANK.x, BANK.y), DISMISS])

    def test_stuck_intro_is_not_clicked_twice(self):
        clicks, end, _ = self.play([frame("stage_tutorial")])
        self.assertIn("未重复确认", end)
        self.assertEqual(clicks, [(1280, 1315)])

    def test_tutorial_cannot_start_challenge(self):
        clicks, end, _ = self.play([frame("stage_tutorial"), frame("challenge_ix")])
        self.assertEqual(end, "已返回挑战详情")
        self.assertEqual(clicks, [(1280, 1315)])
