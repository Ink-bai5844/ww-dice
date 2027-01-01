"""Offline carousel replay. Neither the desktop nor the user's profile is accessed."""

from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import badge_icons as icons
import badge_vision as vision
import equipment as eq
from gear_grid import Card
from vision import template


BASE, ROCK, ECHO = "命运徽记", "深岩徽记", "聚响徽记"
BADGES = (BASE, ROCK, ECHO)
SIZES = ((2560, 1440), (1920, 1080), (1280, 720))
OPEN, NEXT, PREV, CONFIRM = (2378, 606), (1586, 696), (289, 696), (2270, 1268)
SAVE, REOPEN = (2060, 1250), (2055, 1254)


def crop(frame, name, x, y):
    data = (Path(__file__).parent / "gear" / (name + ".png")).read_bytes()
    part = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    h, w = part.shape[:2]
    frame[y : y + h, x : x + w] = part


def controls(*buttons):
    frame = np.zeros((1440, 2560, 3), np.uint8)
    for name, x, y in (("gear_panel", 65, 44), *buttons):
        part = template(name)
        h, w = part.shape
        frame[y : y + h, x : x + w] = part[..., None]
    return frame


def selector(page, *, single=False):
    # badge_more/001..003. The three selector icons already ship as UI templates.
    tag = icons.BUILTIN[BADGES[page]]
    buttons = [
        ("gear_choose", 293, 133),
        ("gear_next", 2201, 1240),
        ("badge_icon_" + tag, 2169, 264),
    ]
    if page > 0:
        buttons.append(("badge_left", 259, 652))
    if page < 2 and not single:
        buttons.append(("badge_right", 1556, 650))
    frame = controls(*buttons)
    crop(frame, "badge_" + tag + "_text", 1760, 146)
    if single:
        crop(frame, "badge_single_dots", 912, 1026)  # badge/003
    else:
        crop(frame, "badge_" + tag + "_dots", 832, 1026)
    return frame


def editor(name):
    frame = controls(
        ("gear_done", 1962, 1211),
        ("gear_preset", 1470, 1122),
        ("gear_dice", 205, 171),
        ("gear_bag", 556, 171),
        ("gear_lock", 2207, 943),
        ("gear_lock3", 2174, 1083),
    )
    # badge_now/001 and badge_rock/007, including the change button.
    crop(frame, "badge_" + icons.BUILTIN[name] + "_edit", 2212, 356)
    return frame


def six_dice(kind):
    if kind == "curios":
        return []
    return [Card(0, 0, "苍白方块", True, i) for i in range(6)]


def prior_record():
    old = dict(badge=BASE, dice=["苍白方块"] * 6, curios=[])
    levels = dict.fromkeys(BADGES, 1)
    return dict(
        before=old,
        target=dict(old, badge=ROCK),
        visible={**levels, "苍白方块": 6},
        levels=levels,
        slots=1,
        verified=True,
        restored=False,
    )


class BadgeVisionTests(unittest.TestCase):
    def test_real_names_levels_and_page_markers(self):
        for count in (1, 3):
            for page in range(count):
                original = selector(page, single=count == 1)
                for size in SIZES:
                    with self.subTest(count=count, page=page, size=size):
                        frame = cv2.resize(cv2.resize(original, size), (2560, 1440))
                        self.assertEqual(vision.read_badge(frame), (BADGES[page], 1))
                        self.assertEqual(len(vision.badge_pages(frame)), count)
                        self.assertEqual(vision.active_page(frame), page)

    def test_incomplete_or_ambiguous_selector(self):
        frame = selector(1)
        self.assertFalse(vision.badges(frame[:-1]))
        self.assertEqual(vision.badge_pages(frame[:-1]), ())
        frame[1240:1302, 2201:2341] = 0
        self.assertIsNone(vision.read_badge(frame))
        frame[1026:1066, 991:1031] = 0
        self.assertEqual(vision.badge_pages(frame), ())
        for level in (0, 195, 255):
            with self.subTest(level=level):
                frame = selector(1)
                x = 932 if level == 0 else 853
                frame[1041:1051, x - 5 : x + 5] = level
                self.assertIsNone(vision.active_page(frame))

    def test_ocr_must_report_an_emblem_and_current_rank(self):
        frame = selector(0)
        for name, rank, expected in (
            ((BASE, 0.88), ("当前等级：1", 1), None),
            (("苍白方块", 1), ("当前等级：1", 1), None),
            ((BASE, 1), ("当前等级：2", 0.88), None),
            ((BASE, 1), ("下一等级：2", 1), None),
            ((BASE, 1), ("当前等级：4", 1), None),
            ((BASE, 1), ("当前等级：12", 1), None),
            (("命运 徽记", 1), ("当前等级： ３", 1), (BASE, 3)),
        ):
            with (
                self.subTest(name=name, rank=rank),
                patch.object(vision, "line", side_effect=[name, rank]),
            ):
                self.assertEqual(vision.read_badge(frame), expected)

    def test_tilted_icons_and_ambiguous_matches(self):
        refs = {n: icons.selector_icon(selector(i)) for i, n in enumerate(BADGES)}
        for name in (BASE, ROCK):
            original = editor(name)
            for size in SIZES:
                with self.subTest(name=name, size=size):
                    frame = cv2.resize(cv2.resize(original, size), (2560, 1440))
                    self.assertTrue(eq.can_change_badge(frame))
                    self.assertFalse(vision.badges(frame))
                    area = icons.icon_area(frame)
                    self.assertEqual(icons.identify_icon(area, refs), name)
                    self.assertIsNone(icons.identify_icon(area, {ECHO: refs[ECHO]}))
                    self.assertIsNone(
                        icons.identify_icon(area, {**refs, ECHO: refs[name]})
                    )
                    self.assertIsNone(icons.identify_icon(np.zeros_like(area), refs))

    def test_hud_only_uses_rank_for_matching_saved_icon(self):
        frame = np.zeros((1440, 2560, 3), np.uint8)
        crop(frame, "hud_base", 181, 1110)
        refs = {n: icons.selector_icon(selector(i)) for i, n in enumerate(BADGES)}
        with patch.object(icons, "_write") as write:
            icons.save_badges({BASE: 3, ROCK: 2}, refs)
        saved = write.call_args.args[1]
        with patch.object(icons, "_json", return_value=saved):
            self.assertEqual(icons.resume_badge(frame), (BASE, 3))
            for stale in (saved[ROCK], [True, saved[BASE][1]], [3, "bad base64!"]):
                saved[BASE] = stale
                self.assertEqual(icons.resume_badge(frame), (BASE, 1))
            self.assertIsNone(icons.resume_badge(np.zeros_like(frame)))


class BadgeSessionTests(unittest.TestCase):
    def setUp(self):
        self.session = eq.Session(Mock(), Mock(), Mock(), Mock())
        self.screen = self.session.screen
        self.game = self.session.game
        self.records = []
        for context in (
            patch("equipment.time.sleep"),
            patch("equipment._json", return_value={}),
            patch(
                "equipment._write",
                side_effect=lambda _, r: self.records.append(deepcopy(r)),
            ),
            patch("equipment.save_badges"),
            patch("equipment.load_profile", return_value={"emblem": None}),
        ):
            context.start()
            self.addCleanup(context.stop)

    def replay(self, start, *steps):
        """Run real pre-click guards and advance only on the expected coordinates."""
        pending = list(steps)
        self.screen.grab.return_value = start

        def click(bounds, x, y):
            self.assertTrue(pending, f"unexpected click {(x, y)}")
            expected, frame = pending.pop(0)
            self.assertEqual((x, y), expected)
            self.screen.grab.return_value = frame
            return True

        self.game.click.side_effect = click
        self.addCleanup(self.assertEqual, pending, [])

    def test_single_badge_never_uses_an_arrow(self):
        original = editor(BASE)
        self.replay(original, (OPEN, selector(0, single=True)), (CONFIRM, original))
        self.session.inspect_badges()
        self.assertEqual(self.session.levels, {BASE: 1})
        self.assertEqual(self.records, [])

    def test_covered_end_markers_cannot_fake_a_single_page(self):
        frame = selector(1)
        frame[1026:1066, 832:872] = 0
        frame[1026:1066, 991:1031] = 0
        self.replay(frame)
        with self.assertRaises(eq.Stop):
            self.session.scan_badges()
        self.game.point.assert_not_called()
        self.game.click.assert_not_called()

    def test_inspection_restores_editor_icon_even_if_selector_opens_elsewhere(self):
        original = editor(BASE)
        first, middle, last = map(selector, range(3))
        self.replay(
            original,
            (OPEN, middle),
            (PREV, first),
            (NEXT, middle),
            (NEXT, last),
            (PREV, middle),
            (PREV, first),
            (CONFIRM, original),
        )
        self.session.inspect_badges()
        self.assertEqual(self.session.levels, dict.fromkeys(BADGES, 1))
        self.assertEqual(self.session.badge, BASE)
        self.assertEqual(self.records, [])

    def test_changed_icon_under_pointer_prevents_confirmation(self):
        frame = selector(0, single=True)
        self.replay(frame)
        self.session.scan_badges()

        def swap_icon(*args):
            frame[264:365, 2169:2287] = template("badge_icon_rock")[..., None]
            return True

        self.game.point.side_effect = swap_icon
        with self.assertRaisesRegex(eq.Stop, "点击前复核"):
            self.session.select_badge(BASE)
        self.game.click.assert_not_called()

    def test_bad_page_never_repeats_the_arrow(self):
        for issue in ("missing", "duplicate", "blank", "stuck"):
            with self.subTest(issue=issue):
                session = eq.Session(self.game, self.screen, Mock(), Mock())
                frame = selector(1)
                if issue == "missing":
                    frame[1026:1066, 991:1031] = 0
                elif issue == "duplicate":
                    crop(frame, "badge_base_text", 1760, 146)
                elif issue == "blank":
                    frame[264:365, 2169:2287] = 0
                else:
                    frame = selector(0)
                self.replay(selector(0), (NEXT, frame))
                with self.assertRaises(eq.Stop):
                    session.scan_badges()

    def test_hovered_swap_arrows_still_require_editor_controls(self):
        screen = editor(BASE)
        crop(screen, "badge_hovering", 2325, 558)
        self.assertLess(eq.similarity(screen, "gear_badge", 2340, 570), 0.81)
        for size in (*SIZES, (1600, 900), (1366, 768)):
            with self.subTest(size=size):
                frame = cv2.resize(cv2.resize(screen, size), (2560, 1440))
                self.assertTrue(eq.can_change_badge(frame))
                frame[1180:1330, 1930:2300] = 0
                self.assertFalse(eq.can_change_badge(frame))
        screen[557:655, 2324:2441] = 0
        self.assertFalse(eq.can_change_badge(screen))

    def test_wrong_editor_after_confirmation_never_saves(self):
        frame = selector(0, single=True)
        self.replay(frame, (CONFIRM, editor(ROCK)))
        self.session.scan_badges()
        with self.assertRaisesRegex(eq.Stop, "未保存"):
            self.session.select_badge(BASE)
        self.assertEqual(self.records, [])

    def test_badge_only_change_reopens_and_restores_original(self):
        self.session.badge_override = ROCK
        self.session.read = six_dice
        base, rock = editor(BASE), editor(ROCK)
        first, middle, last = map(selector, range(3))
        panel = controls(("gear_edit", 2009, 1222), ("gear_active", 1042, 178))
        self.replay(
            base,
            (OPEN, first),
            (NEXT, middle),
            (NEXT, last),
            (PREV, middle),
            (CONFIRM, rock),
            (SAVE, panel),
            (REOPEN, rock),
            (SAVE, panel),
            (REOPEN, rock),
            (OPEN, middle),
            (PREV, first),
            (CONFIRM, base),
            (SAVE, panel),
            (REOPEN, base),
            (SAVE, panel),
        )
        self.session.run(None, test_restore=True)
        self.assertEqual(self.session.badge, BASE)
        before, saved, restored = self.records
        self.assertFalse(before["verified"])
        self.assertEqual(saved["before"]["badge"], BASE)
        self.assertEqual(saved["target"]["badge"], ROCK)
        self.assertEqual(saved["levels"], dict.fromkeys(BADGES, 1))
        self.assertTrue(saved["verified"])
        self.assertTrue(restored["restored"])

    def test_separate_restore_only_marks_record_after_reopening_with_original_icon(
        self,
    ):
        record = prior_record()
        base, rock = editor(BASE), editor(ROCK)
        first, middle, last = map(selector, range(3))
        panel = controls(("gear_edit", 2009, 1222), ("gear_active", 1042, 178))
        steps = (
            (OPEN, first),
            (NEXT, middle),
            (NEXT, last),
            (PREV, middle),
            (PREV, first),
            (CONFIRM, base),
            (SAVE, panel),
        )
        with patch("equipment._json", return_value=record):
            self.replay(rock, *steps, (REOPEN, rock))
            self.session.read = six_dice
            with self.assertRaisesRegex(eq.Stop, "重新进入后"):
                self.session.run(None, restore=True)
            self.assertEqual(self.records, [])

            fresh = eq.Session(self.game, self.screen, Mock(), Mock())
            fresh.read = six_dice
            self.replay(rock, *steps, (REOPEN, base), (SAVE, panel))
            fresh.run(None, restore=True)
            self.assertEqual(fresh.badge, BASE)
            self.assertEqual(self.records, [dict(record, restored=True)])

    def test_unavailable_lock_returns_to_original_without_saving(self):
        self.session.badge_override = ROCK
        self.session.read = six_dice
        base = editor(BASE)
        self.replay(base, (OPEN, selector(0, single=True)), (CONFIRM, base))
        with self.assertRaisesRegex(ValueError, "指定徽记"):
            self.session.run(None)
        self.assertEqual(self.records, [])

    def test_restore_rejects_unrelated_badge_and_handles_legacy_records(self):
        record = prior_record()
        old, goal, stock = record["before"], record["target"], record["visible"]
        self.assertEqual(eq.recovery_plan(record, goal, stock, 1), old)
        with self.assertRaises(eq.Stop):
            eq.recovery_plan(record, dict(goal, badge=ECHO), stock, 1)
        legacy = dict(before=old, target=old, visible={BASE: 1, "苍白方块": 6}, slots=1)
        self.assertEqual(eq.recovery_plan(legacy, old, stock, 1), old)
        with self.assertRaises(eq.Stop):
            eq.recovery_plan(legacy, goal, stock, 1)
