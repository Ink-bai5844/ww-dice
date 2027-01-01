"""Read saved frames and construct recommendations. These tests need no desktop."""

from collections import Counter
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import assistant_data as app
from planner import ITEMS, recommend

ROOT = Path(__file__).resolve().parents[1]


class OfflineRecognition(unittest.TestCase):
    def test_all_names_and_rules(self):
        self.assertEqual(len(app.EFFECTS), 42)
        self.assertEqual(
            Counter(i["kind"] for i in ITEMS.values()),
            {"die": 40, "curio": 47, "emblem": 7},
        )
        for name in app.EFFECTS:
            self.assertEqual(app._read_names([(name, 1)])[0], name)
        for name in ITEMS:
            self.assertEqual(app._read_names([(name, 1)])[1], [name])
        self.assertIsNone(app._read_names([("衡平·II", 1), ("丰饶·IV", 1)])[0])
        self.assertIsNone(app._read_names([("丰饶·XXV", 1)])[0])
        self.assertFalse(app._read_names([("深岩徽记", 0.48)])[1])

    def test_captured_cards_and_cropped_numerals(self):
        for key, name in (
            ("abundance-ix", "丰饶·IX"),
            ("burn", "焚燃·I"),
            ("detail", "丰饶·V"),
        ):
            result = app.read_file(ROOT / "evidence" / "rules" / (key + ".jpg"))
            self.assertEqual(result["effect"], name)
        for key, name in (
            ("modelinfo", "机兵模型"),
            ("keyinfo", "黄铜钥匙"),
            ("purple", "烟色方块"),
            ("orange", "橙红方块"),
            ("seventh", "苍白方块"),
        ):
            result = app.read_file(ROOT / "evidence" / "rules" / (key + ".jpg"))
            self.assertIn(name, result["items"])
            self.assertIsNone(result["effect"])

    def test_glyphs_without_template(self):
        for key, name in (("abundance_ix", "丰饶·IX"), ("burn", "焚燃·I")):
            raw = (ROOT / "tests" / "frames" / (key + ".png")).read_bytes()
            f = cv2.imdecode(np.frombuffer(raw, np.uint8), 1)
            self.assertEqual(app.title_rule(f), name)
            self.assertEqual(app.analyze(f)["effect"], name)

    def test_inventory_is_opt_in_and_private(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(app, "DATA", Path(folder)),
        ):
            self.assertIsNone(app.load_profile()["inventory"])
            profile = dict(
                inventory={"苍白方块": 6, "命运徽记": 1}, slots=1, emblem=None
            )
            app.save_profile(profile)
            lines = []
            app.record_scan(
                {
                    "effect": "焚燃·I",
                    "items": ["机兵模型"],
                    "text": ["unrelated nickname"],
                },
                lines.append,
            )
            self.assertEqual(app.load_profile(), profile)
            self.assertEqual(app.latest_scan()["items"], ["机兵模型"])
            self.assertNotIn("unrelated nickname", str(app.latest_scan()))
            self.assertIn("苍白方块×6", "".join(lines))
            self.assertNotIn("深岩徽记", "".join(lines))

    def test_every_rule_with_every_badge(self):
        for name, effect in app.EFFECTS.items():
            for badge in [k for k, v in ITEMS.items() if v["kind"] == "emblem"]:
                options = recommend(effect, emblem=badge)
                self.assertEqual(len(options), 1, (name, badge))
                build = options[0]
                self.assertEqual(build["emblem"], badge)
                self.assertEqual(len(build["dice"]), 6)
                self.assertLessEqual(
                    sum("legendary" in ITEMS[k]["tags"] for k in build["dice"]), 1
                )
                self.assertLessEqual(len(build["curios"]), 3)
                self.assertEqual(len(set(build["curios"])), len(build["curios"]))
                self.assertFalse(
                    any("unconfirmed" in ITEMS[k]["tags"] for k in build["curios"])
                )
                if name == "倾覆·IV":
                    self.assertEqual(build["curios"], [])
                if name == "律令·IX":
                    self.assertFalse(
                        any("heal" in ITEMS[k]["tags"] for k in build["curios"])
                    )

    def test_scan_has_no_input_path(self):
        import main

        fake = Mock()
        fake.game_window.return_value.foreground.return_value = True
        fake.Screen.return_value.grab.return_value = object()
        with (
            patch.object(main, "win", fake),
            patch.object(main, "analyze", return_value={"effect": None}),
            patch.object(main, "record_scan") as record,
        ):
            main.scan_game(lambda msg: None)
            record.assert_called_once()
        fake.Screen.return_value.close.assert_called_once()
        fake.game_window.return_value.click.assert_not_called()
        fake.game_window.return_value.point.assert_not_called()
