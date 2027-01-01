"""Read real hover titles and ensure retries never cause a second input."""

from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import equipment as eq
from gear_grid import grid
from vision import template

if __package__:
    from .test_curio_labels import NAMES, page
else:
    from test_curio_labels import NAMES, page


def hovered(index):
    frame = page(index == 11)
    data = (Path(__file__).parent / "gear" / "curio_titles.png").read_bytes()
    strips = cv2.imdecode(np.frombuffer(data, np.uint8), 1)
    frame[201:261, 844:1166] = np.vsplit(strips, len(NAMES))[index]
    part = template("gear_curio_text")
    h, w = part.shape
    frame[470 : 470 + h, 857 : 857 + w] = part[..., None]
    return frame


class CurioDetailTests(unittest.TestCase):
    def test_all_twelve_titles(self):
        for i, expected in enumerate(NAMES):
            frame = hovered(i)
            for size in [
                (2560, 1440),
                (1920, 1080),
                (1600, 900),
                (1366, 768),
                (1280, 720),
            ]:
                with self.subTest(expected=expected, size=size):
                    scaled = cv2.resize(cv2.resize(frame, size), (2560, 1440))
                    self.assertEqual(eq.detail_name(scaled, "curios"), expected)

    def test_missing_first_glyph_header_or_conflict(self):
        for y, end, x, right in [(206, 256, 849, 892), (470, 517, 857, 1018)]:
            frame = hovered(11)
            frame[y:end, x:right] = 0
            self.assertIsNone(eq.detail_name(frame, "curios"))
        with patch(
            "equipment.line",
            side_effect=[("募造星声", 0.86), ("摹造星声", 0.96), ("赝作星声", 0.98)],
        ):
            self.assertIsNone(eq.detail_name(hovered(11), "curios"))

    def setUp(self):
        self.session = eq.Session(Mock(), Mock(), Mock(), Mock())
        self.card = grid(page(), "curios")[5]
        self.session.hover = Mock(return_value=page())
        self.session.frame = Mock(return_value=hovered(5))
        guard = patch.dict(eq.TABS, {"curios": lambda im: True})
        guard.start()
        self.addCleanup(guard.stop)

    def tearDown(self):
        self.session.game.click.assert_not_called()
        self.session.game.point.assert_not_called()

    def test_sixth_title_appears_after_hover(self):
        _, name = self.session.hover_title(self.card, "curios")
        self.assertEqual(name, "晶体阵列")
        self.session.hover.assert_called_once()
        self.session.frame.assert_called_once()

    def test_lost_pointer_or_unknown_item_stops(self):
        self.session.game.on_target.return_value = False
        with self.assertRaisesRegex(eq.Stop, "鼠标位置"):
            self.session.hover_title(self.card, "curios")
        self.session.game.on_target.return_value = True
        self.session.frame.return_value = page()
        with self.assertRaisesRegex(eq.Stop, "第 6 格名称"):
            self.session.hover_title(self.card, "curios")

    def test_unknown_last_card_at_720p_requires_matching_detail(self):
        def resized(im):
            return cv2.resize(cv2.resize(im, (1280, 720)), (2560, 1440))

        frame = resized(page())
        cards = grid(frame, "curios")
        self.assertIsNone(cards[-1].name)
        self.session.hover.return_value = resized(hovered(11))
        result = self.session.identify(frame, cards, "curios")
        self.assertEqual([card.name for card in result], NAMES)
        self.session.hover.assert_called_once()

    def test_wait_for_full_last_row_before_identifying(self):
        cards = grid(page(), "curios")
        self.session.switch = Mock(return_value=page())
        self.session.identify = Mock(side_effect=lambda frame, slots, kind: slots)
        with patch("equipment.grid", side_effect=[cards[:10], cards, cards, cards]):
            self.assertEqual(self.session.read("curios"), cards)
        self.assertEqual(self.session.identify.call_count, 2)
        self.session.hover.assert_not_called()

    def test_inspection_never_closes_an_existing_editor(self):
        self.session.tap = Mock()
        with self.assertRaisesRegex(eq.Stop, "未确认挑战详情"):
            self.session.inspect_curios()
        self.session.tap.assert_not_called()

    def test_diagnostic_only_navigates_and_hovers(self):
        s = self.session
        s.tap = Mock()
        s.read = Mock(return_value=grid(page(), "curios"))
        s.hover.side_effect = [hovered(i) for i in range(12)]
        s.wait_detail = Mock()
        with (
            patch("equipment.Challenge") as challenge,
            patch("equipment.can_change_badge", return_value=True),
            patch("equipment.closable_panel", return_value=True),
            patch("equipment.challenge", return_value=True),
        ):
            s.inspect_curios()
        s.read.assert_called_once_with("curios")
        self.assertEqual(s.hover.call_count, 12)
        self.assertEqual(
            [call.args[1:3] for call in s.tap.call_args_list],
            [(220, 919), (2055, 1250), (2412, 86), (2412, 86)],
        )
        s.wait_detail.assert_called_once_with(
            challenge.return_value, s.tap.return_value
        )
