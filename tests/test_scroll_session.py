"""Replay a second scroll notch before accepting the eight-entry loadout."""

import unittest
from unittest.mock import Mock, patch

import equipment
from vision import template

if __package__:
    from .test_opening import image
    from .test_opponent_end import moving, settled, top
    from .test_opponent_reader import info
else:
    from test_opening import image
    from test_opponent_end import moving, settled, top
    from test_opponent_reader import info


class ScrollSessionTests(unittest.TestCase):
    def setUp(self):
        self.detail = image("frames/challenge_ix")
        button = template("opponent_button")
        h, w = button.shape
        self.detail[898 : 898 + h, 2220 : 2220 + w] = button[..., None]
        first, self.middle, last = top(), moving(), settled()
        for frame in (first, self.middle, last):
            frame[170:218, 195:603] = self.detail[675:723, 1642:2050]

        # Reuse the real 聚响徽记 popup while keeping this rival's list intact.
        badge = first.copy()
        badge[200:1290, 905:1105] = info()[200:1290, 905:1105]
        self.screen = Mock()
        self.screen.grab.return_value = self.detail
        self.session = equipment.Session(Mock(), self.screen, Mock(), Mock())
        self.steps = [
            ("click", 2315, 920, first),
            ("click", 420, 655, badge),
            ("click", 1570, 1190, first),
            ("wheel", 710, 985, self.middle),
            ("wheel", 710, 985, last),
            ("click", 2412, 86, self.detail),
        ]

        def advance(action, x, y):
            self.assertTrue(self.steps, "Unexpected input after returning to challenge")
            kind, expected_x, expected_y, frame = self.steps.pop(0)
            self.assertEqual((action, x, y), (kind, expected_x, expected_y))
            self.screen.grab.return_value = frame
            return True

        game = self.session.game
        game.click.side_effect = lambda bounds, x, y: advance("click", x, y)
        game.wheel_down.side_effect = lambda bounds, x, y: advance("wheel", x, y)
        sleeper = patch("time.sleep")
        sleeper.start()
        self.addCleanup(sleeper.stop)

    def test_scrolls_past_partial_position_then_returns_with_six_dice(self):
        rival = self.session.inspect_opponent()
        self.assertEqual(self.steps, [])
        self.assertIs(self.screen.grab.return_value, self.detail)
        self.assertEqual(self.session.game.wheel_down.call_count, 2)
        self.assertEqual(
            rival,
            {
                "badge": "聚响徽记",
                "level": 1,
                "curios": ["黄铜钥匙", "噩梦泳圈"],
                "dice": "暗金方块 乌木方块 铸铁方块·二 烟色方块 烟色方块 暗绿方块".split(),
            },
        )

    def test_changed_rival_at_partial_position_blocks_second_scroll(self):
        title = self.middle[170:218, 195:603]
        title[:, 141:188] = title[:, :47]  # Only the fourth character changes.
        with self.assertRaisesRegex(equipment.Stop, "对手"):
            self.session.inspect_opponent()
        self.session.game.wheel_down.assert_called_once()
        self.assertIs(self.screen.grab.return_value, self.middle)
