"""Compare the two visible inventory pages before and after equipping 乌木方块."""

from collections import Counter
import unittest

import cv2

from gear_grid import grid

if __package__:
    from .test_blocked_grid import SIZES, panel as original_panel
    from .test_gear_grid import fixture
else:
    from test_blocked_grid import SIZES, panel as original_panel
    from test_gear_grid import fixture


def panel():
    # reorder/panel, retaining the same status and caption strips as blocked_grid.
    return fixture("reordered_grid", 100, 270)


class ReorderedGridTests(unittest.TestCase):
    def test_equipped_slots_and_shifted_inventory_after_reordering(self):
        original, reordered = original_panel(), panel()
        old_six = "暗金方块 黑曜方块 黑曜方块 铅灰方块 铅灰方块 深紫方块".split()
        new_six = "暗金方块 黑曜方块 黑曜方块 乌木方块 铅灰方块 铅灰方块".split()
        # The two numbered dice display truncated names in both views.
        shared = [None, "桂冠方块", "深空方块", "靛青方块", None]
        shared += "翠蓝方块 浅绿方块 深黄方块 橙红方块".split()

        for size in SIZES:
            with self.subTest(size=size):
                before = grid(cv2.resize(cv2.resize(original, size), (2560, 1440)))
                after = grid(cv2.resize(cv2.resize(reordered, size), (2560, 1440)))
                for cards, equipped, blocked in (
                    (before, old_six, 8),
                    (after, new_six, 7),
                ):
                    self.assertEqual([c.index for c in cards], list(range(16)))
                    self.assertEqual(
                        [c.index for c in cards if c.equipped], list(range(6))
                    )
                    self.assertEqual([c.name for c in cards if c.equipped], equipped)
                    self.assertEqual([c.index for c in cards if c.blocked], [blocked])
                    self.assertEqual(cards[blocked].name, "桂冠方块")
                    self.assertFalse(cards[blocked].equipped)

                old_names = [c.name for c in before]
                new_names = [c.name for c in after]
                self.assertEqual(old_names[6:], ["乌木方块", *shared])
                self.assertEqual(new_names[6:], [*shared, "暗绿方块"])
                # These counts describe the visible page only.
                old, new = Counter(old_names), Counter(new_names)
                self.assertEqual(old - new, {"深紫方块": 1})
                self.assertEqual(new - old, {"暗绿方块": 1})
