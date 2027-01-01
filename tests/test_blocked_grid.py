"""Keep disabled dice in their real inventory slots without inferring missing cards."""

import unittest

import cv2

from gear_grid import clickable, grid
from planner import ITEMS

if __package__:
    from .test_gear_grid import fixture
else:
    from test_gear_grid import fixture


SIZES = ((2560, 1440), (1920, 1080), (1600, 900), (1366, 768), (1280, 720))


def panel():
    # slotfix/panel: only captions, rarity bands, status symbols and left rims.
    return fixture("blocked_grid", 100, 270)


class BlockedGridTests(unittest.TestCase):
    def test_disabled_ninth_die_does_not_renumber_the_inventory(self):
        original = panel()
        for size in SIZES:
            with self.subTest(size=size):
                frame = cv2.resize(cv2.resize(original, size), (2560, 1440))
                cards = grid(frame)
                self.assertEqual([c.index for c in cards], list(range(16)))
                self.assertEqual([c.index for c in cards if c.blocked], [8])
                self.assertEqual([c.index for c in cards if c.equipped], list(range(6)))
                ninth = cards[8]
                self.assertEqual(ninth.name, "桂冠方块")
                self.assertIn("legendary", ITEMS[ninth.name]["tags"])
                self.assertTrue(ninth.blocked)
                self.assertFalse(ninth.equipped)
                self.assertFalse(clickable(frame, ninth))
                # A second legendary die is active. Rarity alone cannot block it.
                self.assertEqual(cards[0].name, "暗金方块")
                self.assertFalse(cards[0].blocked)

    def test_dim_caption_with_missing_or_obscured_symbol_is_not_a_card(self):
        for right in (145, 171):
            with self.subTest(right=right):
                frame = panel()
                frame[731:782, 122:right] = 0
                cards = grid(frame)
                self.assertEqual(
                    [c.index for c in cards], [i for i in range(16) if i != 8]
                )
                self.assertFalse(any(c.blocked for c in cards))

    def test_unmarked_dark_label_is_not_filled_from_an_adjacent_blocked_die(self):
        frame = panel()
        frame[879:935, 293:461] = frame[879:935, 118:286]
        cards = grid(frame)
        self.assertEqual([c.index for c in cards], [i for i in range(16) if i != 9])
        self.assertEqual([c.index for c in cards if c.blocked], [8])

    def test_visible_restriction_cannot_supply_a_missing_name(self):
        frame = panel()
        frame[897:930, 122:282] = 0
        card = grid(frame)[8]
        self.assertEqual(card.index, 8)
        self.assertTrue(card.blocked)
        self.assertIsNone(card.name)
        self.assertFalse(clickable(frame, card))

    def test_click_guard_rechecks_current_symbol_and_caption(self):
        frame = panel()
        tenth = grid(frame)[9]
        self.assertTrue(clickable(frame, tenth))
        # The previously readable slot has just acquired a restriction.
        frame[727:783, 293:346] = frame[727:783, 118:171]
        self.assertFalse(clickable(frame, tenth))
        # Even if the symbol disappears, a dim caption still blocks input.
        frame[727:783, 293:346] = 0
        frame[879:935, 293:461] = frame[879:935, 118:286]
        self.assertFalse(clickable(frame, tenth))

    def test_blocked_state_follows_the_card_in_a_different_slot(self):
        frame = panel()
        ninth = frame[726:935, 112:286]
        last = frame[944:1153, 637:811]
        ninth[:], last[:] = last.copy(), ninth.copy()
        cards = grid(frame)
        self.assertEqual([c.index for c in cards], list(range(16)))
        self.assertEqual([c.index for c in cards if c.blocked], [15])
        self.assertEqual(cards[15].name, "桂冠方块")
        self.assertFalse(cards[15].equipped)
