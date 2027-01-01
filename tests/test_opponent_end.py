"""Check the last five rows only when the scroll thumb has reached the end."""

import unittest

import opponent

if __package__:
    from .test_opponent_reader import _normalized, _page
else:
    from test_opponent_reader import _normalized, _page


SIZES = ((2560, 1440), (1920, 1080), (1600, 900), (1366, 768), (1280, 720))
LAST = (
    ("暗金方块", 1),
    ("乌木方块", 1),
    ("铸铁方块·二", 1),
    ("烟色方块", 2),
    ("暗绿方块", 1),
)
FIRST = (("聚响徽记", 1), ("黄铜钥匙", 1), ("噩梦泳圈", 1), *LAST[:2])


def top():
    return _page("end_top")  # qty_bottom/003


def moving():
    return _page("end_moving")  # qtyfix/end, before scrolling finished


def settled():
    # Preserve the horizontal borders and background used to locate the rows.
    return _page("end_settled")  # qtyfix/settled


class OpponentEndTests(unittest.TestCase):
    def test_partial_scroll_can_already_have_legible_dice(self):
        # At 720p the original reader could recognize all five labels here.
        # The thumb must reject this position independently of OCR confidence.
        for size in SIZES:
            with self.subTest(size=size):
                frame = _normalized(moving(), size)
                position = opponent.thumb(frame)
                self.assertEqual(position, (799, 1269))
                self.assertFalse(opponent.at_bottom(position))
                self.assertIsNone(opponent.read_rows(frame, bottom=True))

    def test_eight_entries_including_hovered_numbered_die_and_quantity(self):
        expected = {
            "badge": "聚响徽记",
            "curios": ["黄铜钥匙", "噩梦泳圈"],
            "dice": "暗金方块 乌木方块 铸铁方块·二 烟色方块 烟色方块 暗绿方块".split(),
        }
        for size in SIZES:
            with self.subTest(size=size):
                upper = _normalized(top(), size)
                lower = _normalized(settled(), size)
                self.assertEqual(opponent.thumb(upper), (604, 1074))
                self.assertFalse(opponent.at_bottom(opponent.thumb(upper)))
                self.assertEqual(opponent.thumb(lower), (824, 1289))
                self.assertTrue(opponent.at_bottom(opponent.thumb(lower)))
                centers = opponent.row_centers(lower, bottom=True)
                self.assertIn(centers[-1], range(1241, 1246))
                first = opponent.read_rows(upper)
                last = opponent.read_rows(lower, bottom=True)
                self.assertEqual(first, FIRST)
                self.assertEqual(last, LAST)
                self.assertEqual(opponent.merge_rows(first, last), expected)

    def test_readable_rows_alone_cannot_prove_the_end(self):
        frame = settled()
        frame[585:1300, 905:925] = moving()[585:1300, 905:925]
        self.assertIsNone(opponent.read_rows(frame, bottom=True))
        frame[585:1300, 905:925] = 0
        self.assertIsNone(opponent.read_rows(frame, bottom=True))

    def test_missing_variant_or_multiplicity_cannot_be_guessed(self):
        for y, left, right in ((985, 439, 505), (1114, 839, 877)):
            with self.subTest(y=y):
                frame = settled()
                frame[y - 25 : y + 25, left:right] = 0
                self.assertIsNone(opponent.read_rows(frame, bottom=True))

    def test_other_list_lengths_and_missing_thumb(self):
        self.assertFalse(opponent.at_bottom(None))
        for name, expected in (
            ("top", False),
            ("rock_top", False),
            ("bottom", True),
            ("rock_bottom", True),
        ):
            with self.subTest(name=name):
                position = opponent.thumb(_page(name))
                self.assertIsNotNone(position)
                self.assertEqual(opponent.at_bottom(position), expected)
