import unittest
from itertools import combinations_with_replacement
from pathlib import Path

import cv2
import numpy as np

from dice import Die, read_dice
from player import Board, Player, observe
from strategy import decide, score
from vision import START, ROLL, BANK, REROLL, BURN_I


def frame(name):
    path = Path(__file__).parent / "frames" / f"{name}.png"
    return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)


class Scoring(unittest.TestCase):
    def test_abundance_no_full_roll_bust(self):
        # Without 1 or 5, seven dice must include a triple or three pairs.
        count = 0
        for hand in combinations_with_replacement(range(1, 7), 7):
            plan = decide(hand, enemy_hp=1600, total_dice=7)
            self.assertIsNotNone(plan, hand)
            self.assertGreater(plan.points, 0, hand)
            self.assertEqual(plan.points, score(hand[i] for i in plan.indices), hand)
            count += 1
        self.assertEqual(count, 792)

    def test_game_table(self):
        for text, expected in [
            ("1", 100),
            ("5", 50),
            ("15", 150),
            ("13", 0),
            ("44", 0),
            ("111", 1000),
            ("222", 200),
            ("4444", 800),
            ("55555", 2000),
            ("666666", 4800),
            ("12345", 500),
            ("23456", 750),
            ("123456", 1500),
            ("223344", 1000),
            ("113355", 1000),
            ("333115", 550),
            ("1222", 300),
        ]:
            self.assertEqual(score(map(int, text)), expected, text)

    def test_bust_and_lethal(self):
        self.assertIsNone(decide((2, 2, 3, 4, 6)))
        self.assertTrue(decide((1, 2, 2, 3, 4, 6)).reroll)
        self.assertFalse(decide((1, 2, 2, 3, 4, 6), bank=1000, enemy_hp=1050).reroll)
        self.assertEqual(decide((2, 3, 4, 6, 6, 6), enemy_hp=216).indices, (3, 4, 5))

    def test_all_standard_rolls(self):
        for n in range(1, 7):
            for hand in combinations_with_replacement(range(1, 7), n):
                d = decide(hand, bank=100, enemy_hp=700)
                if d:
                    self.assertEqual(len(set(d.indices)), len(d.indices))
                    self.assertGreater(d.points, 0)
                    self.assertEqual(d.points, score(hand[i] for i in d.indices))
                    if d.points >= 600:
                        self.assertFalse(d.reroll)
                else:
                    self.assertTrue(all(v not in (1, 5) and hand.count(v) < 3 for v in hand))
                    self.assertNotEqual(sorted(map(hand.count, set(hand))), [2, 2, 2])


class Table(unittest.TestCase):
    def test_burn_popup(self):
        raw = frame("burn")
        for scale in (160, 120, 80):
            small = cv2.resize(raw, (scale * 16, scale * 9), interpolation=cv2.INTER_AREA)
            self.assertEqual(observe(cv2.resize(small, (2560, 1440))).phase, BURN_I)
        # Both the specific rule and the dismiss instruction must be visible.
        for x, y, w, h in (
            (1153, 41, 250, 78),
            (1152, 838, 246, 143),
            (715, 1008, 295, 56),
            (1207, 1013, 77, 47),
            (1150, 1310, 260, 44),
        ):
            incomplete = raw.copy()
            incomplete[y : y + h, x : x + w] = 0
            self.assertIsNone(Player().action(observe(incomplete)))

    def test_burn_changes_play_for_this_challenge(self):
        rule = observe(frame("burn"))
        p = Player()
        row = tuple(Die(i, 0, 0, i == 1, False) for i in (1, 2, 3, 4))
        picked = Board("pick", row, 2000, 100)
        self.assertEqual(p.action(picked), REROLL)
        self.assertEqual(p.action(rule), BURN_I)
        p.clicked(BURN_I, rule)
        self.assertEqual(p.action(picked), BANK)
        p.clicked(BANK, picked)
        p.clicked(ROLL, Board(ROLL))
        self.assertEqual(p.action(picked), BANK)
        p.clicked(START, Board(START))
        self.assertEqual(p.action(picked), REROLL)

    def test_abundance_remaining_and_reset(self):
        def picked(values, count, points):
            row = tuple(Die(v, 0, 0, i < count, False) for i, v in enumerate(values))
            return Board("pick", row, 1600, points)

        p = Player()
        # Three pairs and a single 1 clear all seven, so a full reroll is available.
        clear = picked((1, 2, 2, 3, 3, 4, 4), 7, 1125)
        self.assertEqual(p.action(clear), REROLL)
        p.clicked(REROLL, clear)
        self.assertEqual((p.total, p.bank), (7, 1125))
        # With only 475 HP worth of further damage needed, take the winning hand.
        win = picked((2, 3, 4, 5, 6, 6, 6), 0, 1125)
        p.action(win)
        self.assertFalse(p.plan.reroll)
        self.assertGreaterEqual(p.plan.points + p.bank, win.hp)

        p.new_turn()
        # A six-die straight leaves one non-scoring die and no combo.
        partial = picked((1, 2, 3, 4, 5, 6, 2), 6, 1500)
        self.assertEqual(p.action(partial), BANK)
        self.assertEqual(p.total, 7)
        p.clicked(BANK, partial)
        self.assertEqual((p.total, p.bank), (6, 0))

    def test_mimi_capture(self):
        # Recorded UI regions only. Scaling is a regression test, not live coverage.
        for scale in (160, 120, 80):
            player = Player()
            expected = [
                START,
                ROLL,
                941,
                1077,
                1347,
                1483,
                1619,
                BANK,
                ROLL,
                941,
                1077,
                1213,
                1483,
                1619,
                BANK,
                None,
            ]
            points = [None, None, 0, 125, 250, 0, 0, 850, None, 0, 125, 250, 1000, 1050, 1100, None]
            for i, action in enumerate(expected, 1):
                with self.subTest(scale=scale, frame=i):
                    f = frame(f"{i:03}")
                    if scale < 160:
                        small = cv2.resize(f, (scale * 16, scale * 9), interpolation=cv2.INTER_AREA)
                        f = cv2.resize(small, (2560, 1440))
                    b = observe(f)
                    t = player.action(b)
                    self.assertEqual(b.points, points[i - 1])
                    if b.phase == "pick":
                        self.assertEqual(b.hp, 1600 if i < 9 else 750)
                    if isinstance(action, int):
                        self.assertEqual(t.x, action)
                    else:
                        self.assertEqual(t, action)
                    if t:
                        player.clicked(t, b)
                    else:
                        self.assertEqual(b.phase, "finished")

    def test_reroll_and_five(self):
        p = Player()
        combo = observe(frame("combo"))
        self.assertEqual(p.action(combo), REROLL)
        p.clicked(REROLL, combo)
        self.assertEqual(p.bank, 1000)
        b = observe(frame("five"))
        self.assertEqual(b.values, (1, 1, 1, 3, 3))
        self.assertEqual((b.points, b.hp), (125, 475))
        self.assertEqual(p.action(b).x, 1009)

    def test_no_action(self):
        for name in ("motion", "opponent", "016"):
            self.assertIsNone(Player().action(observe(frame(name))))
        f = frame("003")
        f[732:836, 1040:1110] = 0
        self.assertFalse(read_dice(f))
        self.assertIsNone(Player().action(observe(f)))
        self.assertIsNone(Player().action(observe(np.zeros_like(f))))


if __name__ == "__main__":
    unittest.main()
