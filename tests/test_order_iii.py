"""Selection limits, resuming a red row and crossing turn boundaries."""

from itertools import combinations, combinations_with_replacement
import unittest

from badge_icons import DEFAULT
from badge_strategy import DANCE, ECHO, ROCK, _rolls, decide_badge, score_badge
from dice import Die
from player import ORDER_III, Board, Player
from vision import BANK, REROLL, ROLL


HAND = (2, 2, 4, 4, 4, 4)


def row(hand=HAND, selected=(), points=0, red=()):
    return Board(
        "pick",
        tuple(Die(v, i * 10, 50, i in selected, i in red) for i, v in enumerate(hand)),
        hp=5400,
        points=points,
        lives=1,
    )


class OrderIII(unittest.TestCase):
    def setUp(self):
        self.p = Player()
        self.p.set_badge(ECHO, 2)
        self.p.set_effect(ORDER_III)

    def test_recover_red_or_selected_excess_then_bank_positive_score(self):
        for count in (6, 5):
            board = row(selected=range(4), red=range(4, count))
            target = self.p.action(board)
            self.assertEqual(target.name, f"取消第{count}颗")
            self.assertEqual(self.p.action(board), target)  # Pre-click recheck.
            self.p.clicked(target, board)
        self.assertIsNone(self.p.action(row(selected=range(4), points=None)))
        self.assertEqual(self.p.action(row(selected=range(4), points=300)), BANK)
        self.assertEqual(self.p.plan.indices, (0, 1, 2, 3))

    def test_four_already_valid_on_resume(self):
        self.assertEqual(self.p.action(row(selected=range(4), points=300)), BANK)

    def test_stable_invalid_pick_gets_only_one_different_alternative(self):
        self.p.action(row(selected=range(6)))
        board = row(selected=range(4), points=300, red=(3,))
        self.assertEqual(self.p.action(board).name, "取消第1颗")
        self.assertEqual(self.p.action(board).name, "取消第1颗")
        self.assertEqual(self.p.plan.indices, (2, 3, 4, 5))
        for _ in range(3):
            self.assertIsNone(self.p.action(row(selected=range(2, 6))))
        self.assertEqual(self.p.action(row(selected=range(2, 6), points=330)), BANK)
        self.p.clicked(ROLL, Board(ROLL))
        self.assertFalse(self.p.retried_pick)

    def test_no_legal_prefix_or_subset(self):
        self.p.set_badge(DEFAULT, 1)
        hand = (2, 2, 3, 3, 4, 4)
        for n in (6, 5):
            self.assertEqual(self.p.action(row(hand, range(n))).name, f"取消第{n}颗")
        self.assertIsNone(self.p.action(row(hand, range(4))))
        self.p.set_effect(None)
        self.assertEqual(self.p.action(row(hand, range(6), 1000)), REROLL)

    def test_partial_pair_stays_on_plan_then_full_pool_restored(self):
        hand = (2, 2)
        self.assertEqual(self.p.action(row(hand)).x, 0)
        self.assertEqual(self.p.action(row(hand, red=(0,))).x, 10)
        complete = row(hand, range(2), 110)
        self.assertEqual(self.p.action(complete), REROLL)
        self.p.clicked(REROLL, complete)
        self.p.action(row(points=110))
        self.assertEqual(self.p.total, 6)
        self.assertEqual(self.p.bank, 110)
        self.assertLessEqual(len(self.p.plan.indices), 4)
        self.assertFalse(self.p.retried_pick)

    def test_restricted_future_rolls_and_cache_isolation(self):
        for badge in (ROCK, ECHO, DANCE):
            normal = _rolls(6, badge, 2)[1]
            self.assertTrue(normal[:, 0].any())
            capped = _rolls(6, badge, 2, max_pick=4)[1]
            self.assertEqual(capped.shape[1], 6)
            self.assertFalse(capped[:, :2].any())
            self.assertTrue(capped[:, 2].any())
            self.assertIs(_rolls(6, badge, 2)[1], normal)

    def test_every_six_die_hand_with_badge(self):
        for badge in (ROCK, ECHO, DANCE, "热焰徽记"):
            for hand in combinations_with_replacement(range(1, 7), 6):
                plan = decide_badge(hand, badge, 2, enemy_hp=5400, max_pick=4)
                if not plan:
                    self.assertFalse(
                        any(
                            score_badge(take, badge, 2)
                            for n in range(1, 5)
                            for take in combinations(hand, n)
                        ),
                        (badge, hand),
                    )
                    continue
                self.assertTrue(1 <= len(plan.indices) <= 4)
                self.assertEqual(len(set(plan.indices)), len(plan.indices))
                self.assertGreater(plan.points, 0)
                self.assertEqual(
                    plan.points,
                    score_badge(tuple(hand[i] for i in plan.indices), badge, 2),
                )
