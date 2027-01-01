"""Scoring, first-combination bonuses and live player wiring, without input."""

from itertools import combinations_with_replacement
import unittest

from badge_strategy import DANCE, ECHO, ROCK, decide_badge, qualifies_badge, score_badge
from dice import Die
from player import ABUNDANCE_X, Board, Player
from strategy import decide, score
from vision import ABUNDANCE_IX, BANK, REROLL, ROLL


def row(dice, selected=0, points=0, hp=2200, invalid=False):
    return Board(
        "pick",
        tuple(
            Die(v, 80 * i, 50, i < selected, invalid and i < selected)
            for i, v in enumerate(dice)
        ),
        hp,
        points,
    )


class BadgeScoring(unittest.TestCase):
    def test_rock(self):
        self.assertEqual(score_badge([1, 5], ROCK), 225)
        self.assertEqual(score_badge([1, 1, 1], ROCK), 1000)
        self.assertEqual(score_badge([4, 4, 4, 4, 5], ROCK, 2), 960 + 75)
        self.assertEqual(score_badge([1, 2, 3, 4, 5, 6], ROCK, 2), 1800)
        self.assertEqual(score_badge([1, 1, 2, 2, 3, 3], ROCK), 1000)
        self.assertEqual(score_badge([4, 4], ROCK), 0)

    def test_echo(self):
        for face, pts in enumerate([350, 100, 120, 150, 200, 250], 1):
            self.assertEqual(score_badge([face, face], ECHO), pts)
        self.assertEqual(score_badge([2, 2, 2], ECHO), 0)
        self.assertEqual(score_badge([1, 1, 5, 5], ECHO, 3), 655)
        self.assertEqual(score_badge([1, 1, 2, 2, 5], ECHO, 3), 495 + 50)
        self.assertEqual(score_badge([2, 2, 4, 4, 6, 6], ECHO), 500)
        self.assertTrue(qualifies_badge((2, 2), ECHO))
        self.assertFalse(qualifies_badge((1, 1), ROCK))
        self.assertFalse(qualifies_badge((1, 2, 3, 4, 5, 6), ECHO))

    def test_dance(self):
        self.assertEqual(score_badge([2, 2, 4, 4, 6, 6], DANCE), 0)
        self.assertEqual(score_badge([3, 3, 3], DANCE), 0)
        self.assertEqual(score_badge([4, 5, 6], DANCE), 600)
        self.assertEqual(score_badge([1, 2, 3, 4], DANCE, 2), 900)
        self.assertEqual(score_badge([2, 2, 3, 3, 4, 4], DANCE, 2), 1440)
        self.assertEqual(score_badge(range(1, 7), DANCE), 1250)
        self.assertFalse(qualifies_badge([2, 2, 3, 3, 4, 4], DANCE))

    def test_every_six_die_roll_has_a_legal_plan_or_no_scoring_subset(self):
        from itertools import combinations

        for badge in (ROCK, DANCE, ECHO):
            for hand in combinations_with_replacement(range(1, 7), 6):
                plan = decide_badge(hand, badge, 2, enemy_hp=450)
                if plan is None:
                    self.assertFalse(
                        any(
                            score_badge(c, badge, 2)
                            for n in range(1, 7)
                            for c in combinations(hand, n)
                        )
                    )
                    continue
                self.assertGreater(plan.points, 0)
                self.assertEqual(len(plan.indices), len(set(plan.indices)))
                self.assertEqual(
                    plan.points, score_badge([hand[i] for i in plan.indices], badge, 2)
                )
                if plan.points >= 450:
                    self.assertFalse(plan.reroll)

    def test_no_unseen_dynamic_bonus(self):
        for badge in ("灵药徽记", "热焰徽记", "不夜徽记"):
            for hand in ((2,), (3, 3, 3), (5, 6), (1, 2, 3, 4, 5)):
                self.assertEqual(score_badge(hand, badge), score(hand))
                self.assertEqual(decide_badge(hand, badge), decide(hand))


class BadgePlayer(unittest.TestCase):
    def test_effect_refresh_keeps_equipment_and_overrides_can_disable_it(self):
        player = Player()
        player.set_badge(ECHO, 2)
        player.set_effect(ABUNDANCE_IX)
        self.assertEqual(player.active_badge, ECHO)
        self.assertIsNotNone(player.action(row([3, 3])))
        player.set_effect("倾覆·IV")
        self.assertIsNone(player.action(row([3, 3])))
        player.set_effect(None)
        self.assertEqual(player.active_badge, ECHO)
        self.assertEqual(player.badge_level, 2)

    def test_first_pair_then_same_turn(self):
        player = Player()
        player.set_badge(ECHO, 1)
        player.set_effect(ABUNDANCE_X)
        player.clicked(ROLL, Board(ROLL))
        self.assertEqual(player.action(row([2, 2], 1, 0, invalid=True)).x, 80)
        self.assertEqual(player.plan.points, 200)
        complete = row([2, 2], 2, 200)
        player.clicked(REROLL, complete)
        self.assertFalse(player.bonus_available)
        player.action(row([2, 2], 0, 200))
        self.assertEqual(player.plan.points, 100)

    def test_shown_points_override_estimate_and_invalid_never_commits(self):
        player = Player()
        player.set_badge(ROCK, 1)
        self.assertEqual(player.action(row([5], 1, 115, 110)), BANK)
        self.assertIsNone(player.action(row([5], 1, 115, 110, True)))


if __name__ == "__main__":
    unittest.main()
