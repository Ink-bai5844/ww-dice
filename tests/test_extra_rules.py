"""Selection and HUD confirmation for the 35 additional environmental effects."""

from dataclasses import replace
from itertools import combinations_with_replacement
import unittest
from unittest.mock import patch

from badge_icons import DEFAULT
from badge_strategy import DANCE, ECHO, ROCK
from effect_forecast import Forecast
from effect_policy import POLICIES, Context, confirm, estimate, select, settlement
from strategy import Decision


def next_roll(gain=180, *, bust=0.4, ones=0):
    # At 500 points the default forecast is worth 0.6 * 500 + 180 = 480.
    # Keep the roll fixed to isolate a change in health, turn or stage.
    outcome = Forecast(
        gain=gain, bust=bust, combo=0, ones=ones, sum_faces=0, mean_pick=1
    )
    return patch("effect_policy.forecast", return_value=outcome)


def reroll(c, actual=500, *, left=2, take=(1,)):
    return confirm(c, take, left, actual)[0]


class ExtraRulesTests(unittest.TestCase):
    def test_hard_limits_and_confirmation_on_every_six_die_hand(self):
        for badge in (DEFAULT, ECHO, DANCE, ROCK):
            for rule in ("倾覆·I", "焚燃·V", "倾覆·II", "衡平·VI"):
                # Already enough to win under 倾覆·II, but no combo this turn.
                bank = 300 if rule == "倾覆·II" else 0
                c = Context(rule, badge, level=2, enemy=300, bank=bank)
                for hand in combinations_with_replacement(range(1, 7), 6):
                    plan = select(c, hand)
                    if plan is None:
                        continue
                    picked = tuple(hand[i] for i in plan.indices)
                    left = len(hand) - len(picked)
                    total = bank + plan.points
                    case = (rule, badge, hand, plan)
                    self.assertEqual(
                        reroll(c, total, left=left, take=picked), plan.reroll, case
                    )
                    if rule == "倾覆·I":
                        self.assertGreaterEqual(len(picked), 2, case)
                        self.assertFalse(left == 1 and plan.reroll, case)
                    elif rule == "衡平·VI":
                        self.assertNotIn(5, hand, case)
                    elif rule == "倾覆·II" or total < 500:
                        self.assertTrue(plan.reroll, case)

    def test_every_policy_can_finish_and_rejects_malformed_hands(self):
        self.assertEqual(len(POLICIES), 35)
        hand = (1, 1, 1, 2)
        for rule in POLICIES:
            with self.subTest(rule=rule):
                c = Context(rule, DEFAULT, combo=True, enemy=500, stage=1, turn=4)
                plan = select(c, hand)
                self.assertIsNotNone(plan)
                picked = tuple(hand[i] for i in plan.indices)
                self.assertGreaterEqual(plan.points, c.enemy)
                self.assertEqual(plan.points, estimate(c, picked))
                self.assertFalse(plan.reroll)
                self.assertFalse(
                    reroll(c, plan.points, left=len(hand) - len(picked), take=picked)
                )
                for invalid in ((), (0, 1), (7, 1), (1,) * 9):
                    self.assertIsNone(select(c, invalid))

    def test_burn_minimum_uses_total_preview_even_if_the_pick_looked_lethal(self):
        c = Context("焚燃·V", DEFAULT, enemy=100, bank=400)
        hand = (1, 2)
        self.assertEqual(select(c, hand), Decision((0,), 100, False))
        self.assertTrue(select(replace(c, bank=399), hand).reroll)
        self.assertTrue(reroll(c, 499, left=1))
        self.assertFalse(reroll(c, 500, left=1))

    def test_minimum_two_dice_and_no_reroll_with_only_one_left(self):
        c = Context("倾覆·I", DEFAULT)
        for hand in ((1,), (5,), (1, 2, 3, 4)):
            self.assertIsNone(select(c, hand))
        self.assertEqual(select(c, (1, 5, 3)), Decision((0, 1), 150, False))
        self.assertTrue(select(c, (1, 5)).reroll)
        pair = select(replace(c, badge=ECHO), (1, 4, 4))
        self.assertGreaterEqual(len(pair.indices), 2)

    def test_lethal_score_needs_a_previous_combo_even_above_the_score_horizon(self):
        c = Context("倾覆·II", DEFAULT, enemy=500, bank=3900)
        self.assertTrue(select(c, (1,)).reroll)
        self.assertTrue(reroll(c, 4000, left=0))
        self.assertTrue(reroll(c, 4000, left=1))
        self.assertEqual(settlement(c, (1,), 4000, False, 1), 499)
        ready = replace(c, combo=True)
        self.assertFalse(select(ready, (1,)).reroll)
        self.assertFalse(reroll(ready, 4000, left=0))

    def test_even_pick_damage_can_outweigh_a_lethal_four_of_a_kind(self):
        c = Context("倾覆·VII", DEFAULT, enemy=2000, own=444)
        hand = (1, 1, 1, 1)
        self.assertEqual(len(select(c, hand).indices) % 2, 1)
        self.assertEqual(
            select(replace(c, own=445), hand), Decision((0, 1, 2, 3), 2000, False)
        )

    def test_rejected_pattern_and_avoided_die_are_different_constraints(self):
        c = Context("倾覆·V", DEFAULT, enemy=50)
        hand = (1, 1, 5)
        # Even a 70% reduction leaves 75 for all three, versus 15 for a lone 5.
        self.assertEqual(select(c, hand, excluded=(1,)).indices, (0, 1, 2))
        self.assertEqual(select(c, (1, 1), excluded=(1,)).indices, (0, 1))
        self.assertIsNone(select(c, (1, 2), excluded=(1,)))
        self.assertEqual(select(c, hand, avoid=(0, 2)).indices, (1,))
        self.assertIsNone(select(c, hand, avoid=range(3)))

    def test_fourth_turn_deadline_never_overrides_a_real_win(self):
        c = Context("律令·I", DEFAULT, enemy=4500, bank=3900)
        for turn in (None, 1, 3, 4):
            with self.subTest(turn=turn):
                state = replace(c, turn=turn)
                self.assertEqual(select(state, (1, 2)).reroll, turn == 4)
                self.assertEqual(reroll(state, 4000, left=1), turn == 4)
                self.assertFalse(reroll(state, 4500, left=1))

    def test_revive_can_favor_a_smaller_hit_until_turn_four(self):
        c = Context("律令·IV", DEFAULT, enemy=150, enemy_max=2000, turn=3)
        hand = (1, 5, 2)
        self.assertEqual(select(c, hand), Decision((0,), 100, False))
        self.assertEqual(select(replace(c, turn=4), hand), Decision((0, 1), 150, False))

    def test_quarter_cap_uses_phase_maximum_not_remaining_hp(self):
        c = Context("律令·VII", DEFAULT, enemy=900, enemy_max=2000)
        self.assertEqual(settlement(c, (1,), 900, False, 1), 500)
        self.assertTrue(reroll(c, 490, left=0))
        self.assertFalse(reroll(c, 500, left=0))
        self.assertTrue(reroll(replace(c, enemy_max=None), 500, left=0))
        self.assertTrue(reroll(replace(c, enemy_max=2400), 500, left=0))

    def test_first_bonus_increases_only_eligible_picks_and_is_then_spent(self):
        for rule, badge, take, base in (
            ("丰饶·I", ECHO, (2, 2), 100),
            ("丰饶·II", DANCE, (2, 3, 4), 600),
        ):
            with self.subTest(rule=rule), next_roll() as lookup:
                c = Context(rule, badge, bonus=True)
                self.assertEqual(select(c, take).points, base + 200)
                self.assertFalse(lookup.call_args.args[-1])
                self.assertEqual(select(replace(c, bonus=False), take).points, base)
                self.assertEqual(select(c, (1,)).points, 100)
                self.assertTrue(lookup.call_args.args[-1])

    def test_small_bank_bonus_is_end_only_and_strictly_below_300(self):
        c = Context("丰饶·III", DEFAULT, enemy=500, bank=199)
        self.assertEqual(select(c, (1,)), Decision((0,), 100, False))
        self.assertEqual(settlement(c, (1,), 299, False, 1), 599)
        self.assertEqual(settlement(c, (1,), 300, False, 1), 300)
        self.assertFalse(reroll(c, 299, left=0))
        self.assertTrue(reroll(c, 300, left=0))

    def test_only_a_lone_two_or_six_can_be_taken_for_zero(self):
        c = Context("丰饶·IV", DEFAULT)
        for face in (2, 6):
            self.assertEqual(select(c, (face,)), Decision((0,), 0, True))
            self.assertTrue(reroll(c, 0, left=0, take=(face,)))
            self.assertIsNone(select(c, (3, face)))
            self.assertIsNone(select(replace(c, rule="丰饶·VII"), (face,)))
        for face in (3, 4):
            self.assertIsNone(select(c, (face,)))

    def test_third_keep_heal_is_valuable_only_when_injured(self):
        c = Context("丰饶·VI", DEFAULT, own=500, own_max=2000, keeps=1)
        self.assertTrue(reroll(c, 200))
        self.assertFalse(reroll(replace(c, keeps=2), 200))
        self.assertFalse(reroll(replace(c, own=2000), 200))

    def test_only_last_single_combo_grows_pool_and_it_stops_at_eight(self):
        with next_roll() as lookup:
            for total, pick, left, expected in (
                (6, (1,), 0, 7),
                (7, (1,), 0, 8),
                (8, (1,), 0, 8),
                (6, (1, 5), 0, 6),
                (6, (1,), 1, 1),
            ):
                c = Context("丰饶·VII", DEFAULT, total=total)
                reroll(c, left=left, take=pick)
                self.assertEqual(lookup.call_args.args[0], expected)

    def test_stage_healing_and_fourth_roll_award_do_not_inflate_pick_points(self):
        c = Context("丰饶·XII", DEFAULT, own=300, own_max=1800, stage=1, turn=3)
        with next_roll():
            self.assertFalse(reroll(c, left=0))
            self.assertTrue(reroll(replace(c, stage=2), left=0))
            self.assertFalse(reroll(replace(c, stage=2), left=1))
            late = replace(c, stage=3, own=1800)
            for roll in (None, 2, 3, 4):
                state = replace(late, roll=roll)
                self.assertEqual(reroll(state), roll == 3)
                self.assertEqual(estimate(state, (1,)), 100)

    def test_turn_modifiers_apply_only_to_new_points(self):
        for rule, turns in (
            ("丰饶·XII", {None: 100, 1: 70, 2: 70, 3: 100}),
            ("律令·XI", {None: 100, 1: 85, 2: 100, 3: 85}),
            ("衡平·III", {None: 100, 4: 100, 5: 130, 6: 130}),
        ):
            for turn, points in turns.items():
                with self.subTest(rule=rule, turn=turn):
                    c = Context(rule, DEFAULT, stage=1, turn=turn, bank=400, enemy=450)
                    self.assertEqual(select(c, (1,)), Decision((0,), points, False))

    def test_low_health_can_force_another_roll_but_never_past_lethal(self):
        for rule, stage, low in (
            ("丰饶·VIII", 1, 200),
            ("律令·XI", 2, 100),
            ("倾覆·III", 1, 410),
            ("衡平·II", 1, 200),
        ):
            with self.subTest(rule=rule):
                c = Context(
                    rule, DEFAULT, stage=stage, own=low, own_max=2000, enemy=4500
                )
                self.assertTrue(reroll(c, 4000))
                self.assertFalse(reroll(replace(c, own=2000), 4000))
                self.assertFalse(reroll(c, 4500))

    def test_face_sum_healing_can_favor_five_over_one_when_injured(self):
        c = Context("律令·VI", DEFAULT, own=200, own_max=1800)
        with next_roll(gain=0, bust=1):
            self.assertEqual(select(c, (1, 5), excluded=(1, 5)).indices, (1,))
            full = replace(c, own=1800)
            self.assertEqual(select(full, (1, 5), excluded=(1, 5)).indices, (0,))

    def test_verified_healing_item_changes_pair_preference_in_opposite_directions(self):
        c = Context("律令·IX", ECHO, enemy=800, enemy_max=2000)
        with next_roll(gain=0, bust=1):
            for state, pair, plain, equipped in (
                (c, 4, (1, 2), (0,)),
                (replace(c, rule="衡平·V"), 2, (0,), (1, 2)),
            ):
                hand = (1, pair, pair)
                self.assertEqual(select(state, hand, excluded=hand).indices, plain)
                gear = replace(state, gear=("沉梦安瓿",))
                self.assertEqual(select(gear, hand, excluded=hand).indices, equipped)

    def test_balance_reoptimizes_singles_and_waits_for_five_conversion(self):
        c = Context("衡平·I", DEFAULT, enemy=600)
        self.assertEqual(select(c, (1, 1, 1)), Decision((0, 1, 2), 600, False))
        changed = replace(c, rule="衡平·VI")
        self.assertIsNone(select(changed, (1, 5, 6, 6)))
        self.assertEqual(select(changed, (6, 6, 6)), Decision((0, 1, 2), 600, False))

    def test_combo_discount_is_removed_only_after_a_reroll(self):
        c = Context("衡平·VII", DEFAULT, enemy=500)
        self.assertEqual(settlement(c, (1,), 500, False, 1), 300)
        self.assertEqual(settlement(c, (1,), 500, True, 1), 500)
        self.assertTrue(reroll(c, left=0))
        self.assertFalse(reroll(replace(c, combo=True), left=0))
        # Already in combo: the next full clearance adds 20% to the carry.
        with next_roll(gain=70, bust=0.2):
            active = replace(c, combo=True, enemy=2000)
            self.assertTrue(reroll(active, left=0))
            self.assertFalse(reroll(active, left=1))

    def test_only_a_known_even_turn_grants_a_retry(self):
        for turn in (None, 1, 2, 3, 4):
            c = Context("衡平·VIII", DEFAULT, turn=turn, bank=200)
            self.assertEqual(select(c, (1, 2, 3)).reroll, turn in (2, 4))
            self.assertEqual(reroll(c, 300), turn in (2, 4))
            self.assertFalse(reroll(c, 1000))

    def test_phase_two_counts_distinct_faces_across_the_turn(self):
        c = Context("衡平·X", DEFAULT, stage=2, faces=frozenset((1, 2)), enemy=725)
        take = (1, 5, 5)
        self.assertEqual(settlement(c, take, 500, False, 2), 725)
        self.assertFalse(reroll(c, take=take))
        for stage in (None, 1):
            self.assertEqual(
                settlement(replace(c, stage=stage), take, 500, False, 2), 500
            )

    def test_even_groups_gain_points_but_self_damage_can_rule_out_a_pair(self):
        c = Context("衡平·XII", ECHO, stage=1, enemy=150, own=100)
        self.assertEqual(select(c, (1, 4, 4)).indices, (0,))
        self.assertEqual(estimate(c, (4, 4)), 150)
        self.assertEqual(estimate(replace(c, stage=2), (4, 4)), 165)

    def test_combo_heal_and_second_stage_enemy_recovery(self):
        c = Context("衡平·XIV", DEFAULT, stage=1, own=500, own_max=2000)
        with next_roll():
            self.assertTrue(reroll(c, left=0))
            full = replace(c, own=2000, enemy_max=2000, enemy=1500)
            self.assertFalse(reroll(full, left=0))
            self.assertTrue(reroll(replace(full, stage=2), left=0))

    def test_downside_can_reverse_an_otherwise_profitable_roll(self):
        with next_roll(gain=250):
            # Swapping a single die carries less uncertainty than all six.
            self.assertTrue(reroll(Context("衡平·IX", DEFAULT)))
            self.assertFalse(reroll(Context("衡平·IV", DEFAULT)))
        with next_roll(gain=230):
            self.assertFalse(reroll(Context("焚燃·III", DEFAULT)))
        with next_roll(gain=400):
            c = Context("焚燃·VI", DEFAULT, own=400)
            self.assertFalse(reroll(c))
            self.assertTrue(reroll(replace(c, own=800)))
        with next_roll(gain=300, ones=0.5):
            c = Context("倾覆·VI", DEFAULT, own=300)
            self.assertFalse(reroll(c))
            self.assertTrue(reroll(replace(c, own=800)))
