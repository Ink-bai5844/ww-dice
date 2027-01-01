"""Replay 律令·III through main.play with a click-driven 224444 hand."""

import unittest
from unittest.mock import Mock, patch

import equipment
import main
from dice import Die
from player import Board, Player, observe
from vision import BANK, DISMISS, REROLL, ROLL, START

if __package__:
    from .test_stage_play import frame, with_label
else:
    from test_stage_play import frame, with_label


RULE = "律令·III"
BADGE = ("聚响徽记", 2)
VALUES = (2, 2, 4, 4, 4, 4)
DICE = [(x, 656) for x in (941, 1077, 1213, 1347, 1483, 1619)]
CHECK = (246, 63)
COMMIT = ((BANK.x, BANK.y), (REROLL.x, REROLL.y))


class OrderResumeTests(unittest.TestCase):
    def replay(self, *, resume=True, popup=True, rule=RULE, score_override=...):
        game, screen, keys, log = Mock(), Mock(), Mock(), Mock()
        detail, roll, result = frame("challenge_ix"), frame("002"), frame("016")
        table = with_label(frame("003"))
        # Reuse only the dialog layout. The title is supplied via popup_rule.
        dialog = frame("abundance_ix")
        screen.grab.return_value = table if resume else detail
        selected = set(range(6)) if resume else set()
        player = Player()
        events = []
        clock = 0.0

        def sleep(seconds):
            nonlocal clock
            clock += seconds
            self.assertLess(clock, 40, "control loop did not terminate")

        def board(im):
            if im is not table:
                return observe(im)
            dice = tuple(
                Die(value, *DICE[i], i in selected, False)
                for i, value in enumerate(VALUES)
            )
            # The recorded HUD showed 110 for 22 and 300 for 2244. The
            # two other legal groups are synthetic alternatives for new games.
            hand = tuple(VALUES[i] for i in sorted(selected))
            scores = {(2, 2): 110, (4, 4): 150, (2, 2, 4, 4): 300, (4, 4, 4, 4): 330}
            points = scores.get(hand, 0)
            if points and score_override is not ...:
                points = score_override
            return Board("pick", dice, 5400, points, 1)

        def prepare(session, im):
            session.badge = BADGE[0]
            session.levels = {BADGE[0]: BADGE[1]}
            return equipment.Challenge(im), "已核对"

        def click(bounds, x, y):
            spot = (x, y)
            current = screen.grab.return_value
            events.append(spot)
            if current is detail:
                self.assertEqual(spot, (START.x, START.y))
                screen.grab.return_value = dialog if popup else roll
            elif current is dialog:
                self.assertEqual(spot, DISMISS)
                screen.grab.return_value = table if resume else roll
            elif current is roll:
                self.assertEqual(spot, (ROLL.x, ROLL.y))
                screen.grab.return_value = table
            elif spot == CHECK:
                self.assertTrue(resume)
                self.assertEqual(events, [CHECK])
                screen.grab.return_value = dialog
            else:
                self.assertIs(current, table)
                self.assertEqual(player.effect, RULE)
                self.assertEqual((player.badge, player.badge_level), BADGE)
                if spot in COMMIT:
                    self.assertLessEqual(len(selected), 4)
                    self.assertGreater(board(table).points or 0, 0)
                    screen.grab.return_value = result
                else:
                    self.assertIn(spot, DICE)
                    index = DICE.index(spot)
                    if index in selected:
                        selected.remove(index)
                    else:
                        self.assertLess(len(selected), 4, "selected a fifth die")
                        selected.add(index)
            return True

        game.click.side_effect = click
        with (
            patch("time.monotonic", lambda: clock),
            patch("time.sleep", sleep),
            patch.object(main, "record_scan"),
            patch.object(main, "Player", return_value=player),
            patch.object(main, "observe", board),
            patch.object(main, "popup_rule", lambda im: rule if im is dialog else None),
            patch.object(main, "resume_badge", return_value=BADGE),
            patch.object(equipment.Session, "prepare", prepare),
            patch.object(
                equipment, "read_preview", return_value="丰饶·IX" if popup else RULE
            ),
        ):
            end = main.play(game, screen, keys, log, 8, from_detail=not resume)
        return events, end

    def test_resume_verifies_rule_then_cancels_excess_before_committing(self):
        events, end = self.replay()
        self.assertEqual(end, "已到对局结果页")
        self.assertEqual(events[:-1], [CHECK, DISMISS, DICE[5], DICE[4]])
        self.assertIn(events[-1], COMMIT)

    def test_unknown_resume_rule_leaves_popup_and_dice_alone(self):
        events, end = self.replay(rule=None)
        self.assertEqual(events, [CHECK])
        self.assertIn("保留弹窗", end)

    def test_zero_or_unreadable_score_cannot_commit_or_reselect_a_fifth_die(self):
        for score in (0, None):
            with self.subTest(score=score):
                events, end = self.replay(score_override=score)
                self.assertEqual(events[:2], [CHECK, DISMISS])
                self.assertGreaterEqual(len(events[2:]), 2)
                self.assertTrue(all(spot in DICE for spot in events[2:]))
                self.assertIn("长时间", end)

    def test_new_game_uses_popup_over_preview_or_preview_alone(self):
        for popup in (True, False):
            with self.subTest(popup=popup):
                events, end = self.replay(resume=False, popup=popup)
                expected = [(START.x, START.y)]
                if popup:
                    expected.append(DISMISS)
                expected.append((ROLL.x, ROLL.y))
                self.assertEqual(events[: len(expected)], expected)
                self.assertIn(events[-1], COMMIT)
                self.assertEqual(end, "已到对局结果页")
