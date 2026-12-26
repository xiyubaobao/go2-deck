"""Rehearse line correction with synthetic camera frames and a virtual clock."""
from dataclasses import replace
import unittest

from control.line_follow import MAX_FRAME_AGE, LineConfig, LineResult, detect_line
from control.rehearsal import Rehearsal
from tests.test_line_vision import scene


STRAIGHT = LineResult(0., True, "已识别连续路线")


def feed(run, result, start, count):
    targets = []
    for tick in range(start, start + count):
        stamp = tick / 10
        targets.append(run.update(replace(result, received=stamp), stamp))
    return targets


class RehearsalTests(unittest.TestCase):
    def setUp(self):
        self.config = LineConfig()
        self.run = Rehearsal(self.config)

    def test_waits_for_three_distinct_frames_and_does_not_ramp_on_repeats(self):
        self.assertIsNone(self.run.update(None, 0.))
        self.assertFalse(self.run.stopped)
        self.assertEqual(feed(self.run, STRAIGHT, 0, 2), [None, None])
        self.assertIsNone(self.run.update(replace(STRAIGHT, received=.1), .15))
        self.assertEqual(self.run.valid_count, 2)
        target = self.run.update(replace(STRAIGHT, received=.2), .2)
        self.assertAlmostEqual(target.vx, .06)
        self.assertEqual(target.yaw, 0.)
        self.assertEqual(self.run.update(replace(STRAIGHT, received=.2), .29), target)
        self.assertEqual(self.run.valid_count, 3)
        self.assertAlmostEqual(feed(self.run, STRAIGHT, 3, 1)[0].vx, .12)

    def test_detected_bends_turn_slow_and_recover_smoothly(self):
        straight = detect_line(scene("straight"), self.config)
        for kind, sign in (("left", 1), ("right", -1)):
            with self.subTest(kind=kind):
                run = Rehearsal(self.config)
                cruise = feed(run, straight, 0, 10)[-1]
                bend = detect_line(scene(kind), self.config)
                turning = feed(run, bend, 10, 6)
                recovery = feed(run, straight, 16, 6)
                self.assertGreater(sign * turning[-1].yaw, 0.)
                self.assertLess(turning[-1].vx, cruise.vx)
                self.assertLess(turning[-1].vx, recovery[0].vx)
                self.assertLess(recovery[0].vx, cruise.vx)
                self.assertAlmostEqual(recovery[-1].vx, cruise.vx)
                self.assertAlmostEqual(recovery[-1].yaw, cruise.yaw)
                last = cruise
                for target in turning + recovery:
                    self.assertEqual(target.vy, 0.)
                    self.assertLessEqual(abs(target.vx - last.vx), .060001)
                    self.assertLessEqual(abs(target.yaw - last.yaw), .150001)
                    last = target

    def test_documented_right_bend_and_turn_limit(self):
        bend = replace(STRAIGHT, error=.1, heading=.2)
        target = feed(self.run, bend, 0, 10)[-1]
        self.assertAlmostEqual(target.yaw, -.323)
        self.assertAlmostEqual(target.vx, .178875)
        sharp = replace(STRAIGHT, heading=.9)
        target = feed(self.run, sharp, 10, 10)[-1]
        self.assertEqual(target.yaw, -self.config.turn_limit)
        self.assertEqual(target.vx, .25 * self.config.speed)

    def test_offset_still_slows_when_heading_cancels_turn(self):
        offset = replace(STRAIGHT, error=.56, heading=-.4)
        target = feed(self.run, offset, 0, 10)[-1]
        self.assertAlmostEqual(target.yaw, 0.)
        self.assertLess(target.vx, self.config.speed)

    def test_gap_fork_and_expiry_end_the_run_until_restart(self):
        for kind, reason in (("gap", "中断"), ("fork", "分叉")):
            with self.subTest(kind=kind):
                run = Rehearsal(self.config)
                self.assertIsNotNone(feed(run, STRAIGHT, 0, 6)[-1])
                bad = detect_line(scene(kind, .6), self.config)
                self.assertIsNone(run.update(bad, .6))
                self.assertIsNone(run.target)
                self.assertEqual(feed(run, STRAIGHT, 7, 5), [None] * 5)
                self.assertIn(reason, run.reason)
                self.assertTrue(run.stopped)
                self.assertEqual(run.valid_count, 0)
        self.assertIsNotNone(feed(self.run, STRAIGHT, 12, 3)[-1])
        same = replace(STRAIGHT, received=1.4)
        self.assertIsNotNone(self.run.update(same, 1.4 + MAX_FRAME_AGE))
        self.assertIsNone(self.run.update(same, 1.41 + MAX_FRAME_AGE))
        self.assertIn("过期", self.run.reason)
        self.assertIsNone(self.run.target)

    def test_stops_on_missing_corrupt_or_discontinuous_input(self):
        fresh = replace(STRAIGHT, received=.3)
        faults = (
            (None, .3),
            (replace(fresh, received=.15), .3),  # reversed frame order
            (replace(fresh, received=.31), .3),  # future frame
            (replace(fresh, received=.51), .51),  # fresh but after a dropout
            (replace(fresh, received=.15), .15),  # clock went backwards
            (replace(fresh, received=float("nan")), .3),
            (replace(fresh, error=float("nan")), .3),
            (replace(fresh, heading=float("inf")), .3),
            (fresh, float("nan")),
            (replace(fresh, received=.2, valid=False, message=""), .3),
        )
        for result, now in faults:
            with self.subTest(result=result, now=now):
                run = Rehearsal(self.config)
                self.assertIsNotNone(feed(run, STRAIGHT, 0, 3)[-1])
                self.assertIsNone(run.update(result, now))
                self.assertTrue(run.stopped)
                self.assertTrue(run.reason)
                self.assertIsNone(run.target)
                self.assertIsNone(run.update(replace(fresh, received=.6), .6))


if __name__ == "__main__":
    unittest.main()
