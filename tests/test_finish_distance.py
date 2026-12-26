"""Measured feedback only: no transport, camera, device or real-time waits."""
import math
import unittest

from control.finish_distance import FinishDistance
from control.motion import Velocity, ZERO


class FinishDistanceTests(unittest.TestCase):
    def test_trapezoidal_horizontal_odometry_and_bounded_straight_output(self):
        first, second = Velocity(.16, .01, .02), Velocity(.18, -.01, -.02)
        finish = FinishDistance(1., 1., first)
        command = finish.advance(1.05, 1.05, second, .6)
        expected = (math.hypot(.16, .01) + math.hypot(.18, -.01)) / 2 * .05
        self.assertAlmostEqual(finish.distance, expected)
        self.assertEqual(command.vy, 0.)
        self.assertEqual(command.yaw, 0.)
        self.assertTrue(0 < command.vx <= .18)
        self.assertEqual(finish.advance(1.10, 1.10, first, .08), Velocity(.08, 0., 0.))
        self.assertGreater(finish.distance, .016)

    def test_duplicate_feedback_never_adds_command_based_distance(self):
        measured = Velocity(.17)
        finish = FinishDistance(1., 1., measured)
        finish.advance(1.05, 1.05, measured, .6)
        distance = finish.distance
        for now in (1.07, 1.09, 1.11):
            self.assertGreater(finish.advance(now, 1.05, measured, .6).vx, 0.)
            self.assertEqual(finish.distance, distance)
        with self.assertRaisesRegex(ValueError, "过期"):
            finish.advance(1.24, 1.05, measured, .6)

    def run_to_finish(self, *, lag=0., measured=.17, limit=.6):
        speed = Velocity(measured)
        finish = FinishDistance(1. + lag, 1., speed)
        for i in range(1, 140):
            stamp = 1. + i * .05
            try:
                command = finish.advance(stamp + lag, stamp, speed, limit)
            except ValueError as exc:
                self.assertIn("收尾完成", str(exc))
                self.assertTrue(finish.finished)
                self.assertLess(finish.distance, .50)
                return finish
            self.assertLessEqual(command.vx, min(.18, limit))
            self.assertEqual((command.vy, command.yaw), (0., 0.))
        self.fail("measured distance did not finish")

    def test_stops_before_half_metre_and_reserves_for_feedback_lag(self):
        fresh = self.run_to_finish()
        delayed = self.run_to_finish(lag=.12)
        self.assertGreater(fresh.distance, .40)
        self.assertLess(delayed.distance, fresh.distance)
        speed = .17
        reserve = speed * (.12 + .20) + speed**2 / (2 * .60)
        self.assertLessEqual(delayed.distance + reserve, .50)
        distance = delayed.distance
        with self.assertRaisesRegex(ValueError, "收尾完成"):
            delayed.advance(8., 8., Velocity(.17), .6)
        self.assertEqual(delayed.distance, distance)

    def test_faster_feedback_stops_earlier_and_commands_do_not_define_odometry(self):
        normal = self.run_to_finish()
        fast = self.run_to_finish(measured=.30)
        self.assertLess(fast.distance, normal.distance)
        low_limit = self.run_to_finish(limit=.08)
        self.assertAlmostEqual(low_limit.distance, normal.distance)

    def assert_latched(self, finish, call, reason):
        with self.assertRaisesRegex(ValueError, reason):
            call()
        distance = finish.distance
        self.assertTrue(finish.finished)
        with self.assertRaises(ValueError):
            finish.advance(1.1, 1.1, Velocity(.17), .6)
        self.assertEqual(finish.distance, distance)

    def test_backward_stale_future_and_missing_clocks_latch(self):
        cases = ((.99, .99, "倒退"), (1.05, .99, "倒退"),
                 (1.10, 1.11, "超前"), (1.19, 1., "过期"),
                 (1.201, 1.201, "控制周期"), (float("nan"), 1., "时钟"),
                 (1.05, float("inf"), "时间戳"), (1.05, None, "时间戳"))
        for now, stamp, reason in cases:
            with self.subTest(now=now, stamp=stamp):
                finish = FinishDistance(1., 1., Velocity(.17))
                self.assert_latched(finish, lambda: finish.advance(now, stamp, Velocity(.17), .6), reason)

    def test_feedback_gap_is_rejected_even_with_fresh_current_sample(self):
        finish = FinishDistance(1., 1., Velocity(.17))
        finish.advance(1.10, 1.10, Velocity(.17), .6)
        finish.advance(1.20, 1.10, Velocity(.17), .6)
        self.assert_latched(finish, lambda: finish.advance(1.29, 1.29, Velocity(.17), .6), "间隔")
        self.assertAlmostEqual(finish.distance, .017)

    def test_reused_timestamp_with_different_measurement_is_invalid(self):
        finish = FinishDistance(1., 1., Velocity(.17))
        self.assert_latched(finish, lambda: finish.advance(1.05, 1., Velocity(.18), .6), "不一致")

    def test_invalid_measured_speed_lateral_turn_and_values_stop_immediately(self):
        bad = (Velocity(.36), Velocity(-.03), Velocity(.17, .051), Velocity(.17, 0., .201),
               Velocity(float("nan")), Velocity(.17, float("inf")), Velocity(True), None)
        for measured in bad:
            with self.subTest(measured=measured):
                finish = FinishDistance(1., 1., Velocity(.17))
                self.assert_latched(finish, lambda: finish.advance(1.05, 1.05, measured, .6), "收尾失败")
                self.assertEqual(finish.distance, 0.)
        for limit in (0, -.1, float("nan"), float("inf"), True, None):
            with self.subTest(limit=limit):
                finish = FinishDistance(1., 1., Velocity(.17))
                self.assert_latched(finish, lambda: finish.advance(1.05, 1.05, Velocity(.17), limit), "上限")

    def test_small_body_sway_is_allowed_but_cumulative_drift_and_turn_stop(self):
        finish = FinishDistance(1., 1., Velocity(.17))
        for i in range(1, 35):
            side = .007 if i % 2 else -.007
            command = finish.advance(1. + i * .05, 1. + i * .05, Velocity(.17, side, side * 2), .6)
            self.assertEqual((command.vy, command.yaw), (0., 0.))
        for measured, reason in ((Velocity(.17, .04), "横向偏移"), (Velocity(.17, 0., .19), "累计转向")):
            with self.subTest(reason=reason):
                finish = FinishDistance(1., 1., measured)
                with self.assertRaisesRegex(ValueError, reason):
                    for i in range(1, 30):
                        finish.advance(1. + i * .05, 1. + i * .05, measured, .6)

    def test_no_progress_and_total_timeout_end_without_estimated_distance(self):
        finish = FinishDistance(1., 1., ZERO)
        with self.assertRaisesRegex(ValueError, "没有前进"):
            for i in range(1, 20):
                finish.advance(1. + i * .05, 1. + i * .05, ZERO, .6)
        self.assertEqual(finish.distance, 0.)
        finish = FinishDistance(1., 1., Velocity(.02))
        with self.assertRaisesRegex(ValueError, "超时"):
            for i in range(1, 170):
                finish.advance(1. + i * .05, 1. + i * .05, Velocity(.02), .6)
        self.assertLess(finish.distance, .20)

    def test_constructor_rejects_invalid_or_old_feedback(self):
        for now, stamp, measured in ((-1., -1., ZERO), (1., 1.01, ZERO), (1., .80, ZERO),
                                     (None, 1., ZERO), (1., 1., Velocity(.17, .1)),
                                     (1., 1., Velocity(.17, 0., .3)), (1., 1., None)):
            with self.subTest(now=now, stamp=stamp, measured=measured), self.assertRaises(ValueError):
                FinishDistance(now, stamp, measured)


if __name__ == "__main__":
    unittest.main()
