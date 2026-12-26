import unittest
from concurrent.futures import Future

import numpy as np

from communication.mock_client import MockClient
from communication.video import PreviewFrame
from control.line_follow import LineConfig, LineResult, LineTracker, detect_line
from control.motion import ZERO
from control.safety import Controller, State


def frame_at(x=.5, *, stamp=1., color=(230, 45, 45), branch=False, broad=False, slope=0):
    # Deliberate row padding checks that detector does not treat padding as pixels.
    data = np.full((240, 320 * 3 + 16), 105, np.uint8)
    rgb = data[:, :320 * 3].reshape(240, 320, 3)
    for y in range(240):
        center = int(320 * (x + slope * (1 - y / 240)))
        half = 70 if broad else 6
        rgb[y, max(0, center-half):min(320, center+half)] = color
        if branch:
            rgb[y, 65:77] = color
    return PreviewFrame(320, 240, data.shape[1], data.tobytes(), stamp, 30)


class DetectionTests(unittest.TestCase):
    def test_straight_center_and_turn_sign(self):
        for x, sign in ((.5, 0), (.65, -1), (.35, 1)):
            tracker = LineTracker()
            tracker.result = result = detect_line(frame_at(x), tracker.config)
            self.assertTrue(result.valid, result.message)
            command = tracker.command(1.05)
            self.assertEqual(command.vy, 0.)
            if sign:
                self.assertGreater(command.yaw * sign, 0.)
                self.assertLess(command.vx, tracker.config.speed)
            else:
                self.assertLess(abs(command.yaw), .02)

    def test_bend_uses_far_direction(self):
        config = LineConfig()
        result = detect_line(frame_at(slope=.25), config)
        self.assertTrue(result.valid)
        self.assertGreater(result.heading, 0.)

    def test_neutral_and_chromatic_samples(self):
        for color in ((240, 240, 240), (10, 10, 10), (20, 80, 220), (230, 210, 20)):
            result = detect_line(frame_at(color=color), LineConfig(color=color))
            self.assertTrue(result.valid, (color, result.message))

    def test_missing_ambiguous_and_overwide_lines_are_invalid(self):
        for frame in (frame_at(color=(105, 105, 105)), frame_at(branch=True), frame_at(broad=True)):
            self.assertFalse(detect_line(frame, LineConfig()).valid)

    def test_stale_future_and_invalid_results_cannot_command(self):
        tracker = LineTracker()
        for result, now in ((LineResult(1., True, "ok"), 1.31),
                            (LineResult(2., True, "ok"), 1.),
                            (LineResult(1., False, "丢线"), 1.1)):
            tracker.result = result
            with self.assertRaises(ValueError):
                tracker.command(now)

    def test_old_worker_generation_and_no_video_clear_results(self):
        tracker = LineTracker()
        tracker._job = Future()
        tracker._job.set_result((0, detect_line(frame_at(), tracker.config)))
        tracker.reset()
        tracker.update(None, 1.)
        self.assertIsNone(tracker.result)
        tracker.result = detect_line(frame_at(), tracker.config)
        tracker.update(None, 1.1)
        self.assertIsNone(tracker.result)
        tracker.close()

    def test_config_bounds(self):
        for values in ({"speed": float("nan")}, {"speed": 0.}, {"speed": -1.},
                       {"turn_limit": float("inf")}, {"turn_limit": 0.}, {"turn_limit": True},
                       {"duration": 121.}, {"roi_top": .95},
                       {"color": (256, 0, 0)}, {"tolerance": 0.}):
            with self.assertRaises(ValueError):
                LineConfig(**values)


class FollowingTests(unittest.TestCase):
    def setUp(self):
        self.client = MockClient()
        self.controller = Controller(self.client)
        self.controller.connect(0.)
        self.controller.tick(.01, set())
        self.tracker = LineTracker(LineConfig(duration=12.))
        self.tracker.result = detect_line(frame_at(stamp=.03), self.tracker.config)

    def start(self):
        self.assertTrue(self.controller.start_following(self.tracker, .03))
        self.controller.tick(.04, set())
        self.assertEqual(self.controller.state, State.MOVING)

    def test_requires_stationary_and_fresh_detection(self):
        self.client.stopping = True
        self.assertFalse(self.controller.start_following(self.tracker, .03))
        self.client.stopping = False
        self.assertFalse(self.controller.start_following(self.tracker, 1.))

    def test_loss_stops_locks_and_does_not_resume(self):
        self.start()
        self.tracker.result = LineResult(.05, False, "丢线")
        self.controller.tick(.06, set())
        self.assertEqual(self.controller.state, State.LOCKED)
        self.assertEqual(self.client.velocity, ZERO)
        self.assertIsNone(self.controller.following)
        self.tracker.result = detect_line(frame_at(stamp=.07), self.tracker.config)
        self.controller.tick(.08, set())
        self.assertEqual(self.client.velocity, ZERO)
        self.assertIsNone(self.client.motion_timeout)

    def test_manual_input_and_focus_lock(self):
        for keys, focus in (({"W"}, True), ({"SPACE"}, True), (set(), False)):
            self.setUp()
            self.start()
            self.controller.tick(.06, keys, focus)
            self.assertEqual(self.controller.state, State.LOCKED)
            self.assertEqual(self.client.velocity, ZERO)
            self.assertIsNone(self.controller.following)

    def test_long_task_has_finite_shared_limit(self):
        self.start()
        self.assertAlmostEqual(self.client.motion_timeout, 12.1)
        for tick in range(3, 603):
            now = tick * .02
            self.tracker.result = detect_line(frame_at(stamp=now), self.tracker.config)
            self.controller.tick(now, set())
            if now < 12.03:
                self.assertEqual(self.controller.state, State.MOVING)
        self.controller.tick(12.06, set())
        self.assertEqual(self.controller.state, State.LOCKED)
        self.assertEqual(self.client.velocity, ZERO)

    def test_lock_cancel_and_no_keyboard_gear_shift(self):
        self.start()
        self.assertFalse(self.controller.select_gear(2))
        self.controller.lock("settings")
        self.assertEqual(self.client.velocity, ZERO)
        self.assertIsNone(self.controller.following)


if __name__ == "__main__":
    unittest.main()
