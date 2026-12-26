"""Black-box endpoint acceptance through the real offline page and controller."""
from dataclasses import replace
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest

from control.line_follow import rgb_array
from control.finish_distance import FinishDistance
from control.motion import ZERO, Velocity
from control.safety import State
from tests.test_line_trial import TrialFixture
from tests.test_track_lines import track_frame


def endpoint_frame(stamp, *, endpoint=.50, near_missing=None, missing=False):
    """Keep the selected near paint, with an independent neighbouring line at .63."""
    frame = track_frame(stamp=stamp, center=.5, others=(.63,))
    rgb = rgb_array(frame).copy()
    yy, xx = np.mgrid[:frame.height, :frame.width]
    x, y = xx / (frame.width - 1), yy / (frame.height - 1)
    selected = np.abs(x - .5) <= .015
    erase = y < endpoint
    if near_missing is not None:
        erase |= y >= near_missing
    if missing:
        erase[:] = True
    rgb[selected & erase] = (100, 100, 100)
    return replace(frame, pixels=np.ascontiguousarray(rgb).tobytes())


class EndpointFieldTests(TrialFixture):
    def endpoint_step(self, *, endpoint=.50, near_missing=None, missing=False,
                      click=False, dt=.05, fresh=True, keys=(), focused=True):
        """Feed actual pixels, then allow only the detector's in-memory job to finish."""
        self.now += dt
        if fresh:
            self.stream.frame = endpoint_frame(
                self.now, endpoint=endpoint, near_missing=near_missing, missing=missing)
        frame = self.stream.frame
        self.w.step(self.now, set(keys), focused)
        if click:
            rect = self.p.source.image_rect()
            pos = QPoint(rect.left() + round(.5 * rect.width()),
                         rect.top() + round(.86 * rect.height()))
            QTest.mouseClick(self.p.source, Qt.LeftButton, pos=pos)
        for _ in range(4):
            job = self.p.tracker._job
            if job is None:
                break
            job.result(timeout=2.)
            self.now += .001
            self.w.step(self.now, set(keys), focused)
        return frame

    def begin_white_walk(self):
        self.endpoint_step(click=True)
        self.endpoint_step()
        self.endpoint_step()
        self.assertTrue(self.ui.start.isEnabled())
        self.starting()
        self.guard.ready = True
        self.endpoint_step()
        self.assertEqual(self.control.state, State.MOVING)
        trial = self.ui.trial
        # Let the normal acceleration ramp settle before comparing slowdown.
        for _ in range(28):
            self.endpoint_step()
        self.assertIs(self.ui.trial, trial)
        self.assertAlmostEqual(self.client.velocity.vx, self.control.speeds.forward, delta=.02)
        return trial

    def assert_forward(self, trial):
        self.assertEqual(self.control.state, State.MOVING)
        self.assertIs(self.control.following, trial)
        self.assertIs(self.ui.trial, trial)
        self.assertGreater(self.client.velocity.vx, 0.)
        self.assertLessEqual(self.client.velocity.vx, self.control.speeds.forward)
        self.assertEqual(self.client.velocity.vy, 0.)
        self.assertFalse(self.p.tracker.lost)
        self.assertEqual(self.client.stops, 0)

    def assert_waiting_for_reselection(self):
        self.stopped()
        self.assertEqual(self.client.velocity, ZERO)
        self.assertFalse(self.ui.start.isEnabled())
        self.assertIsNone(self.p.live_sample)
        self.assertEqual(self.p.valid_count, 0)
        self.assertIn("重选", self.p.status.text())

    def assert_returning_paint_does_not_resume(self):
        moves = self.client.moves
        for _ in range(5):
            self.endpoint_step()
        self.assertEqual(self.client.moves, moves)
        self.assert_waiting_for_reselection()

    def begin_distance_finish(self):
        """A real clicked line ends gradually, with visible near rows at entry."""
        trial = self.begin_white_walk()
        # At 14 Hz every near-end observation advances within the confirmation
        # gate. The unrelated line at .63 must neither block nor replace it.
        approach = tuple(round(.62 + index * .008, 3) for index in range(30))
        for endpoint in (*approach, .86, .875, .89, .905):
            self.endpoint_step(endpoint=endpoint, dt=1 / 14)
            self.assertIs(self.ui.trial, trial, self.ui.notice)
            self.assertIsNone(trial.finish)
            self.assert_forward(trial)
        self.endpoint_step(endpoint=.92, dt=1 / 14)
        self.assertIs(self.ui.trial, trial, self.ui.notice)
        self.assertIsInstance(trial.finish, FinishDistance)
        self.assertFalse(trial.finish.finished)
        self.assertGreaterEqual(trial.finish.distance, 0.)
        self.assertIn("里程收尾", self.p.replay_status.text())
        self.assertTrue(self.p.mask.held_end)
        self.assertIn("里程收尾", self.w.console.state.text())
        self.assert_finishing_command(trial)
        return trial

    def assert_finishing_command(self, trial):
        self.assertIs(self.ui.trial, trial)
        self.assertIs(self.control.following, trial)
        self.assertEqual(self.control.state, State.MOVING)
        self.assertGreater(self.client.velocity.vx, 0.)
        self.assertLessEqual(self.client.velocity.vx, min(.18, trial.config.speed))
        self.assertEqual((self.client.velocity.vy, self.client.velocity.yaw), (0., 0.))

    def assert_finish_interruption_stays_stopped(self, trial):
        self.stopped()
        self.assertFalse(self.p.mask.held_end)
        self.assertTrue(trial.closed)
        self.assertEqual(self.client.stops, 1)
        moves = self.client.moves
        # Neither fresh camera/telemetry nor returning paint may start a new run.
        for _ in range(5):
            self.endpoint_step()
        self.assertEqual(self.client.moves, moves)
        self.stopped()
        self.assertFalse(self.ui.start.isEnabled())

    def test_unconfirmed_far_endpoint_slows_then_stops_without_distance_finish(self):
        trial = self.begin_white_walk()
        full_speed = self.client.velocity.vx
        speeds = []
        # The .86 -> .905 jump clears the advancing endpoint history. A later
        # near stub is a stop cue, never permission for image-independent travel.
        for endpoint in (.62, .66, .70, .74, .78, .82, .86, .905):
            with self.subTest(endpoint=endpoint):
                self.endpoint_step(endpoint=endpoint)
                self.assert_forward(trial)
                speeds.append(self.client.velocity.vx)
        self.assertLess(speeds[-1], full_speed)
        self.assertLess(speeds[-1], speeds[0])
        self.assertLessEqual(speeds[-1], .18)

        count = trial.metrics.count
        final = self.endpoint_step(endpoint=.923)
        self.assert_waiting_for_reselection()
        self.assertIn("断点", self.ui.notice)
        self.assertIsNone(trial.finish)
        self.assertTrue(trial.closed)
        self.assertEqual(trial.metrics.count, count + 1)
        self.assertEqual(trial.metrics.last_stamp, final.received)
        _, entries = self.w.journal.since(0)
        self.assertTrue(any("实走结束" in e.message and f"样本 {trial.metrics.count} " in e.message
                            for e in entries))
        self.assertEqual(trial.metrics.valid, trial.metrics.count - 1)
        self.assertEqual(self.client.stops, 1)
        self.assert_returning_paint_does_not_resume()

        # A fresh explicit selection is the only way to make another run available.
        self.endpoint_step(click=True)
        self.endpoint_step()
        self.endpoint_step()
        self.assertTrue(self.ui.start.isEnabled())
        self.assertEqual(self.client.velocity, ZERO)

    def test_sudden_nearest_stub_at_point_93_stops_without_confirmed_end(self):
        trial = self.begin_white_walk()
        for endpoint in (.62, .74, .84):
            self.endpoint_step(endpoint=endpoint)
            self.assert_forward(trial)
        count = trial.metrics.count
        final = self.endpoint_step(endpoint=.93)
        self.assert_waiting_for_reselection()
        self.assertIn("断点", self.ui.notice)
        self.assertIsNone(trial.finish)
        self.assertEqual(trial.metrics.count, count + 1)
        self.assertEqual(trial.metrics.last_stamp, final.received)
        self.assert_returning_paint_does_not_resume()

    def test_confirmed_end_finishes_measured_distance_with_fresh_video_without_paint(self):
        trial = self.begin_distance_finish()
        finish = trial.finish
        distance_at_entry, entered = finish.distance, self.now

        def measured_feedback(now):
            # A measured speed different from the command proves odometry is
            # feedback-driven. No positions are inferred from camera geometry.
            self.client.timestamp = now
            return now, Velocity(.12, 0., 0.)

        with patch.object(self.client, "feedback", side_effect=measured_feedback):
            for _ in range(10):
                self.endpoint_step(missing=True)
                self.assert_finishing_command(trial)
                self.assertIn("里程收尾", self.p.replay_status.text())
            self.assertTrue(self.p.mask.held_end)
            self.assertLess(self.p.mask.received, self.p.source.frame.received)
            self.assertFalse(self.p.mask.grab().isNull())
            self.assertAlmostEqual(finish.distance - distance_at_entry,
                                   .12 * (self.now - entered), delta=.004)
            for _ in range(100):
                self.endpoint_step(missing=True)
                if self.ui.trial is None:
                    break
                self.assert_finishing_command(trial)
        self.stopped()
        self.assertTrue(finish.finished)
        self.assertTrue(trial.closed)
        self.assertGreater(finish.distance, .35)
        self.assertLess(finish.distance, .50)
        self.assertIn("收尾完成", self.ui.notice)
        self.assertIn("收尾完成", self.p.replay_status.text())
        _, entries = self.w.journal.since(0)
        self.assertTrue(any("里程收尾" in e.message and "反馈前进 0.12" in e.message for e in entries))
        self.assert_finish_interruption_stays_stopped(trial)

    def test_stationary_feedback_at_visual_end_cannot_restart_walk(self):
        trial = self.begin_white_walk()
        for endpoint in (.86, .875, .89, .905):
            self.endpoint_step(endpoint=endpoint, dt=1 / 14)
        with patch.object(self.client, "feedback", side_effect=lambda now: (now, ZERO)):
            self.endpoint_step(endpoint=.92, dt=1 / 14)
        self.assertIsNone(trial.finish)
        self.assertIn("未确认前进", self.ui.notice)
        self.assert_finish_interruption_stays_stopped(trial)

    def test_focus_loss_and_source_replacement_cancel_finish(self):
        trial = self.begin_distance_finish()
        self.endpoint_step(missing=True, focused=False)
        self.assert_finish_interruption_stays_stopped(trial)

    def test_stream_generation_change_ends_finish(self):
        trial = self.begin_distance_finish()
        self.stream.generation += 1
        self.endpoint_step(missing=True)
        self.assert_finish_interruption_stays_stopped(trial)

    def test_manual_direction_stops_distance_finish_and_held_key_does_not_take_over(self):
        trial = self.begin_distance_finish()
        self.endpoint_step(missing=True, keys={"W"})
        self.stopped()
        moves = self.client.moves
        for _ in range(4):
            self.endpoint_step(missing=True, keys={"W"})
        self.assertEqual(self.client.moves, moves)
        self.assert_finish_interruption_stays_stopped(trial)

    def test_global_emergency_stop_ends_distance_finish_immediately(self):
        trial = self.begin_distance_finish()
        QTest.mouseClick(self.w.stop_button, Qt.LeftButton)
        self.assert_finish_interruption_stays_stopped(trial)

    def test_frozen_video_ends_distance_finish_at_freshness_limit(self):
        trial = self.begin_distance_finish()
        # Keep controller and measured feedback ticking so only video expires.
        for _ in range(7):
            self.endpoint_step(fresh=False)
            if self.ui.trial is None:
                break
        self.assert_finish_interruption_stays_stopped(trial)
        self.assertLess(trial.finish.distance, .10)

    def test_frozen_measured_feedback_ends_distance_finish_without_estimated_progress(self):
        trial = self.begin_distance_finish()
        self.client.freeze_feedback = True
        start_distance = trial.finish.distance
        try:
            for _ in range(4):
                self.endpoint_step(missing=True)
                if self.ui.trial is None:
                    break
            self.stopped()
            self.assertEqual(trial.finish.distance, start_distance)
            self.assertLess(self.now - self.client.timestamp, .30)
        finally:
            self.client.freeze_feedback = False
        self.assert_finish_interruption_stays_stopped(trial)

    def test_avoidance_loss_ends_distance_finish_on_next_tick(self):
        trial = self.begin_distance_finish()
        self.guard.ready = False
        self.guard.enabled = False
        self.endpoint_step(missing=True)
        self.assert_finish_interruption_stays_stopped(trial)

    def test_sudden_near_end_loss_stops_even_if_far_target_and_neighbour_remain(self):
        trial = self.begin_white_walk()
        count = trial.metrics.count
        final = self.endpoint_step(near_missing=.86)
        self.assert_waiting_for_reselection()
        self.assertEqual(trial.metrics.count, count + 1)
        self.assertEqual(trial.metrics.last_stamp, final.received)
        self.assertEqual(self.client.stops, 1)
        self.assert_returning_paint_does_not_resume()

    def test_whole_target_loss_cannot_continue_on_visible_neighbour(self):
        trial = self.begin_white_walk()
        count = trial.metrics.count
        final = self.endpoint_step(missing=True)
        self.assert_waiting_for_reselection()
        self.assertEqual(trial.metrics.count, count + 1)
        self.assertEqual(trial.metrics.last_stamp, final.received)
        self.assertEqual(self.client.stops, 1)
        moves = self.client.moves
        for _ in range(4):
            self.endpoint_step(missing=True)
        self.assertEqual(self.client.moves, moves)
        self.assert_waiting_for_reselection()
        self.assert_returning_paint_does_not_resume()
