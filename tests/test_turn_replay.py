"""The turn rehearsal is RGB geometry, never a precomputed detection result."""
import unittest

import numpy as np

from control.line_follow import LineConfig, LineTracker, detect_line, line_velocity, rgb_array
from control.rehearsal import Rehearsal
from control.replay_sources import SyntheticReplay, SyntheticReplaySource


class TurnReplayTests(unittest.TestCase):
    @staticmethod
    def config():
        return LineConfig(color=(235, 235, 235), trapezoid=True, roi_top=.6, anchor=(.5, .86))

    @staticmethod
    def white_runs(frame, level):
        row = np.all(rgb_array(frame)[round(level * (frame.height - 1))] == 235, axis=1)
        edges = np.flatnonzero(np.diff(np.pad(row.astype(np.int8), (1, 1))))
        return tuple(zip(edges[::2], edges[1::2]))

    def target_x(self, frame, level):
        spans = self.white_runs(frame, level)
        centers = [(start + end - 1) / (2 * (frame.width - 1)) for start, end in spans]
        # At the straight and left-hinge snapshots used below, the selected
        # stripe is the candidate closest to the original image-centre anchor.
        targets = [x for x in centers if .35 < x < .75]
        return min(targets, key=lambda x: abs(x - .5))

    def test_first_frame_has_clickable_white_target_red_floor_and_two_neighbours(self):
        for width in (320, 640):
            for source_type in (SyntheticReplaySource, SyntheticReplay):
                with self.subTest(width=width, source=source_type.__name__):
                    source = source_type(scenario="track_turns", width=width,
                                         height=width * 9 // 16, fps=10)
                    self.addCleanup(source.close)
                    frame = source.read().frame if source_type is SyntheticReplaySource else source.frame(20.)
                    self.assertEqual(frame.fps, 10)
                    self.assertEqual(frame.stride, width * 3)
                    self.assertIsInstance(frame.pixels, bytes)
                    rgb = rgb_array(frame)
                    self.assertTrue(np.all(rgb[round(.86 * (frame.height - 1)),
                                               round(.5 * (width - 1))] == 235))
                    self.assertEqual(len(self.white_runs(frame, .86)), 3)
                    floor = rgb[round(.86 * (frame.height - 1)), round(.40 * (width - 1))].astype(int)
                    self.assertGreater(floor[0], floor[1] + 60)
                    self.assertGreater(floor[0], floor[2] + 60)
                    result = detect_line(frame, self.config())
                    self.assertTrue(result.valid, result.message)
                    self.assertFalse(result.approaching_end)

    def test_pixel_geometry_makes_left_hinge_right_curve_then_returns_to_start(self):
        source = SyntheticReplaySource(scenario="track_turns", width=640, height=360, fps=10)
        self.addCleanup(source.close)
        frames = {index: source.read().frame for index in range(201)}
        first, left, right, recovered = (frames[index] for index in (0, 50, 130, 180))
        self.assertEqual(first.pixels, recovered.pixels)
        self.assertEqual(first.pixels, frames[200].pixels)
        self.assertAlmostEqual(self.target_x(first, .62), .5, delta=.005)
        # At the left knee the near paint stays vertical; farther paint moves left.
        self.assertAlmostEqual(self.target_x(left, .84), .5, delta=.005)
        self.assertLess(self.target_x(left, .64), .43)
        self.assertLess(self.target_x(left, .70), self.target_x(left, .76) - .025)
        # Rightward bending paint continues beyond the nominal top-right ROI.
        spans = self.white_runs(right, .62)
        self.assertTrue(any(.69 < (start + end - 1) / (2 * 639) < .74 for start, end in spans))
        self.assertEqual(len(self.white_runs(right, .86)), 3)
        self.assertNotEqual(left.pixels, right.pixels)

    def test_both_resolutions_track_full_loop_without_false_endpoint_and_recover_speed(self):
        for width in (320, 640):
            with self.subTest(width=width):
                source = SyntheticReplaySource(scenario="track_turns", width=width,
                                               height=width * 9 // 16, fps=10, start_at=100.)
                self.addCleanup(source.close)
                config = self.config()
                rehearsal = Rehearsal(config)
                previous = None
                kinds = set()
                turns = []
                speeds = []
                edge_frames = 0
                errors = []
                for index in range(211):
                    frame = source.read().frame
                    result = detect_line(frame, config, previous)
                    self.assertTrue(result.valid, (width, index, result.message))
                    self.assertFalse(result.approaching_end, (width, index))
                    self.assertFalse(result.at_endpoint, (width, index))
                    self.assertFalse(result.confirmed_end, (width, index))
                    kinds.add(result.track.fit_kind)
                    edge_frames += bool(result.track.edge_exit)
                    errors.append(abs(result.error))
                    command = line_velocity(result, config, limit_offset=True)
                    self.assertGreater(command.vx, 0.)
                    self.assertEqual(command.vy, 0.)
                    self.assertLessEqual(abs(command.yaw), config.turn_limit)
                    target = rehearsal.update(result, frame.received)
                    self.assertFalse(rehearsal.stopped, rehearsal.reason)
                    if index >= 2:
                        self.assertIsNotNone(target)
                        turns.append(target.yaw)
                        speeds.append(target.vx)
                    previous = result
                self.assertIn("corner", kinds)
                self.assertIn("curve", kinds)
                self.assertGreater(edge_frames, 0)
                self.assertLess(min(turns), -.05)
                self.assertGreater(max(turns), .05)
                self.assertLess(max(errors), .025, "the near paint remains near the image centre")
                self.assertAlmostEqual(turns[-1], 0., delta=.02)
                self.assertAlmostEqual(speeds[-1], config.speed, delta=.01)
                self.assertLess(min(speeds[40:150]), speeds[-1] - .02)
                self.assertEqual(rehearsal.valid_count, 211)

    def test_paced_source_matches_sync_pixels_and_timing_across_loop_boundary(self):
        sync = SyntheticReplaySource(scenario="track_turns", start_at=30., fps=10)
        paced = SyntheticReplay(scenario="track_turns", fps=10)
        self.addCleanup(sync.close)
        self.addCleanup(paced.close)
        for index in range(205):
            expected = sync.read()
            now = 30. + index / 10
            frame = paced.frame(now)
            self.assertIsNotNone(frame, index)
            self.assertEqual(frame.received, now)
            self.assertEqual(frame.pixels, expected.frame.pixels)
            self.assertIsNone(paced.frame(now + .02))
        self.assertFalse(paced.done)
        paced.close()
        self.assertIsNone(paced.frame(51.))

    def test_actual_async_tracker_keeps_clicked_identity_through_one_complete_cycle(self):
        source = SyntheticReplaySource(scenario="track_turns", width=320, height=180,
                                       fps=10, start_at=50.)
        self.addCleanup(source.close)
        tracker = LineTracker(self.config())
        self.addCleanup(tracker.close)
        selected_at = None
        for index in range(202):
            frame = source.read().frame
            if index == 0:
                tracker.select(frame, self.config())
            tracker.update(frame, frame.received)
            job = tracker._job
            if job is not None:
                job.result(timeout=2.)
            tracker.update(frame, frame.received + .001)
            self.assertIsNotNone(tracker.result, index)
            self.assertTrue(tracker.result.valid, (index, tracker.result.message))
            self.assertFalse(tracker.lost, index)
            selected_at = tracker.result.track.selected_at if selected_at is None else selected_at
            self.assertEqual(tracker.result.track.selected_at, selected_at)
            self.assertFalse(tracker.result.confirmed_end)
