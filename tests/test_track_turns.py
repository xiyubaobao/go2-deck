"""Camera-free turn/ROI-exit acceptance using real detection and steering."""
from dataclasses import replace
import unittest

import numpy as np

from communication.video import PreviewFrame
from control.line_follow import LineConfig, LineTracker, detect_line, line_velocity, lookahead_point, rgb_array


WIDTH, HEIGHT = 640, 360
WHITE = (235, 235, 235)


def turn_x(y, direction, *, kind="corner", knee=.77, slope=.70, amplitude=.24):
    if kind == "corner":
        return .5 + direction * slope * np.maximum(0., knee - y)
    if kind == "curve":
        depth = np.clip((.94 - y) / .34, 0., 1.)
        return .5 + direction * amplitude * depth**2
    return np.full_like(y, .5)


def turn_frame(*, stamp=1., direction=-1, kind="corner", knee=.77, slope=.70,
               amplitude=.24, neighbour=False, missing=False, endpoint=None,
               branch=False, shadow=False):
    """A 2.2%-wide stripe; geometry is image-space, not a calibrated route."""
    yy, xx = np.mgrid[:HEIGHT, :WIDTH]
    x, y = xx / (WIDTH - 1), yy / (HEIGHT - 1)
    floor = 97 + 8 * y + 2 * np.sin(x * 37) * np.cos(y * 61)
    rgb = np.stack((floor - 2, floor, floor + 2), axis=-1)
    center = turn_x(y, direction, kind=kind, knee=knee, slope=slope, amplitude=amplitude)
    paint = (np.abs(x - center) <= .011) & (y >= .50)
    if endpoint is not None:
        paint &= y >= endpoint
    if missing:
        paint[:] = False
    if branch:
        # A physical second continuation connects to the selected near stem.
        opposite = .5 - direction * slope * np.maximum(0., knee - y)
        paint |= (np.abs(x - opposite) <= .011) & (y >= .50)
    rgb[paint] = WHITE
    if neighbour:
        # Put a separate marking opposite the turn, never connected to it.
        other_x = .5 - direction * .11
        rgb[(np.abs(x - other_x) <= .011) & (y >= .50)] = WHITE
    if shadow:
        rgb[(y > .73) & (y < .81)] *= .49
    pixels = np.ascontiguousarray(rgb.astype(np.uint8))
    return PreviewFrame(WIDTH, HEIGHT, WIDTH * 3, pixels.tobytes(), stamp, 20)


class TurnGeometryTests(unittest.TestCase):
    def config(self):
        return LineConfig(color=WHITE, trapezoid=True, roi_top=.6, anchor=(.5, .86))

    def assert_safe_geometry(self, result, *, direction):
        self.assertTrue(result.valid, result.message)
        self.assertIsNotNone(result.track)
        self.assertIn(result.track.fit_kind, ("corner", "curve", "straight"))
        self.assertEqual(len(result.points), len(result.track.observed))
        self.assertGreaterEqual(len(result.points), 3)
        self.assertTrue(all(0 <= x <= 1 and .59 <= y <= .95 for x, y in result.points))
        command = line_velocity(result, self.config(), limit_offset=True)
        self.assertGreater(command.vx, 0.)
        self.assertLessEqual(command.vx, self.config().speed)
        self.assertEqual(command.vy, 0.)
        self.assertLessEqual(abs(command.yaw), self.config().turn_limit)
        self.assertLess(direction * command.yaw, 0., "image-right route requires negative robot yaw")
        self.assertFalse(result.confirmed_end)
        return command

    def test_mirrored_clear_corners_fit_piecewise_and_turn_toward_route(self):
        results, commands = [], []
        for direction in (-1, 1):
            with self.subTest(direction=direction):
                result = detect_line(turn_frame(direction=direction), self.config())
                command = self.assert_safe_geometry(result, direction=direction)
                self.assertEqual(result.track.fit_kind, "corner")
                self.assertFalse(result.track.edge_exit)
                self.assertFalse(result.approaching_end)
                results.append(result)
                commands.append(command)
        self.assertEqual(len(commands), 2)
        self.assertAlmostEqual(commands[0].vx, commands[1].vx, delta=.02)
        self.assertAlmostEqual(commands[0].yaw, -commands[1].yaw, delta=.035)
        for left, right in zip(results[0].points, results[1].points):
            self.assertAlmostEqual(left[0] + right[0], 1., delta=.015)

    def test_steeper_single_corner_inside_roi_never_becomes_endpoint(self):
        # About 65 degrees from the near vertical segment in this 16:9 image.
        # The far leg stays clear of the side boundary, isolating the hinge fit.
        for direction in (-1, 1):
            with self.subTest(direction=direction):
                frame = turn_frame(direction=direction, knee=.70, slope=1.20)
                result = detect_line(frame, self.config())
                self.assert_safe_geometry(result, direction=direction)
                self.assertEqual(result.track.fit_kind, "corner")
                self.assertFalse(result.approaching_end)
                self.assertFalse(result.track.edge_exit)

    def test_approaching_corner_keeps_identity_with_neighbour_and_shadow(self):
        for direction in (-1, 1):
            with self.subTest(direction=direction):
                previous = None
                selection = None
                for i in range(11):
                    # The visible knee approaches by 1% image height every 50 ms.
                    knee = .69 + .01 * i
                    frame = turn_frame(stamp=2. + .05 * i, direction=direction,
                                       knee=knee, neighbour=True, shadow=True)
                    result = detect_line(frame, self.config(), previous)
                    self.assert_safe_geometry(result, direction=direction)
                    self.assertTrue(result.track.others)
                    self.assertFalse(result.track.edge_exit)
                    self.assertFalse(result.approaching_end)
                    if selection is None:
                        selection = result.track.selected_at
                    self.assertEqual(result.track.selected_at, selection)
                    self.assertAlmostEqual(result.points[0][0], .5, delta=.02)
                    previous = result

    def test_smooth_continuation_leaving_trapezoid_is_edge_exit_not_terminal(self):
        for direction in (-1, 1):
            with self.subTest(direction=direction):
                previous = None
                saw_edge = False
                for i, amplitude in enumerate((.10, .12, .14, .16, .18, .20, .22, .24)):
                    frame = turn_frame(stamp=3. + .05 * i, direction=direction,
                                       kind="curve", amplitude=amplitude)
                    result = detect_line(frame, self.config(), previous)
                    self.assert_safe_geometry(result, direction=direction)
                    self.assertEqual(result.track.fit_kind, "curve")
                    self.assertFalse(result.approaching_end)
                    self.assertFalse(result.at_endpoint)
                    self.assertFalse(result.confirmed_end)
                    saw_edge |= result.track.edge_exit
                    previous = result
                self.assertTrue(saw_edge)
                self.assertTrue(previous.track.edge_exit)
                # The paint is still continuous in the unmasked source frame.
                self.assertGreater(direction * (turn_x(np.array(.60), direction,
                                                      kind="curve", amplitude=.24) - .5), .20)

    def test_corner_with_visible_neighbour_stops_on_target_loss_without_lane_swap(self):
        for direction in (-1, 1):
            with self.subTest(direction=direction):
                config = self.config()
                previous = detect_line(turn_frame(stamp=4., direction=direction, neighbour=True), config)
                self.assert_safe_geometry(previous, direction=direction)
                gone = detect_line(turn_frame(stamp=4.05, direction=direction,
                                               neighbour=True, missing=True), config, previous)
                self.assertFalse(gone.valid)
                self.assertFalse(gone.confirmed_end)
                with self.assertRaises(ValueError):
                    line_velocity(gone, config)

    def test_diagonal_tip_crosses_both_ends_of_view_without_losing_original(self):
        # At low resolution the far arm is only 3 pixels wide. Its first
        # appearance spans fewer than three bands, but every row has paint.
        for h in (180, 360):
            w = h * 16 // 9
            y, x = np.ogrid[:h, :w]
            x, y = x / (w - 1), y / (h - 1)
            radius = .005 + .01 * np.clip((y - .60) / .34, 0, 1)
            config = self.config()
            previous = None
            for k in range(60, 95):
                center = .5 - 1.55 * np.maximum(k / 100 - y, 0.)
                rgb = np.full((h, w, 3), 90, np.uint8)
                rgb[abs(center - x) < radius] = WHITE
                frame = PreviewFrame(w, h, w * 3, rgb.tobytes(), k / 20, 20)
                result = detect_line(frame, config, previous)
                self.assertTrue(result.valid, (h, k, result.message))
                self.assertEqual(result.track.selected_at, 3.)
                self.assertFalse(result.approaching_end or result.confirmed_end)
                self.assertEqual(result.track.endpoint_history, ())
                target = lookahead_point(result)
                self.assertTrue(result.track.observed[result.points.index(target)])
                if k >= 68:
                    self.assertGreater(line_velocity(result, config).yaw, 0.)
                previous = result

    def test_turn_across_optical_axis_does_not_steer_toward_near_offset(self):
        # Reconstruct the observed right-of-centre stem bending sharply left
        # near y=.765. The mirror must give the opposite command.
        y, x = np.ogrid[:HEIGHT, :WIDTH]
        x, y = x / (WIDTH - 1), y / (HEIGHT - 1)
        for side in (-1, 1):
            center = .5 + side * (-.061 + .18 * (.94 - y) + 1.48 * np.maximum(.765 - y, 0.))
            rgb = np.full((HEIGHT, WIDTH, 3), 90, np.uint8)
            rgb[abs(center - x) < .007 + .009 * np.clip((y - .6) / .34, 0., 1.)] = WHITE
            frame = PreviewFrame(WIDTH, HEIGHT, WIDTH * 3, rgb.tobytes(), 1., 20)
            config = replace(self.config(), anchor=(.5 - side * .047, .86))
            result = detect_line(frame, config)
            self.assertTrue(result.valid, result.message)
            self.assertEqual(result.track.fit_kind, "corner")
            self.assertLess(result.error * side, 0.)
            self.assertGreater((lookahead_point(result)[0] - .5) * side, 0.)
            self.assertLess(line_velocity(result, config).yaw * side, 0.)
            self.assertTrue(result.brake_promptly)

    def test_expansion_stops_at_unpainted_rows_and_rejects_an_exterior_fork(self):
        frame = turn_frame(kind="curve", amplitude=.24)
        config = replace(self.config(), anchor=(.487, .86))
        raw = rgb_array(frame).copy()
        cut = 224
        raw[cut:cut + 4] = 95
        result = detect_line(replace(frame, pixels=raw.tobytes()), config)
        self.assertTrue(result.valid, result.message)
        self.assertTrue(result.track.edge_exit)
        self.assertTrue(all(y > cut / (HEIGHT - 1) for x, y in result.points))
        self.assertFalse(result.mask[:cut].any())
        self.assertFalse(result.confirmed_end)
        y, x = np.ogrid[:HEIGHT, :WIDTH]
        center = turn_x(y / (HEIGHT - 1), -1, kind="curve")
        for side in (-1, 1):
            raw = rgb_array(frame).copy()
            arm = center + side * np.maximum(0., (230 - y) / 240)
            raw[(abs(x / (WIDTH - 1) - arm) < .011) & (y < 230)] = WHITE
            fork = detect_line(replace(frame, pixels=raw.tobytes()), config)
            self.assertFalse(fork.valid)
            self.assertFalse(fork.confirmed_end)

    def test_real_branch_is_not_treated_as_single_sharp_corner(self):
        config = self.config()
        previous = detect_line(turn_frame(stamp=5., kind="straight"), config)
        self.assertTrue(previous.valid, previous.message)
        branch = detect_line(turn_frame(stamp=5.05, branch=True), config, previous)
        self.assertFalse(branch.valid)
        self.assertFalse(branch.confirmed_end)
        with self.assertRaises(ValueError):
            line_velocity(branch, config)

    def test_interior_real_endpoint_remains_distinct_from_side_exit(self):
        config = self.config()
        previous = detect_line(turn_frame(stamp=6., kind="straight"), config)
        self.assertTrue(previous.valid, previous.message)
        for i, endpoint in enumerate((.86, .875, .89, .905), 1):
            result = detect_line(turn_frame(stamp=6. + i / 14., kind="straight", endpoint=endpoint),
                                 config, previous)
            self.assertTrue(result.valid, result.message)
            self.assertTrue(result.approaching_end)
            self.assertFalse(result.track.edge_exit)
            self.assertFalse(result.confirmed_end)
            previous = result
        ended = detect_line(turn_frame(stamp=6. + 5 / 14., kind="straight", endpoint=.92),
                            config, previous)
        self.assertFalse(ended.valid)
        self.assertTrue(ended.at_endpoint)
        self.assertTrue(ended.confirmed_end)
        self.assertIn("断点", ended.message)


class TurnTrackerSafetyTests(unittest.TestCase):
    def finish(self, tracker, frame):
        tracker.update(frame, frame.received)
        job = tracker._job
        if job is not None:
            job.result(timeout=2.)
        tracker.update(frame, frame.received + .001)
        return tracker.result

    def test_lost_corner_cannot_reuse_click_to_select_neighbour_or_returning_route(self):
        config = LineConfig(color=WHITE, trapezoid=True, roi_top=.6, anchor=(.5, .86))
        tracker = LineTracker(config)
        self.addCleanup(tracker.close)
        first = turn_frame(stamp=10., direction=1, neighbour=True)
        tracker.select(first, config)
        selected = self.finish(tracker, first)
        self.assertIsNotNone(selected)
        self.assertTrue(selected.valid, selected.message)
        self.assertEqual(selected.track.fit_kind, "corner")
        gone = turn_frame(stamp=10.05, direction=1, neighbour=True, missing=True)
        self.finish(tracker, gone)
        self.assertTrue(tracker.lost)
        with self.assertRaises(ValueError):
            tracker.command(10.06)
        returned = replace(first, received=10.10)
        result = self.finish(tracker, returned)
        self.assertFalse(result is not None and result.valid)
        self.assertTrue(tracker.lost)
        tracker.select(replace(first, received=10.15), config)
        selected = self.finish(tracker, replace(first, received=10.15))
        self.assertIsNotNone(selected)
        self.assertTrue(selected.valid, selected.message)
