"""Selected white-line tracking, using real detection and camera-free RGB frames."""
from dataclasses import replace
from threading import Event
from unittest.mock import patch
import unittest

import numpy as np

from communication.video import PreviewFrame
from control.line_follow import LineConfig, LineTracker, detect_line, line_velocity, rgb_array
from control.replay_sources import SyntheticReplaySource
from control.track_lines import TrackEnd, find_track, near_stop_y


WHITE = (235, 235, 235)
WIDTH, HEIGHT = 640, 360


def path_center(y, *, center=.5, bend=0.):
    """Image-space test geometry; no assumed camera calibration or metric scale."""
    distance = np.clip((.94 - y) / .34, 0., 1.)
    return center + bend * distance ** 2


def track_frame(*, stamp=1., center=.5, bend=0., others=(), shadow=False,
                artifact=None, missing=False, fork=False):
    """White lines occupy 3% of image width, safely resolved after downsampling."""
    yy, xx = np.mgrid[:HEIGHT, :WIDTH]
    x, y = xx / (WIDTH - 1), yy / (HEIGHT - 1)
    floor = 94 + 12 * y + 3 * np.sin(x * 51) * np.cos(y * 37)
    rgb = np.stack((floor - 2, floor, floor + 2), axis=-1)
    target = np.abs(x - path_center(y, center=center, bend=bend)) <= .015
    if missing:
        target[:] = False
    if fork:
        # One near stem physically splits into two long, similarly plausible arms.
        spread = np.clip((.81 - y) / .21, 0., 1.) * .11
        target = np.abs(np.abs(x - center) - spread) <= .015
    if artifact == "wear":
        target &= ~((y > .752) & (y < .764))
    rgb[target & (y >= .50)] = WHITE
    for other in others:
        stripe = np.abs(x - path_center(y, center=other, bend=bend)) <= .015
        rgb[stripe & (y >= .50)] = WHITE
    if artifact == "block":
        # A detached white patch on the same rows as the selected stripe.
        rgb[(x > .555) & (x < .585) & (y > .745) & (y < .785)] = WHITE
    elif artifact == "crossing":
        # A thin transverse marking, rather than a second longitudinal route.
        rgb[(x > .28) & (x < .72) & (y > .772) & (y < .779)] = WHITE
    if shadow:
        rgb[(y > .72) & (y < .82)] *= .46
    pixels = np.ascontiguousarray(rgb.astype(np.uint8))
    return PreviewFrame(WIDTH, HEIGHT, WIDTH * 3, pixels.tobytes(), stamp, 20)


class TrackLineTests(unittest.TestCase):
    def config(self, x=.5):
        return LineConfig(color=WHITE, trapezoid=True, roi_top=.6, anchor=(x, .86))

    def assert_track(self, result, *, center=.5, bend=0., tolerance=.018):
        self.assertTrue(result.valid, result.message)
        self.assertEqual(len(result.points), 14)
        self.assertIsNotNone(result.track)
        self.assertEqual(len(result.track.observed), 14)
        self.assertTrue(all(isinstance(value, (bool, np.bool_)) for value in result.track.observed))
        self.assertIsNotNone(result.mask)
        self.assertEqual(result.mask.dtype, np.uint8)
        self.assertTrue(result.mask.flags.c_contiguous)
        self.assertTrue(set(np.unique(result.mask)) <= {0, 255})
        for (x, y), observed in zip(result.points, result.track.observed):
            self.assertAlmostEqual(x, float(path_center(y, center=center, bend=bend)),
                                   delta=tolerance)
            self.assertTrue(.59 <= y <= .95)
            if observed:
                h, w = result.mask.shape
                px, py = round(x * (w - 1)), round(y * (h - 1))
                self.assertTrue(result.mask[max(0, py - 1):py + 2,
                                            max(0, px - 1):px + 2].any())

    def test_click_selects_noncentral_parallel_line_instead_of_image_centre(self):
        for selected, other in ((.41, .59), (.59, .41)):
            with self.subTest(selected=selected):
                frame = track_frame(center=selected, others=(other,))
                result = detect_line(frame, self.config(selected), previous=None)
                self.assert_track(result, center=selected)
                self.assertGreaterEqual(len(result.track.others), 1)
                self.assertTrue(all(abs(x - other) > .08 for x, _ in result.points))

    def test_small_white_patch_transverse_mark_and_local_wear_do_not_change_target(self):
        config = self.config()
        seed = detect_line(track_frame(stamp=2., others=(.63,)), config, previous=None)
        self.assert_track(seed)
        for index, artifact in enumerate(("block", "crossing", "wear"), 1):
            with self.subTest(artifact=artifact):
                frame = track_frame(stamp=2. + index * .05, others=(.63,), artifact=artifact)
                result = detect_line(frame, config, previous=seed)
                self.assert_track(result)
                self.assertGreaterEqual(sum(result.track.observed), 10)
                seed = result

    def test_gradual_bend_shadow_and_motion_keep_selected_identity(self):
        config = self.config(.47)
        previous = None
        for index in range(7):
            center = .47 + index * .01
            bend = -.045 + index * .012
            frame = track_frame(stamp=3. + index * .05, center=center, bend=bend,
                                others=(center + .105,), shadow=True)
            result = detect_line(frame, config, previous=previous)
            self.assert_track(result, center=center, bend=bend)
            self.assertGreaterEqual(len(result.track.others), 1)
            previous = result

    def test_connected_y_fork_is_rejected_instead_of_picking_one_arm(self):
        config = self.config()
        previous = detect_line(track_frame(stamp=4.), config, previous=None)
        self.assert_track(previous)
        result = detect_line(track_frame(stamp=4.05, fork=True), config, previous=previous)
        self.assertFalse(result.valid, "a physical split must not silently select an arm")

    def test_missing_selected_line_cannot_jump_to_remaining_parallel_candidate(self):
        config = self.config()
        previous = detect_line(track_frame(stamp=5., others=(.60,)), config, previous=None)
        self.assert_track(previous)
        frame = track_frame(stamp=5.05, others=(.60,), missing=True)
        result = detect_line(frame, config, previous=previous)
        self.assertFalse(result.valid, "the remaining line is 10% of image width from the target")

    def test_camera_displacement_cannot_silently_replace_one_of_two_close_lines(self):
        initial = detect_line(track_frame(others=(.59,)), self.config())
        self.assert_track(initial)
        # A lone adjacent line moves into the previous gate as the original vanishes.
        remaining = track_frame(stamp=1.05, others=(.52,), missing=True)
        self.assertFalse(detect_line(remaining, self.config(), previous=initial).valid)

    def test_one_sided_fork_at_far_end_and_width_jump_fail_closed(self):
        initial = detect_line(track_frame(), self.config())
        y, x = np.mgrid[:HEIGHT, :WIDTH]
        x, y = x / (WIDTH - 1), y / (HEIGHT - 1)
        for pixels in ((y < .68) & (abs(x - (.5 + .75 * (.68 - y))) < .015),
                       abs(x - .5) < .027):
            frame = track_frame(stamp=1.05)
            raw = rgb_array(frame).copy()
            raw[pixels] = WHITE
            result = detect_line(replace(frame, pixels=raw.tobytes()), self.config(), initial)
            self.assertFalse(result.valid)

    def test_short_crossings_with_visible_continuation(self):
        y, x = np.mgrid[:HEIGHT, :WIDTH]
        x, y = x / (WIDTH - 1), y / (HEIGHT - 1)
        for slope in (0., .1, .2, .3, .4, .5):
            with self.subTest(slope=slope):
                frame = track_frame()
                raw = rgb_array(frame).copy()
                raw[(abs(y - .77 - slope * (x - .5)) <= .004) & (abs(x - .5) < .22)] = WHITE
                self.assert_track(detect_line(replace(frame, pixels=raw.tobytes()), self.config()))

    def test_wear_is_marked_as_inferred_and_click_must_hit_the_stripe(self):
        frame = track_frame(artifact="wear")
        selected = detect_line(frame, self.config())
        self.assert_track(selected)
        self.assertIn(False, selected.track.observed)
        for anchor in ((.53, .86), (.5, .40), (.5, .76)):
            self.assertFalse(detect_line(frame, replace(self.config(), anchor=anchor)).valid)

    def test_curvature_changes_sign_and_reduces_speed(self):
        straight = line_velocity(detect_line(track_frame(), self.config()), self.config())
        for direction in (-1, 1):
            config = self.config()
            frame = track_frame(bend=direction * .09)
            result = detect_line(frame, config)
            self.assert_track(result, bend=direction * .09)
            velocity = line_velocity(result, config)
            self.assertGreater(direction * result.track.curvature, .05)
            self.assertLess(direction * velocity.yaw, 0)
            self.assertLess(velocity.vx, straight.vx)

    def test_whole_curve_and_target_disappearance_with_red_surface(self):
        for scenario, length in (("track", 121), ("track_loss", 21)):
            source = SyntheticReplaySource(scenario=scenario)
            result = None
            for i in range(length):
                frame = source.read().frame
                result = detect_line(frame, self.config(), result)
                self.assertEqual(result.valid, scenario == "track" or i < 20,
                                 (scenario, i, result.message))
            source.close()

    def test_select_shortened_stripe_at_default_top_and_regain_full_length(self):
        # In the indoor screenshot the far end starts at ~62.3%, inside the
        # original first band. It must still be selectable without moving the ROI.
        config = self.config()
        frame = track_frame()
        raw = rgb_array(frame).copy()
        raw[:224] = 100
        picked = detect_line(replace(frame, pixels=raw.tobytes()), config)
        self.assert_track(picked)
        self.assertTrue(picked.approaching_end)
        self.assertAlmostEqual(picked.track.endpoint_y, 224 / 359)
        self.assertTrue(all(y >= picked.track.endpoint_y for _, y in picked.points))
        full = detect_line(replace(frame, received=1.05), config, picked)
        self.assert_track(full)
        self.assertFalse(full.approaching_end)
        self.assertEqual(picked.track.selected_at, full.track.selected_at)
        self.assertLess(line_velocity(picked, config).vx, line_velocity(full, config).vx)

    def test_gap_uses_near_paint_only_and_stops_at_original_near_band(self):
        for top in (.60, .72):
            with self.subTest(top=top):
                config = replace(self.config(), roi_top=top)
                frame = track_frame(others=(.59,))
                prev = detect_line(frame, config)
                last_speed = line_velocity(prev, config).vx
                stop_row = int(np.ceil(near_stop_y(top) * (HEIGHT - 1)))
                for i, row in enumerate((275, 295, 311, 324, stop_row - 1, stop_row), 1):
                    raw = rgb_array(frame).copy()
                    # An aligned far continuation and a full neighbour both remain visible.
                    raw[row - 12:row, 300:340] = 100
                    result = detect_line(replace(frame, received=1. + i * .06,
                                                 pixels=raw.tobytes()), config, prev)
                    if row == stop_row:
                        self.assertFalse(result.valid)
                        self.assertIn("断点", result.message)
                        self.assertEqual(result.failed_band, (near_stop_y(top), .94))
                        with self.assertRaises(ValueError):
                            line_velocity(result, config)
                        break
                    self.assertTrue(result.valid, result.message)
                    self.assertAlmostEqual(result.track.endpoint_y, row / (HEIGHT - 1))
                    self.assertTrue(all(y >= result.track.endpoint_y for _, y in result.points))
                    self.assertAlmostEqual(result.error, 0., delta=.002)
                    command = line_velocity(result, config)
                    self.assertGreater(command.vx, 0.)
                    self.assertLess(command.vx, last_speed)
                    last_speed, prev = command.vx, result

    def test_short_curve_uses_shared_rows_and_keeps_parallel_neighbour_separate(self):
        config = self.config()
        frame = track_frame(bend=-.10, others=(.614,))
        prev = detect_line(frame, config)
        y, x = np.mgrid[:HEIGHT, :WIDTH]
        selected = np.abs(x / (WIDTH - 1) - path_center(y / (HEIGHT - 1), bend=-.10)) <= .015
        for i, row in enumerate((225, 247, 270, 278, 290, 308, 323, 327), 1):
            raw = rgb_array(frame).copy()
            raw[(y < row) & selected] = 100
            result = detect_line(replace(frame, received=1. + i * .06, pixels=raw.tobytes()),
                                 config, prev)
            self.assertTrue(result.valid, (row, result.message))
            self.assertTrue(result.track.others)
            self.assertAlmostEqual(result.track.endpoint_y, row / (HEIGHT - 1))
            for px, py in result.points:
                self.assertAlmostEqual(px, float(path_center(py, bend=-.10)), delta=.008)
            prev = result

    def test_remaining_parallel_line_cannot_take_over_short_target(self):
        config = self.config()
        frame = track_frame(others=(.59,))
        prev = detect_line(frame, config)
        raw = rgb_array(frame).copy()
        raw[:320, 300:340] = 100
        short = detect_line(replace(frame, pixels=raw.tobytes(), received=1.05), config, prev)
        self.assertTrue(short.valid)
        self.assertTrue(short.approaching_end)
        lone_neighbour = track_frame(stamp=1.1, others=(.52,), missing=True)
        self.assertFalse(detect_line(lone_neighbour, config, short).valid)


class ConfirmedEndpointTests(unittest.TestCase):
    """Terminal confirmation is extra evidence; every TrackEnd still stops."""

    def setUp(self):
        self.config = LineConfig(color=WHITE, trapezoid=True, roi_top=.6, anchor=(.5, .86))
        self.caught = []

        def observe(*args, **kwargs):
            try:
                return find_track(*args, **kwargs)
            except TrackEnd as exc:
                self.caught.append(exc)
                raise

        instrument = patch("control.line_follow.find_track", side_effect=observe)
        instrument.start()
        self.addCleanup(instrument.stop)

    def frame(self, endpoint=None, *, index=0, width=640, gap=False, center=.5,
              half_width=.015, crossing=False, fragments=False, other=None):
        height = width * 9 // 16
        yy, xx = np.mgrid[:height, :width]
        x, y = xx / (width - 1), yy / (height - 1)
        rgb = np.full((height, width, 3), 100, np.uint8)
        target = (abs(x - center) <= half_width) & (y >= .50)
        if endpoint is not None:
            target &= ((y >= endpoint) | (gap & (y < endpoint - .12)))
        if fragments:
            # Two missing rows survive the single-row wear cleanup.
            target &= ~((yy == int(height * .925)) | (yy == int(height * .925) + 1))
        rgb[target] = WHITE
        if crossing:
            rgb[(y >= .925) & (y <= .933) & (abs(x - center) < .09)] = WHITE
        if other is not None:
            rgb[(abs(x - other) <= .015) & (y >= .50)] = WHITE
        return PreviewFrame(width, height, width * 3, rgb.tobytes(), 10. + index / 14., 14)

    def approach(self, *, width=640, gap=False):
        result = detect_line(self.frame(width=width), self.config)
        self.assertTrue(result.valid, result.message)
        for index, endpoint in enumerate((.86, .875, .89, .905), 1):
            result = detect_line(self.frame(endpoint, index=index, width=width, gap=gap),
                                 self.config, result)
            self.assertTrue(result.valid, result.message)
            self.assertFalse(self.caught, "confirmation must wait for the unchanged stopping band")
        return result

    def test_progressing_real_end_confirms_only_at_stop_band_with_three_or_more_remaining_rows(self):
        for width in (320, 640):
            with self.subTest(width=width):
                self.caught.clear()
                previous = self.approach(width=width)
                self.assertGreaterEqual(len(previous.track.endpoint_history), 3)
                result = detect_line(self.frame(.92, index=5, width=width), self.config, previous)
                self.assertFalse(result.valid)
                self.assertEqual(len(self.caught), 1)
                end = self.caught[-1]
                self.assertTrue(end.confirmed)
                self.assertGreaterEqual(end.endpoint_y, near_stop_y(.6))
                self.assertAlmostEqual(end.endpoint_y, np.ceil(.92 * (width * 9 // 16 - 1)) /
                                       (width * 9 // 16 - 1))
                self.assertTrue(result.confirmed_end)
                self.assertEqual(result.end_y, end.endpoint_y)
                self.assertEqual(result.previous_stamp, previous.received)

    def test_single_pixel_advances_are_measurable_at_low_speed(self):
        result = detect_line(self.frame(), self.config)
        for index, row in enumerate(range(318, 330), 1):
            result = detect_line(self.frame(row / 359, index=index), self.config, result)
            if row < 329:
                self.assertTrue(result.valid)
        self.assertTrue(result.confirmed_end)

    def test_visible_far_continuation_is_a_gap_and_never_a_confirmed_terminal_end(self):
        previous = self.approach(gap=True)
        self.assertEqual(previous.track.endpoint_history, ())
        result = detect_line(self.frame(.92, index=5, gap=True), self.config, previous)
        self.assertFalse(result.valid)
        self.assertFalse(result.confirmed_end)
        self.assertFalse(self.caught[-1].confirmed)

    def test_sudden_end_jump_stationary_flicker_and_insufficient_history_do_not_confirm(self):
        sequences = ((.92,), (.86, .87, .88, .92), (.895, .900, .905, .905, .92),
                     (.86, .875, .86, .905, .92), (.89, .905, .92))
        for endpoints in sequences:
            with self.subTest(endpoints=endpoints):
                self.caught.clear()
                previous = detect_line(self.frame(), self.config)
                for index, endpoint in enumerate(endpoints, 1):
                    result = detect_line(self.frame(endpoint, index=index), self.config, previous)
                    if not result.valid:
                        break
                    previous = result
                self.assertFalse(result.valid)
                self.assertEqual(len(self.caught), 1)
                self.assertFalse(self.caught[-1].confirmed)

    def test_near_stub_must_match_previous_position_width_and_have_contiguous_paint(self):
        cases = ({"center": .52}, {"half_width": .025}, {"crossing": True},
                 {"fragments": True}, {"other": .54}, {"endpoint": .936})
        for changes in cases:
            with self.subTest(changes=changes):
                self.caught.clear()
                previous = self.approach()
                parameters = dict(endpoint=.92, index=5)
                parameters.update(changes)
                result = detect_line(self.frame(**parameters), self.config, previous)
                self.assertFalse(result.valid)
                self.assertFalse(any(end.confirmed for end in self.caught))

    def test_lost_target_and_outdated_endpoint_history_cannot_confirm(self):
        previous = self.approach()
        lost = self.frame(.92, index=5)
        raw = rgb_array(lost).copy()
        raw[:] = 100
        result = detect_line(replace(lost, pixels=raw.tobytes()), self.config, previous)
        self.assertFalse(result.valid)
        self.assertEqual(self.caught, [])
        # Receiving a valid-looking short stub after a long pause cannot use
        # otherwise plausible endpoint history to obtain terminal confirmation.
        result = detect_line(self.frame(.92, index=20), self.config, previous)
        self.assertFalse(result.valid)
        self.assertEqual(self.caught, [])

    def test_crossbar_clipped_by_trapezoid_cannot_hide_as_a_terminal_end(self):
        previous = self.approach()
        frame = self.frame(.92, index=5)
        raw = rgb_array(frame).copy()
        # This broad bar is intentionally excluded from the inside-ROI runs.
        # Its original camera pixels must still veto positive confirmation.
        raw[328:331, 10:630] = WHITE
        result = detect_line(replace(frame, pixels=raw.tobytes()), self.config, previous)
        self.assertFalse(result.valid)
        self.assertEqual(len(self.caught), 1)
        self.assertFalse(self.caught[-1].confirmed)


class AsyncTrackLineTests(unittest.TestCase):
    def setUp(self):
        self.config = LineConfig(color=WHITE, trapezoid=True, roi_top=.6, anchor=(.5, .86))
        self.tracker = LineTracker(self.config)
        self.addCleanup(self.tracker.close)

    def finish(self, frame):
        """Wait only for bounded in-memory work, then poll with a deterministic clock."""
        self.tracker.update(frame, frame.received)
        job = self.tracker._job
        if job is not None:
            job.result(timeout=2.)
        self.tracker.update(frame, frame.received + .001)
        return self.tracker.result

    def select(self, frame):
        self.tracker.select(frame, self.config)
        result = self.finish(frame)
        self.assertIsNotNone(result)
        self.assertTrue(result.valid, result.message)
        self.assertEqual(len(result.points), 14)
        return result

    def assert_not_locked(self, frame):
        result = self.finish(frame)
        self.assertFalse(result is not None and result.valid, "selection must be explicit after loss")
        with self.assertRaises(ValueError):
            self.tracker.command(frame.received + .002)

    def test_stream_gap_discards_lock_and_requires_new_click(self):
        first = track_frame(stamp=10., others=(.62,))
        self.select(first)
        self.tracker.update(None, 10.05)
        self.assertIsNone(self.tracker.result)
        self.assert_not_locked(track_frame(stamp=10.10, others=(.62,)))
        self.assert_not_locked(track_frame(stamp=10.15, others=(.62,), missing=True))
        self.select(track_frame(stamp=10.20, others=(.62,)))

    def test_invalid_detection_latches_without_reusing_original_anchor(self):
        self.select(track_frame(stamp=11., others=(.62,)))
        self.assert_not_locked(track_frame(stamp=11.05, others=(.62,), missing=True))
        self.assert_not_locked(track_frame(stamp=11.10, others=(.62,)))
        self.select(track_frame(stamp=11.15, others=(.62,)))

    def test_pending_click_job_cannot_reacquire_after_reset(self):
        frame = track_frame(stamp=12., others=(.62,))
        self.tracker.select(frame, self.config)
        pending = self.tracker._job
        self.tracker.update(None, 12.01)
        if pending is not None:
            pending.result(timeout=2.)
        self.assert_not_locked(replace(frame, received=12.05))
        self.select(replace(frame, received=12.10))

    def test_new_selection_during_busy_worker_uses_clicked_pixels(self):
        old = track_frame(stamp=15.)
        clicked = track_frame(stamp=15.03, center=.45, others=(.55,))
        latest = track_frame(stamp=15.05, center=.55)
        started, release = Event(), Event()
        detect = self.tracker._detect

        def delay(frame, *args):
            if frame is old:
                started.set()
                release.wait(2.)
            return detect(frame, *args)

        with patch.object(self.tracker, "_detect", side_effect=delay):
            try:
                self.tracker.select(old, self.config)
                self.assertTrue(started.wait(1.))
                self.tracker.select(clicked, replace(self.config, anchor=(.45, .86)))
                self.assertIsNone(self.tracker.result)
            finally:
                release.set()
            for _ in range(2):
                self.tracker._job.result(timeout=2.)
                self.tracker.update(latest, 15.06)
            self.assertIs(self.tracker.result_frame, clicked)
            self.assertAlmostEqual(self.tracker.result.points[0][0], .45, delta=.004)
            self.tracker._job.result(timeout=2.)
            self.tracker.update(latest, 15.07)
            self.assertTrue(self.tracker.lost)
            self.assertFalse(self.tracker.result.valid)
