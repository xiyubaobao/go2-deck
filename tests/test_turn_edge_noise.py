"""Indoor right-corner edge noise: real RGB detection, no UI or robot I/O."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np

from communication.video import PreviewFrame
from control.line_follow import LineConfig, detect_line, line_velocity, rgb_array
from control.line_trial import MAX_OFFSET, observation_error


WHITE = (235, 235, 235)
NEAR_X, KNEE_Y, SLOPE = .686, .835, 1.15


def edge_noise_frame(*, width=640, stamp=1., split_rows=0, split_at=.75,
                     tiny_block=False, persistent_fork=False, missing=False):
    """Image-space reproduction of the visible paint, not inferred camera geometry.

    A short vertical near leg bends right above y=.835 and crosses the nominal
    66%-top trapezoid near y=.79.  Noise is confined to the outer search area.
    """
    height = width * 9 // 16
    yy, xx = np.mgrid[:height, :width]
    x, y = xx / (width - 1), yy / (height - 1)
    center = NEAR_X + SLOPE * np.maximum(0., KNEE_Y - y)
    carpet = 99 + 3 * np.sin(x * 47) * np.cos(y * 41)
    rgb = np.stack((carpet - 2, carpet, carpet + 1), axis=-1).astype(np.uint8)
    target = (np.abs(x - center) <= .015) & (y >= .50)
    if not missing:
        rgb[target] = WHITE
    row_start = round(split_at * (height - 1))
    if split_rows:
        # A shallow crack splits a 3%-wide stripe into two genuine horizontal
        # runs, then the very same paint rejoins one or two rows farther up.
        gap = max(2, round(width * .00625))
        for row in range(row_start, row_start + split_rows):
            column = round(float(center[row, 0]) * (width - 1))
            rgb[row, column - gap // 2:column + (gap + 1) // 2] = (99, 99, 99)
    if tiny_block:
        # A small detached neutral patch beside the arm, not another route.
        block = ((yy >= row_start) & (yy < row_start + 2)
                 & (np.abs(x - (center - .022)) <= .004))
        rgb[block] = WHITE
    if persistent_fork:
        # Two real, continuing arms meet outside the nominal ROI at y=.785.
        branch_center = (NEAR_X + SLOPE * np.maximum(0., KNEE_Y - y)
                         - 1.8 * np.maximum(0., .785 - y))
        branch = (np.abs(x - branch_center) <= .015) & (y >= .66) & (y <= .795)
        rgb[branch] = WHITE
    return PreviewFrame(width, height, width * 3,
                        np.ascontiguousarray(rgb).tobytes(), stamp, 20)


class TurnEdgeNoiseTests(unittest.TestCase):
    @staticmethod
    def config():
        return LineConfig(color=WHITE, trapezoid=True, roi_top=.66, anchor=(NEAR_X, .89))

    def assert_continuing_corner(self, result):
        self.assertFalse(result.confirmed_end)
        self.assertFalse(result.at_endpoint)
        self.assertTrue(result.valid, result.message)
        self.assertEqual(result.track.fit_kind, "corner")
        self.assertTrue(result.track.edge_exit)
        self.assertFalse(result.approaching_end)
        self.assertIsNone(result.track.endpoint_y)
        self.assertAlmostEqual(result.points[0][0], NEAR_X, delta=.025)
        command = line_velocity(result, self.config(), limit_offset=True)
        self.assertGreater(command.vx, 0.)
        self.assertEqual(command.vy, 0.)
        self.assertLess(command.yaw, 0., "a visible rightward turn must not command left yaw")

    def test_clean_offcentre_corner_can_be_recognised_without_claiming_endpoint(self):
        for width in (320, 640):
            with self.subTest(width=width):
                self.assert_continuing_corner(detect_line(edge_noise_frame(width=width), self.config()))

    def test_side_lit_carpet_does_not_merge_with_bend_or_create_a_branch(self):
        # Centre floor luminance around 70, rising towards 120 on the right.
        # The older row-only comparison picked up the right side as extra paint.
        config = replace(self.config(), color=(193, 205, 201))
        previous = None
        for i in range(6):
            frame = edge_noise_frame(stamp=1. + i * .05)
            y, x = np.ogrid[:frame.height, :frame.width]
            floor = (69 + 51 * np.clip((x / 639 - .58) / .42, 0., 1.)
                     + 4 * np.sin(.33 * x + .27 * y + i))
            pixels = np.repeat(floor[:, :, None], 3, axis=2).astype(np.uint8)
            pixels[rgb_array(frame)[:, :, 0] == 235] = config.color
            result = detect_line(replace(frame, pixels=pixels.tobytes()), config, previous)
            self.assert_continuing_corner(result)
            self.assertGreater(result.points[-1][0], .76)
            self.assertFalse(result.mask[308:330, 477:501].any())
            previous = result

    def test_split_must_rejoin_and_cannot_last_three_rows(self):
        result = detect_line(edge_noise_frame(split_rows=3, split_at=.77), self.config())
        self.assertFalse(result.valid)
        self.assertFalse(result.confirmed_end)

    def test_outer_arm_split_for_one_or_two_rows_then_rejoin_is_not_a_persistent_fork(self):
        for width in (320, 640):
            for rows in (1, 2):
                for place in (.75, .77):
                    with self.subTest(width=width, rows=rows, place=place):
                        clean = detect_line(edge_noise_frame(width=width), self.config())
                        self.assert_continuing_corner(clean)
                        frame = edge_noise_frame(width=width, stamp=1.05,
                                                 split_rows=rows, split_at=place)
                        result = detect_line(frame, self.config(), clean)
                        self.assert_continuing_corner(result)
                        recovered = detect_line(edge_noise_frame(width=width, stamp=1.10),
                                                self.config(), result)
                        self.assert_continuing_corner(recovered)
                        self.assertEqual(clean.track.selected_at, recovered.track.selected_at)

    def test_short_detached_white_patch_near_outer_arm_is_not_a_route_split(self):
        for width in (320, 640):
            with self.subTest(width=width):
                clean = detect_line(edge_noise_frame(width=width), self.config())
                self.assert_continuing_corner(clean)
                frame = edge_noise_frame(width=width, stamp=1.05, tiny_block=True)
                self.assert_continuing_corner(detect_line(frame, self.config(), clean))

    def test_genuine_persistent_branch_is_rejected_and_never_confirms_finish(self):
        for width in (320, 640):
            with self.subTest(width=width):
                clean = detect_line(edge_noise_frame(width=width), self.config())
                self.assert_continuing_corner(clean)
                result = detect_line(edge_noise_frame(width=width, stamp=1.05, persistent_fork=True),
                                     self.config(), clean)
                self.assertFalse(result.valid, "two persistent continuations must not choose an arm")
                self.assertFalse(result.confirmed_end)
                with self.assertRaises(ValueError):
                    line_velocity(result, self.config())

    def test_missing_corner_does_not_create_confirmed_endpoint(self):
        clean = detect_line(edge_noise_frame(), self.config())
        self.assert_continuing_corner(clean)
        result = detect_line(edge_noise_frame(stamp=1.05, missing=True), self.config(), clean)
        self.assertFalse(result.valid)
        self.assertFalse(result.confirmed_end)
        with self.assertRaises(ValueError):
            line_velocity(result, self.config())

    def test_geometry_tolerance_does_not_relax_real_walk_lateral_offset_limit(self):
        frame = edge_noise_frame()
        result = detect_line(frame, self.config())
        self.assert_continuing_corner(result)
        self.assertGreater(abs(result.error) / 2, MAX_OFFSET)
        tracker = SimpleNamespace(config=self.config(), result=result, result_frame=frame, lost=False)
        stream = SimpleNamespace(frame=frame)
        reason = observation_error(tracker, stream, frame.received)
        self.assertIn("横向偏差超限", reason)
        self.assertIn("偏右", reason)
        self.assertIn("10%", reason)
        # The independent safety gate remains 10% of image width even though
        # preview fitting can recognise a farther-off-centre selected stripe.
        self.assertEqual(MAX_OFFSET, .10)

    def test_noise_is_actual_short_lived_rgb_run_split_not_a_detector_flag(self):
        frame = edge_noise_frame(split_rows=2)
        pixels = rgb_array(frame)
        row = round(.75 * (frame.height - 1))
        counts = []
        for level in (row - 1, row, row + 1, row + 2):
            white = np.all(pixels[level] == WHITE, axis=1)
            edges = np.flatnonzero(np.diff(np.pad(white.astype(np.int8), (1, 1))))
            counts.append(len(edges) // 2)
        self.assertEqual(counts, [1, 2, 2, 1])
