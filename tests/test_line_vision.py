"""Synthetic, camera-free examples for the stage 2 visual preview."""
import unittest

import numpy as np

from communication.video import PreviewFrame
from control.line_follow import LineConfig, detect_line, rgb_array, roi_bounds


def _frame(rgb, stamp=1.):
    height, width = rgb.shape[:2]
    return PreviewFrame(width, height, 3 * width, rgb.tobytes(), stamp, 30)


def scene(kind, stamp=1.):
    """A perspective floor with the default red stripe and known geometry."""
    if kind not in ("straight", "left", "right", "shadow", "gap", "fork"):
        raise ValueError(kind)
    y, x = np.mgrid[:360, :640]
    x, y = x / 639, y / 359
    floor = np.where(y < .28, 93 + 36 * y, 143 + 40 * y - 45 * (x - .5)**2)
    rgb = np.stack((floor - 6, floor, floor + 5), axis=-1)
    distance = np.clip((1 - y) / .7, 0, 1)
    radius = .033 - .026 * distance
    center = .5
    if kind in ("left", "right"):
        center += (-1 if kind == "left" else 1) * .27 * distance**2
    stripe = np.abs(x - center) <= radius
    if kind == "fork":
        stripe = np.abs(np.abs(x - .5) - np.maximum(0, .7 - y) * .67) <= radius
    if kind == "gap":
        stripe &= (y < .62) | (y > .72)
    rgb[stripe & (y >= .30)] = LineConfig().color
    if kind == "shadow":
        rgb[(y - x * .26 > .42) & (y - x * .26 < .63)] *= .36
    return _frame(rgb.astype(np.uint8), stamp)


def white_floor_scene(kind="straight", *, sides=True):
    """A white perspective stripe on textured carpet, plus unrelated white tape."""
    y, x = np.mgrid[:360, :640]
    x, y = x / 639, y / 359
    carpet = 91 + 16 * y + 5 * np.sin(x * 73) * np.sin(y * 59)
    rgb = np.stack((carpet - 3, carpet, carpet + 2), axis=-1)
    depth = np.clip((y - .30) / .64, 0, 1)
    radius = .006 + .014 * depth
    center = np.full_like(x, .5)
    if kind in ("left", "right"):
        center += (-1 if kind == "left" else 1) * .12 * np.clip((.94 - y) / .34, 0, 1)**2
    elif kind == "boundary":
        center += .36 * np.clip((y - .60) / .34, 0, 1)
    elif kind == "jump":
        center[(y >= .82) & (y <= .84)] = .68
    stripe = np.abs(x - center) <= radius
    if kind == "fork":
        stripe = np.abs(np.abs(x - .5) - np.maximum(0, .80 - y) * .45) <= radius
    elif kind == "gap":
        stripe &= (y < .74) | (y > .77)
    elif kind == "missing":
        stripe[:] = False
    elif kind == "wide":
        stripe = (x >= .05) & (x <= .45)
    if sides:
        offset = .24 + .16 * depth
        stripe |= np.abs(np.abs(x - .5) - offset) <= .009
    rgb[stripe & (y >= .30)] = 235
    # A large white object above the selected ground ROI.
    rgb[(x > .18) & (x < .82) & (y > .32) & (y < .46)] = 239
    if kind == "shadow":
        rgb[(y > .72) & (y < .80)] *= .44
    return _frame(rgb.astype(np.uint8), 42.)


class VisionTests(unittest.TestCase):
    def test_roi_bounds_are_shared_normalised_ground_geometry(self):
        full = LineConfig(roi_top=.6)
        trap = LineConfig(roi_top=.6, trapezoid=True)
        self.assertEqual(roi_bounds(full, .6), (0., 1.))
        for y, expected in ((.6, (.35, .65)), (.77, (.25, .75)), (.94, (.15, .85)),
                            (0., (.35, .65)), (1., (.15, .85))):
            actual = roi_bounds(trap, y)
            self.assertTrue(all(type(value) is float for value in actual))
            np.testing.assert_allclose(actual, expected)
        for value in (0, 1, "true", None):
            with self.subTest(trapezoid=value), self.assertRaises(ValueError):
                LineConfig(trapezoid=value)
        with self.assertRaises(ValueError):
            roi_bounds(trap, float("nan"))

    def test_white_perspective_line_ignores_external_sides_and_upper_clutter(self):
        config = LineConfig(color=(235, 235, 235), roi_top=.6, trapezoid=True)
        for kind in ("straight", "left", "right", "shadow"):
            with self.subTest(kind=kind):
                frame = white_floor_scene(kind)
                result = detect_line(frame, config)
                self.assertTrue(result.valid, result.message)
                self.assertEqual(len(result.points), 7)
                self.assertIsNone(result.failed_band)
                self.assertEqual(result.received, frame.received)
                self.assertEqual(result.mask.shape, (180, 320))
                self.assertEqual(result.mask.dtype, np.uint8)
                self.assertTrue(result.mask.flags.c_contiguous)
                self.assertEqual(set(np.unique(result.mask)), {0, 255})
                self.assertFalse(result.mask[:108].any())
                self.assertFalse(result.mask[int(180 * .94):].any())
                yy, xx = np.nonzero(result.mask)
                for row, column in zip(yy, xx):
                    left, right = roi_bounds(config, row / 179)
                    self.assertLessEqual(left, column / 319)
                    self.assertLessEqual(column / 319, right)
                for x, y in result.points:
                    self.assertEqual(result.mask[round(179 * y), round(319 * x)], 255)
                    pixel = rgb_array(frame)[round(359 * y), round(639 * x)]
                    self.assertGreater(int(pixel.min()), 170 if kind != "shadow" else 90)
                if kind in ("left", "right"):
                    self.assertGreater(result.heading * (-1 if kind == "left" else 1), .08)
        full = detect_line(white_floor_scene(), LineConfig(color=(235,) * 3, roi_top=.6))
        self.assertFalse(full.valid)
        self.assertIn("分叉", full.message)

    def test_trapezoid_still_rejects_fork_gap_boundary_width_and_jump(self):
        config = LineConfig(color=(235,) * 3, roi_top=.6, trapezoid=True)
        for kind, message in (("fork", "分叉"), ("gap", "中断"), ("boundary", "边界"),
                              ("wide", "过宽"), ("jump", "跳变"), ("missing", "未检测到")):
            with self.subTest(kind=kind):
                result = detect_line(white_floor_scene(kind), config)
                self.assertFalse(result.valid)
                self.assertIn(message, result.message)
                self.assertIsNotNone(result.failed_band)
                self.assertEqual(result.mask.shape, (180, 320))
                self.assertLess(len(result.points), 7)

    def test_stripe_centers_in_source_frame_and_mask(self):
        for kind in ("straight", "left", "right", "shadow"):
            with self.subTest(kind=kind):
                frame = scene(kind, 25.)
                result = detect_line(frame, LineConfig())
                self.assertTrue(result.valid, result.message)
                self.assertIsNone(result.failed_band)
                self.assertEqual(len(result.points), 7)
                self.assertEqual(result.received, 25.)
                self.assertEqual(result.mask.shape, (180, 320))
                self.assertEqual(result.mask.dtype, np.uint8)
                self.assertTrue(result.mask.flags.c_contiguous)
                self.assertEqual(set(np.unique(result.mask)), {0, 255})
                self.assertFalse(result.mask[:81].any())
                for x, y in result.points:
                    pixel = rgb_array(frame)[round(359 * y), round(639 * x)]
                    self.assertGreater(pixel[0], pixel[1])
                    self.assertEqual(result.mask[round(179 * y), round(319 * x)], 255)
                if kind in ("left", "right"):
                    self.assertGreater(result.heading * (1 if kind == "right" else -1), .15)

    def test_gap_and_fork_have_different_reasons_and_localized_failure(self):
        for kind, reason in (("fork", "分叉"), ("gap", "中断")):
            with self.subTest(kind=kind):
                result = detect_line(scene(kind), LineConfig())
                self.assertFalse(result.valid)
                self.assertIn(reason, result.message)
                top, bottom = result.failed_band
                self.assertTrue(.55 < top < bottom < .80)
                self.assertTrue(result.mask.any())

    def test_red_hue_wraps_and_blue_does_not_match(self):
        raw = np.full((180, 320, 3), 145, np.uint8)
        raw[:, 154:166] = (220, 19, 28)
        config = LineConfig(color=(220, 28, 19), tolerance=.06)
        self.assertTrue(detect_line(_frame(raw), config).valid)
        raw[:, 154:166] = (18, 30, 220)
        self.assertFalse(detect_line(_frame(raw), config).valid)

    def test_black_and_white_tape_require_floor_contrast(self):
        for value in (15, 235):
            with self.subTest(value=value):
                config = LineConfig(color=(value,) * 3)
                raw = np.full((180, 320, 3), 130, np.uint8)
                raw[:, 154:166] = value
                raw[100:120] = raw[100:120] // 2
                self.assertTrue(detect_line(_frame(raw), config).valid)
                raw[:] = value
                self.assertFalse(detect_line(_frame(raw), config).valid)

    def test_thin_diagonal_survives_without_hiding_ambiguity(self):
        raw = np.full((180, 320, 3), 145, np.uint8)
        for y in range(180):
            raw[y, 185 - y // 2:189 - y // 2] = LineConfig().color
        self.assertTrue(detect_line(_frame(raw), LineConfig()).valid)
        raw[:, 210:318] = LineConfig().color
        result = detect_line(_frame(raw), LineConfig())
        self.assertFalse(result.valid)
        self.assertIn("过宽", result.message)

    def test_position_jump_inside_a_band(self):
        raw = np.full((180, 320, 3), 145, np.uint8)
        raw[:, 154:166] = LineConfig().color
        raw[144:147] = np.roll(raw[144:147], 70, axis=1)
        result = detect_line(_frame(raw), LineConfig())
        self.assertFalse(result.valid)
        self.assertIn("跳变", result.message)

    def test_isolated_pixel_removed_but_clipped_edge_rejected(self):
        raw = np.full((180, 320, 3), 145, np.uint8)
        raw[:, 154:166] = LineConfig().color
        raw[110, 0] = LineConfig().color
        result = detect_line(_frame(raw), LineConfig())
        self.assertTrue(result.valid)
        self.assertEqual(result.mask[110, 0], 0)
        raw = np.roll(raw, -154, axis=1)
        result = detect_line(_frame(raw), LineConfig())
        self.assertFalse(result.valid)
        self.assertIn("边界", result.message)

    def test_compression_specks_and_single_missing_row_do_not_break_stripe(self):
        rng = np.random.default_rng(42)
        for color in ((230, 45, 45), (235, 235, 235), (17, 17, 17)):
            with self.subTest(color=color):
                config = LineConfig(color=color)
                raw = np.full((180, 320, 3), 130, np.int16)
                raw[:, 154:166] = color
                raw[100:103, 90:93] = color
                raw[125] = 130
                raw[135, 159:161] = 130
                raw += rng.integers(-7, 8, raw.shape, dtype=np.int16)
                result = detect_line(_frame(raw.astype(np.uint8)), config)
                self.assertTrue(result.valid, result.message)
                self.assertFalse(result.mask[100:103, 90:93].any())
                self.assertEqual(result.mask[125, 160], 255)
                raw[130:133] = 130
                self.assertFalse(detect_line(_frame(raw.astype(np.uint8)), config).valid)
                raw[130:133, 154:166] = color
                raw[:, 90:92] = color
                self.assertIn("分叉", detect_line(_frame(raw.astype(np.uint8)), config).message)
