"""Image-space geometry only: no Qt, communication, images or hardware."""
import unittest

import numpy as np

from control.track_corner import fit_corner


class CornerFitTests(unittest.TestCase):
    def setUp(self):
        self.t = (np.arange(14) + .5) / 14
        self.widths = .030 - self.t * .015
        self.present = np.ones(14, dtype=bool)

    def fit(self, x, *, widths=None, present=None, width=640, t=None):
        return fit_corner(self.t if t is None else t, x,
                          self.widths if widths is None else widths,
                          self.present if present is None else present, width)

    def corner(self, sign=-1):
        return .55 + sign * (.045 * self.t + .44 * np.maximum(0., self.t - .61))

    def test_screenshot_centres_support_one_left_corner_with_observed_far_arm(self):
        centers = np.array((.560, .555, .552, .549, .545, .542, .537,
                            .533, .525, .487, .452, .417, .384, .349))
        widths = np.array((.032, .032, .029, .027, .027, .024, .024,
                           .021, .024, .023, .019, .019, .016, .013))
        result = self.fit(centers, widths=widths, width=375)
        self.assertIsNotNone(result)
        xs, expected, keep, curve = result
        self.assertGreaterEqual(keep.sum(), 11)
        self.assertTrue(keep[0] and keep[-1])
        self.assertLess(np.max(abs(xs[keep] - centers[keep])), .006)
        self.assertTrue(np.all(expected > 0))
        self.assertLess(curve, -.15)
        self.assertGreaterEqual(curve, -.35)

    def test_left_and_right_corners_return_continuous_bounded_geometry(self):
        for sign in (-1, 1):
            with self.subTest(sign=sign):
                x = self.corner(sign)
                result = self.fit(x)
                self.assertIsNotNone(result)
                xs, widths, keep, curve = result
                self.assertGreater(sign * curve, .15)
                self.assertLessEqual(abs(curve), .35)
                self.assertGreaterEqual(keep.sum(), 11)
                self.assertLess(np.max(abs(xs - x)), .004)
                self.assertLess(np.max(abs(np.diff(xs) / np.diff(self.t))), .72)

    def test_one_isolated_position_and_width_outlier_are_not_fitted(self):
        x = self.corner()
        x[4] += .014
        widths = self.widths.copy()
        widths[8] *= 2.6
        result = self.fit(x, widths=widths)
        self.assertIsNotNone(result)
        _, _, keep, _ = result
        self.assertFalse(keep[4])
        self.assertFalse(keep[8])
        self.assertGreaterEqual(keep.sum(), 11)

    def test_missing_samples_need_sufficient_support_on_both_arms_and_both_ends(self):
        for missing in ((0,), (13,), (9, 10, 11), (3, 5, 7, 9)):
            with self.subTest(missing=missing):
                present = self.present.copy()
                present[list(missing)] = False
                self.assertIsNone(self.fit(self.corner(), present=present))

    def test_edge_corner_uses_three_samples_only_with_a_fully_measured_other_arm(self):
        for knot in (.20, .22, .78, .80):
            with self.subTest(knot=knot):
                x = .55 - .045 * self.t - .44 * np.maximum(0., self.t - knot)
                result = self.fit(x)
                self.assertIsNotNone(result)
                xs, _, keep, curve = result
                self.assertTrue(keep.all())
                self.assertLess(np.max(abs(xs - x)), .003)
                self.assertLess(curve, -.15)
        # Two samples on one arm are insufficient, even with perfect pixels.
        x = .55 - .045 * self.t - .44 * np.maximum(0., self.t - .14)
        self.assertIsNone(self.fit(x))
        for knot in (.20, .80):
            x = .55 - .045 * self.t - .44 * np.maximum(0., self.t - knot)
            present = self.present.copy()
            present[5] = False
            self.assertIsNone(self.fit(x, present=present))

    def test_straight_and_smooth_quadratic_curves_are_left_to_the_ordinary_fit(self):
        for x in (.5 + .08 * self.t, .5 - .25 * self.t ** 2,
                  .5 + .18 * (self.t - .5) ** 2,
                  .55 - .18 * np.sin(self.t * np.pi / 2),
                  .55 - .16 * (1 - np.sqrt(1 - (.9 * self.t) ** 2)),
                  .55 - .2 * self.t ** 3):
            self.assertIsNone(self.fit(x))

    def test_step_extreme_slope_zigzag_and_width_step_are_rejected(self):
        x = self.corner()
        width_step = self.widths.copy()
        width_step[7:] *= 2
        for measured, widths in ((.5 + .10 * (self.t > .60), self.widths),
                                  (.2 + .80 * self.t, self.widths),
                                  (.5 + .08 * np.sin(self.t * 5 * np.pi), self.widths),
                                  (x, width_step)):
            with self.subTest(measured=measured.tolist()):
                self.assertIsNone(self.fit(measured, widths=widths))

    def test_invalid_shapes_clocks_and_nonfinite_observations_fail_closed(self):
        x = self.corner()
        invalid = x.copy()
        invalid[2] = np.nan
        self.assertIsNone(self.fit(invalid))
        self.assertIsNone(self.fit(x, t=self.t[::-1]))
        self.assertIsNone(self.fit(x, width=0))
        self.assertIsNone(fit_corner(self.t[:-1], x[:-1], self.widths[:-1], self.present[:-1], 640))


if __name__ == "__main__":
    unittest.main()
