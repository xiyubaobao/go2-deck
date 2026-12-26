"""Recognition statistics use timestamps and results only, never hardware."""
import unittest

from control.line_follow import MAX_FRAME_AGE, LineResult
from control.line_metrics import LineMetrics


def result(stamp, valid=True, error=0.):
    return LineResult(stamp, valid, "有效" if valid else "丢线", error=error)


class LineMetricsTests(unittest.TestCase):
    def test_counts_valid_and_invalid_frames_and_measures_maxima(self):
        metrics = LineMetrics(10.)
        self.assertTrue(metrics.add(result(10., error=-.2), 10.05))
        self.assertTrue(metrics.add(result(10.1, False, error=8.), 10.2))
        self.assertTrue(metrics.add(result(10.5, error=.4), 10.7))
        self.assertEqual((metrics.count, metrics.valid), (3, 2))
        self.assertAlmostEqual(metrics.max_age_ms, 200.)
        self.assertAlmostEqual(metrics.max_gap_ms, 400.)
        self.assertAlmostEqual(metrics.max_offset_pct, 20.)
        self.assertEqual(metrics.last_stamp, 10.5)

    def test_duplicate_and_out_of_order_samples_do_not_change_statistics(self):
        metrics = LineMetrics(1.)
        self.assertTrue(metrics.add(result(1.2), 1.25))
        for sample, now in ((result(1.2, False), 1.3), (result(1.1), 1.3),
                            (result(1.24), 1.24)):
            self.assertFalse(metrics.add(sample, now))
        self.assertEqual((metrics.count, metrics.valid, metrics.last_stamp), (1, 1, 1.2))
        self.assertEqual(metrics.max_gap_ms, 0.)

    def test_rejects_stale_future_and_pre_run_frames_without_consuming_stamp(self):
        metrics = LineMetrics(1.)
        self.assertFalse(metrics.add(result(.99), 1.1))
        self.assertFalse(metrics.add(result(1.1), 1.1 + MAX_FRAME_AGE + .01))
        self.assertFalse(metrics.add(result(1.2), 1.19))
        self.assertTrue(metrics.add(result(1.2), 1.21))
        self.assertEqual(metrics.count, 1)

    def test_freshness_boundary_is_inclusive(self):
        metrics = LineMetrics(0.)
        self.assertTrue(metrics.add(result(0.), MAX_FRAME_AGE))
        self.assertAlmostEqual(metrics.max_age_ms, MAX_FRAME_AGE * 1000)

    def test_invalid_clocks_and_error_cannot_corrupt_metrics(self):
        metrics = LineMetrics(1.)
        for value in (float("nan"), float("inf"), -float("inf"), None, "bad", True):
            with self.subTest(clock=value):
                self.assertFalse(metrics.add(result(value), 1.1))
                self.assertFalse(metrics.add(result(1.), value))
        self.assertFalse(metrics.add(result(1., error=float("nan")), 1.1))
        self.assertTrue(metrics.add(result(1., False, error=float("nan")), 1.1))
        self.assertEqual((metrics.count, metrics.valid), (1, 0))
        self.assertEqual(metrics.max_offset_pct, 0.)

    def test_summary_has_duration_rates_and_local_age_scope(self):
        metrics = LineMetrics(10.)
        metrics.add(result(10., error=-.3), 10.05)
        metrics.add(result(10.2, False), 10.3)
        report = metrics.summary(11.)
        for text in ("耗时 1.0 s", "样本 2", "识别有效率 50.0%", "检测帧率 2.0 Hz",
                     "最大帧龄 100 ms", "最长间隔 200 ms", "最大横偏 15.0%",
                     "本机接收后", "非端到端"):
            self.assertIn(text, report)

    def test_empty_and_invalid_reporting_clocks_are_finite_and_do_not_mutate(self):
        metrics = LineMetrics(1.)
        self.assertIsNone(metrics.last_stamp)
        self.assertIn("检测帧率 0.0 Hz", metrics.summary(1.))
        self.assertIn("识别有效率 0.0%", metrics.summary(float("nan")))
        self.assertTrue(metrics.add(result(1.5), 1.6))
        for now in (float("inf"), None, .5):
            self.assertIn("耗时 0.6 s", metrics.summary(now))
        self.assertEqual((metrics.count, metrics.valid, metrics.last_stamp), (1, 1, 1.5))

    def test_constructor_rejects_invalid_start(self):
        for started in (-1., float("nan"), float("inf"), None, "bad", True):
            with self.subTest(started=started), self.assertRaises(ValueError):
                LineMetrics(started)


if __name__ == "__main__":
    unittest.main()
