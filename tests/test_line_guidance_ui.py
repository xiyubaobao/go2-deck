"""Fit and steering explanations are rendered offline, without motion clients."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QApplication

from control.line_follow import LineConfig, LineResult, detect_line, line_velocity, lookahead_point
from control.motion import Velocity
from tests.test_track_lines import track_frame
from ui.line_follow import LinePage


WHITE = (235, 235, 235)


class LineGuidanceUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.page = LinePage()
        self.page.setAttribute(Qt.WA_DontShowOnScreen)
        self.page.resize(730, 740)
        self.page.show()
        self.app.processEvents()
        self.addCleanup(self.page.deleteLater)
        self.addCleanup(self.page.close)
        self.addCleanup(self.page.tracker.close)
        self.config = LineConfig(color=WHITE, anchor=(.5, .86), roi_top=.6, trapezoid=True)
        self.page.selected_color = WHITE
        self.page.anchor = self.config.anchor
        self.page.source.config = self.config
        self.page.tracker.configure(self.config)
        self.frame = track_frame(stamp=10.)

    def result(self, *, kind="curve", edge=False, endpoint=None):
        points = ((.50, .91), (.53, .82), (.61, .72))
        track = SimpleNamespace(points=points, observed=(True, True, True), widths=(.03,)*3,
                                curvature=.2, predicted=(), corridor=(), others=(),
                                endpoint_y=endpoint, fit_kind=kind, edge_exit=edge)
        return LineResult(10., True, "接近断点" if endpoint is not None else "目标白线已锁定",
                          points=points, error=.1, heading=.2,
                          mask=np.zeros((180, 320), np.uint8), track=track)

    def test_preview_uses_real_valid_fit_without_starting_a_walk(self):
        result = detect_line(self.frame, self.config)
        self.assertTrue(result.valid, result.message)
        self.assertIsNotNone(lookahead_point(result))
        expected = line_velocity(result, self.config, limit_offset=True).yaw
        self.page.show_pair(self.frame, result, "")
        self.assertIsNone(self.page.source.target)
        self.assertIsNotNone(self.page.mask.guidance)
        self.assertIn("前瞻 X", self.page.mask.toolTip())
        self.assertIn(f"预计转向 {expected:+.2f} rad/s", self.page.mask.toolTip())
        with patch.object(self.page.mask, "draw_guidance", wraps=self.page.mask.draw_guidance) as draw:
            self.assertFalse(self.page.mask.grab().isNull())
            draw.assert_called_once()

    def test_fit_kind_direction_edge_and_lookahead_are_compactly_explained(self):
        for kind, fit, yaw, direction, edge in (
            ("straight", "直线", 0., "直行", False),
            ("curve", "曲线", .25, "左转", False),
            ("corner", "折角", -.3, "右转", True),
        ):
            with self.subTest(kind=kind):
                result = self.result(kind=kind, edge=edge)
                with patch("ui.line_follow.lookahead_point", return_value=(.61, .72)) as look, \
                        patch("ui.line_follow.line_velocity", return_value=Velocity(.2, 0., yaw)) as velocity:
                    self.page.show_pair(self.frame, result, "")
                text = self.page.mask.toolTip()
                for content in (fit, direction, "前瞻 X 61% / Y 72%", f"预计转向 {yaw:+.2f} rad/s"):
                    self.assertIn(content, text)
                self.assertEqual("识别区已扩展" in text, edge)
                look.assert_called_once_with(result)
                velocity.assert_called_once_with(result, self.config, limit_offset=True)

    def test_mask_draws_lookahead_on_correct_frame_and_never_on_new_live_source(self):
        result = self.result()
        with patch("ui.line_follow.lookahead_point", return_value=(.61, .72)), \
                patch("ui.line_follow.line_velocity", return_value=Velocity(.2, 0., .25)):
            self.page.show_pair(self.frame, result, "")
            self.page.source.live = True
            self.page.source.display(replace(self.frame, received=10.1), "")
            with patch.object(self.page.mask, "draw_guidance", wraps=self.page.mask.draw_guidance) as draw:
                self.page.source.grab()
                draw.assert_not_called()
                self.page.mask.grab()
                draw.assert_called_once()
            image = QImage(320, 180, QImage.Format_ARGB32)
            image.fill(QColor("black"))
            painter = QPainter(image)
            try:
                self.page.mask.draw_guidance(painter, QRect(0, 0, 320, 180),
                                             ((.61, .72), .25, "曲线 · 左转 · 预计转向 +0.25 rad/s"))
            finally:
                painter.end()
            # The targeting crosshair reaches across the exact normalised point.
            self.assertNotEqual(image.pixelColor(round(.61*319), round(.72*179)), QColor("black"))

    def test_invalid_or_expired_fit_hides_estimate_and_keeps_endpoint_state(self):
        result = self.result(endpoint=.70)
        with patch("ui.line_follow.lookahead_point", return_value=(.61, .72)), \
                patch("ui.line_follow.line_velocity", return_value=Velocity(.17, 0., .25)):
            self.page.show_pair(self.frame, result, "")
            self.assertIn("接近断点", self.page.status.text())
            self.assertIsNotNone(self.page.mask.guidance)
            self.page.source.live = True
            self.page._refresh_detection(None, 10.31)
            self.assertIsNone(self.page.mask.guidance)
            self.assertIsNone(self.page.source.target)
            self.assertIn("过期", self.page.reason.text())
            self.page.show_pair(self.frame, result, "")
            invalid = replace(result, valid=False, message="白线断点进入最近段", at_endpoint=True,
                              failed_band=(.916, .94))
            with patch("ui.line_follow.line_velocity") as estimate:
                self.page.show_pair(self.frame, invalid, "")
                self.page.mask.grab()
                estimate.assert_not_called()
            self.assertIsNone(self.page.mask.guidance)
            self.assertEqual(self.page.reason.text(), invalid.message)
            with patch.object(self.page.source, "draw_endpoint", wraps=self.page.source.draw_endpoint) as mark, \
                    patch.object(self.page.mask, "draw_guidance") as draw:
                self.page.mask.grab()
                mark.assert_called_once()
                draw.assert_not_called()

    def test_stale_or_held_mask_never_paints_steering_overlay(self):
        result = self.result()
        with patch("ui.line_follow.lookahead_point", return_value=(.61, .72)), \
                patch("ui.line_follow.line_velocity", return_value=Velocity(.2, 0., .25)):
            self.page.show_pair(self.frame, result, "")
            for stale, held in ((400, False), (None, True)):
                with self.subTest(stale=stale, held=held):
                    self.page.mask.stale_age_ms = stale
                    self.page.mask.held_end = held
                    with patch.object(self.page.mask, "draw_guidance") as draw:
                        self.page.mask.grab()
                        draw.assert_not_called()

    def test_unavailable_lookahead_clears_previous_estimate(self):
        result = self.result()
        with patch("ui.line_follow.lookahead_point", return_value=(.61, .72)), \
                patch("ui.line_follow.line_velocity", return_value=Velocity(.2, 0., .25)):
            self.page.show_pair(self.frame, result, "")
        for point in (None, (float("nan"), .7), (.5, 1.2)):
            with self.subTest(point=point), patch("ui.line_follow.lookahead_point", return_value=point), \
                    patch("ui.line_follow.line_velocity") as estimate:
                self.page._show_detection(result, "")
                self.assertIsNone(self.page.mask.guidance)
                estimate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
