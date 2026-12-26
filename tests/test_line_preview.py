"""Exercise the preview through the real Qt page using only in-memory frames."""
import unittest
from dataclasses import replace
from pathlib import Path
from time import monotonic, sleep
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from communication.mock_client import MockClient
from control.line_follow import MAX_FRAME_AGE, LineResult, rgb_array
from control.line_metrics import LineMetrics
from control.motion import Velocity
from control.replay_sources import SyntheticReplaySource
from control.safety import State
from tests.test_line_vision import scene
from ui.main_window import MainWindow


class PreviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.w = MainWindow(profile_path=Path(tmp.name)/"speed.json", log_directory=Path(tmp.name))
        self.w.timer.stop()
        self.w.setAttribute(Qt.WA_DontShowOnScreen)
        self.w.show()
        self.addCleanup(self.w.deleteLater)
        self.addCleanup(self.w.close)
        self.client = MockClient()
        self.stream = self.client.video = SimpleNamespace(
            available=True, enabled=False, frame=None, message="视频已关闭", generation=0, request=Mock())
        with patch("ui.main_window.WebRTCClient", return_value=self.client):
            self.w.link.click()
        self.page = self.w.line_page
        self.w.nav[self.w.pages.indexOf(self.page)].click()
        self.app.processEvents()

    def frame(self, frame):
        self.stream.enabled = True
        self.stream.frame = frame
        self.step(frame.received, set())

    def step(self, now, keys):
        # Production samples its preview clock after taking the transport snapshot.
        self.preview_now = now
        with patch("ui.line_follow.monotonic", return_value=now):
            self.w.step(now, keys)

    def finish(self):
        job = self.page.tracker._job
        if job is not None:
            job.result(timeout=2)
        self.step(self.stream.frame.received + .02, set())

    def click_stripe(self):
        rect = self.page.source.image_rect()
        pos = QPoint(rect.center().x(), rect.top() + round(.83 * rect.height()))
        with patch("ui.line_follow.monotonic", return_value=self.preview_now):
            QTest.mouseClick(self.page.source, Qt.LeftButton, pos=pos)

    def test_live_preview_accepts_manual_keys_but_never_steers_automatically(self):
        page = self.page
        self.page.toggle.click()
        self.stream.request.assert_called_once_with(True)
        self.frame(scene("straight"))
        self.click_stripe()
        with patch.object(self.w.controller, "start_following") as start, \
                patch.object(page.tracker, "command") as command:
            for i, kind in enumerate(("straight", "left", "right", "shadow", "gap", "fork")):
                self.frame(scene(kind, 2. + i))
                self.finish()
                self.assertEqual(page.source.result.valid, kind not in ("gap", "fork"))
                self.assertFalse(page.mask.image.isNull())
                self.step(2.04 + i, {"R"})
                self.assertEqual(self.client.moves, i)
                self.step(2.06 + i, {"W", "J"})
                self.assertEqual(self.client.velocity, self.w.controller.speeds.command({"W", "J"}))
                self.step(2.08 + i, set())
            command.assert_not_called()
            start.assert_not_called()
        self.assertEqual(self.w.controller.state, State.LOCKED)
        self.assertEqual((self.client.moves, self.client.stops), (6, 6))

    def test_letterbox_pick_median_and_live_controls(self):
        page = self.page
        frame = scene("straight")
        pixels = rgb_array(frame).copy()
        pixels[np.all(pixels == (230, 45, 45), axis=2)] = (20, 85, 210)
        self.frame(replace(frame, pixels=pixels.tobytes()))
        self.assertGreater(page.source.image_rect().top(), 0)
        QTest.mouseClick(page.source, Qt.LeftButton, pos=QPoint(5, 2))
        self.assertIsNone(page.selected_color)
        self.click_stripe()
        self.assertEqual(page.selected_color, (20, 85, 210))
        self.frame(replace(self.stream.frame, received=1.1))
        self.finish()
        self.assertTrue(page.source.result.valid)
        self.assertEqual(page.valid_count, 1)
        self.step(1.13, set())
        self.assertEqual(page.valid_count, 1)
        page.tolerance.setValue(23)
        page.roi_top.setValue(60)
        self.assertTrue(page.mask.image.isNull())
        self.assertEqual(page.tracker.config.tolerance, .23)
        self.frame(replace(self.stream.frame, received=1.14))
        self.finish()
        self.assertEqual(page.mask.image.pixelColor(160, 95).red(), 0)
        self.assertEqual(page.mask.image.pixelColor(160, 120).red(), 255)

    def test_live_camera_advances_before_mask_and_ages_independently(self):
        page = self.page
        first = scene("straight")
        self.frame(first)
        self.click_stripe()
        self.step(1.01, set())
        page.tracker._job.result(timeout=2)
        second = scene("fork", 1.05)
        self.frame(second)
        self.assertIs(page.source.frame, second)
        self.assertEqual(page.mask.received, first.received)
        self.assertTrue(page.source.result.valid)
        with patch.object(page.source, "draw_result", wraps=page.source.draw_result) as draw:
            page.source.grab()
            draw.assert_not_called()
            page.mask.grab()
            draw.assert_called_once()
        self.finish()
        self.assertIs(page.source.frame, second)
        self.assertEqual(page.mask.received, second.received)
        self.assertIn("分叉", page.reason.text())
        self.assertIsNotNone(page.source.result.failed_band)
        old_mask = page.mask.image.copy()
        page.source.target = Velocity(.2, 0., .3)
        self.step(second.received + MAX_FRAME_AGE + .01, set())
        self.assertIs(page.source.frame, second)
        self.assertEqual(page.mask.image, old_mask)
        self.assertIsNone(page.source.result)
        self.assertIsNone(page.tracker.result)
        self.assertIsNone(page.source.target)
        self.assertFalse(page.source.sample_enabled)
        self.assertEqual(page.source.stale_age_ms, 310)
        self.assertFalse(page.source.grab().isNull())
        self.assertEqual(page.mask.stale_age_ms, 310)
        self.assertIn("非实时", page.status.text())
        self.assertIn("过期", page.metrics.text())
        self.assertEqual(page.valid_count, 0)
        self.step(second.received + 60., set())
        self.assertIs(page.source.frame, second)
        self.assertEqual(page.mask.image, old_mask)
        self.assertEqual(page.source.stale_age_ms, 60000)
        self.assertNotIn("离线", page.source.message)

    def test_restart_and_navigation_discard_old_results(self):
        page = self.page
        self.frame(scene("straight"))
        self.click_stripe()
        self.step(1.01, set())
        page.tracker._job.result(timeout=2)
        self.stream.generation += 1
        self.frame(scene("gap", 1.02))
        self.assertIsNone(page.source.result)
        self.finish()
        self.assertIn("中断", page.reason.text())
        self.w.navigate(self.w.pages.indexOf(self.w.history))
        self.assertIsNone(page.tracker.result)
        self.assertTrue(page.mask.image.isNull())
        self.assertTrue(self.stream.enabled)
        self.w.navigate(self.w.pages.indexOf(page))
        self.w.link.click()
        self.assertFalse(page.toggle.isEnabled())
        self.assertIsNone(page.source.frame)

    def test_camera_recovers_before_mask_and_only_fresh_frames_can_be_sampled(self):
        page = self.page
        first = scene("straight", 10.)
        self.frame(first)
        self.click_stripe()
        self.step(10.01, set())
        self.finish()
        self.assertFalse(page.mask.image.isNull())
        original_mask = page.mask.image.copy()
        sampled = Mock()
        page.source.sampled.connect(sampled)

        self.step(10.31, set())
        self.click_stripe()
        sampled.assert_not_called()
        with self.assertRaises(ValueError):
            page.tracker.command(10.31)

        second = scene("left", 10.4)
        self.frame(second)
        self.assertIs(page.source.frame, second)
        self.assertEqual(page.mask.image, original_mask)
        self.assertIsNone(page.source.result)
        self.assertIsNone(page.source.stale_age_ms)
        self.assertEqual(page.mask.stale_age_ms, 400)
        self.assertTrue(page.source.sample_enabled)
        self.finish()
        self.assertIs(page.source.frame, second)
        self.assertTrue(page.source.result.valid)
        self.assertIsNone(page.source.stale_age_ms)
        self.assertIsNone(page.mask.stale_age_ms)
        self.assertTrue(page.source.sample_enabled)
        self.assertEqual(page.valid_count, 1)
        self.assertNotEqual(page.mask.image, original_mask)

        # A fresh input can arrive in the same tick that the old result expires.
        third = scene("right", 10.8)
        self.frame(third)
        self.assertIs(page.source.frame, third)
        self.assertIsNone(page.source.result)
        self.assertTrue(page.source.sample_enabled)
        self.assertEqual(page.mask.stale_age_ms, 400)
        self.finish()
        self.assertIs(page.source.frame, third)
        self.assertEqual(page.valid_count, 1)
        self.assertIsNone(page.source.stale_age_ms)

    def test_slow_worker_does_not_hold_camera_or_replay_queued_frames(self):
        page = self.page
        self.frame(scene("straight", 5.))
        self.click_stripe()
        self.step(5.01, set())
        self.finish()
        old_mask = page.mask.image.copy()
        started, release = Event(), Event()
        detect = page.tracker._detect
        processed = []

        def slow(frame, config, generation):
            processed.append(frame.received)
            started.set()
            if not release.wait(2):
                raise TimeoutError
            return detect(frame, config, generation)

        with patch.object(page.tracker, "_detect", side_effect=slow):
            try:
                self.frame(scene("fork", 5.05))
                self.assertTrue(started.wait(1))
                job = page.tracker._job
                for i in range(1, 11):
                    latest = scene("left", 5.05 + .05 * i)
                    self.frame(latest)
                    self.assertIs(page.source.frame, latest)
                    self.assertIsNone(page.source.stale_age_ms)
                    self.assertTrue(page.source.sample_enabled)
                    self.assertIs(page.tracker._job, job)
                    self.assertEqual(page.mask.image, old_mask)
                self.assertEqual(page.mask.stale_age_ms, 500)
                self.assertIsNone(page.source.result)
                self.assertIsNone(page.tracker.result)
                self.assertEqual(page.valid_count, 0)
            finally:
                release.set()
            job.result(timeout=2)
            self.step(5.56, set())
            self.assertIsNone(page.source.result)
            self.finish()
        self.assertEqual(processed, [5.05, latest.received])
        self.assertIs(page.source.frame, latest)
        self.assertEqual(page.mask.received, latest.received)
        self.assertIsNone(page.mask.stale_age_ms)
        self.assertTrue(page.source.result.valid)
        self.assertEqual(page.valid_count, 1)

    def test_close_disconnect_reset_and_source_switch_clear_frozen_pair(self):
        page = self.page

        def frozen(stamp):
            self.frame(scene("straight", stamp))
            if not page.selected_color:
                self.click_stripe()
                self.step(stamp + .01, set())
            self.finish()
            self.step(stamp + .4, set())
            self.assertFalse(page.mask.image.isNull())

        def empty():
            self.assertIsNone(page.source.frame)
            self.assertTrue(page.mask.image.isNull())
            self.assertIsNone(page.source.stale_age_ms)
            self.assertIsNone(page.mask.stale_age_ms)
            self.assertIsNone(page.source.target)

        frozen(20.)
        self.stream.enabled = False
        self.step(20.41, set())
        empty()
        frozen(21.)
        page.refresh(None, 21.41)
        empty()
        frozen(22.)
        page.clear()
        empty()
        frozen(23.)
        page.scenario.setCurrentIndex(page.scenario.findData("fork"))
        empty()
        frozen(24.)
        self.step(25.2, set())
        page.roi_top.setValue(60)
        empty()

    def test_preview_reads_clock_after_async_frame_snapshot(self):
        page = self.page
        frame = scene("straight", 30.001)
        state = {"snapshot": False}

        class Stream:
            generation = 0
            available = enabled = True
            message = "实时画面"

            @property
            def frame(self):
                state["snapshot"] = True
                return frame

        def clock():
            return 30.002 if state["snapshot"] else 30.

        page.selected_color = (230, 45, 45)
        with patch("ui.line_follow.monotonic", side_effect=clock):
            page.refresh(Stream())
        self.assertIs(page.source.frame, frame)
        self.assertFalse(page.source.image.isNull())
        self.assertIsNone(page.source.stale_age_ms)
        self.assertTrue(page.source.sample_enabled)
        self.assertIs(page.tracker._frame, frame)

    def test_frozen_ticks_do_not_recopy_mask_or_restyle_badge(self):
        page = self.page
        self.frame(scene("straight", 40.))
        self.click_stripe()
        self.step(40.01, set())
        self.finish()
        self.step(40.31, set())
        with patch.object(page.mask, "display_mask", wraps=page.mask.display_mask) as copy_mask, \
                patch("ui.line_follow.badge") as restyle:
            for now in (40.32, 40.34, 40.39, 40.41, 41., 45.):
                self.step(now, set())
            copy_mask.assert_not_called()
            restyle.assert_not_called()
        self.assertEqual(page.source.stale_age_ms, 5000)
        self.assertNotIn("离线", page.replay_status.text())

    def test_sampling_checks_age_at_click_even_between_refreshes(self):
        page = self.page
        self.frame(scene("straight", 50.))
        sampled = Mock()
        page.source.sampled.connect(sampled)
        rect = page.source.image_rect()
        pos = QPoint(rect.center().x(), rect.top() + round(.83 * rect.height()))
        with patch("ui.line_follow.monotonic", return_value=50.31):
            QTest.mouseClick(page.source, Qt.LeftButton, pos=pos)
        sampled.assert_not_called()
        self.assertIsNone(page.selected_color)

    def test_each_gap_freezes_latest_unsampled_image(self):
        page = self.page
        for stamp in (60., 70.):
            frame = scene("straight", stamp)
            self.frame(frame)
            self.assertIsNone(page.source.stale_age_ms)
            self.step(stamp + 5., set())
            self.assertIs(page.source.frame, frame)
            self.assertEqual(page.source.stale_age_ms, 5000)
            self.assertTrue(page.mask.image.isNull())
            self.assertFalse(page.source.sample_enabled)

    def _advance_offline(self, page, start, count, step=.1):
        latest = None
        for index in range(count):
            now = start + index * step
            # Preserve the connected-but-disabled mock stream from setUp.
            # Changing the stream identity correctly resets and stops playback.
            page.refresh(self.stream, now)
            job = page.tracker._job
            if job is not None:
                job.result(timeout=2)
            page.refresh(self.stream, now + .001)
            latest = page.rehearsal
            self.app.processEvents()
        return latest

    def test_synthetic_course_runs_detector_turns_plots_and_never_moves(self):
        page = self.page
        self.w.navigate(self.w.pages.indexOf(page))
        with patch.object(self.w.controller, "start_following") as start, \
                patch.object(self.w.controller.client, "move") as move, \
                patch.object(page.tracker, "command") as command:
            page.start_rehearsal(100.)
            self.step(100., set())
            self.step(100.02, {"W"})
            self._advance_offline(page, 100.02, 84)
            self.assertIsNotNone(page.rehearsal)
            self.assertGreater(len(page.plot.samples), 30)
            speeds = [vx for _, vx, _ in page.plot.samples]
            yaws = [yaw for _, _, yaw in page.plot.samples]
            self.assertGreater(max(yaws), .05)
            self.assertLess(min(yaws), -.05)
            self.assertGreater(max(speeds), min(speeds))
            self.assertIsNotNone(page.source.target)
            self.assertFalse(page.source.grab().isNull())
            self.assertFalse(page.plot.grab().isNull())
            self.w.stop_button.click()
            self.assertIsNone(page.replay_source)
            self.assertIsNone(page.source.target)
            self.assertEqual(page.play_button.text(), "开始预演")
            start.assert_not_called()
            move.assert_not_called()
            command.assert_not_called()
        self.assertEqual((self.client.moves, self.client.stops), (0, 0))

    def test_synthetic_line_loss_latches_and_requires_manual_replay(self):
        page = self.page
        page.scenario.setCurrentIndex(page.scenario.findData("loss"))
        with patch.object(self.w.controller.client, "move") as move:
            page.start_rehearsal(200.)
            self._advance_offline(page, 200., 34)
            self.assertIsNone(page.replay_source)
            self.assertIsNone(page.source.target)
            self.assertIn("未检测到", page.replay_status.text())
            self.assertEqual(page.play_button.text(), "开始预演")
            move.assert_not_called()

    def test_track_preview_shows_neighbours_freezes_on_loss_and_restores_colour_settings(self):
        p = self.page
        p.roi_top.setValue(48)
        for scenario in ("track", "track_loss"):
            p.scenario.setCurrentIndex(p.scenario.findData(scenario))
            p.start_rehearsal(100.)
            self._advance_offline(p, 100., 16)
            self.assertEqual(p.roi_top.value(), 60)
            self.assertEqual(len(p.source.result.points), 14)
            self.assertTrue(p.source.result.track.others)
            self.assertIsNotNone(p.source.target)
            self.assertIsNone(p.live_sample)
            with patch.object(p.source, "draw_result", wraps=p.source.draw_result) as draw:
                p.mask.grab()
                draw.assert_called_once()
            if scenario == "track":
                p.stop_rehearsal()
            else:
                self._advance_offline(p, 101.6, 9)
                self.assertIsNone(p.replay_source)
                self.assertIsNone(p.source.target)
                self.assertTrue(p.source.frozen_replay)
                self.assertFalse(p.source.sample_enabled)
                self.assertFalse(p.mask.image.isNull())
                self.assertIn("丢失", p.replay_status.text())
        p.scenario.setCurrentIndex(p.scenario.findData("course"))
        self.assertEqual(p.roi_top.value(), 48)
        self.assertFalse(p.source.frozen_replay)
        self.assertIsNone(p.tracker.config.anchor)
        p.start_rehearsal(200.)
        self._advance_offline(p, 200., 5)
        self.assertIsNotNone(p.source.target)
        self.assertEqual(self.client.moves, 0)

    def test_short_track_marks_endpoint_and_stop_band_without_crossing_blank(self):
        p = self.page
        p.source.config = replace(p.tracker.config, roi_top=.6, trapezoid=True)
        points = ((.5, .91), (.5, .87), (.5, .83))
        track = SimpleNamespace(points=points, observed=(True, False, True),
                                predicted=((.5, .91), (.5, .83), (.5, .65)),
                                corridor=((.44, .91, .56), (.44, .83, .56), (.44, .65, .56)),
                                others=(), endpoint_y=.80)
        result = LineResult(5., True, "接近断点", points=points,
                            mask=np.zeros((180, 320), np.uint8), track=track)
        p.show_pair(scene("straight", 5.), result, "")
        self.assertEqual(p.status.text(), "接近断点")
        image = QImage(320, 180, QImage.Format_ARGB32)
        image.fill(QColor("white"))
        painter = QPainter(image)
        try:
            p.source.draw_result(painter, QRect(0, 0, 320, 180))
        finally:
            painter.end()
        # No fitted/predicted path extends into blank space beyond the endpoint.
        self.assertEqual(image.pixelColor(160, 120), QColor("white"))
        self.assertNotEqual(image.pixelColor(160, 156), QColor("white"))
        # Endpoint bar and the nearest fixed 1/14-ROI stopping band are visible.
        self.assertNotEqual(image.pixelColor(160, 143), QColor("white"))
        self.assertNotEqual(image.pixelColor(105, 168), QColor("white"))
        self.assertFalse(p.source.grab().isNull())
        self.assertFalse(p.mask.grab().isNull())

    def test_live_endpoint_marker_only_uses_matching_camera_and_mask_frames(self):
        p = self.page
        result = LineResult(5., True, "接近断点", points=((.5, .90), (.5, .84)),
                            mask=np.zeros((180, 320), np.uint8),
                            track=SimpleNamespace(endpoint_y=.82, points=((.5, .90), (.5, .84)),
                                                  observed=(True, True), predicted=(),
                                                  corridor=(), others=()))
        p.show_pair(scene("straight", 5.), result, "")
        p.source.live = True
        with patch.object(p.source, "draw_endpoint", wraps=p.source.draw_endpoint) as draw:
            p.source.grab()
            self.assertEqual(draw.call_count, 1)
            p.source.display(scene("straight", 5.1), "")
            draw.reset_mock()
            p.source.grab()
            draw.assert_not_called()
            p.mask.grab()
            draw.assert_called_once()

    def test_lost_trial_counts_final_invalid_result_once_before_stopping(self):
        controls, tracker = self.w.trials, self.page.tracker
        metrics = LineMetrics(5.)
        metrics.add(LineResult(5., True, "已锁定"), 5.01)
        trial = SimpleNamespace(metrics=metrics)
        controls.trial = trial
        tracker.result = LineResult(5.1, False, "断点进入停车区，请重新点选白线",
                                    failed_band=(.915, .94))
        tracker.lost = True
        try:
            with patch.object(controls, "stop") as stop:
                controls.tick(5.12, set(), True)
                controls.tick(5.13, set(), True)
            self.assertEqual((metrics.count, metrics.valid), (2, 1))
            self.assertEqual(stop.call_args.args, (tracker.result.message,))
        finally:
            controls.trial = None
            tracker.reset()

    def test_track_endpoint_scenario_approaches_then_freezes_on_breakpoint(self):
        p = self.page
        index = p.scenario.findData("track_end")
        self.assertGreaterEqual(index, 0)
        self.assertEqual(p.scenario.itemText(index), "白线·接近断点")
        p.scenario.setCurrentIndex(index)
        p.start_rehearsal(100.)
        approached = False
        short_segment = False
        for tick in range(100):
            self._advance_offline(p, 100. + tick * .1, 1)
            result = p.source.result
            if result is not None and result.valid and getattr(result.track, "endpoint_y", None) is not None:
                approached = True
                self.assertLessEqual(len(result.points), 14)
                short_segment |= len(result.points) < 14
                self.assertIn("接近断点", p.status.text())
                self.assertIn("接近断点", p.replay_status.text())
            if p.replay_source is None:
                break
        self.assertTrue(approached)
        self.assertTrue(short_segment)
        self.assertIsNone(p.replay_source)
        self.assertIsNone(p.source.target)
        self.assertTrue(p.source.frozen_replay)
        self.assertIn("断点", p.replay_status.text())
        self.assertIn("断点", p.metrics.text())
        self.assertIsNotNone(p.source.result.failed_band)
        self.assertEqual(self.client.moves, 0)

    def test_local_mp4_pauses_at_clicked_white_line_and_resumes_there(self):
        import av
        p = self.page
        path = self.w.profile_path.with_name("white-track.mp4")
        with av.open(str(path), "w") as output:
            stream = output.add_stream("mpeg4", rate=10)
            codec = stream.codec_context
            codec.width, codec.height, codec.pix_fmt = 320, 180, "yuv420p"
            with SyntheticReplaySource(scenario="track") as source:
                for i in range(16):
                    pixels = rgb_array(source.read().frame).copy()
                    if i < 2:
                        pixels[:] = (152, 70, 47)  # No line at the beginning of the file.
                    for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")):
                        output.mux(packet)
                for packet in stream.encode():
                    output.mux(packet)
        p.roi_top.setValue(60)
        with patch("ui.line_follow.QFileDialog.getOpenFileName", return_value=(str(path), "")):
            p.choose_video()
        decoder = p.preview_source
        deadline = monotonic() + 3.
        while decoder._queue.qsize() < 3 and monotonic() < deadline:
            sleep(.005)
        self.assertIsNone(decoder.error)
        for t in (10., 10.1, 10.2):
            p.refresh(self.stream, t)
        self.preview_now = 10.2
        self.click_stripe()
        selected = p.source.frame
        self.assertAlmostEqual(selected.received, 10.2)
        self.assertIsNotNone(p.anchor)
        p.refresh(self.stream, 15.)
        self.assertIs(p.source.frame, selected)
        p.start_rehearsal(25.)
        self._advance_offline(p, 25., 6)
        self.assertIsNotNone(p.replay_source, p.replay_status.text())
        self.assertIsNotNone(p.source.target)
        self.assertIsNone(p.live_sample)
        self.assertTrue(p.source.result.track)
        self.assertEqual(self.client.moves, 0)
        p.choose_video()
        self.assertIsNone(p.video_path)
        self.assertIsNone(p.tracker.config.anchor)

    def test_local_video_replay_uses_detector_and_stops_at_end(self):
        class FakeVideoReplay:
            def __init__(self, path):
                self.path = path
                self.origin = None
                self.last_bucket = -1
                self.done = False
                self.error = None
                self.dropout = False
                self.closed = False

            def frame(self, now):
                if self.closed or self.done:
                    return None
                if self.origin is None:
                    self.origin = now
                bucket = int((now - self.origin) * 10 + 1e-8)
                if bucket == self.last_bucket:
                    return None
                self.last_bucket = bucket
                if bucket >= 6:
                    self.done = True
                    return None
                kind = "left" if 3 <= bucket < 5 else "straight"
                return replace(scene(kind), received=now)

            def close(self):
                self.closed = True

        page = self.page
        with patch("ui.line_follow.VideoReplay", FakeVideoReplay), \
                patch("ui.line_follow.QFileDialog.getOpenFileName",
                      return_value=(r"C:\temp\local-route.mp4", "")):
            page.choose_video()
            page.refresh(self.stream, 300.)
            self.assertEqual(page.video_path.name, "local-route.mp4")
            self.assertIsNotNone(page.source.frame)
            page.start_rehearsal(301.)
            for index in range(8):
                now = 301. + index * .1
                page.refresh(self.stream, now)
                job = page.tracker._job
                if job is not None:
                    job.result(timeout=2)
                page.refresh(self.stream, now + .001)
            self.assertIsNone(page.replay_source)
            self.assertIsNone(page.source.target)
            self.assertIn("结束", page.replay_status.text())
            self.assertGreater(len(page.plot.samples), 2)
        self.assertEqual((self.client.moves, self.client.stops), (0, 0))
