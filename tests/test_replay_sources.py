"""Decode real local files and feed synthetic pixels through the real detector."""
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import av
import numpy as np

from control.line_follow import MAX_FRAME_AGE, LineConfig, detect_line, rgb_array
from control.rehearsal import Rehearsal
from control.replay_sources import SyntheticReplay, SyntheticReplaySource, VideoReplay, VideoReplaySource


class SyntheticReplayTests(unittest.TestCase):
    @staticmethod
    def white_runs(frame, y):
        """Return painted RGB235 spans, without involving the line detector."""
        rgb = rgb_array(frame)
        row = np.all(rgb[round(y * (frame.height - 1))] == 235, axis=1)
        edges = np.flatnonzero(np.diff(np.pad(row.astype(np.int8), (1, 1))))
        return list(zip(edges[::2], edges[1::2]))

    def test_track_first_frame_has_clickable_white_target_and_red_perspective_floor(self):
        for scenario in ("track", "track_loss", "track_end"):
            for source_type in (SyntheticReplaySource, SyntheticReplay):
                with self.subTest(scenario=scenario, source=source_type.__name__):
                    source = source_type(scenario=scenario)
                    self.addCleanup(source.close)
                    frame = source.read().frame if source_type is SyntheticReplaySource else source.frame(40.)
                    self.assertEqual((frame.width, frame.height, frame.stride), (320, 180, 960))
                    self.assertIsInstance(frame.pixels, bytes)
                    rgb = rgb_array(frame)
                    y, x = round(.865 * 179), round(.5 * 319)
                    self.assertTrue(np.all(rgb[y - 2:y + 3, x - 2:x + 3] == 235))
                    near = min(self.white_runs(frame, .865), key=lambda run: abs(sum(run) / 2 - 160))
                    far = min(self.white_runs(frame, .60), key=lambda run: abs(sum(run) / 2 - 160))
                    self.assertIn(near[1] - near[0], range(7, 11))
                    self.assertIn(far[1] - far[0], (3, 4))
                    self.assertGreaterEqual(len(self.white_runs(frame, .865)), 3)
                    ground = rgb[y, round(.1 * 319)].astype(int)
                    self.assertGreater(ground[0], ground[1] + 60)
                    self.assertGreater(ground[0], ground[2] + 60)

    def test_track_curve_moves_smoothly_and_contains_separate_white_markings(self):
        source = SyntheticReplaySource(scenario="track")
        centers = []
        first = None
        for _ in range(41):
            frame = source.read().frame
            first = frame if first is None else first
            runs = self.white_runs(frame, .865)
            target = min(runs, key=lambda run: abs(sum(run) / 2 - 160))
            centers.append(sum(target) / 2)
        self.assertGreater(max(centers) - min(centers), 5)
        self.assertLessEqual(max(abs(value) for value in np.diff(centers)), 2)
        self.assertNotEqual(first.pixels, frame.pixels)
        # The first transverse tick and block are independently painted pixels,
        # not metadata that tells the detector which feature to ignore.
        self.assertTrue(any(193 <= start < end <= 223 for start, end in self.white_runs(first, .62)))
        self.assertTrue(any(122 <= start < end <= 130 for start, end in self.white_runs(first, .78)))
        source.close()

    def test_track_loss_removes_only_target_and_preserves_a_close_matching_line(self):
        faulty = SyntheticReplaySource(scenario="track_loss", fault_after=.3)
        reference = SyntheticReplaySource(scenario="track_loss", fault_after=100.)
        for index in range(4):
            event, expected = faulty.read(), reference.read()
            if index < 3:
                self.assertEqual(event.frame.pixels, expected.frame.pixels)
                self.assertEqual(faulty.phase, "track")
        self.assertEqual(faulty.phase, "track_loss")
        self.assertEqual(event.now, .3)
        self.assertIsNotNone(event.frame)
        before = np.all(rgb_array(expected.frame) == 235, axis=2)
        after = np.all(rgb_array(event.frame) == 235, axis=2)
        self.assertTrue(np.any(before & ~after))
        self.assertFalse(np.any(after & ~before))  # No replacement line is spawned at the fault.
        for y in (.65, .78, .865, .92):
            baseline = self.white_runs(expected.frame, y)
            target = min(baseline, key=lambda run: abs(sum(run) / 2 - 160))
            target_x = sum(target) / 2
            other = min((run for run in baseline if sum(run) / 2 > target_x + .04 * 320),
                        key=lambda run: sum(run) / 2)
            spacing = (sum(other) / 2 - target_x) / 320
            self.assertTrue(.07 <= spacing <= .10, (y, spacing))
            row = round(y * 179)
            self.assertFalse(after[row, target[0]:target[1]].any())
            self.assertTrue(after[row, other[0]:other[1]].all())
            self.assertIn(other, self.white_runs(event.frame, y))
        faulty.close()
        reference.close()

    def test_track_scenarios_share_pixels_fault_timing_and_pacing_across_replay_interfaces(self):
        for scenario in ("track", "track_loss", "track_end"):
            with self.subTest(scenario=scenario):
                sync = SyntheticReplaySource(scenario=scenario, start_at=70., fault_after=.3)
                paced = SyntheticReplay(scenario=scenario, fault_after=.3)
                for index in range(8):
                    event = sync.read()
                    now = 200. + index / 10
                    frame = paced.frame(now)
                    self.assertIsNotNone(frame)
                    self.assertEqual(frame.pixels, event.frame.pixels)
                    self.assertEqual(frame.received, now)
                    self.assertEqual(paced._source.phase, sync.phase)
                    self.assertIsNone(paced.frame(now + .01))
                sync.close()
                paced.close()
                self.assertIsNone(paced.frame(201.))

    def test_track_end_gap_approaches_nearest_band_without_erasing_the_far_continuation(self):
        source = SyntheticReplaySource(scenario="track_end")
        reference = SyntheticReplaySource(scenario="track")
        self.addCleanup(source.close)
        self.addCleanup(reference.close)
        near_lengths = {}
        snapshots = {}
        for index in range(81):
            event, complete = source.read(), reference.read()
            self.assertIsNotNone(event.frame)
            self.assertEqual(event.now, event.frame.received)
            if index < 20:
                self.assertEqual(event.frame.pixels, complete.frame.pixels)
                self.assertEqual(source.phase, "track")
                continue
            self.assertEqual(source.phase, "track_end")
            baseline = np.all(rgb_array(complete.frame) == 235, axis=2)
            painted = np.all(rgb_array(event.frame) == 235, axis=2)
            self.assertTrue(np.any(baseline & ~painted))
            self.assertFalse(np.any(painted & ~baseline))
            # Follow the original centre stripe in the unbroken reference,
            # independently of the perception algorithm or neighboring lanes.
            target = []
            for row in range(108, 169):  # Actual .60-.94 ROI at 320x180.
                runs = self.white_runs(complete.frame, row / 179)
                left, right = min(runs, key=lambda run: abs(sum(run) / 2 - 160))
                target.append(painted[row, (left + right - 1) // 2])
            near_count = 0
            for exists in reversed(target):
                if not exists:
                    break
                near_count += 1
            near_lengths[index] = near_count
            if index in (50, 64, 66, 80):
                snapshots[index] = np.array(target)

        # The discontinuity has a remote continuation and an independently
        # shrinking nearby part, with a large genuine gap between both.
        midway = snapshots[50]
        self.assertTrue(midway[:12].all())
        self.assertFalse(midway[20:36].any())
        self.assertTrue(midway[-12:].all())
        nearest = [near_lengths[index] for index in range(59, 67)]
        self.assertTrue(all(1 <= before - after <= 2 for before, after in zip(nearest, nearest[1:])))
        # At 6.4s, three rows remain: ~.0168 image height, the discrete-pixel
        # representation of a .015-high near remnant at the default 10fps.
        self.assertEqual(near_lengths[64], 3)
        self.assertLess(abs(near_lengths[64] / 179 - .015), 1 / 179)
        self.assertEqual(near_lengths[66], 0)
        self.assertTrue(snapshots[80][:38].all())
        self.assertFalse(snapshots[80][-15:].any())

    def test_track_end_paced_default_shows_the_short_near_remnant_and_holds_final_gap(self):
        paced = SyntheticReplay(scenario="track_end")
        reference = SyntheticReplaySource(scenario="track_end", start_at=30.)
        self.addCleanup(paced.close)
        self.addCleanup(reference.close)
        for index in range(71):
            expected = reference.read()
            now = 50. + index / 10
            frame = paced.frame(now)
            self.assertIsNotNone(frame)
            self.assertEqual(frame.pixels, expected.frame.pixels)
            self.assertEqual(frame.received, now)
            self.assertIsNone(paced.frame(now + .01))
        self.assertFalse(paced.done)
        # The gap stays at the near end after the approach; it never loops back
        # into a complete target line or pretends to be a missing camera frame.
        late = paced.frame(90.)
        self.assertIsNotNone(late)
        self.assertEqual(paced._source.phase, "track_end")
        self.assertFalse(any(125 < (left + right) / 2 < 195
                             for left, right in self.white_runs(late, .865)))

    def test_nonblocking_frame_interface_emits_once_per_tick_bucket(self):
        source = SyntheticReplay(fps=10, scenario="course")
        first = source.frame(8.)
        self.assertIsNotNone(first)
        self.assertEqual(first.received, 8.)
        self.assertIsNone(source.frame(8.01))
        second = source.frame(8.1)
        self.assertIsNotNone(second)
        self.assertEqual(second.received, 8.1)
        with self.assertRaises(ValueError):
            source.frame(8.09)
        self.assertFalse(source.done)
        source.close()
        self.assertTrue(source.done)
        self.assertIsNone(source.frame(8.2))

    def test_course_renders_geometry_and_loops_with_increasing_timestamps(self):
        source = SyntheticReplaySource(start_at=40., fps=10)
        phases = []
        last = None
        for index in range(105):
            event = source.read()
            result = detect_line(event.frame, LineConfig())
            self.assertTrue(result.valid, result.message)
            self.assertEqual(event.now, event.frame.received)
            self.assertAlmostEqual(event.now, 40. + index / 10)
            self.assertEqual((event.frame.width, event.frame.height), (320, 180))
            self.assertEqual(len(event.frame.pixels), 320 * 180 * 3)
            if last is not None:
                self.assertGreater(event.now, last)
            last = event.now
            if index % 20 == 0:
                phases.append(source.phase)
                if source.phase == "left":
                    self.assertLess(result.heading, -.1)
                elif source.phase == "right":
                    self.assertGreater(result.heading, .1)
                else:
                    self.assertAlmostEqual(result.heading, 0.)
            rgb = rgb_array(event.frame)
            for x, y in result.points:
                color = rgb[round(179 * y), round(319 * x)]
                self.assertGreater(color[0], color[1])
        self.assertEqual(phases, ["straight", "left", "straight", "right", "recovery", "straight"])
        source.close()
        source.close()
        with self.assertRaises(RuntimeError):
            source.read()

    def test_faults_use_pixels_and_timeout_can_expire_the_last_frame(self):
        for kind, reason in (("loss", "未检测到"), ("fork", "分叉")):
            with self.subTest(kind=kind):
                source = SyntheticReplaySource(scenario=kind, fault_after=.3)
                run = Rehearsal(LineConfig())
                for index in range(5):
                    event = source.read()
                    result = detect_line(event.frame, run.config)
                    run.update(result, event.now)
                    self.assertEqual(result.valid, index < 3)
                self.assertIn(reason, run.reason)
                self.assertTrue(run.stopped)
        source = SyntheticReplaySource(scenario="timeout", fault_after=.3)
        run = Rehearsal(LineConfig())
        previous = None
        for _ in range(8):
            event = source.read()
            if event.frame is not None:
                previous = detect_line(event.frame, run.config)
            run.update(previous, event.now)
        self.assertGreater(event.now - previous.received, MAX_FRAME_AGE)
        self.assertIsNone(event.frame)
        self.assertIn("过期", run.reason)
        self.assertTrue(run.stopped)

    def test_validates_inputs_and_context_closes(self):
        for kwargs in ({"fps": 0}, {"fps": True}, {"start_at": float("nan")},
                       {"scenario": "unknown"}, {"width": 0}, {"fault_after": -1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SyntheticReplaySource(**kwargs)
        with SyntheticReplaySource() as source:
            self.assertIsNotNone(source.read())
        with self.assertRaises(RuntimeError):
            source.read()


class VideoReplayTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "route.mp4"

    def write_video(self):
        with av.open(str(self.path), "w") as container:
            stream = container.add_stream("mpeg4", rate=10)
            stream.codec_context.width = 320
            stream.codec_context.height = 180
            stream.codec_context.pix_fmt = "yuv420p"
            source = SyntheticReplaySource()
            for _ in range(5):
                frame = av.VideoFrame.from_ndarray(rgb_array(source.read().frame), format="rgb24")
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)

    def wait_queued(self, source, timeout=2.):
        deadline = __import__("time").monotonic() + timeout
        while source._queue.empty() and __import__("time").monotonic() < deadline:
            __import__("time").sleep(.005)
        self.assertFalse(source._queue.empty())

    def test_async_frame_nonblocking_pacing_and_media_timestamps_survive_delay(self):
        self.write_video()
        source = VideoReplay(self.path, queue_size=2)
        self.addCleanup(source.close)
        self.wait_queued(source)
        first = source.frame(50.)
        self.assertIsNotNone(first)
        self.assertAlmostEqual(first.received, 50.)
        # Moving the simulated clock forward does not advance the decoder thread.
        self.wait_queued(source)
        # The next frame belongs 100ms into media time and must not be surfaced early.
        self.assertIsNone(source.frame(50.01))
        second = source.frame(50.1)
        self.assertIsNotNone(second)
        self.assertAlmostEqual(second.received, 50.1, places=5)
        self.wait_queued(source)
        # A delayed consumer gets old source time, never a fake fresh timestamp.
        delayed = source.frame(51.)
        self.assertIsNotNone(delayed)
        self.assertLess(delayed.received, 51.)
        self.assertTrue(source.dropout)
        self.assertGreater(source.dropped_frames, 0)

    def test_async_decode_error_is_reported_and_close_is_idempotent(self):
        self.path.touch()
        source = VideoReplay(self.path)
        deadline = __import__("time").monotonic() + 2.
        while not source.done and __import__("time").monotonic() < deadline:
            __import__("time").sleep(.005)
        self.assertTrue(source.done)
        self.assertIsNotNone(source.error)
        source.close()
        source.close()
        self.assertIsNone(source.frame(1.))

    def test_local_video_decodes_to_detectable_owned_rgb_and_releases_at_eof(self):
        self.write_video()
        with VideoReplaySource(self.path, start_at=12.) as source:
            events = [source.read() for _ in range(5)]
            self.assertIsNone(source.read())
            self.assertIsNone(source._container)
            self.assertIsNone(source.read())
            for index, event in enumerate(events):
                self.assertAlmostEqual(event.now, 12. + index / 10)
                self.assertEqual(event.frame.received, event.now)
                self.assertTrue(detect_line(event.frame, LineConfig()).valid)
            # The immutable RGB copies remain usable after decoder release.
            self.assertGreater(rgb_array(events[0].frame)[150, 160, 0], 150)
        source.close()
        with self.assertRaises(RuntimeError):
            source.read()

    def fake_decoder(self, frames):
        self.path.touch()
        stream = SimpleNamespace(type="video", average_rate=10, time_base=Fraction(1, 10))
        container = Mock()
        container.streams = [stream]
        container.decode.return_value = iter(frames)
        return container

    def test_rebases_pts_and_falls_back_when_pts_are_absent(self):
        frames = [SimpleNamespace(pts=pts, time_base=Fraction(1, 10))
                  for pts in (50, 51, None)]
        container = self.fake_decoder(frames)
        with patch("av.open", return_value=container), \
                patch("control.replay_sources.convert_frame", side_effect=lambda _, stamp, fps: stamp):
            source = VideoReplaySource(self.path, start_at=20.)
            self.assertEqual([source.read().now for _ in frames], [20., 20.1, 20.2])
            self.assertIsNone(source.read())
            container.close.assert_called_once()

    def test_bad_timestamp_decode_and_conversion_errors_close_the_decoder(self):
        for fault in ("timestamp", "decode", "convert"):
            with self.subTest(fault=fault):
                good = SimpleNamespace(pts=0, time_base=Fraction(1, 10))
                container = self.fake_decoder([good, good])
                if fault == "decode":
                    def failing():
                        yield good
                        raise OSError("damaged video")
                    container.decode.return_value = failing()
                with patch("av.open", return_value=container), \
                        patch("control.replay_sources.convert_frame", return_value=object()) as convert:
                    source = VideoReplaySource(self.path)
                    source.read()
                    if fault == "convert":
                        container.decode.return_value = iter([])
                        source._frames = iter([SimpleNamespace(pts=1, time_base=Fraction(1, 10))])
                        convert.side_effect = RuntimeError("conversion failed")
                    with self.assertRaises((OSError, RuntimeError, ValueError)):
                        source.read()
                    container.close.assert_called_once()
                    with self.assertRaises(RuntimeError):
                        source.read()

    def test_missing_file_invalid_clock_and_audio_only_are_rejected(self):
        with self.assertRaises(FileNotFoundError):
            VideoReplaySource(self.path)
        with self.assertRaises(ValueError):
            VideoReplaySource(self.path, start_at=float("nan"))
        container = self.fake_decoder([])
        container.streams = [SimpleNamespace(type="audio")]
        with patch("av.open", return_value=container), self.assertRaises(ValueError):
            VideoReplaySource(self.path)
        container.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
