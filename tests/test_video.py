"""Offline frames only. No camera, network or real robot."""
import asyncio
from fractions import Fraction
from threading import Event
from time import monotonic
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

import av
from aiortc import VideoStreamTrack
from unitree_webrtc_connect.constants import DATA_CHANNEL_TYPE
from unitree_webrtc_connect.webrtc_datachannel import WebRTCDataChannel
from unitree_webrtc_connect.webrtc_video import WebRTCVideoChannel

from communication.video import VideoStream, convert_frame


def solid_frame(width=322, height=180, rgb=(230, 32, 12)):
    frame = av.VideoFrame(width, height, "rgb24")
    plane = frame.planes[0]
    row = bytes(rgb) * width + bytes(plane.line_size - width * 3)
    plane.update(row * height)
    return frame


class Channel:
    def __init__(self):
        self.commands = []
        self.queue = asyncio.Queue()

    def add_track_callback(self, callback):
        self.read = callback

    def switchVideoChannel(self, enabled):
        self.commands.append(enabled)

    async def recv(self):
        return await self.queue.get()


async def until(condition):
    async with asyncio.timeout(3):
        while not condition():
            await asyncio.sleep(.005)


class VideoTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.events = []
        self.stream = VideoStream(lambda level, text: self.events.append(text))
        self.channel = Channel()
        self.stream.attach(self.channel)
        self.reader = asyncio.create_task(self.channel.read(self.channel))
        await asyncio.sleep(0)

    async def asyncTearDown(self):
        self.stream.close()
        await asyncio.gather(self.reader, return_exceptions=True)

    async def enable(self):
        self.stream.request(True)
        await until(lambda: self.stream.enabled)

    async def test_switch_and_reopen_single_track(self):
        self.assertEqual(self.channel.commands, [])
        await self.enable()
        self.channel.queue.put_nowait(solid_frame())
        await until(lambda: self.stream.frame)
        frame = self.stream.frame
        self.assertEqual((frame.width, frame.height), (322, 180))
        self.assertEqual(frame.pixels[frame.stride:frame.stride+3], bytes([230, 32, 12]))
        self.stream.request(False)
        await until(lambda: not self.stream.enabled)
        self.assertIsNone(self.stream.frame)
        self.channel.queue.put_nowait(solid_frame())
        await asyncio.sleep(.02)
        self.assertIsNone(self.stream.frame)
        await self.enable()
        self.channel.queue.put_nowait(solid_frame(rgb=(25, 30, 180)))
        await until(lambda: self.stream.frame)
        self.assertEqual(self.stream.frame.pixels[:3], bytes([25, 30, 180]))
        self.stream.close()
        self.assertEqual(self.channel.commands, [True, False, True, False])
        self.assertIsNone(self.stream.frame)

    async def test_stalled_video_keeps_timestamp_and_recovers_without_switch(self):
        await self.enable()
        self.channel.queue.put_nowait(solid_frame())
        await until(lambda: self.stream.frame)
        old = self.stream.frame
        generation = self.stream.generation
        with patch("communication.video.monotonic", return_value=old.received + 60.):
            await until(lambda: "过期" in self.stream.message)
            await asyncio.sleep(.3)
        self.assertIs(self.stream.frame, old)
        self.assertEqual(self.stream.generation, generation)
        self.assertEqual(sum("冻结" in msg for msg in self.events), 1)
        self.assertTrue(self.stream.enabled)
        self.channel.queue.put_nowait(solid_frame(rgb=(1, 2, 3)))
        await until(lambda: self.stream.frame is not old)
        self.assertEqual(self.channel.commands, [True])
        self.assertEqual(self.stream.frame.pixels[:3], bytes([1, 2, 3]))
        self.assertEqual(self.stream.message, "实时画面")
        self.assertIn("恢复", self.events[-1])

    async def test_diagnostics_are_limited_and_ignore_non_video_stats(self):
        await self.enable()
        get_stats = AsyncMock(return_value={
            "ice": SimpleNamespace(type="transport"),
            "audio": SimpleNamespace(type="inbound-rtp", kind="audio"),
            "v": SimpleNamespace(type="inbound-rtp", kind="video", packetsReceived=42,
                                 packetsLost=2, jitter=.012, nackCount=3)})
        self.channel.pc = SimpleNamespace(getStats=get_stats)
        self.stream.report_gap(20.)
        self.stream.report_gap(21.)
        await self.stream._stats_task
        get_stats.assert_awaited_once()
        self.assertIn("累计收包 42", self.events[-1])
        self.assertIn("抖动 12.0 ms", self.events[-1])
        get_stats.side_effect = ValueError("sensitive-data")
        self.stream.report_gap(26.)
        await self.stream._stats_task
        self.assertNotIn("sensitive-data", repr(self.events))
        self.assertTrue(self.stream.enabled)

    async def test_burst_coalesces_decoded_images_before_rgb_conversion(self):
        await self.enable()
        with patch("communication.video.convert_frame", wraps=convert_frame) as convert:
            for i in range(6):
                self.channel.queue.put_nowait(solid_frame(rgb=(i, 0, 0)))
            await until(lambda: self.stream.frame and self.stream.frame.pixels[0] == 5)
            self.assertEqual(convert.call_count, 1)

    async def test_no_first_frame_switches_off(self):
        with patch("communication.video.FIRST_FRAME_TIMEOUT", .01):
            await self.enable()
            await until(lambda: not self.stream.enabled)
        self.assertIn("超时", self.stream.message)
        self.assertEqual(self.channel.commands, [True, False])

    async def test_old_conversion_cannot_restore_frame_after_disable(self):
        started, release = Event(), Event()

        def slow(*args):
            started.set()
            release.wait(2)
            return convert_frame(*args)

        await self.enable()
        with patch("communication.video.convert_frame", side_effect=slow):
            self.channel.queue.put_nowait(solid_frame())
            await until(started.is_set)
            self.stream.request(False)
            await until(lambda: not self.stream.enabled)
            await self.enable()
            release.set()
            await until(lambda: self.stream._conversion.done())
        self.assertIsNone(self.stream.frame)

    async def test_corrupted_frame_only_disables_preview(self):
        await self.enable()
        self.channel.queue.put_nowait(object())
        await until(lambda: not self.stream.enabled)
        self.assertIn("转换失败", self.stream.message)
        self.assertIsNone(self.stream.frame)


class SDKVideoTests(unittest.IsolatedAsyncioTestCase):
    async def test_sdk_video_track_and_repeated_toggle(self):
        # Exercise SDK dispatch and video messages with no network or device.
        data = WebRTCDataChannel.__new__(WebRTCDataChannel)
        data.pub_sub = Mock()
        channel = WebRTCVideoChannel(Mock(), data)
        stream = VideoStream(lambda *_: None)
        stream.attach(channel)
        track = VideoStreamTrack()  # aiortc's built-in synthetic frames
        reader = asyncio.create_task(channel.track_handler(track))
        try:
            with patch("builtins.print"):
                for _ in range(2):
                    stream.request(True)
                    await until(lambda: stream.frame and stream.frame.fps >= 2)
                    stream.request(False)
                    await until(lambda: not stream.enabled)
                    self.assertIsNone(stream.frame)
            commands = data.pub_sub.publish_without_callback.call_args_list
            self.assertEqual([cmd.args for cmd in commands],
                             [("", val, DATA_CHANNEL_TYPE["VID"]) for val in ("on", "off") * 2])
        finally:
            stream.close()
            track.stop()
            await asyncio.gather(reader, return_exceptions=True)


class FrameTests(unittest.TestCase):
    def test_h264_decode_and_color_conversion(self):
        encoder = av.CodecContext.create("libx264", "w")
        encoder.width, encoder.height = 320, 180
        encoder.pix_fmt = "yuv420p"
        encoder.time_base = Fraction(1, 25)
        raw = solid_frame(320).reformat(format="yuv420p")
        raw.pts = 0
        packets = encoder.encode(raw) + encoder.encode(None)
        decoder = av.CodecContext.create("h264", "r")
        frames = [frame for packet in packets for frame in decoder.decode(packet)]
        frames.extend(decoder.decode(None))
        converted = convert_frame(frames[0], monotonic(), 1)
        self.assertEqual((converted.width, converted.height), (320, 180))
        for value, expected in zip(converted.pixels[:3], (230, 32, 12)):
            self.assertAlmostEqual(value, expected, delta=6)
