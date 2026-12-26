"""Offline SDK packets and subscription lifecycle. No peer or device."""
import asyncio
import json
from math import sqrt
import struct
from threading import Event
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import patch, Mock

import lz4.block
import numpy as np
from unitree_webrtc_connect.constants import RTC_TOPIC
from unitree_webrtc_connect.msgs.pub_sub import WebRTCDataChannelPubSub
from unitree_webrtc_connect.webrtc_datachannel import WebRTCDataChannel

from communication.lidar_stream import (
    CLOUD, POSE, SWITCH, LidarStream, match_pose, parse_pose, decode_scan,
)


def pose(x=0., stamp=12.4, frame="odom", turn=False):
    return {"data": {"header": {"frame_id": frame, "stamp": stamp},
                     "pose": {"position": {"x": x, "y": 0.},
                              "orientation": {"x": 0, "y": 0, "z": sqrt(.5) if turn else 0,
                                              "w": sqrt(.5) if turn else 1}}}}


def cloud(x=1., stamp=12.4):
    return {"data": {"frame_id": "odom", "stamp": stamp,
                     "data": {"points": [[x, 0, .2], [0, 0, -.1]]}}}


async def until(condition):
    async with asyncio.timeout(3):
        while not condition():
            await asyncio.sleep(.005)


class PoseTests(TestCase):
    def test_device_time_and_quaternion(self):
        data = cloud()["data"]
        poses = [(1., parse_pose(pose(9, stamp=12.6))),
                 (.95, parse_pose(pose(1, stamp={"sec": 12, "nanosec": 390000000}, turn=True)))]
        matched, timing = match_pose(data, 1., poses)
        self.assertEqual(timing, "设备时间")
        result = decode_scan(cloud(2.)["data"], matched)
        np.testing.assert_allclose(result.xy, [[0, -1]], atol=1e-8)
        self.assertIsNone(match_pose(data, 1., poses[:1])[0])

    def test_incompatible_stale_or_invalid_pose(self):
        data = cloud()["data"]
        for arrival, frame in [(1., "map"), (1., ""), (.8, "odom")]:
            self.assertIsNone(match_pose(data, 1., [(arrival, parse_pose(pose(frame=frame)))])[0])
        with self.assertRaises(ValueError):
            parse_pose(pose(x=float("nan")))
        data["stamp"] = 1796425000.
        self.assertEqual(match_pose(data, 1., [(1., parse_pose(pose()))])[1], "接收时间")
        data["frame_id"] = "map"
        self.assertEqual(match_pose(data, 1., [(1., parse_pose(pose()))]), (None, "坐标未确认"))

    def test_limit_dense_point_cloud(self):
        points = np.column_stack((np.indices((100, 100)).reshape(2, -1).T * .06, np.ones(10000)))
        data = cloud()["data"]
        data["data"]["points"] = points
        scan = decode_scan(data, parse_pose(pose())[2])
        self.assertEqual(scan.total, 10000)
        self.assertLessEqual(len(scan.xy), 3200)
        self.assertAlmostEqual(np.min(np.hypot(*scan.xy.T)), scan.nearest)


class PacketTests(IsolatedAsyncioTestCase):
    readyState = "open"

    def send(self, raw):
        packet = json.loads(raw)
        self.sent.append(packet)
        if packet["type"] == "rtc_inner_req":
            response = {"type": packet["type"], "topic": "", "info": {"execution": "ok"}}
            asyncio.get_running_loop().call_soon(self.pub.run_resolve, response)

    async def asyncSetUp(self):
        self.sent = []
        self.events = []
        self.channel = WebRTCDataChannel.__new__(WebRTCDataChannel)
        self.old = self.channel.decoder = Mock()
        self.pub = self.channel.pub_sub = WebRTCDataChannelPubSub(self)
        self.stream = LidarStream(lambda level, text: self.events.append(text))
        self.stream.attach(self.channel)

    async def asyncTearDown(self):
        self.stream.close()
        await asyncio.sleep(0)

    async def start(self):
        self.stream.request(True)
        await until(lambda: CLOUD in self.pub.subscriptions)
        self.cloud = self.pub.subscriptions[CLOUD]
        self.pose = self.pub.subscriptions[POSE]

    async def test_sdk_lz4_binary_packet_and_shutdown(self):
        self.assertEqual((CLOUD, POSE, SWITCH),
                         (RTC_TOPIC["ULIDAR_ARRAY"], RTC_TOPIC["ROBOTODOM"], RTC_TOPIC["ULIDAR_SWITCH"]))
        self.assertFalse(self.stream.enabled)
        self.assertFalse(self.sent)
        await self.start()
        self.pose(pose())
        raw = bytearray(2048)
        raw[2] = 128
        meta = {"frame_id":"odom", "stamp":12.4, "origin":[0.,0.,.2],
                "resolution":.05, "src_size":len(raw)}
        header = json.dumps({"type":"msg", "topic":CLOUD, "data":meta}).encode()
        compressed = lz4.block.compress(bytes(raw), store_size=False)
        packet = struct.pack("<HHII", 2, 0, len(header), 0) + header + compressed
        self.pub.run_resolve(self.channel.deal_array_buffer(packet))
        await until(lambda: self.stream.frame)
        frame = self.stream.frame
        self.assertAlmostEqual(frame.scan.nearest, .8)
        self.assertEqual(frame.hz, 1)
        self.old.decode.assert_not_called()
        self.stream.request(False)
        await until(lambda: not self.stream.enabled)
        self.assertFalse(self.pub.subscriptions)
        self.assertIsNone(self.stream.frame)
        self.assertEqual([p["data"] for p in self.sent if p["topic"] == SWITCH], ["on"])
        self.assertEqual({p["topic"] for p in self.sent if p["type"] == "unsubscribe"}, {CLOUD, POSE})
        self.stream.close()
        self.assertIs(self.channel.decoder, self.old)

    async def test_latest_only_and_odom_fallback(self):
        await self.start()
        for x in range(1, 21):
            self.cloud(cloud(x/10))
        await until(lambda: self.stream.frame)
        first = self.stream.frame
        self.assertEqual(first.hz, 20)
        self.assertIsNone(first.scan.nearest)
        self.assertAlmostEqual(first.scan.xy[0][0], 2.)
        self.pose(pose())
        self.cloud(cloud())
        await until(lambda: self.stream.frame is not first)
        self.assertAlmostEqual(self.stream.frame.scan.nearest, 1.)
        self.cloud({"bad": 1})
        await until(lambda: not self.stream.frame)
        self.assertIn("无效", self.stream.message)
        self.cloud(cloud())
        await until(lambda: self.stream.frame)
        self.assertTrue(any("恢复" in m for m in self.events))

    async def test_silence_timeout_and_stale_recovery(self):
        with patch("communication.lidar_stream.FIRST_TIMEOUT", .04):
            await self.start()
            await until(lambda: not self.stream.enabled)
        self.assertIn("超时", self.stream.message)
        self.assertFalse(self.pub.subscriptions)
        previous = self.cloud
        await self.start()
        previous(cloud())
        self.assertIsNone(self.stream._pending)
        self.cloud(cloud())
        await until(lambda: self.stream.frame)
        with patch("communication.lidar_stream.STALE_AFTER", .01):
            await until(lambda: not self.stream.frame)
        self.assertIn("断流", self.stream.message)
        self.cloud(cloud())
        await until(lambda: self.stream.frame)

    async def test_close_while_worker_busy_cannot_restore_frame(self):
        entered, release = Event(), Event()

        def slow(*args):
            entered.set()
            release.wait(2)
            return decode_scan(*args)

        await self.start()
        with patch("communication.lidar_stream.decode_scan", side_effect=slow):
            self.cloud(cloud())
            await until(entered.is_set)
            self.stream.request(False)
            await until(lambda: not self.stream.enabled)
            await self.start()
            release.set()
            await asyncio.sleep(.12)
        self.assertIsNone(self.stream.frame)
        self.assertTrue(self.stream.enabled)

    async def test_partial_subscription_failure(self):
        real = self.pub.subscribe
        def fail(topic, callback):
            if topic == CLOUD:
                raise RuntimeError("private")
            real(topic, callback)
        with patch.object(self.pub, "subscribe", side_effect=fail):
            self.stream.request(True)
            await until(lambda: "失败" in self.stream.message)
        self.assertFalse(self.stream.enabled)
        self.assertFalse(self.pub.subscriptions)
        self.assertNotIn("private", str(self.events))

    async def test_disable_while_waiting_for_traffic_config_then_reopen(self):
        begun, release = asyncio.Event(), asyncio.Event()

        async def wait_for_config(enabled):
            begun.set()
            await release.wait()
            return enabled

        with patch.object(self.channel, "disableTrafficSaving", side_effect=wait_for_config) as configure:
            self.stream.request(True)
            await until(begun.is_set)
            self.stream.request(False)
            await until(lambda: not self.stream.enabled)
            self.assertFalse(self.pub.subscriptions)
            self.stream.request(True)
            await until(lambda: self.stream.enabled)
            release.set()
            await until(lambda: CLOUD in self.pub.subscriptions)
            configure.assert_awaited_once_with(True)

    async def test_rejected_traffic_request_can_retry(self):
        with patch.object(self.channel, "disableTrafficSaving", return_value=False):
            self.stream.request(True)
            await until(lambda: "设置失败" in self.stream.message)
        self.assertFalse(self.stream.enabled)
        self.assertFalse(self.pub.subscriptions)
        await self.start()
        self.assertTrue(self.stream.enabled)
