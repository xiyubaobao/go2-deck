"""Offline transport tests. The only endpoint used here is FakeGo2."""
import asyncio
import json
from time import monotonic, sleep
from threading import Event, get_ident
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from communication.webrtc_client import WebRTCClient, STATE, SWITCHER, SPORT, local_connection
from communication.avoidance import AVOID, GET, SET, SOURCE, MOVE
from communication.battery import LOW_STATE
from communication.errors import LinkError
from communication.lidar_stream import CLOUD, POSE, SWITCH, decode_scan
from control.motion import Velocity, DEFAULT_PROFILES
from control.safety import Controller, State


class FakeGo2:
    def __init__(self):
        self.datachannel = self.pub_sub = self.channel = self
        self.readyState = "open"
        self.data_channel_opened = True
        self.moves = []
        self.requests = []
        self.mode = "mcf"
        self.stop_status = 0
        self.stop_delay = 0.
        self.speed = 0.
        self.streaming = True
        self.subscriptions = 0
        self.ended = False
        self.enabled = True
        self.grants = []
        self.source_replies = []
        self.rpc_threads = set()
        self.refuse = None
        self.ignore_switch = False
        self.delay = {}

    async def connect(self):
        pass

    async def disconnect(self):
        self.ended = True

    async def publish_request_new(self, topic, options):
        self.rpc_threads.add(get_ident())
        self.requests.append((topic, options["api_id"]))
        status = self.stop_status if topic == SPORT else 0
        if topic == SPORT:
            await asyncio.sleep(self.stop_delay)
        data = {"name": self.mode}
        if topic == AVOID:
            api = options["api_id"]
            status = 987 if self.refuse == api else 0
            if api == SET and not self.ignore_switch and not status:
                self.enabled = options["parameter"]["enable"]
            if api == SOURCE:
                self.grants.append(options["parameter"]["is_remote_commands_from_api"])
            await asyncio.sleep(self.delay.get(api, 0))
            if api == SOURCE:
                self.source_replies.append(options["parameter"]["is_remote_commands_from_api"])
            data = {"enable": self.enabled}
        return {"data": {"header": {"status": {"code": status}},
                         "data": json.dumps(data)}}

    def subscribe(self, topic, callback):
        assert topic == STATE
        self.subscriptions += 1
        self.callback = callback
        if self.subscriptions > 1:
            return  # SDK keeps a single callback per topic.

        def feed():
            if self.streaming:
                self.callback({"data": {"velocity": [self.speed, 0.], "yaw_speed": 0.}})
            if not self.ended:
                asyncio.get_running_loop().call_later(.01, feed)
        feed()

    def send(self, packet):
        self.moves.append(json.loads(packet))


def wait_for(predicate, timeout=3):
    deadline = monotonic() + timeout
    while not predicate():
        if monotonic() >= deadline:
            raise AssertionError("timed out waiting for fake transport")
        sleep(.005)


class WebRTCTest(unittest.TestCase):
    def test_transport_selection_without_device(self):
        methods = SimpleNamespace(LocalAP="ap", LocalSTA="sta")
        driver = SimpleNamespace(WebRTCConnectionMethod=methods)
        with patch.dict("sys.modules", {"unitree_webrtc_connect": driver}), \
                patch.object(driver, "UnitreeWebRTCConnection", create=True) as create, \
                patch("communication.webrtc_client.Path.read_text", return_value="0" * 32):
            local_connection("192.168.137.42")
            create.assert_called_once_with("sta", ip="192.168.137.42", aes_128_key="0" * 32)
            local_connection()
            create.assert_called_with("ap", aes_128_key="0" * 32)

    def setUp(self):
        self.fake = FakeGo2()
        self.events = []
        self.client = WebRTCClient(factory=lambda: self.fake,
                                   log=lambda level, msg: self.events.append((level, msg)))
        self.control = Controller(self.client)

    def tearDown(self):
        self.client.disconnect()
        if self.client.thread:
            self.client.thread.join(3)
            self.assertFalse(self.client.thread.is_alive())

    def connect(self):
        self.control.connect(monotonic())
        wait_for(lambda: not self.client.connecting)
        self.control.tick(monotonic(), set())
        if self.client.connected:
            wait_for(lambda: not self.client.avoidance.action)

    def acquire(self):
        """Acquire only the transport for tests of its independent safety paths."""
        wait_for(self.client.ready_to_arm)
        self.assertTrue(self.client.avoidance.request("接管"))
        wait_for(lambda: self.client.avoidance.ready)

    def nonzero_moves(self):
        return [msg for msg in self.fake.moves
                if any(json.loads(msg["data"]["parameter"])[axis] for axis in ("x", "y", "yaw"))]

    def hold_until(self, predicate, keys, timeout=3., *, focused=True):
        deadline = monotonic() + timeout
        while True:
            self.control.tick(monotonic(), keys, focused=focused)
            if predicate():
                return
            if monotonic() >= deadline:
                self.fail("timed out driving fake controller with held keys")
            sleep(.02)

    def hold_for(self, seconds, keys, *, focused=True):
        until = monotonic() + seconds
        self.hold_until(lambda: monotonic() >= until, keys, timeout=seconds + .5, focused=focused)

    def drive(self, keys=None):
        keys = {"W"} if keys is None else keys
        self.control.tick(monotonic(), set())
        before = len(self.nonzero_moves())
        self.hold_until(lambda: len(self.nonzero_moves()) > before, keys)
        self.assertEqual(self.control.state, State.MOVING)
        self.assertTrue(self.client.avoidance.ready)

    def assert_stopped(self):
        self.assertIn((SPORT, 1003), self.fake.requests)
        self.assertGreaterEqual(len(self.fake.moves), 3)
        for msg in self.fake.moves[-3:]:
            self.assertEqual(msg["topic"], AVOID)
            self.assertEqual(json.loads(msg["data"]["parameter"]),
                             {"x": 0., "y": 0., "yaw": 0., "mode": 0})

    def test_feedback_published_after_key_poll_uses_snapshot_time(self):
        # Model the worker publishing a fresh sample while the UI thread is preempted.
        self.client.connected = True
        self.control.state = State.LOCKED
        self.client._feedback = (10.025, Velocity())
        with patch("control.safety.monotonic", return_value=10.030):
            self.control.tick(10., set())
            self.assertEqual(self.control.state, State.LOCKED)
            self.assertTrue(self.control.manual_ready)
        self.client._feedback = (10.320, Velocity())
        with patch("control.safety.monotonic", return_value=10.325):
            self.control.tick(10.05, {"W"})
            self.assertFalse(self.control.manual_ready)
            self.assertFalse(self.control.authorized)
            self.assertIsNone(self.client._pending)
        self.client._feedback = (10.500, Velocity())
        with patch("control.safety.monotonic", return_value=10.350):
            self.control.tick(10.340, set())
            self.assertEqual(self.control.state, State.FAULT)

    def test_first_keyboard_hold_claims_without_standstill_and_release_retains_control(self):
        self.connect()
        self.assertEqual(self.control.state, State.LOCKED)
        self.assertIsNone(self.client.motion_timeout)
        self.assertFalse(self.client.ready_to_arm())
        self.control.tick(monotonic(), {"R"})
        self.assertEqual(self.fake.moves, [])
        self.assertEqual(self.fake.requests, [(SWITCHER, 1001), (AVOID, GET)])
        self.drive({"W", "J"})
        msg = self.nonzero_moves()[0]
        self.assertEqual(msg["topic"], AVOID)
        self.assertEqual(msg["data"]["header"]["identity"]["api_id"], MOVE)
        self.assertEqual(json.loads(msg["data"]["parameter"]), {
            "x": DEFAULT_PROFILES[0].forward, "y": 0., "yaw": DEFAULT_PROFILES[0].turn, "mode": 0})
        self.control.tick(monotonic(), set())
        self.hold_until(lambda: not self.client.stopping, set())
        self.assert_stopped()
        self.assertFalse(self.control.authorized)
        self.assertEqual(self.control.state, State.LOCKED)
        self.assertTrue(self.client.avoidance.ready)
        self.assertEqual(self.fake.grants, [True])
        self.drive({"D"})
        self.assertEqual(self.fake.grants, [True])
        self.control.tick(monotonic(), {"SPACE"})
        wait_for(lambda: not self.client.stopping and not self.client.avoidance.claimed)
        self.assertEqual(self.fake.grants, [True, False])
        self.assertNotIn(get_ident(), self.fake.rpc_threads)
        self.assertEqual(self.fake.rpc_threads, {self.client.thread.ident})

    def test_camera_uses_existing_session_and_turns_off_on_disconnect(self):
        switches = []
        video = self.fake.video = SimpleNamespace(
            add_track_callback=lambda fn: setattr(self.fake, "reader", fn),
            switchVideoChannel=switches.append)
        self.connect()
        self.assertTrue(self.client.video.available)
        self.assertEqual(switches, [])
        self.client.video.request(True)
        wait_for(lambda: switches == [True])
        self.assertEqual(self.fake.requests, [(SWITCHER, 1001), (AVOID, GET)])
        self.assertEqual(self.fake.moves, [])
        self.assertEqual(self.control.state, State.LOCKED)
        self.client.disconnect()
        wait_for(lambda: not self.client.thread.is_alive())
        self.assertEqual(switches, [True, False])
        self.assertFalse(self.client.video.available)
        self.assertIs(self.fake.video, video)

    def test_camera_failure_does_not_break_stop(self):
        def fail(enabled):
            raise RuntimeError("unavailable")

        self.fake.video = SimpleNamespace(add_track_callback=lambda fn: None,
                                          switchVideoChannel=fail)
        self.connect()
        self.acquire()
        self.client.move(Velocity(.1))
        wait_for(lambda: self.fake.moves)
        self.client.video.request(True)
        wait_for(lambda: "切换失败" in self.client.video.message)
        self.assertTrue(self.client.connected)
        self.client.stop()
        wait_for(lambda: not self.client.stopping)
        self.assert_stopped()
        self.assertTrue(self.client.connected)

    def test_slow_radar_worker_does_not_delay_stop_or_disable_avoidance(self):
        subscriptions, published, video = {}, [], []
        original = self.fake.subscribe
        entered, release = Event(), Event()

        async def traffic(on):
            return on

        def subscribe(topic, callback):
            if topic == STATE:
                return original(topic, callback)
            subscriptions[topic] = callback
            if topic == LOW_STATE:
                callback({"data": {"bms_state": {"soc": 80}}})

        def publish(topic, value):
            published.append((topic, value))
            subscriptions[CLOUD]({"data": {"frame_id": "odom", "data": {"points": [[1, 0, .3]]}}})

        def slow(*args):
            entered.set()
            release.wait(2)
            return decode_scan(*args)

        self.fake.video = SimpleNamespace(add_track_callback=lambda fn: None,
                                          switchVideoChannel=video.append)
        self.fake.disableTrafficSaving = traffic
        self.fake.subscribe = subscribe
        self.fake.unsubscribe = subscriptions.pop
        self.fake.publish_without_callback = publish
        self.connect()
        self.assertTrue(self.client.lidar.available)
        self.assertFalse(published)
        self.acquire()
        self.client.video.request(True)
        with patch("communication.lidar_stream.decode_scan", side_effect=slow):
            try:
                self.client.lidar.request(True)
                wait_for(entered.is_set)
                self.assertEqual(set(subscriptions), {POSE, CLOUD})
                self.client.avoidance.checked = monotonic() - .46
                wait_for(lambda: self.fake.requests.count((AVOID, GET)) >= 4, timeout=.25)
                self.client.move(Velocity(.1))
                wait_for(lambda: self.fake.moves)
                self.client.stop()
                wait_for(lambda: not self.client.stopping, timeout=.25)
                self.assert_stopped()
                self.assertTrue(self.client.avoidance.ready)
                self.assertEqual(video, [True])
            finally:
                release.set()
        wait_for(lambda: self.client.lidar.frame)
        self.client.disconnect()
        wait_for(lambda: not self.client.thread.is_alive())
        self.assertFalse(subscriptions)
        self.assertEqual(published, [(SWITCH, "on")])
        self.assertEqual(video, [True, False])
        self.assertEqual(self.fake.grants, [True, False])

    def test_reject_wrong_mode(self):
        self.fake.mode = "other"
        self.connect()
        self.assertEqual(self.control.state, State.FAULT)
        self.assertEqual(self.fake.requests, [(SWITCHER, 1001)])
        self.assertFalse(self.fake.moves)

    def test_handshake_diagnostic_hides_raw_error(self):
        async def fail():
            raise TimeoutError("private-device-response")

        self.fake.connect = fail
        self.connect()
        errors = [msg for level, msg in self.events if level == "ERROR"]
        self.assertEqual(len(errors), 1)
        self.assertIn("WebRTC 握手", errors[0])
        self.assertIn("TimeoutError", errors[0])
        self.assertNotIn("private-device-response", repr(self.events))
        self.assertNotIn("private-device-response", self.client.error)

    def test_rejected_mode_request_logs_api_and_code(self):
        async def reject(topic, options):
            return {"data": {"header": {"status": {"code": 1234}}}}

        self.fake.publish_request_new = reject
        self.connect()
        self.assertTrue(any("MCF 模式检查" in text and "1001" in text and "1234" in text
                            for level, text in self.events if level == "ERROR"))
        self.assertFalse(self.fake.moves)

    def test_high_gear_only_changes_move_parameters(self):
        self.connect()
        wait_for(self.client.ready_to_arm)
        self.assertTrue(self.control.select_gear(3))
        self.assertFalse(self.fake.moves)
        self.assertEqual(self.fake.requests, [(SWITCHER, 1001), (AVOID, GET)])
        self.drive({"D", "L"})
        self.assertEqual(json.loads(self.nonzero_moves()[-1]["data"]["parameter"]),
                         {"x": 0., "y": -DEFAULT_PROFILES[2].lateral,
                          "yaw": -DEFAULT_PROFILES[2].turn, "mode": 0})
        self.control.tick(monotonic(), set())
        self.hold_until(lambda: not self.client.stopping, set())
        self.assert_stopped()
        self.assertEqual(self.fake.grants, [True])
        self.assertEqual(self.control.state, State.LOCKED)
        self.assertFalse(self.control.authorized)
        self.control.tick(monotonic(), {"SPACE"})
        wait_for(lambda: not self.client.avoidance.claimed)
        self.assertEqual(self.fake.grants, [True, False])

    def test_no_ui_ticks_watchdog(self):
        self.connect()
        self.acquire()
        self.client.move(Velocity(.1))
        wait_for(lambda: not self.client.thread.is_alive())
        self.assertTrue(self.fake.ended)
        self.assertEqual(self.fake.grants, [True, False])
        self.assert_stopped()
        self.assertIn("超时", self.client.error)

    def test_stop_rejected(self):
        self.connect()
        self.fake.stop_status = 1
        self.acquire()
        self.client.move(Velocity(.1))
        wait_for(lambda: self.fake.moves)
        self.client.stop()
        wait_for(lambda: not self.client.thread.is_alive())
        self.assertIn("停车未确认", self.client.error)
        self.assertFalse(self.client.connected)

    def test_prolonged_feedback_loss_keeps_locked_link_and_recovers_once(self):
        switches = []
        self.fake.video = SimpleNamespace(add_track_callback=lambda fn: None,
                                          switchVideoChannel=switches.append)
        self.connect()
        self.client.video.request(True)
        wait_for(lambda: self.client.video.enabled)
        self.fake.streaming = False
        sleep(.04)
        stamp, _ = self.client.feedback(monotonic())
        self.client._on_feedback({"velocity": [float("nan"), 0], "yaw_speed": 0})
        self.assertEqual(stamp, self.client.feedback(monotonic())[0])
        wait_for(lambda: self.fake.subscriptions == 2, timeout=4)
        sleep(.1)
        self.assertGreater(monotonic() - stamp, 3.)
        self.assertEqual(self.fake.subscriptions, 2)
        self.assertEqual(switches, [True])
        self.assertTrue(self.client.connected)
        self.assertTrue(self.client.feedback_missing)
        self.control.tick(monotonic(), {"R"})
        self.assertEqual(self.control.state, State.LOCKED)
        self.assertFalse(self.control.authorized)
        with self.assertRaises(LinkError):
            self.client.move(Velocity(.2))
        self.fake.streaming = True
        wait_for(lambda: not self.client.feedback_missing)
        self.control.tick(monotonic(), {"R", "W"})
        self.assertFalse(self.client.ready_to_arm())
        self.assertFalse(self.control.authorized)
        self.assertEqual(self.control.state, State.LOCKED)
        self.assertFalse(self.fake.grants)
        self.assertFalse(self.fake.moves)
        self.assertTrue(self.client.connected)
        self.assertFalse(self.client.error)

    def test_recovery_skips_busy_channel_and_subscription_error_is_nonfatal(self):
        self.connect()
        self.fake.bufferedAmount = 1024
        self.fake.streaming = False
        with patch("communication.webrtc_client.FEEDBACK_RESUBSCRIBE_AFTER", .1), \
                patch.object(self.fake, "subscribe", side_effect=RuntimeError("private")) as retry:
            wait_for(lambda: self.client.feedback_missing)
            sleep(.05)
            retry.assert_not_called()
            self.fake.bufferedAmount = 0
            wait_for(lambda: any("重新订阅速度反馈失败" in msg for _, msg in self.events))
            sleep(.05)
            retry.assert_called_once()
            self.assertNotIn("private", repr(self.events))
            self.fake.streaming = True
            wait_for(lambda: not self.client.feedback_missing)
        self.assertTrue(self.client.connected)
        self.assertFalse(self.fake.moves)

    def test_terminal_ice_failure_still_ends_locked_session(self):
        self.fake.pc = SimpleNamespace(iceConnectionState="completed", connectionState="connected")
        self.connect()
        self.fake.streaming = False
        wait_for(lambda: self.client.feedback_missing)
        self.fake.pc.iceConnectionState = "failed"
        wait_for(lambda: not self.client.thread.is_alive(), timeout=.5)
        self.assertFalse(self.client.connected)
        self.assertTrue(self.fake.ended)
        self.assertFalse(self.fake.moves)

    def test_disconnect_while_moving(self):
        self.connect()
        self.acquire()
        self.client.move(Velocity(.1))
        wait_for(lambda: self.fake.moves)
        self.client.disconnect()
        wait_for(lambda: not self.client.thread.is_alive())
        self.assert_stopped()
        self.assertTrue(self.fake.ended)
        self.assertFalse(self.client.error)

    def test_switch_readback_before_claim(self):
        self.fake.enabled = False
        self.connect()
        wait_for(self.client.ready_to_arm)
        guard = self.client.avoidance
        self.assertFalse(guard.request("接管"))
        with self.assertRaises(LinkError):
            self.client.move(Velocity(.1))
        self.fake.ignore_switch = True
        self.assertTrue(guard.request("开启"))
        wait_for(lambda: not guard.action)
        self.assertIs(guard.enabled, False)
        self.assertFalse(guard.request("接管"))
        self.fake.ignore_switch = False
        for action, expected in (("开启", True), ("关闭", False), ("开启", True)):
            self.assertTrue(guard.request(action))
            wait_for(lambda: not guard.action)
            self.assertIs(guard.enabled, expected)
            self.assertEqual(self.fake.requests[-2:], [(AVOID, SET), (AVOID, GET)])
        self.assertFalse(self.fake.moves)
        self.assertFalse(self.fake.grants)
        self.acquire()
        self.assertFalse(guard.request("关闭"))
        guard.relinquish()
        wait_for(lambda: not guard.claimed)
        self.assertEqual(self.fake.grants, [True, False])

    def test_invalid_switch_state_disables_control_but_keeps_link(self):
        self.fake.enabled = "false"
        self.connect()
        self.assertTrue(self.client.connected)
        self.assertIsNone(self.client.avoidance.enabled)
        self.assertFalse(self.client.avoidance.request("接管"))
        self.assertFalse(self.fake.moves)
        self.assertFalse(self.fake.grants)

    def test_claim_denied_never_falls_back_to_sport_move(self):
        self.connect()
        self.fake.refuse = SOURCE
        wait_for(self.client.ready_to_arm)
        self.assertTrue(self.client.avoidance.request("接管"))
        wait_for(lambda: not self.client.thread.is_alive())
        self.assertIn("归还未确认", self.client.error)
        self.assertTrue(any("987" in text for _, text in self.events))
        self.assertIn(False, self.fake.grants)
        for msg in self.fake.moves:
            self.assertEqual(msg["topic"], AVOID)
            self.assertEqual(json.loads(msg["data"]["parameter"])["x"], 0)

    def test_release_during_delayed_claim_cancels_late_ack_without_replaying_key(self):
        self.connect()
        self.fake.delay[SOURCE] = .12
        wait_for(self.client.ready_to_arm)
        self.control.tick(monotonic(), set())
        self.control.tick(monotonic(), {"W"})
        wait_for(lambda: self.fake.grants)
        self.assertTrue(self.client.avoidance.claimed)
        self.assertFalse(self.client.avoidance.ready)
        self.assertFalse(self.nonzero_moves())
        self.assertEqual(self.control.state, State.LOCKED)
        self.control.tick(monotonic(), set())
        self.assertFalse(self.client.avoidance.wanted)
        self.assertFalse(self.control.authorized)
        self.hold_for(.35, set())
        wait_for(lambda: not self.client.avoidance.claimed and not self.client.avoidance.action)
        self.hold_for(.1, set())
        self.assertEqual(self.control.state, State.LOCKED)
        self.assertFalse(self.client.avoidance.ready)
        self.assertFalse(self.nonzero_moves())
        self.assertEqual(self.fake.grants, [True, False])
        self.assertEqual(self.fake.source_replies, [True, False])
        self.assertTrue(self.client.connected)

    def test_manual_claim_uses_latest_direction_instead_of_original_key(self):
        self.connect()
        self.fake.delay[SOURCE] = .15
        self.control.tick(monotonic(), {"W"})
        self.hold_until(lambda: self.fake.grants == [True], {"W"})
        self.hold_for(.04, {"D"})
        self.assertFalse(self.nonzero_moves())
        self.hold_until(lambda: bool(self.nonzero_moves()), {"S"})
        for msg in self.nonzero_moves():
            self.assertEqual(json.loads(msg["data"]["parameter"]), {
                "x": -self.control.speeds.reverse, "y": 0., "yaw": 0., "mode": 0})
        self.assertEqual(self.fake.grants, [True])
        self.control.tick(monotonic(), {"SPACE"})
        wait_for(lambda: not self.client.stopping and not self.client.avoidance.claimed)
        self.assert_stopped()

    def test_new_direction_waits_for_cancelled_claim_release_then_starts(self):
        self.connect()
        self.fake.delay[SOURCE] = .15
        self.control.tick(monotonic(), {"W"})
        self.hold_until(lambda: self.fake.grants == [True], {"W"})
        self.control.tick(monotonic(), set())
        self.hold_until(lambda: self.fake.grants == [True, False], set())
        self.assertEqual(self.fake.source_replies, [True])
        self.hold_for(.04, {"D"})
        self.assertFalse(self.nonzero_moves())
        self.assertEqual(self.fake.grants, [True, False])
        self.hold_until(lambda: bool(self.nonzero_moves()), {"D"})
        self.assertEqual(self.fake.grants, [True, False, True])
        self.assertEqual(self.fake.source_replies, [True, False, True])
        for msg in self.nonzero_moves():
            self.assertEqual(json.loads(msg["data"]["parameter"]), {
                "x": 0., "y": -self.control.speeds.lateral, "yaw": 0., "mode": 0})
        self.control.tick(monotonic(), {"SPACE"})
        wait_for(lambda: not self.client.stopping and not self.client.avoidance.claimed)
        self.assert_stopped()

    def test_avoidance_loss_during_motion(self):
        self.connect()
        self.drive()
        self.fake.enabled = False
        self.client.avoidance.checked = monotonic() - .46
        wait_for(lambda: not self.client.avoidance.claimed)
        self.assertTrue(self.client.connected)
        self.assertFalse(self.client.avoidance.enabled)
        self.assertFalse(self.client.avoidance.ready)
        self.control.tick(monotonic(), {"W"})
        self.assertEqual(self.control.state, State.LOCKED)
        self.assertFalse(self.control.authorized)
        with self.assertRaises(LinkError):
            self.client.move(Velocity(.1))
        self.assert_stopped()
        self.assertEqual(self.fake.grants, [True, False])
        sent = len(self.nonzero_moves())
        self.hold_for(.2, {"W"})
        self.assertEqual(len(self.nonzero_moves()), sent)
        self.assertFalse(self.client.avoidance.wanted)
        self.assertTrue(self.client.connected)

    def test_poll_timeout_does_not_delay_stop(self):
        self.connect()
        self.acquire()
        self.client.move(Velocity(.1))
        wait_for(lambda: self.fake.moves)
        self.fake.delay[GET] = 2.
        self.client.avoidance.checked = monotonic() - .46
        wait_for(lambda: self.fake.requests.count((AVOID, GET)) >= 4)
        self.client.stop()
        wait_for(lambda: (SPORT, 1003) in self.fake.requests, timeout=.25)
        wait_for(lambda: not self.client.avoidance.claimed)
        self.assert_stopped()
        self.assertIsNone(self.client.avoidance.enabled)
        self.assertTrue(self.client.connected)
        self.assertEqual(self.fake.grants, [True, False])
        self.fake.delay.clear()
        self.control.tick(monotonic(), set())
        self.assertFalse(self.control.authorized)
        self.assertTrue(self.client.avoidance.request("查询"))
        wait_for(lambda: not self.client.avoidance.action)
        self.assertTrue(self.client.avoidance.enabled)
        self.assertFalse(self.client.avoidance.ready)
        self.acquire()
        self.assertEqual(self.fake.grants, [True, False, True])

    def test_slow_stop_ack_keeps_avoidance_fresh(self):
        self.connect()
        self.acquire()
        self.fake.delay[GET] = .12
        for delay in (.73, .854, 1.2):
            with self.subTest(seconds=delay):
                self.fake.stop_delay = delay
                self.client.avoidance.checked = monotonic() - .28
                start = len(self.fake.moves)
                self.client.move(Velocity(.1))
                wait_for(lambda: len(self.fake.moves) > start)
                self.client.stop()
                polls = self.fake.requests.count((AVOID, GET))
                self.assertTrue(self.client.stopping)
                until = monotonic() + 2.5
                while self.client.stopping and monotonic() < until:
                    sleep(.02)
                self.assertFalse(self.client.stopping)
                self.assertTrue(self.client.connected)
                self.assertTrue(self.client.avoidance.ready)
                self.assertGreater(self.fake.requests.count((AVOID, GET)), polls)
                self.assertEqual(self.fake.grants, [True])
                self.assert_stopped()
        self.assertTrue(any("静止等待" in msg for _, msg in self.events))

    def test_manual_release_keeps_monitoring_until_stop_confirmed(self):
        self.connect()
        self.drive()
        self.fake.stop_delay = .65
        polls = self.fake.requests.count((AVOID, GET))
        self.control.tick(monotonic(), set())
        self.assertTrue(self.client.stopping)
        self.assertTrue(self.client.avoidance.wanted)
        self.hold_until(lambda: self.fake.requests.count((AVOID, GET)) > polls, set())
        self.assertTrue(self.client.avoidance.claimed)
        self.assertEqual(self.fake.grants, [True])
        self.hold_until(lambda: not self.client.stopping, set())
        self.assertFalse(self.client.stopping)
        self.assertTrue(self.client.avoidance.ready)
        self.assertEqual(self.fake.grants, [True])
        self.assert_stopped()
        self.control.tick(monotonic(), {"SPACE"})
        wait_for(lambda: not self.client.avoidance.claimed)
        self.assertEqual(self.fake.grants, [True, False])

    def test_direction_held_during_stop_starts_after_ack_without_reclaim(self):
        self.connect()
        self.drive()
        self.fake.stop_delay = .25
        before = len(self.nonzero_moves())
        self.control.tick(monotonic(), set())
        self.assertTrue(self.client.stopping)
        self.assertTrue(self.control.select_gear(2))
        self.hold_for(.06, {"S"})
        self.assertEqual(len(self.nonzero_moves()), before)
        self.hold_until(lambda: len(self.nonzero_moves()) > before, {"D"})
        self.assertFalse(self.client.stopping)
        self.assertEqual(self.fake.grants, [True])
        for msg in self.nonzero_moves()[before:]:
            self.assertEqual(json.loads(msg["data"]["parameter"]), {
                "x": 0., "y": -self.control.speeds.lateral, "yaw": 0., "mode": 0})
        self.assertIn((SPORT, 1003), self.fake.requests)
        self.control.tick(monotonic(), {"SPACE"})
        wait_for(lambda: not self.client.stopping and not self.client.avoidance.claimed)
        self.assert_stopped()

    def test_direction_released_before_stop_ack_is_never_replayed(self):
        self.connect()
        self.drive()
        self.fake.stop_delay = .25
        before = len(self.nonzero_moves())
        self.control.tick(monotonic(), set())
        self.hold_for(.06, {"S"})
        self.hold_until(lambda: not self.client.stopping, set())
        self.hold_for(.1, set())
        self.assertEqual(len(self.nonzero_moves()), before)
        self.assertEqual(self.control.state, State.LOCKED)
        self.assertTrue(self.client.avoidance.ready)
        self.assertEqual(self.fake.grants, [True])
        self.assert_stopped()
        self.control.tick(monotonic(), {"SPACE"})
        wait_for(lambda: not self.client.avoidance.claimed)

    def test_manual_direction_runs_beyond_eight_seconds_until_explicit_release(self):
        self.connect()
        self.drive()
        self.fake.speed = self.control.speeds.forward
        before = len(self.nonzero_moves())
        started = monotonic()

        def sustained():
            self.assertEqual(self.control.state, State.MOVING)
            self.assertTrue(self.client.connected)
            self.assertFalse(self.client.error)
            self.assertTrue(self.client.avoidance.ready)
            self.assertIsNone(self.client.motion_timeout)
            return monotonic() - started > 8.3

        self.hold_until(sustained, {"W"}, timeout=9.5)
        self.assertGreater(len(self.nonzero_moves()), before)
        self.assertNotIn((SPORT, 1003), self.fake.requests)
        self.assertEqual(self.fake.grants, [True])
        self.fake.speed = 0.
        self.control.tick(monotonic(), set())
        self.hold_until(lambda: not self.client.stopping, set())
        self.assert_stopped()
        self.assertTrue(self.client.avoidance.ready)
        self.assertEqual(self.fake.grants, [True])
        self.assertIsNone(self.client.motion_timeout)
        self.control.tick(monotonic(), {"SPACE"})
        wait_for(lambda: not self.client.avoidance.claimed)
        self.assertTrue(self.client.connected)
        self.assertFalse(self.client.error)

    def test_slow_standstill_does_not_unlock_or_disconnect(self):
        self.connect()
        self.acquire()
        self.fake.speed = .25
        self.client.move(Velocity(.1))
        wait_for(lambda: self.fake.moves and self.client.feedback(monotonic())[1].vx > .1)
        self.client.stop()
        wait_for(lambda: self.client.stop_warning)
        self.assertTrue(self.client.connected)
        self.assertTrue(self.client.stopping)
        self.assertGreater(self.fake.requests.count((AVOID, GET)), 5)
        with self.assertRaises(LinkError):
            self.client.move(Velocity(.1))
        self.fake.speed = 0.
        wait_for(lambda: not self.client.avoidance.claimed)
        self.control.tick(monotonic(), {"R", "W"})
        self.assertTrue(self.client.connected)
        self.assertFalse(self.client.stop_warning)
        self.assertFalse(self.control.authorized)
        self.assertEqual(self.control.state, State.LOCKED)
        self.assert_stopped()

    def test_brief_feedback_loss_locks_and_recovers_without_reconnect(self):
        self.connect()
        self.drive()
        self.fake.streaming = False
        deadline = monotonic() + 2
        while not self.client.feedback_missing and monotonic() < deadline:
            self.control.tick(monotonic(), {"W"})
            sleep(.02)
        wait_for(lambda: (SPORT, 1003) in self.fake.requests, timeout=.3)
        self.control.tick(monotonic(), {"W"})
        self.assertEqual(self.control.state, State.LOCKED)
        self.assertFalse(self.control.authorized)
        self.assertTrue(self.client.connected)
        self.assertFalse(self.client.ready_to_arm())
        self.fake.streaming = True
        wait_for(lambda: not self.client.avoidance.claimed)
        wait_for(lambda: not self.client.feedback_missing)
        self.assertTrue(self.client.connected)
        self.assertFalse(self.client.feedback_missing)
        self.assertFalse(self.client.ready_to_arm())
        sent = len(self.nonzero_moves())
        # Stationary feedback recovery must not turn a still-held key into a new press.
        self.hold_for(1.1, {"W"})
        self.assertTrue(self.client.ready_to_arm())
        self.assertEqual(self.control.state, State.LOCKED)
        self.assertEqual(len(self.nonzero_moves()), sent)
        self.assertEqual(self.fake.grants, [True, False])
        self.assert_stopped()
        self.drive()
        self.control.tick(monotonic(), {"SPACE"})
        wait_for(lambda: not self.client.stopping and not self.client.avoidance.claimed)
        self.assert_stopped()
        self.assertEqual(self.fake.grants, [True, False, True, False])

    def test_held_direction_across_page_focus_loss_needs_release_before_restart(self):
        self.connect()
        self.drive()
        self.control.tick(monotonic(), {"W"}, focused=False)
        wait_for(lambda: not self.client.stopping and not self.client.avoidance.claimed)
        sent = len(self.nonzero_moves())
        self.hold_for(.12, {"W"}, focused=False)
        self.hold_for(.25, {"W"})
        self.assertEqual(self.control.state, State.LOCKED)
        self.assertFalse(self.control.authorized)
        self.assertEqual(len(self.nonzero_moves()), sent)
        self.assertEqual(self.fake.grants, [True, False])
        self.assert_stopped()
        self.drive()
        self.control.tick(monotonic(), {"SPACE"})
        wait_for(lambda: not self.client.stopping and not self.client.avoidance.claimed)
        self.assert_stopped()
        self.assertEqual(self.fake.grants, [True, False, True, False])

    def prepare_field_trial(self):
        from dataclasses import replace
        from control.line_follow import LineTracker, detect_line
        from control.line_trial import LineTrial
        from tests.test_line_follow import frame_at

        self.fake.video = SimpleNamespace(add_track_callback=lambda fn: None,
                                          switchVideoChannel=lambda enabled: None)
        self.connect()
        wait_for(self.client.ready_to_arm)
        video = self.client.video
        video.request(True)
        wait_for(lambda: video.enabled)
        tracker = LineTracker()
        self.addCleanup(tracker.close)
        frame = frame_at()
        result = detect_line(frame, tracker.config)

        def image(now):
            video.frame = tracker.result_frame = replace(frame, received=now)
            tracker.result = replace(result, received=now)

        now = monotonic()
        image(now)
        trial = LineTrial(self.client, tracker, now)
        self.assertFalse(self.fake.moves)
        self.assertFalse(self.fake.grants)
        return trial, image, now

    def advance_field_trial(self, image, predicate, timeout=2., *, keys=None):
        keys = set() if keys is None else keys
        deadline = monotonic() + timeout
        while True:
            now = monotonic()
            image(now)
            self.control.tick(now, keys)
            if predicate():
                return
            if monotonic() >= deadline:
                self.fail("timed out advancing single-click fake field trial")
            sleep(.02)

    def test_field_trial_uses_real_worker_and_locks_on_missing_telemetry(self):
        trial, image, now = self.prepare_field_trial()
        self.assertTrue(self.control.start_following(trial, now))
        self.assertIsNone(trial.config.duration)
        self.assertEqual(trial.config.speed, self.control.speeds.forward)
        self.assertEqual(trial.config.turn_limit, self.control.speeds.turn)
        self.assertIsNone(self.client.motion_timeout)
        self.assertEqual(self.control.state, State.STARTING)
        self.assertIs(self.control.following, trial)
        self.assertTrue(self.client.avoidance.wanted)
        self.assertFalse(self.nonzero_moves())
        self.advance_field_trial(image, lambda: bool(self.nonzero_moves()))
        self.assertEqual(self.control.state, State.MOVING)
        self.assertTrue(self.client.avoidance.ready)
        now = monotonic()
        self.fake.streaming = False
        deadline = now + 1.5
        while self.control.active and monotonic() < deadline:
            sleep(.02)
            now = monotonic()
            image(now)
            self.control.tick(now, set())
        self.assertEqual(self.control.state, State.LOCKED)
        self.assertIsNone(self.control.following)
        self.assertFalse(self.control.authorized)
        self.assertTrue(self.nonzero_moves())
        for msg in self.nonzero_moves():
            velocity = json.loads(msg["data"]["parameter"])
            self.assertTrue(0 < velocity["x"] <= self.control.speeds.forward)
            self.assertEqual(velocity["y"], 0.)
            self.assertLessEqual(abs(velocity["yaw"]), self.control.speeds.turn)
        wait_for(lambda: (SPORT, 1003) in self.fake.requests)
        self.fake.streaming = True
        wait_for(lambda: not self.client.stopping and not self.client.avoidance.claimed)
        self.assert_stopped()
        self.assertIsNone(self.client.motion_timeout)
        self.assertEqual(self.fake.grants, [True, False])
        self.assertTrue(self.client.connected)
        self.control.tick(monotonic(), {"R", "W"})
        self.assertEqual(self.control.state, State.LOCKED)

    def test_field_trial_emergency_stop_during_claim_ignores_late_ack(self):
        trial, image, now = self.prepare_field_trial()
        self.fake.delay[SOURCE] = .15
        self.assertTrue(self.control.start_following(trial, now))
        self.assertEqual(self.control.state, State.STARTING)
        self.assertIs(self.control.following, trial)
        self.advance_field_trial(image, lambda: self.fake.grants == [True])
        self.assertTrue(self.client.avoidance.claimed)
        self.assertFalse(self.client.avoidance.ready)
        self.assertFalse(self.fake.source_replies)
        self.assertFalse(self.nonzero_moves())

        now = monotonic()
        image(now)
        self.control.tick(now, {"SPACE"})
        self.assertEqual(self.control.state, State.LOCKED)
        self.assertIsNone(self.control.following)
        self.assertFalse(self.control.authorized)
        self.assertFalse(self.client.avoidance.wanted)
        self.assertIsNone(self.client.motion_timeout)
        self.advance_field_trial(image, lambda: self.fake.source_replies == [True, False]
                                 and not self.client.avoidance.claimed)
        # Fresh images, stationary feedback and a late grant cannot restart a
        # cancelled click. Only a later explicit start may create another task.
        until = monotonic() + .3
        self.advance_field_trial(image, lambda: monotonic() >= until)
        self.assertFalse(self.nonzero_moves())
        self.assertEqual(self.fake.grants, [True, False])
        self.assertEqual(self.control.state, State.LOCKED)
        self.assertIsNone(self.control.following)
        self.assertFalse(self.client.avoidance.ready)
        self.assertTrue(self.client.connected)
        self.assertNotIn(get_ident(), self.fake.rpc_threads)

    def test_continuous_walk_still_stops_if_control_loop_stalls(self):
        trial, image, now = self.prepare_field_trial()
        self.assertTrue(self.control.start_following(trial, now))
        self.advance_field_trial(image, lambda: bool(self.nonzero_moves()))
        self.assertIsNone(self.client.motion_timeout)
        # No controller ticks from here. The worker must stop on its own.
        wait_for(lambda: not self.client.thread.is_alive())
        self.assertIn("运动指令超时", self.client.error)
        self.assert_stopped()
        self.assertEqual(self.fake.grants, [True, False])
        self.control.tick(monotonic(), set())
        self.assertEqual(self.control.state, State.FAULT)
        self.assertTrue(trial.closed)
        self.assertIsNone(self.client.motion_timeout)

    def test_field_trial_and_later_manual_drive_have_no_total_duration_limit(self):
        trial, image, now = self.prepare_field_trial()
        self.assertTrue(self.control.select_gear(2))
        now = monotonic()
        image(now)
        self.assertTrue(self.control.start_following(trial, now))
        self.assertEqual(trial.config.speed, DEFAULT_PROFILES[1].forward)
        self.assertEqual(trial.config.turn_limit, DEFAULT_PROFILES[1].turn)
        self.assertIsNone(trial.config.duration)
        self.assertIsNone(self.client.motion_timeout)
        self.advance_field_trial(image, lambda: bool(self.nonzero_moves()))
        self.fake.speed = self.control.speeds.forward
        started = monotonic()
        before = len(self.nonzero_moves())

        def still_running():
            self.assertEqual(self.control.state, State.MOVING)
            self.assertIs(self.control.following, trial)
            self.assertTrue(self.client.connected)
            self.assertFalse(self.client.error)
            self.assertIsNone(self.client.motion_timeout)
            return monotonic() - started > 8.3

        self.advance_field_trial(image, still_running, timeout=9.5)
        self.assertGreater(len(self.nonzero_moves()), before)
        self.assertGreater(monotonic() - self.control.follow_started, 8.1)
        self.assertNotIn((SPORT, 1003), self.fake.requests)
        self.assertEqual(self.fake.grants, [True])
        target = json.loads(self.nonzero_moves()[-1]["data"]["parameter"])
        self.assertAlmostEqual(target["x"], self.control.speeds.forward)
        self.assertEqual(target["y"], 0.)

        # Feed standstill after the explicit stop so stop verification is real.
        self.fake.speed = 0.
        now = monotonic()
        image(now)
        self.control.tick(now, {"SPACE"})
        self.assertIsNone(self.client.motion_timeout)
        wait_for(lambda: not self.client.stopping and not self.client.avoidance.claimed)
        self.assert_stopped()
        self.assertEqual(self.control.state, State.LOCKED)
        self.assertIsNone(self.control.following)
        self.assertTrue(self.client.connected)
        self.assertFalse(self.client.error)
        self.assertFalse(self.control.authorized)
        self.assertEqual(self.fake.grants, [True, False])

        # A later manual press keeps the same unlimited task duration.
        self.drive()
        self.assertIsNone(self.control.following)
        self.assertIsNone(self.client.motion_timeout)
        self.fake.speed = 0.
        self.control.tick(monotonic(), {"SPACE"})
        wait_for(lambda: not self.client.stopping and not self.client.avoidance.claimed)
        self.assert_stopped()
        self.assertIsNone(self.client.motion_timeout)
        self.assertTrue(self.client.connected)
        self.assertFalse(self.client.error)

    def test_closed_datachannel_does_not_wait_for_feedback_grace(self):
        self.connect()
        self.fake.readyState = "closed"
        wait_for(lambda: not self.client.connected, timeout=.35)
        wait_for(lambda: self.client.error)
        self.assertIn("数据通道已关闭", self.client.error)

    def test_lost_stop_ack_retry_needs_new_ack_and_feedback_stays_locked(self):
        self.connect()
        self.acquire()
        self.client.move(Velocity(.1))
        wait_for(lambda: self.fake.moves)
        self.fake.stop_delay = 5.
        with patch("communication.webrtc_client.STOP_ACK_TIMEOUT", .15):
            self.client.stop()
            wait_for(lambda: (SPORT, 1003) in self.fake.requests)
            self.fake.stop_delay = .01
            wait_for(lambda: not self.client.avoidance.claimed)
        self.assertEqual(self.fake.requests.count((SPORT, 1003)), 2)
        self.assertTrue(self.client.connected)
        self.assertFalse(self.client.avoidance.ready)
        self.control.tick(monotonic(), {"W"})
        self.assertFalse(self.control.authorized)
        self.assert_stopped()

    def test_persistent_lost_ack_never_accepts_stillness_alone(self):
        self.connect()
        self.acquire()
        self.client.move(Velocity(.1))
        wait_for(lambda: self.fake.moves)
        self.fake.stop_delay = 5.
        with patch("communication.webrtc_client.STOP_ACK_TIMEOUT", .12):
            self.client.stop()
            wait_for(lambda: not self.client.thread.is_alive())
        self.assertEqual(self.fake.requests.count((SPORT, 1003)), 2)
        self.assertIn("停车未确认", self.client.error)
        self.assertTrue(any("第二次回执" in text for _, text in self.events))
        self.assertFalse(self.client.avoidance.ready)

    def test_standstill_timeout_fails_closed(self):
        self.connect()
        self.acquire()
        self.fake.speed = .25
        self.client.move(Velocity(.1))
        wait_for(lambda: self.fake.moves and self.client.feedback(monotonic())[1].vx > .1)
        with patch("communication.webrtc_client.STOP_STILL_TIMEOUT", .1):
            self.client.stop()
            wait_for(lambda: not self.client.thread.is_alive())
        self.assertIn("停车未确认", self.client.error)
        self.assertTrue(any("回执后的静止反馈" in text for _, text in self.events))
        self.assert_stopped()

    def test_stationary_during_commands_inhibits_motion_but_keeps_connection(self):
        self.connect()
        self.drive()
        with patch("communication.webrtc_client.NO_MOTION_TIMEOUT", .12):
            until = monotonic() + 1.
            while self.client.avoidance.ready and monotonic() < until:
                self.control.tick(monotonic(), {"W"})
                sleep(.02)
            wait_for(lambda: not self.client.avoidance.claimed)
        self.control.tick(monotonic(), {"W"})
        self.assertEqual(self.control.state, State.LOCKED)
        self.assertFalse(self.control.authorized)
        self.assertTrue(self.client.connected)
        self.assert_stopped()
