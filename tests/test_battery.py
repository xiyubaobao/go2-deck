"""Go2 battery display tests with local messages only."""
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import unittest
from unittest.mock import Mock, patch

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication
from unitree_webrtc_connect.msgs.pub_sub import WebRTCDataChannelPubSub

from communication.battery import LOW_STATE, monitor, read_soc, sample
from communication.webrtc_client import WebRTCClient, STATE
from control.safety import State
from tests.test_webrtc import FakeGo2, wait_for
from ui.graphics import AMBER, GRAY, MINT, RED
from ui.battery import BatteryBadge


class BatteryTests(unittest.IsolatedAsyncioTestCase):
    async def test_first_read_is_immediate_then_waits_one_minute(self):
        client = WebRTCClient()
        client.connected = True
        client.pub = Mock()
        client.pub.channel.bufferedAmount = 0
        with patch("communication.battery.sample", return_value=(10., 72)) as read, \
                patch("communication.battery.asyncio.sleep", side_effect=asyncio.CancelledError) as wait:
            with self.assertRaises(asyncio.CancelledError):
                await monitor(client)
        read.assert_awaited_once_with(client.pub)
        self.assertEqual(client.battery, (10., 72))
        wait.assert_awaited_once_with(60.)

    def test_valid_percentages_only(self):
        for value in (0, 1, 20, 54., 100):
            self.assertEqual(read_soc({"data": {"bms_state": {"soc": value}}}), value)
        for value in (True, False, None, "90", -1, 101, 255, float("nan"), 5.2):
            self.assertIsNone(read_soc({"bms_state": {"soc": value}}))
        for message in (None, [], {}, {"data": None}, {"bms_state": []}, {"soc": 12}):
            self.assertIsNone(read_soc(message))

    async def test_sdk_callback_removed_after_timeout_or_cancellation(self):
        pub = WebRTCDataChannelPubSub(Mock(readyState="open"))
        with patch("communication.battery.SAMPLE_TIMEOUT", .01):
            with self.assertRaises(TimeoutError):
                await sample(pub)
        self.assertNotIn(LOW_STATE, pub.subscriptions)
        task = asyncio.create_task(sample(pub))
        await asyncio.sleep(0)
        self.assertIn(LOW_STATE, pub.subscriptions)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertNotIn(LOW_STATE, pub.subscriptions)
        self.assertEqual(pub.channel.send.call_count, 4)


class BatteryIntegrationTests(unittest.TestCase):
    def test_sample_and_unsubscribe_in_live_session_without_motion(self):
        fake = FakeGo2()
        original = fake.subscribe
        fake.unsubscribe = Mock()

        def subscribe(topic, callback):
            if topic == STATE:
                return original(topic, callback)
            self.assertEqual(topic, LOW_STATE)
            callback({"data": {"bms_state": {"soc": 255}}})
            callback({"data": {"bms_state": {"soc": 72}}})

        fake.subscribe = subscribe
        client = WebRTCClient(factory=lambda: fake)
        client.connect(monotonic())
        try:
            wait_for(lambda: client.battery is not None)
            self.assertEqual(client.battery[1], 72)
            fake.unsubscribe.assert_called_once_with(LOW_STATE)
            self.assertTrue(client.connected)
            self.assertFalse(fake.moves)
            self.assertFalse(fake.grants)
        finally:
            client.disconnect()
            client.thread.join(3)
        self.assertFalse(client.thread.is_alive())
        self.assertIsNone(client.battery)

    def test_header_fresh_stale_recovered_and_disconnected(self):
        app = QApplication.instance() or QApplication([])
        status = BatteryBadge()
        self.addCleanup(status.deleteLater)
        self.assertEqual(status.text(), "电量 —")
        self.assertIn("未连接", status.toolTip())
        status.refresh(None, 10., True)
        self.assertIn("等待", status.toolTip())
        for value, color in ((100, MINT), (21, MINT), (20, AMBER), (10, RED), (0, RED)):
            status.refresh((10., value), 20., True)
            self.assertEqual(status.text(), f"电量 {value}%")
            self.assertIn(color, status.styleSheet())
            self.assertFalse(status.grab().isNull())
        status.refresh((10., 25), 70., True)
        self.assertEqual(status.text(), "电量 25%")
        status.refresh((10., 25), 101., True)
        self.assertIn("过期", status.text())
        self.assertIn("90 秒", status.toolTip())
        self.assertIn(GRAY, status.styleSheet())
        status.refresh((102., 88), 102., True)
        self.assertIn("88%", status.text())
        status.refresh((102., 88), 102., False)
        self.assertNotIn("88", status.text())

    def test_header_on_all_pages(self):
        from ui.main_window import MainWindow
        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as folder:
            w = MainWindow(profile_path=Path(folder)/"speed.json", log_directory=Path(folder))
            w.timer.stop()
            w.setAttribute(Qt.WA_DontShowOnScreen)
            w.show()
            try:
                status = w.battery
                w.resize(900, 620)
                client = w.controller.client
                client.connected = True
                w.controller.state = State.LOCKED
                for index in (0, 1, 2):
                    client.battery = (monotonic(), 74 - index)
                    w.navigate(index)
                    app.processEvents()
                    self.assertTrue(status.isVisible())
                    self.assertEqual(status.text(), f"电量 {74 - index}%")
                    self.assertLess(status.geometry().right(), w.avoid_state.geometry().left())
                client.battery = (monotonic() - 91, 72)
                w.render_state(monotonic(), set())
                self.assertIn("过期", status.text())
                client.connected = False
                w.controller.state = State.OFFLINE
                w.render_state(monotonic(), set())
                self.assertEqual(status.text(), "电量 —")
            finally:
                w.close()
                w.deleteLater()
