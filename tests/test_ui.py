import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from communication.mock_client import MockClient
from communication.lidar import Pose, project
from communication.lidar_stream import RadarFrame
from communication.video import PreviewFrame
from communication.webrtc_client import WebRTCClient
from control.motion import DEFAULT_PROFILES, ZERO
from control.safety import State
from ui.main_window import MainWindow
from ui.panels import SpeedDialog
from ui.video import draw_stale


class WindowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "speeds.json"
        self.logs = Path(temp.name) / "log"
        with patch.object(WebRTCClient, "connect") as connect:
            self.window = MainWindow(profile_path=self.path, log_directory=self.logs)
            connect.assert_not_called()
        self.window.timer.stop()
        self.window.setAttribute(Qt.WA_DontShowOnScreen)
        self.window.show()
        with patch("ui.main_window.WebRTCClient", return_value=MockClient()):
            self.window.link.click()
        self.c = self.window.controller
        self.window.step(0, set())
        self.window.step(.04, {"W", "J"})
        self.assertEqual(self.c.state, State.MOVING)

    def tearDown(self):
        self.window.close()
        self.window.deleteLater()

    def test_key_highlight_and_velocity(self):
        page = self.window.console
        self.assertEqual(page.keyboard.keys, {"W", "J"})
        self.assertEqual(page.velocity.data[0].vx, DEFAULT_PROFILES[0].forward)
        self.assertIn("运动中", page.state.text())
        for size in [(960, 660), (1264, 790)]:
            self.window.resize(*size)
            self.assertFalse(self.window.grab().isNull())
            self.assertGreaterEqual(page.keyboard.height(), 108)
            self.assertLess(page.keyboard.height(), 178)
            self.assertGreaterEqual(page.keyboard.width(), 324)
            self.assertEqual(self.window.pages.count(), 3)
        self.window.step(.06, set())
        self.assertEqual(page.keyboard.keys, set())
        self.assertEqual(self.c.client.velocity, ZERO)

    def test_switch_pages_keeps_live_manual_input(self):
        for index in (1, 2, 0):
            self.window.nav[index].click()
            self.assertEqual(self.window.pages.currentIndex(), index)
            self.window.step(self.c.last_tick + .02, {"W"})
            self.assertEqual(self.c.state, State.MOVING)
            self.assertEqual(self.c.client.velocity, self.c.speeds.command({"W"}))
            self.window.step(self.c.last_tick + .02, set())
            self.assertIn("手动就绪", self.window.console.state.text())
            self.window.step(self.c.last_tick + .02, {"W"})
            self.assertGreater(self.c.target.vx, 0)
            self.window.step(self.c.last_tick + .02, set())
            self.assertEqual(self.c.client.velocity, ZERO)
            self.window.step(self.c.last_tick + .02, {"J"})
            self.assertGreater(self.c.target.yaw, 0)

    def test_search_filter_and_slider_take_keyboard_exclusively(self):
        w = self.window
        for page, field in ((2, w.history.search), (2, w.history.level), (2, w.history.table),
                            (1, w.line_page.roi_top)):
            w.navigate(page)
            w.step(self.c.last_tick + .02, set())
            w.step(self.c.last_tick + .02, {"W"})
            self.assertGreater(self.c.target.vx, 0)
            field.setFocus()
            w.step(self.c.last_tick + .02, set())
            w.step(self.c.last_tick + .02, {"W"})
            self.assertEqual(self.c.client.velocity, ZERO)
            self.assertIn("暂停驾驶", w.console.hint.text())
            if field is w.history.search:
                QTest.keyClicks(field, "wasdjl")
                self.assertEqual(field.text(), "wasdjl")
            QTest.keyClick(field, Qt.Key_Escape)
            w.step(self.c.last_tick + .02, {"W"})
            self.assertEqual(self.c.client.velocity, ZERO)
            w.step(self.c.last_tick + .02, set())
            w.step(self.c.last_tick + .02, {"W"})
            self.assertGreater(self.c.target.vx, 0)

    def test_modal_dialog_and_stop_button_prevent_new_press(self):
        w = self.window
        with patch.object(QApplication, "activeModalWidget", return_value=w):
            w.step(.06, set())
            w.step(.08, {"W"})
            self.assertEqual(self.c.client.velocity, ZERO)
        w.step(.1, {"W"})
        self.assertEqual(self.c.state, State.LOCKED)
        QTest.mousePress(w.stop_button, Qt.LeftButton)
        w.step(.12, set())
        w.step(.14, {"W"})
        QTest.mouseRelease(w.stop_button, Qt.LeftButton)
        w.step(.16, {"W"})
        self.assertEqual(self.c.state, State.LOCKED)

    def test_slider_mouse_release_returns_keyboard_without_esc(self):
        w = self.window
        w.navigate(1)
        for slider in (w.line_page.roi_top, w.line_page.tolerance):
            slider.setFocus()
            w.step(self.c.last_tick + .02, {"W"})
            self.assertEqual(self.c.target, ZERO)
            QTest.mouseClick(slider, Qt.LeftButton)
            self.assertIs(w.focusWidget(), w)
            w.step(self.c.last_tick + .02, {"W"})
            self.assertEqual(self.c.target, ZERO)
            w.step(self.c.last_tick + .02, set())
            w.step(self.c.last_tick + .02, {"W"})
            self.assertGreater(self.c.target.vx, 0)

    def test_space_event(self):
        QTest.keyClick(self.window, Qt.Key_Space)
        self.assertEqual(self.c.state, State.LOCKED)
        self.assertEqual(self.c.client.velocity, ZERO)

    def test_video_fullscreen_and_stop(self):
        w = self.window
        panel = w.console.video
        self.assertFalse(panel.toggle.isEnabled())
        stream = self.c.client.video = SimpleNamespace(available=True, enabled=False,
            message="视频已关闭", frame=None, request=Mock())
        w.step(.06, {"W"})
        panel.toggle.click()
        stream.request.assert_called_once_with(True)
        stream.enabled = True
        stream.frame = PreviewFrame(2, 1, 8, bytes([255, 0, 0, 0, 255, 0, 0, 0]), monotonic(), 25)
        w.step(.08, {"W"})
        self.assertEqual(panel.surface.image.pixelColor(1, 0).green(), 255)
        self.assertEqual(panel.surface.frame.fps, 25)
        self.assertFalse(panel.surface.grab().isNull())
        QTest.mouseDClick(panel.surface, Qt.LeftButton)
        self.assertTrue(panel.expanded)
        self.assertTrue(w.stop_button.isVisible())
        self.assertFalse(w.console.map_slot.isVisible())
        QTest.keyClick(w, Qt.Key_Escape)
        self.assertFalse(panel.expanded)
        self.assertEqual(self.c.state, State.LOCKED)
        self.assertEqual(self.c.client.velocity, ZERO)
        panel.expand.click()
        self.assertTrue(panel.expanded)
        w.link.click()
        self.assertFalse(panel.expanded)
        self.assertIsNone(panel.surface.frame)
        self.assertFalse(panel.toggle.isEnabled())

    def test_video_stale_badge_keeps_last_frame_until_restore_or_close(self):
        panel = self.window.console.video
        old = PreviewFrame(2, 1, 6, bytes([255, 0, 0] * 2), monotonic() - 90, 24)
        stream = self.c.client.video = SimpleNamespace(
            available=True, enabled=True, frame=old, message="实时画面", request=Mock())
        with patch("ui.video.draw_stale", wraps=draw_stale) as draw:
            panel.refresh(stream)
            self.assertIs(panel.surface.frame, old)
            self.assertIn("过期", panel.surface.message)
            self.assertFalse(panel.surface.grab().isNull())
            self.assertGreaterEqual(draw.call_args.args[2], 90000)
            draw.reset_mock()
            stream.frame = PreviewFrame(2, 1, 6, bytes([0, 255, 0] * 2), monotonic(), 25)
            panel.refresh(stream)
            self.assertEqual(panel.surface.image.pixelColor(0, 0).green(), 255)
            panel.surface.grab()
            draw.assert_not_called()
        stream.frame = old
        panel.refresh(stream)
        stream.enabled = False
        panel.refresh(stream)
        self.assertIsNone(panel.surface.frame)
        self.assertTrue(panel.surface.image.isNull())

    def test_radar_preview_fullscreen_stop_stale_and_disconnect(self):
        w = self.window
        panel = w.console.map_slot
        self.assertFalse(panel.toggle.isEnabled())
        stream = self.c.client.lidar = SimpleNamespace(
            available=True, enabled=False, message="雷达预览已关闭", frame=None, request=Mock())
        w.step(.06, {"W"})
        panel.toggle.click()
        stream.request.assert_called_once_with(True)
        scan = project([[.4, 0, .2], [0, 1, .2], [0, -2, .2]], Pose(0, 0, 0))
        stream.enabled = True
        stream.frame = RadarFrame(scan, monotonic(), 9, "设备时间")
        w.step(.08, {"W"})
        self.assertEqual(panel.rate.text(), "9 Hz")
        self.assertEqual(len(panel.view.layers), 3)
        self.assertFalse(panel.view.grab().isNull())
        QTest.mouseDClick(panel.view, Qt.LeftButton)
        self.assertTrue(panel.expanded)
        self.assertTrue(w.stop_button.isVisible())
        self.assertFalse(w.console.video.isVisible())
        QTest.keyClick(w, Qt.Key_Escape)
        self.assertFalse(panel.expanded)
        self.assertEqual(self.c.state, State.LOCKED)
        self.assertEqual(self.c.client.velocity, ZERO)
        self.assertTrue(w.console.video.isVisible())
        stream.frame = RadarFrame(scan, monotonic()-2, 9, "设备时间")
        w.step(.10, set())
        self.assertFalse(panel.view.layers)
        self.assertIn("断流", panel.view.message)
        stream.frame = RadarFrame(scan, monotonic(), 10, "设备时间")
        w.step(.12, set())
        panel.expand.click()
        self.assertTrue(panel.expanded)
        w.link.click()
        self.assertFalse(panel.expanded)
        self.assertFalse(panel.view.layers)
        self.assertFalse(panel.toggle.isEnabled())

    def test_native_avoidance_controls_and_automatic_manual_claim(self):
        w = self.window
        w.link.click()
        self.assertFalse(w.avoid_button.isEnabled())
        with patch.object(WebRTCClient, "connect"):
            w.link.click()
        c = w.controller
        client = c.client
        guard = client.avoidance
        client.connected = True
        c.state = State.LOCKED
        client._idle_since = monotonic() - 2
        client._feedback = (monotonic(), ZERO)
        guard.action = ""
        client.feedback_missing = True
        w.render_state(monotonic(), set())
        self.assertIn("等待速度反馈", w.connection.text())
        self.assertIn("等待恢复", w.console.hint.text())
        self.assertFalse(hasattr(w, "authorize"))
        client.feedback_missing = False
        w.render_state(monotonic(), set())
        self.assertIn("已连接", w.connection.text())
        self.assertEqual(w.avoid_button.text(), "重新查询")
        w.step(monotonic(), set())
        w.step(monotonic(), {"W"})
        self.assertFalse(guard.wanted)
        guard.enabled = False
        w.step(monotonic(), set())
        w.step(monotonic(), {"W"})
        self.assertFalse(guard.wanted)
        w.step(monotonic(), set())
        w.avoid_button.click()
        self.assertEqual(guard.action, "开启")
        self.assertFalse(w.avoid_button.isEnabled())
        guard.action = ""
        guard.enabled = True
        w.step(monotonic(), set())
        self.assertTrue(c.manual_ready)
        with patch.object(QMessageBox, "warning", return_value=QMessageBox.Cancel):
            w.avoid_button.click()
        self.assertEqual(guard.action, "")
        with patch.object(QMessageBox, "warning") as warning:
            w.step(monotonic(), {"W"})
            warning.assert_not_called()
        self.assertEqual(guard.action, "手动接管")
        self.assertIn("接管中", w.console.state.text())
        w.step(monotonic(), {"W"})
        self.assertIsNone(client._pending)
        self.assertFalse(w.avoid_button.isEnabled())
        self.assertEqual(c.state, State.LOCKED)
        guard.claimed = guard.granted = True
        guard.checked = monotonic()
        guard.action = ""
        w.step(monotonic(), {"W"})
        self.assertEqual(c.state, State.MOVING)
        self.assertGreater(client._pending[1].vx, 0)
        w.step(monotonic(), set())
        self.assertIsNone(client._pending)
        self.assertTrue(guard.ready)
        self.assertTrue(w.avoid_button.isEnabled())
        self.assertIn("归还", w.avoid_button.text())
        w.avoid_button.click()
        self.assertFalse(guard.wanted)
        self.assertFalse(c.manual_control)
        self.assertFalse(c.authorized)

    def test_hotspot_switch_requires_disconnect_and_no_auto_connect(self):
        self.assertFalse(self.window.source.isEnabled())
        self.window.link.click()
        self.assertEqual(self.c.state, State.OFFLINE)
        self.assertTrue(self.window.source.isEnabled())
        self.window.source.setCurrentIndex(1)
        self.assertIn("实机", self.window.mode.text())
        self.assertEqual(self.c.state, State.OFFLINE)
        self.window.source.setCurrentIndex(0)
        self.assertTrue(self.window.robot_ip.isVisible())
        self.assertEqual(self.window.controller.state, State.OFFLINE)

    def test_default_is_computer_hotspot_without_automatic_connection(self):
        with patch.object(WebRTCClient, "connect") as connect:
            w = MainWindow(profile_path=self.path, log_directory=self.logs)
            self.addCleanup(w.close)
            self.assertEqual(w.source.count(), 2)
            self.assertEqual(w.source.currentData(), "sta")
            self.assertEqual(w.source.itemData(1), "ap")
            self.assertEqual(w.robot_ip.text(), "192.168.137.18")
            self.assertFalse(w.robot_ip.isHidden())
            self.assertEqual(w.link.text(), "连接")
            w.step(0, {"R"})
            w.step(.02, {"W"})
            self.assertEqual(w.controller.state, State.OFFLINE)
            self.assertFalse(w.controller.authorized)
            self.assertEqual(w.controller.target, ZERO)
            connect.assert_not_called()

    def test_close_event(self):
        self.window.close()
        self.assertEqual(self.c.state, State.OFFLINE)
        self.assertEqual(self.c.client.stops, 1)

    def test_reconnect_stops_motion_waits_and_starts_once(self):
        w = self.window
        old = self.c.client
        old.real = True
        old.avoidance = Mock()
        old.thread = Mock()
        old.thread.is_alive.return_value = True
        w.robot_ip.setText("192.168.137.42")
        with patch("ui.main_window.WebRTCClient", wraps=WebRTCClient) as make, \
                patch.object(WebRTCClient, "connect", autospec=True,
                             side_effect=lambda client, now: setattr(client, "connecting", True)) as start:
            w.reconnect.click()
            self.assertEqual(old.velocity, ZERO)
            self.assertEqual(old.stops, 1)
            self.assertFalse(old.connected)
            self.assertTrue(w.reconnect_pending)
            self.assertFalse(w.robot_ip.isEnabled())
            self.assertFalse(w.source.isEnabled())
            self.assertFalse(w.reconnect.isEnabled())
            self.assertEqual(w.link.text(), "取消重连")
            w.reconnect.click()
            w.poll()
            make.assert_not_called()
            old.thread.is_alive.return_value = False
            w.poll()
            make.assert_called_once_with(ip="192.168.137.42", log=w.journal.append)
            start.assert_called_once()
            self.assertFalse(w.reconnect_pending)
            self.assertFalse(w.reconnect.isEnabled())
            self.assertIs(w.controller.profiles, self.c.profiles)
            self.assertEqual(w.controller.gear, 1)
            self.assertFalse(w.controller.authorized)
            client = w.controller.client
            client.connecting = False
            client.connected = True
            client._feedback = (monotonic(), ZERO)
            w.poll()
            self.assertEqual(w.controller.state, State.LOCKED)
            self.assertFalse(client.video.enabled)
            self.assertFalse(client.lidar.enabled)
            make.assert_called_once()

    def test_fault_reconnect_keeps_go2_ap_and_does_not_loop(self):
        w = self.window
        w.link.click()
        self.assertFalse(w.reconnect.isEnabled())
        w.source.setCurrentIndex(1)
        with patch("ui.main_window.WebRTCClient", wraps=WebRTCClient) as make, \
                patch.object(WebRTCClient, "connect"):
            w.link.click()
            w.controller.client.error = "握手失败"
            w.poll()
            self.assertEqual(w.controller.state, State.FAULT)
            self.assertTrue(w.reconnect.isEnabled())
            w.reconnect.click()
            w.poll()
            w.poll()
            self.assertEqual(make.call_count, 2)
            make.assert_called_with(log=w.journal.append)
            self.assertEqual(w.controller.state, State.FAULT)
            self.assertTrue(w.reconnect.isEnabled())

    def test_cancel_reconnect_and_close_while_retiring(self):
        w = self.window
        old = self.c.client
        old.real = True
        old.avoidance = Mock()
        old.thread = Mock()
        old.thread.is_alive.return_value = True
        with patch("ui.main_window.WebRTCClient") as make:
            w.reconnect.click()
            w.link.click()
            self.assertFalse(w.reconnect_pending)
            self.assertFalse(w.link.isEnabled())
            old.thread.is_alive.return_value = False
            w.poll()
            self.assertTrue(w.link.isEnabled())
            self.assertTrue(w.source.isEnabled())
            make.assert_not_called()
        with patch("ui.main_window.WebRTCClient", return_value=MockClient()):
            w.link.click()
        client = w.controller.client
        client.real = True
        client.avoidance = Mock()
        client.thread = Mock()
        with patch("ui.main_window.WebRTCClient") as make:
            w.reconnect.click()
            w.close()
            self.assertFalse(w.reconnect_pending)
            client.thread.is_alive.return_value = False
            w.poll()
            make.assert_not_called()
            self.assertFalse(w.isVisible())

    def test_reconnect_is_cancelled_on_unsafe_teardown(self):
        w = self.window
        old = self.c.client
        old.real = True
        old.avoidance = Mock()
        old.thread = Mock()
        old.thread.is_alive.return_value = False
        old.error = "停车未确认，请立即使用原配遥控器接管"
        with patch("ui.main_window.WebRTCClient") as make, patch.object(QMessageBox, "critical") as warn:
            w.reconnect.click()
            w.poll()
            w.poll()
            warn.assert_called_once()
            make.assert_not_called()
            self.assertFalse(w.reconnect_pending)
            self.assertTrue(w.link.isEnabled())

    def test_windows_hotspot_requires_robot_ip(self):
        w = self.window
        w.link.click()
        w.source.setCurrentIndex(w.source.findData("sta"))
        self.assertTrue(w.robot_ip.isVisible())
        self.assertEqual(w.robot_ip.text(), "192.168.137.18")
        self.assertEqual(w.controller.state, State.OFFLINE)
        with patch("ui.main_window.WebRTCClient") as make:
            for invalid in ("", "192.168.137.999", "127.0.0.1", "test", "224.0.0.1"):
                w.robot_ip.setText(invalid)
                w.link.click()
                self.assertEqual(w.controller.state, State.OFFLINE)
                make.assert_not_called()
        w.robot_ip.setText(" 192.168.137.42 ")
        with patch("ui.main_window.WebRTCClient", wraps=WebRTCClient) as make, \
                patch("communication.webrtc_client.WebRTCClient.connect"):
            w.link.click()
            make.assert_called_once_with(ip="192.168.137.42", log=w.journal.append)
            self.assertFalse(w.robot_ip.isEnabled())
            self.assertEqual(w.controller.state, State.CONNECTING)
            w.link.click()
            w.source.setCurrentIndex(w.source.findData("ap"))
            self.assertFalse(w.robot_ip.isVisible())
            w.link.click()
            make.assert_called_with(log=w.journal.append)

    def test_windows_polling_and_foreground_guard(self):
        # Feed virtual key codes at the Win32 boundary, never generate system input.
        keyboard = self.window.keyboard
        self.window.halt("测试初始化")
        down = set()
        with patch.object(self.window, "isActiveWindow", return_value=True), \
                patch.object(keyboard, "_foreground", return_value=int(self.window.winId())) as fg, \
                patch.object(keyboard, "_pressed", side_effect=lambda vk: -32768 if vk in down else 1):
            self.window.poll()
            down.add(ord("R"))
            self.window.poll()
            self.assertEqual(self.c.state, State.LOCKED)
            down = {ord("S"), ord("D"), ord("L")}
            self.window.poll()
            self.assertEqual(self.window.console.keyboard.keys, set("SDL"))
            self.assertLess(self.c.target.vx, 0)
            self.assertLess(self.c.target.vy, 0)
            self.assertLess(self.c.target.yaw, 0)
            fg.return_value = 0
            self.window.poll()
            self.assertEqual(self.c.state, State.LOCKED)
            self.assertEqual(self.c.client.velocity, ZERO)

    def test_physical_arrows_and_one_hand_turns_on_each_page(self):
        w = self.window
        w.halt("清除模拟时钟下的运动")
        down = set()
        with patch.object(w, "foreground", return_value=True), \
                patch.object(w.keyboard, "_pressed", side_effect=lambda vk: -32768 if vk in down else 0):
            for index in (0, 1, 2):
                w.navigate(index)
                w.poll()
                for vk, key in ((0x26, "W"), (0x28, "S"), (0x25, "A"), (0x27, "D"),
                                (ord("Q"), "J"), (ord("E"), "L")):
                    down.add(vk)
                    w.poll()
                    self.assertEqual(self.c.target, self.c.speeds.command({key}), (index, key))
                    self.assertEqual(w.console.keyboard.keys, {key})
                    down.clear()
                    w.poll()
                    self.assertEqual(self.c.client.velocity, ZERO)
                down.update((ord("W"), ord("Q"), ord("J")))
                w.poll()
                self.assertEqual(self.c.target, self.c.speeds.command({"W", "J"}))
                down.remove(ord("Q"))
                w.poll()
                self.assertEqual(self.c.target, self.c.speeds.command({"W", "J"}))
                down.add(ord("E"))
                w.poll()
                self.assertEqual(self.c.target, self.c.speeds.command({"W"}))
                down.clear()
                w.poll()
                self.assertEqual(self.c.client.velocity, ZERO)

    def test_speed_dialog(self):
        dialog = SpeedDialog(self.window, self.c.profiles)
        self.assertEqual(len(dialog.fields), 12)
        dialog.fields[1, "forward"].setValue(.08)
        dialog.fields[1, "reverse"].setValue(.5)
        dialog.fields[2, "lateral"].setValue(.14)
        dialog.fields[3, "turn"].setValue(.54)
        low, medium, high = dialog.profiles()
        self.assertEqual(low.forward, .08)
        self.assertEqual(low.reverse, .50)
        self.assertEqual(medium.lateral, .14)
        self.assertEqual(high.turn, .54)
        dialog.fields[3, "lateral"].setValue(.09)
        dialog.accept()
        self.assertTrue(dialog.result())
        self.assertEqual(dialog.profiles()[2].lateral, .09)
        dialog.reset()
        self.assertEqual(dialog.profiles(), DEFAULT_PROFILES)

    def test_hotkeys_and_buttons(self):
        w = self.window
        QTest.keyClick(w, Qt.Key_3)
        self.assertEqual(self.c.gear, 3)
        self.assertTrue(w.console.gears[3].isEnabled())
        w.step(.05, {"W"})
        self.assertEqual(self.c.target.vx, DEFAULT_PROFILES[2].forward)
        w.step(.06, set())
        QTest.keyClick(w, Qt.Key_2)
        self.assertTrue(w.console.gears[2].isChecked())
        self.assertFalse(w.console.gears[1].isChecked())
        w.step(.08, {"W"})
        self.assertEqual(self.c.target.vx, DEFAULT_PROFILES[1].forward)
        w.step(.10, set())
        w.console.gears[3].click()
        self.assertEqual(self.c.gear, 3)
        w.step(.12, {"L"})
        self.assertEqual(self.c.target.yaw, -DEFAULT_PROFILES[2].turn)
        w.step(.14, set())
        QTest.keyClick(w, Qt.Key_1)
        self.assertEqual(self.c.gear, 1)
        QTest.keyClick(w, Qt.Key_3, Qt.ControlModifier)
        self.assertEqual(self.c.gear, 1)
        w.navigate(w.pages.indexOf(w.history))
        self.assertIn("1 档", w.console.state.text())
        QTest.keyClick(w, Qt.Key_2)
        self.assertEqual(self.c.gear, 2)
        w.navigate(0)
        QTest.keyClick(w, Qt.Key_3)
        w.navigate(1)
        self.assertIn("3 档", w.console.state.text())
        QTest.keyClick(w, Qt.Key_1)
        self.assertEqual(self.c.gear, 1)

    def test_apply_persists_only_profiles(self):
        def edit(dialog):
            dialog.fields[2, "forward"].setValue(1.72)
            dialog.accept()
            return dialog.result()

        with patch.object(SpeedDialog, "exec", edit):
            self.window.configure()
        self.assertEqual(self.c.state, State.LOCKED)
        self.assertEqual(self.c.client.velocity, ZERO)
        self.assertTrue(self.c.select_gear(2))
        self.assertEqual(self.c.speeds.forward, 1.72)
        self.assertEqual(self.window.console.velocity.scales[0], 1.72)
        self.window.link.click()
        with patch("ui.main_window.WebRTCClient", return_value=MockClient()):
            self.window.link.click()
        self.assertEqual(self.window.controller.gear, 1)
        self.assertEqual(self.window.controller.profiles[1].forward, 1.72)
        restored = MainWindow(profile_path=self.path, log_directory=self.logs)
        self.addCleanup(restored.close)
        self.assertEqual(restored.controller.profiles, self.c.profiles)
        self.assertEqual(restored.controller.gear, 1)
        self.assertEqual(restored.controller.state, State.OFFLINE)

    def test_corrupted_settings_fall_back_to_defaults(self):
        self.path.write_text('[{"forward": 99}]', encoding="utf-8")
        restored = MainWindow(profile_path=self.path, log_directory=self.logs)
        self.addCleanup(restored.close)
        self.assertEqual(restored.controller.profiles, DEFAULT_PROFILES)
