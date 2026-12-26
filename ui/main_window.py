from time import monotonic
from pathlib import Path

from PySide6.QtCore import QEvent, Qt, QTimer, QSize, QStandardPaths, QByteArray
from PySide6.QtGui import QPainter, QPixmap
from PySide6.QtWidgets import (
    QMainWindow, QStackedWidget, QComboBox, QHBoxLayout, QVBoxLayout, QApplication,
    QMessageBox, QLineEdit,
)
from PySide6.QtSvg import QSvgRenderer

from communication.webrtc_client import WebRTCClient, LinkError, hotspot_ip
from control.keyboard import WindowsKeyboard
from control.motion import DIRECTIONS
from control.profiles import load_profiles, save_profiles
from control.safety import Controller, State, PERIOD_MS
from station_log import LOG_DIRECTORY, StationLog
from .battery import BatteryBadge
from .log_page import LogPage
from .theme import apply_light_theme
from .line_follow import LinePage
from .line_trial import TrialControls
from .graphics import MINT, GRAY, WHITE, AMBER, RED, BLUE, icon
from .panels import (
    badge, button, label, panel, picture, ControlPage, SpeedDialog,
)

PAGES = [("dashboard", "控制台"), ("route", "视觉循迹"), ("log", "日志")]
DEFAULT_ROBOT_IP = "192.168.137.18"
HINTS = {
    State.OFFLINE: "选择连接方式后点击连接。",
    State.CONNECTING: "正在连接 Go2，等待模式及速度反馈…",
    State.LOCKED: "方向键或 WASD 平移，Q / E 或 J / L 转向。松开即停，空格或 Esc 急停。",
    State.STARTING: "接管成功后自动起步，点击急停可取消。",
    State.MOVING: "按住移动，松开停车。1 / 2 / 3 可直接换档，空格或 Esc 急停。",
    State.FAULT: "请检查设备后点击重新连接。",
}


class MainWindow(QMainWindow):
    def __init__(self, keyboard=None, profile_path=None, *, log_directory=LOG_DIRECTORY):
        super().__init__()
        apply_light_theme(QApplication.instance())
        self.setWindowTitle("Go2 运动控制台")
        self.setWindowIcon(icon("dog", MINT, 40))
        self.setMinimumSize(900, 620)
        self.resize(1264, 790)
        self.keyboard = keyboard or WindowsKeyboard()
        self.setFocusPolicy(Qt.StrongFocus)
        self.controller = Controller(WebRTCClient(ip=DEFAULT_ROBOT_IP), self.log)
        self.last_state = None
        self.gear_status = None
        self.last_keys = set()
        self.retiring = None
        self.reconnect_pending = False
        self.closing = False
        self.pages = QStackedWidget()
        self.console = ControlPage()
        self.line_page = LinePage()
        self.trials = TrialControls(self)
        local = QStandardPaths.writableLocation(QStandardPaths.GenericDataLocation)
        self.profile_path = profile_path or Path(local) / "Go2Station" / "speeds.json"
        self.journal = StationLog(log_directory)
        self.history = LogPage(self.journal)
        QApplication.instance().aboutToQuit.connect(self.journal.close)
        try:
            self.controller.profiles = load_profiles(self.profile_path)
        except FileNotFoundError:
            pass
        except (ValueError, OSError):
            self.log("WARN", "速度配置不可用，已恢复默认三档参数")
        self.pages.addWidget(self.console)
        self.pages.addWidget(self.line_page)
        self.pages.addWidget(self.history)
        for gear, item in self.console.gears.items():
            item.clicked.connect(lambda checked=False, level=gear: self.shift(level))
        self.console.settings.clicked.connect(self.configure)
        root, stack = panel("", pad=0, gap=0)
        self.setCentralWidget(root)
        self.top_bar = self.header()
        stack.addWidget(self.top_bar)
        body = QHBoxLayout()
        body.setSpacing(0)
        stack.addLayout(body, 1)
        self.navigation = self.sidebar()
        body.addWidget(self.navigation)
        self.expanded_panel = None
        self.console.video.fullscreen_requested.connect(self.toggle_fullscreen)
        self.console.map_slot.fullscreen_requested.connect(
            lambda: self.toggle_fullscreen(self.console.map_slot))
        content, layout = panel("content", pad=0, gap=9)
        layout.setContentsMargins(16, 11, 16, 11)
        body.addWidget(content, 1)
        heading_block = QVBoxLayout()
        heading_block.setContentsMargins(0, 0, 0, 0)
        heading_block.setSpacing(5)
        line = QHBoxLayout()
        line.setSpacing(10)
        self.title = label("控制台", "title")
        line.addWidget(self.title)
        line.addWidget(self.console.state, alignment=Qt.AlignVCenter)
        line.addStretch(1)
        self.stop_button = button(" 急停", "stop", "stop", WHITE)
        self.stop_button.setMinimumWidth(112)
        self.stop_button.setToolTip("立即请求停车并取消启动。断网时请使用原配遥控器接管。")
        self.stop_button.pressed.connect(lambda: self.halt("点击急停"))
        line.addWidget(self.stop_button)
        heading_block.addLayout(line)
        self.context_icon = picture("status", MINT, 17)
        self.context_icon.setObjectName("contextIcon")
        context_row = QHBoxLayout()
        context_row.setSpacing(7)
        context_row.addWidget(self.context_icon, alignment=Qt.AlignTop)
        self.console.hint.setObjectName("context")
        self.console.hint.setWordWrap(True)
        self.console.hint.setMinimumHeight(25)
        context_row.addWidget(self.console.hint, 1)
        heading_block.addLayout(context_row)
        layout.addLayout(heading_block)
        layout.addWidget(self.pages, 1)
        self.line_page.scroll.setFocusPolicy(Qt.NoFocus)
        self.line_page.trapezoid.setFocusPolicy(Qt.NoFocus)
        self.history.follow.setFocusPolicy(Qt.NoFocus)
        self.input_controls = (
            self.robot_ip, self.history.search, self.history.session, self.history.level,
            self.history.table, self.line_page.scenario, self.line_page.tolerance, self.line_page.roi_top,
        )
        for control in self.input_controls:
            control.installEventFilter(self)
        self.history.search.returnPressed.connect(self.setFocus)
        self.navigate(0)
        self.log("INFO", "控制台就绪，默认使用电脑热点，等待手动连接")
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.timeout.connect(self.poll)
        self.timer.start(PERIOD_MS)
        QApplication.instance().applicationStateChanged.connect(self.app_state_changed)

    def header(self):
        top, row = panel("top", True, 0)
        row.setContentsMargins(20, 0, 20, 0)
        top.setFixedHeight(52)
        row.addWidget(picture("dog", MINT, 32))
        row.addWidget(label("GO2", "brand"))
        row.addWidget(label("运动控制台", "heading"))
        self.mode = label("")
        badge(self.mode, "实机模式", AMBER)
        row.addWidget(self.mode, alignment=Qt.AlignVCenter)
        row.addStretch()
        self.battery = BatteryBadge()
        row.addWidget(self.battery, alignment=Qt.AlignVCenter)
        self.avoid_state = label("")
        row.addWidget(self.avoid_state, alignment=Qt.AlignVCenter)
        self.avoid_button = button("")
        self.avoid_button.clicked.connect(self.toggle_avoidance)
        row.addWidget(self.avoid_button)
        return top

    def sidebar(self):
        side, col = panel("sidebar", pad=12, gap=10)
        side.setFixedWidth(170)
        col.addWidget(label("导航", "sectionLabel"))
        self.nav = []
        for i, (_, title) in enumerate(PAGES):
            item = button("   " + title, "nav")
            item.setCheckable(True)
            item.setIconSize(QSize(21, 21))
            item.clicked.connect(lambda checked=False, index=i: self.navigate(index))
            self.nav.append(item)
            col.addWidget(item)
        col.addStretch()
        device = self.robot_art = label("", "robotArt")
        renderer = QSvgRenderer(str(Path(__file__).with_name("robot.svg")))
        canvas = QPixmap(340, 192)
        canvas.fill(Qt.transparent)
        painter = QPainter(canvas)
        renderer.render(painter)
        painter.end()
        canvas.setDevicePixelRatio(2)
        device.setPixmap(canvas)
        device.setFixedSize(170, 96)
        col.addWidget(device, alignment=Qt.AlignHCenter)
        col.addWidget(label("GO2 EDU", "deviceTitle"), alignment=Qt.AlignHCenter)
        self.device_caption = label("四足机器人控制站", "deviceCaption")
        col.addWidget(self.device_caption, alignment=Qt.AlignHCenter)
        col.addSpacing(8)
        col.addWidget(label("设备连接", "sectionLabel"))
        self.connection = label("")
        col.addWidget(self.connection)
        self.source = QComboBox()
        self.source.addItem("实机 · 电脑热点", "sta")
        self.source.addItem("实机 · Go2 热点", "ap")
        self.source.setFocusPolicy(Qt.NoFocus)
        self.source.setToolTip("断开连接后可切换电脑热点或 Go2 热点")
        self.source.currentIndexChanged.connect(self.select_source)
        col.addWidget(self.source)
        self.robot_ip = QLineEdit()
        self.robot_ip.setText(DEFAULT_ROBOT_IP)
        self.robot_ip.setPlaceholderText("Go2 的 IPv4 地址")
        self.robot_ip.setToolTip("查看 Windows 设置 → 网络和 Internet → 移动热点 → 已连接的设备，填写 Go2 的 IPv4 地址")
        self.robot_ip.setMaxLength(32)
        col.addWidget(self.robot_ip)
        self.link = button("", "primary")
        self.link.clicked.connect(self.toggle_connection)
        col.addWidget(self.link)
        self.reconnect = button("重新连接", symbol="reconnect")
        self.reconnect.setToolTip("先停车，等待旧连接退出后，使用当前连接方式和地址重新连接一次。")
        self.reconnect.clicked.connect(self.request_reconnect)
        col.addWidget(self.reconnect)
        col.addWidget(label(" 断开后可切换连接方式", "small"))
        return side

    def select_source(self):
        computer_hotspot = self.source.currentData() == "sta"
        self.robot_ip.setVisible(computer_hotspot)
        if (self.controller.state == State.OFFLINE
                and self.pages.currentWidget() is self.console):
            self.console.hint.setText("请核对电脑热点分配给 Go2 的 IPv4 地址，再点击连接。"
                                      if computer_hotspot else "请先连接 Go2 自带的 Wi-Fi，再点击连接。")

    def navigate(self, index):
        if index != 0 and self.expanded_panel:
            self.toggle_fullscreen()
        if self.pages.currentIndex() != index:
            # Manual driving uses the same live key state on all three pages.
            self.trials.stop("切换页面")
            if self.pages.currentWidget() is self.line_page:
                self.line_page.clear()
        self.pages.setCurrentIndex(index)
        self.setFocus()
        if pause := self.input_pause(monotonic()):
            self.controller.lock(pause)
        self.title.setText(PAGES[index][1])
        for i, widget in enumerate(self.nav):
            widget.setChecked(i == index)
            widget.setIcon(icon(PAGES[i][0], MINT if i == index else GRAY, 21))
        self.last_state = None
        self.render_state(monotonic(), self.last_keys)

    def toggle_fullscreen(self, requested=None):
        video, radar = self.console.video, self.console.map_slot
        panel = self.expanded_panel or requested or video
        entering = self.expanded_panel is None
        if entering:
            frame = video.surface.frame if panel is video else radar.frame
            if frame is None or self.pages.currentIndex() != 0:
                return
            self._previous_state = self.windowState()
        self.expanded_panel = panel if entering else None
        panel.set_expanded(entering)
        other = radar if panel is video else video
        for widget in (self.navigation, self.top_bar, other, self.console.side):
            widget.setVisible(not entering)
        self.setWindowState(Qt.WindowFullScreen if entering else self._previous_state)

    def toggle_avoidance(self):
        c = self.controller
        if c.state != State.LOCKED or c.authorized or not c.client.real:
            return
        if c.manual_control:
            self.halt("归还手动控制权")
            return
        guard = c.client.avoidance
        action = "查询" if guard.enabled is None else ("关闭" if guard.enabled else "开启")
        if action == "关闭":
            answer = QMessageBox.warning(
                self, "关闭原生避障",
                "这会关闭机器狗端的原生避障，其他操作方式也可能受影响。"
                "关闭后上位机将禁止键盘运动。确定关闭吗？",
                QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel)
            if answer != QMessageBox.Yes:
                return
        if (c is not self.controller or c.state != State.LOCKED or c.authorized
                or not guard.request(action)):
            self.log("WARN", "避障请求未发送，请松开运动键并等待停稳")
        self.render_state(monotonic(), set())

    def configure(self):
        self.halt("打开速度设置")
        dialog = SpeedDialog(self, self.controller.profiles, self.controller.gear)
        if dialog.exec():
            profiles = dialog.profiles()
            try:
                save_profiles(self.profile_path, profiles)
            except OSError:
                QMessageBox.warning(self, "保存失败", "无法写入速度配置，保留原参数。")
            else:
                self.controller.profiles = profiles
                self.log("INFO", "三档速度参数已保存")
                self.update_gears()
        dialog.deleteLater()

    def shift(self, gear):
        if not self.input_pause(monotonic()) and self.trials.trial is None:
            self.controller.select_gear(gear)
        self.update_gears()

    def update_gears(self):
        c = self.controller
        enabled = c.can_shift
        status = (enabled, c.gear, c.profiles)
        if self.gear_status is None or self.gear_status[2] != c.profiles:
            self.console.velocity.set_profiles(c.profiles)
        for gear, item in self.console.gears.items():
            item.setChecked(gear == c.gear)
            if status == self.gear_status:
                continue
            item.setEnabled(enabled)
            speed = c.profiles[gear - 1]
            item.setToolTip(f"前进 {speed.forward:.2f}，后退 {speed.reverse:.2f}，横移 "
                            f"{speed.lateral:.2f} m/s，转向 {speed.turn:.2f} rad/s")
        self.gear_status = status

    def request_reconnect(self):
        if (self.closing or self.retiring or self.reconnect_pending
                or self.controller.state in (State.OFFLINE, State.CONNECTING)):
            return
        self.log("INFO", "请求重新连接，先停止并关闭当前会话")
        self.reconnect_pending = True
        self.disconnect_current()

    def disconnect_current(self):
        self.trials.stop("断开连接")
        client = self.controller.client
        self.controller.disconnect()
        if client.real and client.thread is not None:
            self.retiring = client
        self.last_state = None
        self.render_state(monotonic(), set())

    def toggle_connection(self):
        if self.reconnect_pending:
            self.reconnect_pending = False
            self.log("INFO", "已取消重新连接")
            self.last_state = None
            self.render_state(monotonic(), set())
            return
        if self.retiring:
            return
        if self.controller.state != State.OFFLINE:
            self.disconnect_current()
            return
        self.connect_current()

    def connect_current(self):
        if self.pages.currentWidget() is self.console:
            self.select_source()
        source = self.source.currentData()
        if source == "sta":
            try:
                ip = hotspot_ip(self.robot_ip.text())
            except LinkError as error:
                self.console.hint.setText(str(error))
                self.robot_ip.setFocus()
                self.log("WARN", str(error))
                return
            self.robot_ip.setText(ip)
            self.robot_ip.clearFocus()
            self.log("INFO", f"电脑热点 · Go2 地址 {ip}")
            client = WebRTCClient(ip=ip, log=self.journal.append)
        elif source == "ap":
            self.log("INFO", "Go2 热点 · Go2 地址 192.168.12.1")
            client = WebRTCClient(log=self.journal.append)
        else:
            return
        self.controller = Controller(client, self.log, self.controller.profiles)
        self.controller.connect(monotonic())
        self.last_state = None
        self.render_state(monotonic(), set())

    def log(self, level, text):
        self.journal.append(level, text)

    def halt(self, reason):
        self.trials.stop(reason)
        self.controller.lock(reason)
        if self.pages.currentWidget() is self.line_page and self.line_page.replay_source is not None:
            self.line_page.stop_rehearsal(reason)
        self.render_state(monotonic(), set())

    def app_state_changed(self, state):
        if state != Qt.ApplicationActive:
            self.halt("应用失焦")

    def changeEvent(self, event):
        super().changeEvent(event)
        if not hasattr(self, "timer"):
            return
        if (event.type() == QEvent.ActivationChange and not self.isActiveWindow()
                or event.type() == QEvent.WindowStateChange and self.isMinimized()):
            self.halt("窗口失焦或最小化")

    def eventFilter(self, obj, event):
        if obj not in getattr(self, "input_controls", ()):
            return super().eventFilter(obj, event)
        if event.type() == QEvent.FocusIn:
            self.trials.stop("正在操作页面控件")
            self.controller.lock("正在操作页面控件")
        elif (event.type() == QEvent.MouseButtonRelease and event.button() == Qt.LeftButton
              and obj in (self.line_page.roi_top, self.line_page.tolerance)):
            self.setFocus(Qt.MouseFocusReason)
        elif event.type() == QEvent.KeyPress and event.key() == Qt.Key_Escape:
            self.halt("按下停止键")
            self.setFocus()
            return True
        return super().eventFilter(obj, event)

    def input_pause(self, now):
        if self.stop_button.isDown():
            return "正在停车，请松开停止按钮和运动键。"
        if QApplication.activeModalWidget() or QApplication.activePopupWidget():
            return "对话框或菜单打开期间暂停驾驶。"
        if self.focusWidget() in self.input_controls:
            return "正在操作页面控件，已暂停驾驶。按 Esc 退出后可重新按方向键。"
        p = self.line_page
        if self.pages.currentWidget() is p and (
                p.replay_source is not None or p.preview_source is not None or p.video_path is not None):
            return "离线预演或本地视频期间暂停驾驶。结束预演并取消本地视频后可手动驾驶。"
        return ""

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Space, Qt.Key_Escape):
            self.halt("按下停止键")
            if event.key() == Qt.Key_Escape and self.expanded_panel:
                self.toggle_fullscreen()
            event.accept()
        elif event.key() in (Qt.Key_1, Qt.Key_2, Qt.Key_3):
            if not event.isAutoRepeat() and event.modifiers() in (Qt.NoModifier, Qt.KeypadModifier):
                self.shift(event.key() - Qt.Key_0)
            event.accept()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event):
        self.reconnect_pending = False
        if self.controller.state != State.OFFLINE:
            self.disconnect_current()
        if self.retiring:
            self.closing = True
            event.ignore()
            return
        self.timer.stop()
        self.log("INFO", "控制台退出")
        self.journal.close()
        self.line_page.stop_rehearsal("关闭窗口")
        if getattr(self.line_page, "preview_source", None) is not None:
            self.line_page.preview_source.close()
            self.line_page.preview_source = None
        self.line_page.tracker.close()
        super().closeEvent(event)

    def poll(self):
        if self.retiring and not self.retiring.thread.is_alive():
            error = self.retiring.error
            self.retiring = None
            self.last_state = None
            if error:
                self.log("ERROR", error)
                if any(msg in error for msg in ("停车未确认", "断开连接未确认", "控制权归还未确认")):
                    if self.reconnect_pending:
                        self.reconnect_pending = False
                        self.log("WARN", "旧会话未安全结束，已取消重新连接")
                    QMessageBox.critical(self, "请检查设备", error)
            if self.closing:
                self.close()
                return
        if self.reconnect_pending and not self.retiring and not self.closing:
            self.reconnect_pending = False
            self.log("INFO", "旧会话已结束，正在重新连接")
            self.connect_current()
        focused = self.foreground()
        keys = self.keyboard.read() if focused else set()
        self.step(monotonic(), keys, focused)

    def foreground(self):
        return (not self.isMinimized() and self.isActiveWindow()
                and self.keyboard.foreground(int(self.winId())))

    def step(self, now, keys, focused=True):
        pause = self.input_pause(now)
        if pause:
            keys, focused = set(), False
        if self.trials.trial is not None:
            if self.pages.currentWidget() is not self.line_page:
                self.trials.stop("离开视觉循迹")
            else:
                self.line_page.refresh(getattr(self.controller.client, "video", None))
                now = monotonic()
                self.trials.tick(now, keys, focused)
        else:
            self.controller.tick(now, keys, focused, pause=pause)
        self.render_state(now, keys)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        compact = self.height() < 700 or self.width() < 1010
        if hasattr(self, "robot_art"):
            self.robot_art.setVisible(not compact)
            self.device_caption.setText("控制中心")
            self.device_caption.setVisible(not compact)
        if hasattr(self, "avoid_button"):
            narrow = self.width() < 1080
            self.mode.setVisible(not narrow)
        if hasattr(self, "controller") and hasattr(self, "timer"):
            self.last_state = None
            self.render_state(monotonic(), set())
            self.avoid_state.setTextInteractionFlags(Qt.NoTextInteraction if narrow
                                                     else Qt.TextSelectableByMouse)

    def render_state(self, now, keys):
        c, page = self.controller, self.console
        online = c.state in (State.LOCKED, State.STARTING, State.MOVING) and c.client.connected
        self.battery.refresh(getattr(c.client, "battery", None), now, online)
        preview = self.pages.currentWidget() is self.line_page
        stream = getattr(c.client, "video", None) if online else None
        page.video.refresh(stream)
        if preview:
            line = self.line_page
            live = bool(c.client.real and stream and stream.available and stream.enabled
                        and line.replay_source is None and line.preview_source is None
                        and not line.video_path)
            if self.trials.trial and not live:
                self.trials.stop("实机视频已关闭")
            line.set_live_mode(live)
            if not self.trials.trial:
                line.refresh(stream)
            self.trials.render(now, keys)
        page.map_slot.refresh(getattr(c.client, "lidar", None) if online else None)
        if self.expanded_panel and not online:
            self.toggle_fullscreen()
        guard = c.client.avoidance if online and c.client.real else None
        action = guard.action if guard else ""
        enabled = guard.enabled if guard else None
        ready = bool(guard and guard.ready)
        returning = bool(guard and guard.claimed and not guard.wanted)
        pause = self.input_pause(now)
        held = bool(keys & DIRECTIONS)
        idle = c.state == State.LOCKED and not c.authorized and not c.client.stopping
        retained = c.manual_control and idle and ready
        editable = bool(guard and idle and not held and not action and not returning
                        and (retained or c.client.ready_to_arm()))
        finishing = self.trials.trial is not None and self.trials.trial.finish is not None
        status = (c.state, c.gear, c.client.stopping, c.client.error, c.authorized,
                  c.client.feedback_missing, c.client.stop_warning,
                  action, enabled, ready, returning, editable, c.manual_ready, held, pause,
                  retained, bool(self.trials.trial), finishing)
        if status != self.last_state:
            self.last_state = status
            offline = c.state == State.OFFLINE
            fault = c.state == State.FAULT
            color = {State.LOCKED: AMBER, State.FAULT: RED, State.OFFLINE: GRAY,
                     State.CONNECTING: BLUE, State.STARTING: BLUE}.get(c.state, MINT)
            state_label = c.state.value
            if c.state == State.LOCKED:
                if c.client.stopping:
                    state_label = "停车中"
                elif c.authorized:
                    state_label, color = "接管中", BLUE
                elif c.manual_ready and not pause and (not guard or enabled and not action and not returning):
                    state_label, color = "手动就绪", MINT
            if self.trials.trial and c.state == State.MOVING:
                state_label = "里程收尾中" if finishing else "循迹实走中"
            if online:
                state_label += f"  ·  {c.gear} 档"
            badge(page.state, "●  " + state_label, color)
            state_text = ("未连接" if not guard else "归还控制权中" if returning else
                          action + "中" if action else "已接管" if ready else
                          "开启" if enabled else "关闭" if enabled is False else "未知")
            narrow = self.width() < 1080
            compact_state = ("未连接" if not guard else "归还中" if returning else
                             "操作中" if action else "已接管" if ready else
                             "已开" if enabled else "已关" if enabled is False else "未知")
            badge(self.avoid_state, ("避障 · " + compact_state if narrow else
                                     "原生避障 · " + state_text),
                  GRAY if not guard else MINT if ready or enabled and not action else AMBER)
            if retained:
                self.avoid_button.setText("归还" if narrow else "归还控制权")
            else:
                self.avoid_button.setText(
                    ("查询" if enabled is None else "关闭" if enabled else "开启") if narrow else
                    ("重新查询" if enabled is None else "关闭避障" if enabled else "开启避障"))
            self.avoid_button.setEnabled(editable)
            self.avoid_button.setToolTip(
                "归还手动控制权，下一次按运动键时重新接管。" if retained else
                f"原生避障状态为{state_text}。仅在未接管且静止满 1 秒时可操作。"
                "切换会修改机器狗端开关。")
            hint = HINTS[c.state]
            if fault:
                hint = c.client.error or c.fault_reason
                if c.client.real and "停止未确认" in c.fault_reason and "接管" not in hint:
                    hint += "，请用遥控器接管"
            elif self.reconnect_pending:
                hint = "正在关闭旧会话，随后重新连接…"
            elif self.retiring:
                hint = "正在关闭实机连接，请等待…"
            elif c.client.stop_warning:
                hint = c.client.stop_warning
            elif c.client.feedback_missing:
                hint = "速度反馈中断，已暂停驾驶并等待恢复。请确认实机停稳。"
            elif c.client.stopping:
                hint = ("正在确认停车。停稳后按当前仍按住的方向移动。" if c.manual_control
                        else "已请求停车，等待实机反馈")
            elif preview and offline:
                hint = "离线预演无需连接 Go2，结果不会发送运动指令。"
            elif finishing:
                hint = "白线终点已确认，正在按速度反馈低速直行。点击急停或按空格、Esc 停车。"
            elif self.trials.trial and c.state == State.MOVING:
                hint = "正在自动循迹。点击急停或按空格、Esc 停车。断网时请立即用原配遥控器接管。"
            elif online and pause:
                hint = pause
            elif c.state == State.LOCKED:
                if c.authorized:
                    hint = "正在接管避障控制，可随时换方向，松开取消。"
                elif returning:
                    hint = "正在归还避障控制权…"
                elif action:
                    hint = f"正在{action}原生避障，请等待…"
                elif guard and enabled is None:
                    hint = "避障未知，禁止运动。请重新查询。"
                elif guard and not enabled:
                    hint = "请先在右上角开启原生避障。"
                elif not c.manual_ready:
                    hint = "请松开所有运动键，再按方向键驾驶。"
                elif retained:
                    hint = "按方向键继续移动，1 / 2 / 3 换档。空格或 Esc 停车并归还控制权。"
            page.hint.setText(hint)
            editable_link = offline and not self.retiring and not self.reconnect_pending
            if editable_link:
                self.select_source()
            warning = fault or c.client.stop_warning or c.client.feedback_missing
            page.hint.setStyleSheet(f"color: {RED if warning else GRAY};")
            self.link.setEnabled(self.reconnect_pending or not self.retiring)
            self.link.setText("取消重连" if self.reconnect_pending else "连接" if offline else
                              "取消连接" if c.state == State.CONNECTING else "断开连接")
            self.reconnect.setEnabled((online or fault) and not self.retiring and not self.closing)
            self.source.setEnabled(editable_link)
            self.robot_ip.setEnabled(editable_link)
            message = "正在重连" if self.reconnect_pending else "未连接" if offline else "连接中" if c.state == State.CONNECTING else (
                "连接异常" if fault else c.client.name + "已连接")
            if online and c.client.feedback_missing:
                message = "等待速度反馈"
            self.connection.setText(" ●  " + message)
            self.connection.setStyleSheet(f"color: {GRAY if offline else RED if warning else MINT};")
        if keys != self.last_keys:
            self.last_keys = keys.copy()
            page.keyboard.display(keys)
            for key, widget in page.shortcuts.items():
                widget.setProperty("pressed", key in keys)
                widget.style().unpolish(widget)
                widget.style().polish(widget)
        self.update_gears()
        page.velocity.display(c.target, c.measured, online and not c.client.feedback_missing)
        page.rate.setText(f"{len(c.sent):2d} Hz")
        elapsed = now - c.started if c.started is not None else 0
        limit = c.following.config.duration if c.following else None
        if c.follow_started is not None:
            elapsed = now - c.follow_started
        page.duration.setText(f"{elapsed:.1f} s" if limit is None else f"{elapsed:.1f} / {limit:.1f} s")
