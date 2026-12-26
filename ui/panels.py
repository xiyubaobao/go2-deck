from sys import float_info
from time import monotonic

from PySide6.QtCore import Qt, QSize, Signal
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QVBoxLayout, QLabel, QPushButton, QDialog,
    QDialogButtonBox, QDoubleSpinBox, QGridLayout, QSizePolicy, QWidget,
)

from control.motion import AXES, DEFAULT_PROFILES, GEAR_NAMES, Speeds
from control.profiles import validate
from .graphics import AMBER, GRAY, MINT, RED, icon, KeyboardView, VelocityView
from .video import VideoPanel
from .lidar import RadarView
from communication.lidar_stream import STALE_AFTER


def label(text, style=""):
    widget = QLabel(text)
    widget.setObjectName(style)
    return widget


def button(text, style="", symbol=None, color=GRAY):
    widget = QPushButton(text)
    widget.setObjectName(style)
    widget.setFocusPolicy(Qt.NoFocus)
    widget.setCursor(Qt.PointingHandCursor)
    if symbol:
        widget.setIcon(icon(symbol, color))
        widget.setIconSize(QSize(18, 18))
    return widget


def picture(name, color=MINT, size=20):
    widget = label("")
    widget.setPixmap(icon(name, color, size).pixmap(QSize(size, size)))
    return widget


def panel(name="card", horizontal=False, pad=20, gap=12):
    widget = QFrame()
    widget.setObjectName(name)
    layout = QHBoxLayout(widget) if horizontal else QVBoxLayout(widget)
    layout.setContentsMargins(pad, pad, pad, pad)
    layout.setSpacing(gap)
    return widget, layout


def heading(symbol, title):
    row = QHBoxLayout()
    row.setSpacing(9)
    row.addWidget(picture(symbol))
    row.addWidget(label(title, "heading"))
    row.addStretch()
    return row


def divider():
    widget = QFrame()
    widget.setObjectName("line")
    widget.setFixedHeight(1)
    return widget


def badge(widget, text, color):
    widget.setText(text)
    soft = {MINT: "#e2f2ee", RED: "#fdebed", AMBER: "#fbf1dc",
            GRAY: "#edf1f5"}.get(color, "#eaf0f8")
    widget.setStyleSheet(f"background: {soft}; color: {color}; padding: 4px 10px;"
                         "border-radius: 6px; font-weight: bold; font-size: 13px;")


class RadarPanel(QFrame):
    fullscreen_requested = Signal()

    def __init__(self):
        super().__init__()
        self.setObjectName("card")
        self.stream = self.frame = None
        self.expanded = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(1, 0, 1, 1)
        layout.setSpacing(0)
        head = heading("radar", "地图与雷达")
        head.setContentsMargins(14, 8, 12, 8)
        head.setSpacing(6)
        self.rate = label("", "small")
        self.toggle = button("开启雷达")
        self.toggle.setToolTip("仅控制上位机雷达预览，关闭预览不会关闭机载雷达或避障。")
        self.toggle.clicked.connect(self.toggle_lidar)
        self.expand = button("", "link", "expand")
        self.expand.clicked.connect(lambda: self.fullscreen_requested.emit())
        for widget in (self.rate, self.toggle, self.expand):
            head.addWidget(widget)
        layout.addLayout(head)
        self.view = RadarView()
        self.view.double_clicked.connect(self.fullscreen_requested.emit)
        layout.addWidget(self.view, 1)
        self.set_expanded(False)
        self.refresh(None)

    def toggle_lidar(self):
        if self.stream and self.stream.available:
            self.stream.request(not self.stream.enabled)

    def set_expanded(self, expanded):
        self.expanded = expanded
        self.expand.setIcon(icon("shrink" if expanded else "expand", GRAY, 19))
        self.expand.setToolTip("退出全屏" if expanded else "全屏显示")
        self.expand.setEnabled(expanded or self.frame is not None)

    def refresh(self, stream):
        self.stream = stream
        available = bool(stream and stream.available)
        enabled = bool(available and stream.enabled)
        frame = stream.frame if enabled else None
        message = stream.message if stream else "连接 Go2 后可开启激光雷达"
        if frame and monotonic() - frame.received > STALE_AFTER:
            frame = None
            message = "雷达断流，等待恢复"
        self.toggle.setEnabled(available)
        self.toggle.setText("关闭预览" if enabled else "开启雷达")
        self.expand.setEnabled(self.expanded or frame is not None)
        if frame is self.frame and self.view.message == message:
            return
        self.frame = frame
        self.rate.setText(f"{frame.hz} Hz" if frame else "")
        self.rate.setToolTip("最近一秒接收的点云帧数")
        self.view.display(frame.scan if frame else None, message)
        self.view.setToolTip(f"{frame.timing} · 双击切换全屏" if frame else message)


class ControlPage(QWidget):
    def __init__(self):
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(16)
        media = QVBoxLayout()
        media.setSpacing(14)
        layout.addLayout(media, 55)
        self.video = VideoPanel()
        self.map_slot = RadarPanel()
        media.addWidget(self.video, 1)
        media.addWidget(self.map_slot, 1)
        self.side = QWidget()
        side = QVBoxLayout(self.side)
        side.setContentsMargins(0, 0, 0, 0)
        side.setSpacing(14)
        layout.addWidget(self.side, 45)

        controls, col = panel(pad=16, gap=10)
        side.addWidget(controls, 4)
        head = heading("control", "键盘控制")
        head.addWidget(label("方向键也可平移，J / L 也可转向", "small"))
        col.addLayout(head)
        self.keyboard = KeyboardView()
        col.addWidget(self.keyboard, 1)
        shortcuts = QHBoxLayout()
        shortcuts.setSpacing(6)
        self.shortcuts = {}
        for key, text, action in [("SPACE", "Space", "停止运动"), ("ESC", "Esc", "停止 / 退出全屏")]:
            shortcuts.addStretch()
            cap = label(text, "shortcut")
            self.shortcuts[key] = cap
            shortcuts.addWidget(cap)
            shortcuts.addWidget(label(action, "muted"))
        shortcuts.addStretch()
        col.addLayout(shortcuts)

        monitor, col = panel(pad=16, gap=8)
        side.addWidget(monitor, 6)
        head = heading("wave", "运动监测")
        self.settings = button(" 速度设置", "link", "settings")
        head.addWidget(self.settings)
        col.addLayout(head)
        options = QHBoxLayout()
        options.addWidget(label("速度档位"))
        options.addStretch()
        self.gears = {}
        for gear, name in enumerate(GEAR_NAMES, start=1):
            speed = button(f"{gear}  {name}", "gear")
            speed.setCheckable(True)
            self.gears[gear] = speed
            options.addWidget(speed)
        col.addLayout(options)
        self.velocity = VelocityView()
        col.addWidget(self.velocity, 1)
        col.addWidget(divider())
        row = QHBoxLayout()
        self.rate = label("", "metric")
        self.duration = label("", "metric")
        row.addWidget(label("指令频率", "muted"))
        row.addWidget(self.rate)
        row.addStretch()
        row.addWidget(label("连续运动", "muted"))
        row.addWidget(self.duration)
        col.addLayout(row)

        self.state = label("")
        self.hint = label("", "muted")
        self.hint.setWordWrap(True)


class SpeedDialog(QDialog):
    def __init__(self, parent, profiles, current=1):
        super().__init__(parent)
        self.setWindowTitle("运动速度设置")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(14)
        layout.addWidget(label("三档速度", "heading"))
        layout.addWidget(label("手动驾驶和循迹实走共用档位。启动和重连时默认选择 1 档。", "muted"))
        grid = QGridLayout()
        grid.setSpacing(12)
        layout.addLayout(grid)
        self.fields = {}
        for row, name in enumerate(("前进  m/s", "后退  m/s", "横移  m/s", "转向  rad/s"), 1):
            grid.addWidget(label(name), row, 0)
        for profile in profiles:
            gear = profile.gear
            title = label(f"{gear}  {GEAR_NAMES[gear - 1]}")
            if gear == current:
                title.setStyleSheet(f"color: {MINT}; font-weight: bold;")
            grid.addWidget(title, 0, gear, alignment=Qt.AlignCenter)
            for i, axis in enumerate(AXES):
                box = QDoubleSpinBox()
                box.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
                box.setMinimumWidth(110)
                box.setAlignment(Qt.AlignCenter)
                box.setRange(.01, float_info.max)
                box.setToolTip("输入正数，步长 0.01。请按设备能力和场地设置。")
                box.setSingleStep(.01)
                box.setValue(getattr(profile, axis))
                self.fields[gear, axis] = box
                grid.addWidget(box, i + 1, gear)

        self.note = label("循迹使用所选档位的前进和转向参数，启动前请核对设置。", "muted")
        layout.addWidget(self.note)
        actions = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        actions.addButton("恢复默认", QDialogButtonBox.ResetRole).clicked.connect(self.reset)
        actions.button(QDialogButtonBox.Ok).setText("保存")
        actions.button(QDialogButtonBox.Ok).setObjectName("primary")
        actions.button(QDialogButtonBox.Cancel).setText("取消")
        actions.accepted.connect(self.accept)
        actions.rejected.connect(self.reject)
        layout.addWidget(actions)

    def reset(self):
        for profile in DEFAULT_PROFILES:
            for axis in AXES:
                self.fields[profile.gear, axis].setValue(getattr(profile, axis))
        self.note.setStyleSheet("")
        self.note.setText("已恢复默认参数，点击保存后生效。")

    def profiles(self):
        return validate(tuple(Speeds(*(self.fields[gear, axis].value() for axis in AXES), gear=gear)
                              for gear in (1, 2, 3)))

    def accept(self):
        try:
            self.profiles()
        except ValueError as exc:
            self.note.setStyleSheet(f"color: {RED};")
            self.note.setText(str(exc))
            return
        super().accept()
