from time import monotonic

from PySide6.QtCore import Qt, QRect, QSize, Signal
from PySide6.QtGui import QImage, QPainter, QColor, QPainterPath
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from communication.video import STALE_AFTER
from .graphics import CANVAS, GRAY, INK, MINT, PLACEHOLDER, font, icon


def draw_stale(p, rect, age_ms):
    """Make a held image visibly different from live video, including fullscreen."""
    p.save()
    p.fillRect(rect, QColor(12, 22, 36, 82))
    p.setRenderHint(QPainter.Antialiasing)
    p.setFont(font(14, True))
    age = f"{age_ms} ms" if age_ms < 1000 else f"{age_ms / 1000:.1f} 秒"
    text = f"画面已过期  ·  {age}"
    if p.fontMetrics().horizontalAdvance(text) + 32 > rect.width():
        text = "画面已过期"
    box = QRect(0, 0, p.fontMetrics().horizontalAdvance(text) + 24, 32)
    box.moveCenter(rect.center())
    p.setPen(Qt.NoPen)
    p.setBrush(QColor("#8a390c"))
    p.drawRoundedRect(box, 7, 7)
    p.setPen(Qt.white)
    p.drawText(box, Qt.AlignCenter, text)
    p.restore()


class CameraSurface(QWidget):
    double_clicked = Signal()

    def __init__(self):
        super().__init__()
        self.setMinimumSize(250, 116)
        self.frame = None
        self.stale_age_ms = None
        self.image = QImage()
        self.message = ""
        self.camera = icon("video", PLACEHOLDER, 42)

    def display(self, frame, message):
        if frame is self.frame and message == self.message:
            return
        self.frame = frame
        self.message = message
        self.image = (QImage(frame.pixels, frame.width, frame.height, frame.stride, QImage.Format_RGB888)
                      if frame is not None else QImage())
        self.update()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.double_clicked.emit()
            event.accept()

    def image_rect(self):
        size = self.image.size().scaled(self.size(), Qt.KeepAspectRatio)
        dest = QRect(0, 0, size.width(), size.height())
        dest.moveCenter(self.rect().center())
        return dest

    def paintEvent(self, event):
        p = QPainter(self)
        mask = QPainterPath()
        mask.addRoundedRect(0, -12, self.width(), self.height() + 12, 12, 12)
        p.setClipPath(mask)
        p.fillRect(self.rect(), QColor(CANVAS))
        mid = self.rect().center()
        if self.image.isNull():
            self.camera.paint(p, mid.x() - 21, mid.y() - 40, 42, 42)
            p.setFont(font(14))
            p.setPen(QColor(GRAY))
            p.drawText(QRect(0, mid.y() + 10, self.width(), 28), Qt.AlignCenter, self.message)
        else:
            dest = self.image_rect()
            p.drawImage(dest, self.image)
            if self.stale_age_ms is None:
                self.draw_overlay(p, dest)
            else:
                self.draw_expired(p, dest)
        p.end()

    def draw_expired(self, p, dest):
        draw_stale(p, dest, self.stale_age_ms)

    def draw_overlay(self, p, dest):
        stats = f"{self.frame.width} × {self.frame.height}  ·  {self.frame.fps} fps"
        p.setFont(font(13, True, "Segoe UI"))
        width = p.fontMetrics().horizontalAdvance(stats) + 32
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(255, 255, 255, 230))
        p.drawRoundedRect(10, 10, width, 26, 6, 6)
        p.setBrush(QColor(MINT))
        p.drawEllipse(19, 20, 6, 6)
        p.setPen(QColor(INK))
        p.drawText(QRect(31, 10, width - 21, 26), Qt.AlignLeft | Qt.AlignVCenter, stats)


class VideoPanel(QFrame):
    fullscreen_requested = Signal()

    def __init__(self):
        super().__init__()
        self.setObjectName("card")
        self.stream = None
        self._status = None
        self.expanded = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(1, 0, 1, 1)
        layout.setSpacing(0)
        head = QHBoxLayout()
        head.setContentsMargins(14, 8, 12, 8)
        head.setSpacing(7)
        symbol = QLabel()
        symbol.setPixmap(icon("video", MINT, 20).pixmap(QSize(20, 20)))
        head.addWidget(symbol)
        title = QLabel("前视视频")
        title.setObjectName("heading")
        head.addWidget(title)
        head.addStretch()
        self.toggle = QPushButton()
        self.toggle.clicked.connect(self.toggle_video)
        self.expand = QPushButton()
        self.expand.setObjectName("link")
        self.expand.setIconSize(QSize(19, 19))
        self.expand.clicked.connect(lambda: self.fullscreen_requested.emit())
        for action in (self.toggle, self.expand):
            action.setFocusPolicy(Qt.NoFocus)
            action.setCursor(Qt.PointingHandCursor)
            head.addWidget(action)
        layout.addLayout(head)
        self.surface = CameraSurface()
        self.surface.double_clicked.connect(self.fullscreen_requested.emit)
        self.surface.setToolTip("双击切换全屏")
        layout.addWidget(self.surface, 1)
        self.set_expanded(False)
        self.refresh(None)

    def set_expanded(self, expanded):
        self.expanded = expanded
        self.expand.setIcon(icon("shrink" if expanded else "expand", GRAY, 19))
        self.expand.setToolTip("退出全屏" if expanded else "全屏显示")
        self.expand.setEnabled(expanded or self.surface.frame is not None)

    def toggle_video(self):
        if self.stream and self.stream.available:
            self.stream.request(not self.stream.enabled)

    def refresh(self, stream):
        self.stream = stream
        available = bool(stream and stream.available)
        enabled = bool(available and stream.enabled)
        frame = stream.frame if enabled else None
        message = stream.message if stream else "连接 Go2 后可开启前置摄像头"
        age = monotonic() - frame.received if frame else 0.
        stale_age = int(age * 10) * 100 if age > STALE_AFTER else None
        if stale_age is not None:
            message = "画面已过期，等待恢复"
        self.surface.display(frame, message)
        if stale_age != self.surface.stale_age_ms:
            self.surface.stale_age_ms = stale_age
            self.surface.update()
        status = (available, enabled, frame is not None, message)
        if self._status == status:
            return
        self._status = status
        self.toggle.setEnabled(available)
        self.toggle.setText("关闭视频" if enabled else "开启视频")
        self.expand.setEnabled(self.expanded or frame is not None)
