"""Read-only Go2 charge indicator for the shared header."""
from PySide6.QtCore import Qt, QRectF
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QLabel

from communication.battery import STALE_AFTER
from .graphics import AMBER, GRAY, MINT, RED


class BatteryBadge(QLabel):
    def __init__(self):
        super().__init__()
        self.setFixedSize(128, 28)
        self.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self._state = None
        self.refresh(None, 0., False)

    def refresh(self, reading, now, online):
        level = None
        if not online:
            text, tip = "电量 —", "Go2 未连接"
        elif reading is None:
            text, tip = "电量 —", "等待 Go2 上报电池电量"
        elif now - reading[0] > STALE_AFTER:
            text, tip = "电量已过期", f"超过 {STALE_AFTER:g} 秒未收到有效电量"
        else:
            level = reading[1]
            text, tip = f"电量 {level}%", f"Go2 电池剩余电量 {level}%"
        if self._state == (level, tip):
            return
        self._state = level, tip
        self._color = GRAY if level is None else RED if level <= 10 else AMBER if level <= 20 else MINT
        soft = {MINT: "#e2f2ee", RED: "#fdebed", AMBER: "#fbf1dc", GRAY: "#edf1f5"}[self._color]
        self.setText(text)
        self.setToolTip(tip)
        self.setAccessibleName(tip)
        self.setStyleSheet(f"background: {soft}; color: {self._color}; padding-left: 40px;"
                           "border-radius: 6px; font-weight: bold; font-size: 13px;")

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        color = QColor(self._color)
        painter.setPen(QPen(color, 1.5))
        painter.drawRoundedRect(QRectF(10, 8, 20, 12), 2.5, 2.5)
        painter.setPen(Qt.NoPen)
        painter.setBrush(color)
        painter.drawRoundedRect(QRectF(31.5, 11, 2, 6), 1, 1)
        level = self._state[0]
        if level:
            painter.drawRoundedRect(QRectF(12, 10, max(1., level * .16), 8), 1, 1)
        painter.end()
