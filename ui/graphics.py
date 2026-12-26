from PySide6.QtCore import Qt, QRectF, QByteArray, QPointF
from PySide6.QtGui import QIcon, QPixmap, QPainter, QColor, QPen, QFont
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QWidget

from control.motion import AXES, DEFAULT_PROFILES, ZERO

MINT = "#177a69"
GRAY = "#55677e"
WHITE = "#f8fafc"
AMBER = "#986000"
RED = "#c33e49"
BLUE = "#2b64b1"
INK = "#1b2738"
CANVAS = "#f1f6fb"
PLACEHOLDER = "#58748e"

PATHS = {
    "reconnect": "M20 5v6h-6 M20 11a8 8 0 1 0-2 6.4",
    "expand": "M4 9V4h5 M15 4h5v5 M20 15v5h-5 M9 20H4v-5",
    "shrink": "M9 4v5H4 M15 4v5h5 M15 20v-5h5 M9 20v-5H4",
    "dashboard": "M3 3h7v10H3z M14 3h7v6h-7z M3 17h7v4H3z M14 13h7v8h-7z",
    "dog": "M2 7h15l2 -3 4 4 -2 3 -4 -1 -2 4H6L3 10z M6 13l-3 3 2 5 M9 14l-2 2 2 4 M14 14l3 2 -1 5 M16 12l5 4 -1 4",
    "control": "M3 5h18v14H3z M6 9h.2m3.7 0h.2m3.7 0h.2m3.7 0h.2M6 12h.2m3.7 0h.2m3.7 0h.2m3.7 0h.2M8 15h8",
    "video": "M3 6h12v12H3z M15 10l6 -3v10l-6 -3",
    "radar": "M21 12a9 9 0 1 1-9-9 M17 12a5 5 0 1 1-5-5 M12 12l8-8",
    "map": "M3 6l6 -3 6 3 6-3v15l-6 3 -6 -3 -6 3z M9 3v15 M15 6v15",
    "route": "M6 8a2.5 2.5 0 1 1 0-5 2.5 2.5 0 0 1 0 5 M18 21a2.5 2.5 0 1 1 0-5 2.5 2.5 0 0 1 0 5 M9 5.5h8a3.25 3.25 0 1 1 0 6.5H7a3.25 3.25 0 1 0 0 6.5h8",
    "action": "M13 2L4 14h7l-1 8 10-13h-8z",
    "settings": "M3 6h4m4 0h10 M3 12h10m4 0h4 M3 18h4m4 0h10 M7 4h4v4H7z M13 10h4v4h-4z M7 16h4v4H7z",
    "wave": "M2 12h5l3-9 4 18 3-9h5",
    "log": "M4 5l7 7-7 7 M12 19h8",
    "stop": "M6 6h12v12H6z",
    "trash": "M3 6h18 M9 6V3h6v3 M6 6l1 15h10l1-15 M10 10v7m4-7v7",
    "play": "M8 5.6v12.8a1 1 0 0 0 1.5.87l10-6.4a1 1 0 0 0 0-1.74l-10-6.4A1 1 0 0 0 8 5.6z",
    "folder": "M3.5 7a2 2 0 0 1 2-2h4l2.2 2.2h6.8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-13a2 2 0 0 1-2-2z M3.8 10h16.4",
    "status": "M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18z M12 11v5 M12 8h.01",
    "lock": "M5 10h14v11H5z M8 10V7a4 4 0 0 1 8 0v3 M12 14v3",
    "chip": "M5 5h14v14H5z M9 9h6v6H9z M9 2v3m6-3v3 M9 19v3m6-3v3 M2 9h3m-3 6h3 M19 9h3m-3 6h3",
    "W": "M12 20V4m-7 7 7-7 7 7",
    "S": "M12 4v16m-7-7 7 7 7-7",
    "A": "M20 12H4m7-7 -7 7 7 7",
    "D": "M4 12h16m-7-7 7 7-7 7",
    "J": "M4 4v6h6 M4 10a8 8 0 1 1 2 9",
    "L": "M20 4v6h-6 M20 10a8 8 0 1 0-2 9",
}


def icon(name, color=GRAY, size=20):
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><path d="{PATHS[name]}" stroke="{color}" stroke-width="1.8" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>'
    pix = QPixmap(2 * size, 2 * size)
    pix.fill(Qt.transparent)
    painter = QPainter(pix)
    QSvgRenderer(QByteArray(svg.encode())).render(painter)
    painter.end()
    pix.setDevicePixelRatio(2)
    return QIcon(pix)


def font(size, bold=False, family="Microsoft YaHei UI"):
    result = QFont(family)
    result.setPixelSize(size)
    result.setBold(bold)
    return result


class KeyboardView(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(324, 108)
        self.keys = set()
        self.icons = {(k, on): icon(k, "#155f52" if on else MINT, 18)
                      for k in "JWLASD" for on in (True, False)}

    def display(self, keys):
        if keys != self.keys:
            self.keys = keys.copy()
            self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        kw = (self.width() - 20) // 3
        kh = (self.height() - 16) // 2
        for i, (key, cap, title) in enumerate(zip("JWLASD", "QWEASD", ["左转", "前进", "右转", "左移", "后退", "右移"])):
            on = key in self.keys
            x, y = 1 + (i % 3) * (kw + 9), 1 + (i // 3) * (kh + 11) + (2 if on else 0)
            rect = QRectF(x, y, kw, kh)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#76b6a7" if on else "#d7e0e9"))
            p.drawRoundedRect(rect.translated(0, 2 if on else 3), 8, 8)
            p.setBrush(QColor("#c1eee2" if on else "#f7f9fc"))
            p.setPen(QColor("#389582" if on else "#cbd5e0"))
            p.drawRoundedRect(rect, 8, 8)
            p.setPen(QColor("#145d51" if on else "#314158"))
            p.setFont(font(23, True, "Segoe UI"))
            p.drawText(rect.adjusted(11, 0, 0, 0), Qt.AlignLeft | Qt.AlignVCenter, cap)
            p.setFont(font(13))
            p.setPen(QColor("#235f53" if on else GRAY))
            p.drawText(rect, Qt.AlignCenter, title)
            self.icons[key, on].paint(p, x + kw - 28, y + kh // 2 - 9, 18, 18)
        p.end()


class VelocityView(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(312, 96)
        self.data = (ZERO, ZERO, False)
        self.set_profiles(DEFAULT_PROFILES)

    def set_profiles(self, profiles):
        self.scales = tuple(max(getattr(profile, axis) for profile in profiles) for axis in AXES)
        self.update()

    def display(self, target, measured, valid):
        data = (target, measured, valid)
        if data != self.data:
            self.data = data
            self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        target, measured, valid = self.data
        w, h = self.width(), (self.height() - 24) / 3

        def write(x, y, width, text, color=GRAY, right=False):
            p.setPen(QColor(color))
            alignment = Qt.AlignRight if right else Qt.AlignLeft
            p.drawText(QRectF(x, y, width, 24), alignment | Qt.AlignVCenter, text)

        p.setFont(font(12))
        write(0, 0, 84, "运动方向")
        write(w-213, 0, 64, "目标速度", MINT, True)
        write(w-130, 0, 64, "实机反馈", BLUE, True)
        forward, reverse, lateral, turn = self.scales
        for i, (label, axis, maximum, unit) in enumerate([
            ("前后", "vx", forward if target.vx >= 0 else reverse, "m/s"),
            ("横移", "vy", lateral, "m/s"), ("转向", "yaw", turn, "rad/s")
        ]):
            y = 12 + (i + .5) * h
            value, actual = getattr(target, axis), getattr(measured, axis)
            p.setFont(font(14, True))
            write(0, y, 35, label, INK)
            p.setFont(font(14, False, "Consolas"))
            write(39, y, 40, axis.upper())
            p.setFont(font(17, True, "Consolas"))
            write(w-213, y, 64, f"{value:.2f}", MINT, True)
            write(w-130, y, 64, f"{actual:.2f}" if valid else "--", BLUE, True)
            p.setFont(font(13, False, "Segoe UI"))
            write(w-52, y, 52, unit, GRAY, True)
            bar = w - 290
            mid = 74 + bar / 2
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#e2e8f0"))
            p.drawRoundedRect(QRectF(74, y+10, bar, 4), 2, 2)
            p.setBrush(QColor(MINT))
            fraction = max(-1., min(1., value / maximum))
            p.drawRoundedRect(QRectF(mid, y+10, bar * fraction / 2, 4).normalized(), 2, 2)
            p.setPen(QPen(QColor(GRAY), 2))
            p.drawLine(QPointF(mid, y+7), QPointF(mid, y+17))
        p.end()
