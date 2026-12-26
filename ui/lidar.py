"""Plan view for pre-projected LiDAR points. Painting never touches the transport."""
from math import cos, pi
from time import monotonic

from PySide6.QtCore import Qt, QPointF, QRectF, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPolygonF, QTransform
from PySide6.QtWidgets import QWidget

from .graphics import font, icon, CANVAS, MINT, GRAY, INK, PLACEHOLDER

COLORS = ("#21834f", "#a76b00", "#c13f4b")


class RadarView(QWidget):
    double_clicked = Signal()

    def __init__(self):
        super().__init__()
        self.setMinimumSize(310, 145)
        self.scan = None
        self.layers = []
        self.message = "等待点云"
        self.symbol = icon("radar", PLACEHOLDER, 42)
        self.timer = QTimer(self)
        self.timer.setInterval(66)
        self.timer.timeout.connect(self.update)

    def display(self, scan, message="暂无有效点云"):
        self.scan = scan
        self.message = message
        self.layers = []
        if scan is not None and len(scan.xy):
            self.layers = [QPolygonF([QPointF(-left, -forward) for forward, left in layer])
                           for layer in scan.layers()]
        self.animate(bool(self.layers))
        self.update()

    def animate(self, enabled):
        if enabled and self.layers:
            if not self.timer.isActive():
                self.timer.start()
        else:
            self.timer.stop()
        self.update()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.double_clicked.emit()

    def paintEvent(self, event):
        p = QPainter(self)
        try:
            self._draw(p)
        finally:
            p.end()

    def _draw(self, p):
        w, h = self.width(), self.height()
        clip = QPainterPath()
        clip.addRoundedRect(0, -12, w, h+12, 12, 12)
        p.setClipPath(clip)
        p.fillRect(self.rect(), QColor("#f7f9fc" if self.layers else CANVAS))
        if not self.layers:
            self.symbol.paint(p, w//2-21, h//2-40, 42, 42)
            p.setFont(font(14))
            p.setPen(QColor(GRAY))
            p.drawText(QRectF(0, h/2+10, w, 28), Qt.AlignCenter, self.message)
            return
        local = self.scan.pose is not None
        large = w >= 740 and h >= 380
        info = 196 if large else (137 if w >= 450 else 105)
        width = w - info
        cx, cy = width/2, h/2
        scale = min((width-18)/8.1, (h-14)/6.7)
        p.save()
        p.setClipRect(QRectF(0, 0, width, h), Qt.IntersectClip)
        p.translate(cx, cy)
        for k in range(1, int(max(cx, cy)*2/scale)+1):
            p.setPen(QColor("#e7edf3" if k % 2 == 0 else "#f0f3f7"))
            for d in (k*scale/2, -k*scale/2):
                p.drawLine(QPointF(d, -cy), QPointF(d, cy))
                p.drawLine(QPointF(-cx, d), QPointF(cx, d))
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(QPen(QColor("#aebac9"), 1, Qt.DashLine))
        p.drawLine(QPointF(-cx, 0), QPointF(cx, 0))
        p.drawLine(QPointF(0, -cy), QPointF(0, cy))
        p.setFont(font(13 if large else 11, False, "Segoe UI"))
        for r in ((1, 2, 3) if local else ()):
            p.setPen(QPen(QColor("#b8c4d1"), 1))
            p.drawEllipse(QPointF(), scale*r, scale*r)
            p.setPen(QColor(GRAY))
            p.drawText(QRectF(5, scale*r-15, 44, 15), Qt.AlignLeft, f"{r} m")
        p.setPen(QColor("#5f7189"))
        p.setFont(font(13 if large else 11, True))
        p.drawText(QRectF(-23, -cy+4, 46, 18), Qt.AlignCenter, "前" if local else "+X")
        p.drawText(QRectF(-cx+3, -20, 32, 18), Qt.AlignCenter, "左" if local else "+Y")
        if local:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(34, 144, 163, 28))
            p.drawPie(QRectF(-scale, -scale, scale*2, scale*2), 60*16, 60*16)
            size = max(6, min(scale*.22, 16))
            p.setBrush(QColor("#168ba2"))
            p.setPen(QPen(QColor("#ffffff"), 1))
            p.drawPolygon(QPolygonF([QPointF(0, -size*1.35), QPointF(size, size),
                                     QPointF(0, size*.54), QPointF(-size, size)]))
        tone = .77 + .23*cos(2*pi*monotonic()) if self.timer.isActive() else 1.
        transform = QTransform.fromScale(scale, scale)
        if not local:
            # Keep raw cloud visible after driving away from the odometry origin.
            bounds = self.layers[0].boundingRect()
            if (max(abs(bounds.left()), abs(bounds.right())) * scale > cx - 6
                    or max(abs(bounds.top()), abs(bounds.bottom())) * scale > cy - 6):
                transform.translate(-bounds.center().x(), -bounds.center().y())
        dot = min(max(2.1, scale*.034), 6)
        for layer, color in zip(self.layers, COLORS if local else (MINT,)):
            if layer.isEmpty():
                continue
            points = transform.map(layer)
            pen = QPen(QColor(color), dot, Qt.SolidLine, Qt.RoundCap)
            p.setOpacity(.12*tone)
            pen.setWidthF(dot*2.35)
            p.setPen(pen)
            p.drawPoints(points)
            p.setOpacity(tone)
            pen.setWidthF(dot)
            p.setPen(pen)
            p.drawPoints(points)
        p.restore()
        p.fillRect(width, 0, info, h, QColor("#ffffff"))
        p.fillRect(width, 0, 1, h, QColor("#dbe3ec"))
        margin = 20 if large else 12
        x = width + margin
        def write(y, text, size=12, color=GRAY, bold=False, dx=0):
            p.setFont(font(size + (2 if large else 0), bold))
            p.setPen(QColor(color))
            p.drawText(QRectF(x+dx, y-15, info-margin-dx, 30),
                       Qt.AlignLeft | Qt.AlignVCenter, text)
        gap = min(h/(11 if large and local else 9), 40)
        top = h/2 - gap*(4.5 if large and local else 3.5)
        write(top, "原始点数")
        write(top+gap, f"{self.scan.total:,}", 17, INK, True)
        if local and not large:
            write(top+gap*2, f"最近 {self.scan.nearest:.2f} m", 12, MINT)
        else:
            write(top+gap*2, f"显示 {len(self.scan.xy):,} 点")
        p.fillRect(x, int(top+gap*2.85), info-2*margin, 1, QColor("#e2e8ef"))
        if local:
            write(top+gap*3.75, "距示例中心" if self.property("example") else "距机身中心")
            p.setRenderHint(QPainter.Antialiasing)
            for i, (color, text) in enumerate(zip(reversed(COLORS), ("< 0.5 m", "0.5–1.5 m", "≥ 1.5 m"))):
                y = top + gap*(4.8 + i*1.06)
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(color))
                p.drawEllipse(QPointF(x+4, y), 3.5, 3.5)
                write(y, text, 12, INK, dx=15)
            if large:
                p.fillRect(x, int(top+gap*7.8), info-2*margin, 1, QColor("#e2e8ef"))
                write(top+gap*8.9, f"最近点  {self.scan.nearest:.2f} m", 13, INK, True)
        else:
            write(top+gap*3.9, "坐标系")
            write(top+gap*5, "未确认" if self.message == "坐标未确认" else "odom", 15, MINT, True)
            write(top+gap*6.8, "无同步位姿")
