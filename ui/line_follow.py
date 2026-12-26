"""Visual line inspection. Receives only a video stream, never a motion client."""
from collections import deque
from dataclasses import replace
from math import isfinite
from pathlib import Path
from time import monotonic

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QBoxLayout, QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QLayout, QScrollArea, QSizePolicy, QSlider,
    QVBoxLayout, QWidget,
)

from communication.video import STALE_AFTER
from control.line_follow import (
    LineTracker, MAX_FRAME_AGE, LineConfig, is_white, line_velocity, lookahead_point,
    rgb_array, roi_bounds,
)
from control.rehearsal import Rehearsal
from control.replay_sources import SyntheticReplay, VideoReplay
from control.track_lines import near_stop_y
from .graphics import AMBER, BLUE, GRAY, MINT, PLACEHOLDER, RED, WHITE, font, icon
from .panels import badge, button, divider, heading, label, panel
from .video import CameraSurface


def _white_guidance(result, config):
    """An explanatory preview only; never publish this estimate as a target."""
    if result is None or not result.valid or result.track is None or not is_white(config.color):
        return None
    try:
        point = lookahead_point(result)
        if (point is None or len(point) != 2
                or not all(isfinite(v) and 0 <= v <= 1 for v in point)):
            return None
        yaw = line_velocity(result, config, limit_offset=True).yaw
        if not isfinite(yaw):
            return None
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None
    fit = {"straight": "直线", "curve": "曲线", "corner": "折角"}.get(
        getattr(result.track, "fit_kind", ""), "白线")
    direction = "左转" if yaw > .015 else "右转" if yaw < -.015 else "直行"
    edge = " · 识别区已扩展" if getattr(result.track, "edge_exit", False) else ""
    return point, yaw, f"{fit} · {direction}{edge} · 预计转向 {yaw:+.2f} rad/s"


class SampleSurface(CameraSurface):
    sampled = Signal(tuple)
    target_changed = Signal()

    def __init__(self):
        super().__init__()
        self.result = None
        self._target = None
        self.turn_limit = .6
        self.config = LineConfig()
        self.live = False
        self.fresh = False
        self.frozen_replay = False
        self.sample_context = None
        self.setCursor(Qt.CrossCursor)

    @property
    def target(self):
        return self._target

    @target.setter
    def target(self, value):
        if self._target != value:
            self._target = value
            self.target_changed.emit()

    @property
    def sample_enabled(self):
        return (self.frame is not None and self.stale_age_ms is None
                and not self.frozen_replay and (not self.live or self.fresh))

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton or not self.sample_enabled:
            return
        if self.live and not 0 <= monotonic() - self.frame.received <= MAX_FRAME_AGE:
            return
        dest = self.image_rect()
        pos = event.position().toPoint()
        if not dest.contains(pos):
            return
        # Map through the painted image rectangle, not the letterboxed widget.
        x = (pos.x() - dest.left()) * self.frame.width // dest.width()
        y = (pos.y() - dest.top()) * self.frame.height // dest.height()
        patch = rgb_array(self.frame)[max(0, y-2):y+3, max(0, x-2):x+3]
        # Keep the original colour-only signal. Its receiver can bind this click
        # to the exact displayed image, even if the transport publishes meanwhile.
        self.sample_context = (self.frame, (x / max(1, self.frame.width - 1),
                                           y / max(1, self.frame.height - 1)))
        try:
            self.sampled.emit(tuple(map(int, np.median(patch, axis=(0, 1)))))
        finally:
            self.sample_context = None

    def draw_expired(self, p, dest):
        # Warn promptly without flashing a full-frame shade during brief gaps.
        if self.stale_age_ms >= STALE_AFTER * 1000:
            super().draw_expired(p, dest)
            return
        box = QRectF(dest.left() + 8, dest.top() + 8, 148, 26)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#8a390c"))
        p.drawRoundedRect(box, 6, 6)
        p.setFont(font(13, True))
        p.setPen(Qt.white)
        p.drawText(box, Qt.AlignCenter, f"原图已过期 · {self.stale_age_ms} ms")

    def draw_overlay(self, p, dest):
        p.setRenderHint(QPainter.Antialiasing)
        x, y, w, h = dest.left(), dest.top(), dest.width(), dest.height()
        top, bottom = y + self.config.roi_top * h, y + .94 * h
        p.setPen(QPen(QColor(255, 255, 255, 190), 1.2, Qt.DashLine))
        p.drawLine(QPointF(x + w/2, top), QPointF(x + w/2, bottom))
        p.setPen(QPen(QColor(MINT), 1.2))
        near = roi_bounds(self.config, .94)
        far = roi_bounds(self.config, self.config.roi_top)
        path = QPainterPath()
        path.moveTo(x + w * far[0], top)
        path.lineTo(x + w * far[1], top)
        path.lineTo(x + w * near[1], bottom)
        path.lineTo(x + w * near[0], bottom)
        path.closeSubpath()
        p.drawPath(path)
        if not self.live:
            self.draw_result(p, dest)
        elif (self.result is not None and self.frame is not None
              and self.result.received == self.frame.received):
            # A live camera can advance before detection; only mark its exact frame.
            self.draw_endpoint(p, dest)

    def draw_endpoint(self, p, dest):
        """Mark the observed segment end and the fixed nearest stopping band."""
        result = self.result
        if result is None:
            return
        track = result.track
        endpoint = track.endpoint_y if track else None
        stopped = result.at_endpoint
        if endpoint is None and not stopped:
            return
        x, y, w, h = dest.left(), dest.top(), dest.width(), dest.height()
        bottom = .94
        top = near_stop_y(self.config.roi_top)
        left_far, right_far = roi_bounds(self.config, top)
        left_near, right_near = roi_bounds(self.config, bottom)
        band = QPainterPath()
        band.moveTo(x + left_far*w, y + top*h)
        band.lineTo(x + right_far*w, y + top*h)
        band.lineTo(x + right_near*w, y + bottom*h)
        band.lineTo(x + left_near*w, y + bottom*h)
        band.closeSubpath()
        color = "#ff6771" if stopped else "#ffc445"
        p.setRenderHint(QPainter.Antialiasing)
        p.setBrush(QColor(195, 62, 73, 48) if stopped else QColor(227, 175, 40, 38))
        p.setPen(QPen(QColor(color), 1.4, Qt.DashLine))
        p.drawPath(band)
        p.setFont(font(11, True))

        def label(caption, px, py):
            size = p.fontMetrics().horizontalAdvance(caption) + 12
            rect = QRectF(max(x + 3, min(px, x + w - size - 3)), py, size, 19)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#ffe7e9" if stopped else "#fff4d5"))
            p.drawRoundedRect(rect, 4, 4)
            p.setPen(QColor(RED if stopped else AMBER))
            p.drawText(rect, Qt.AlignCenter, caption)

        label("终点判定区", x + left_far*w, y + top*h - 22)
        if endpoint is None:
            return
        points = result.points or (track.points if track else ())
        center = points[-1][0] if points else .5
        end = QPointF(x + center*(w-1), y + endpoint*(h-1))
        half = min(18., max(8., w * .045))
        p.setPen(QPen(QColor(color), 2.5, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(QPointF(end.x() - half, end.y()), QPointF(end.x() + half, end.y()))
        p.setBrush(QColor("#fff5d7"))
        p.drawEllipse(end, 3.5, 3.5)
        label("线段尽头", end.x() + half + 5, max(y + 3, end.y() - 21))

    def draw_result(self, p, dest):
        """Draw on the matching mask in live mode or the paired replay frame."""
        result = self.result
        if result is None:
            return
        p.setRenderHint(QPainter.Antialiasing)
        x, y, w, h = dest.left(), dest.top(), dest.width(), dest.height()
        if result.failed_band and not result.at_endpoint:
            a, b = result.failed_band
            p.setBrush(QColor(242, 64, 72, 60))
            p.setPen(QPen(QColor(RED), 1.5))
            p.drawRect(QRectF(x+1, y+a*h, w-2, (b-a)*h))
        track = result.track
        endpoint = track.endpoint_y if track else None

        def visible(points):
            return points if endpoint is None else tuple((px, py) for px, py in points
                                                         if endpoint <= py <= .94)

        def curve(points, color, width=2., style=Qt.SolidLine):
            if not points:
                return
            path = QPainterPath()
            for index, (px, py) in enumerate(points):
                point = QPointF(x + px*(w-1), y + py*(h-1))
                (path.moveTo if index == 0 else path.lineTo)(point)
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor(color), width, style, Qt.RoundCap, Qt.RoundJoin))
            p.drawPath(path)

        if track is not None:
            for candidate in track.others:
                curve(visible(candidate), BLUE, 1.6)
            corridor = track.corridor if endpoint is None else tuple(
                limits for limits in track.corridor if endpoint <= limits[1] <= .94)
            if corridor:
                pen = QPen(QColor(MINT), 1.3, Qt.DashLine)
                p.setPen(pen)
                p.setBrush(Qt.NoBrush)
                for side in (0, 2):
                    path = QPainterPath()
                    for index, limits in enumerate(corridor):
                        point = QPointF(x + limits[side]*(w-1), y + limits[1]*(h-1))
                        (path.moveTo if index == 0 else path.lineTo)(point)
                    p.drawPath(path)
        shown = [(index, point) for index, point in enumerate(result.points)
                 if endpoint is None or endpoint <= point[1] <= .94]
        points = [QPointF(x + px*(w-1), y + py*(h-1)) for _, (px, py) in shown]
        p.setPen(QPen(QColor(MINT), 2))
        for near, far in zip(points, points[1:]):
            p.drawLine(near, far)
        if track is not None:
            curve(visible(track.predicted), "#e3af28", 1.7, Qt.DashLine)
        p.setPen(QPen(QColor("#ffffff"), 1.3))
        radius = min(3.8, max(1.8, h * (.94 - self.config.roi_top) / 36)) if track else 3.8
        for (index, _), point in zip(shown, points):
            observed = track is None or (index < len(track.observed) and track.observed[index])
            p.setBrush(QColor(MINT) if observed else QColor("#e3af28"))
            p.drawEllipse(point, radius, radius)
        if result.valid and track is None and self.target is not None and abs(self.target.yaw) > .015:
            # Positive yaw is left. Keep the direction marker inside the ROI.
            marker_y = .88 if endpoint is None else max(.88, (endpoint + .94) / 2)
            arrow_height = 7 if endpoint is None else min(7., max(1., h*(.94-endpoint)/4))
            start = QPointF(x + w / 2, y + marker_y * h)
            end = QPointF(start.x() - self.target.yaw / self.turn_limit * min(56., w * .18), start.y())
            p.setPen(QPen(QColor(BLUE), 4, Qt.SolidLine, Qt.RoundCap))
            p.drawLine(start, end)
            direction = -1 if end.x() < start.x() else 1
            tip = QPainterPath(end)
            tip.lineTo(end.x() - direction * 11, end.y() - arrow_height)
            tip.lineTo(end.x() - direction * 11, end.y() + arrow_height)
            tip.closeSubpath()
            p.setBrush(QColor(BLUE))
            p.drawPath(tip)
        self.draw_endpoint(p, dest)


class MaskSurface(CameraSurface):
    def __init__(self, source):
        super().__init__()
        self.source = source
        self.received = None
        self.held_end = False
        self.guidance = None
        source.target_changed.connect(self.update)
        self.camera = icon("route", PLACEHOLDER, 42)

    def display_mask(self, mask, message):
        if mask is None:
            self.image = QImage()
        else:
            h, w = mask.shape
            self.image = QImage(mask.data, w, h, mask.strides[0], QImage.Format_Grayscale8).copy()
        self.message = message
        self.update()

    def draw_overlay(self, p, dest):
        if self.source.result is not None and self.source.result.received == self.received:
            self.source.draw_result(p, dest)
            if self.stale_age_ms is None and not self.held_end and self.guidance is not None:
                self.draw_guidance(p, dest, self.guidance)
        if self.held_end:
            p.setFont(font(12, True))
            caption = "终点确认帧 · 已冻结"
            rect = QRectF(dest.left() + 8, dest.top() + 8,
                          p.fontMetrics().horizontalAdvance(caption) + 20, 25)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#fff4d5"))
            p.drawRoundedRect(rect, 6, 6)
            p.setPen(QColor(AMBER))
            p.drawText(rect, Qt.AlignCenter, caption)

    def draw_guidance(self, p, dest, guidance):
        """Fit, lookahead and estimated yaw remain visible before a live walk."""
        point, yaw, caption = guidance
        x, y, w, h = dest.left(), dest.top(), dest.width(), dest.height()
        p.setRenderHint(QPainter.Antialiasing)
        p.setFont(font(11, True))
        max_width = max(1, int(w - 16))
        text = p.fontMetrics().elidedText(caption, Qt.ElideRight, max_width - 16)
        width = min(max_width, p.fontMetrics().horizontalAdvance(text) + 16)
        box = QRectF(x + 8, y + 8, width, 24)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(242, 248, 253, 245))
        p.drawRoundedRect(box, 5, 5)
        p.setPen(QColor(BLUE))
        p.drawText(box.adjusted(8, 0, -8, 0), Qt.AlignLeft | Qt.AlignVCenter, text)

        target = QPointF(x + point[0]*(w-1), y + point[1]*(h-1))
        p.setPen(QPen(QColor("#ffffff"), 4))
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(target, 6, 6)
        p.setPen(QPen(QColor(BLUE), 2))
        p.drawEllipse(target, 6, 6)
        p.drawLine(QPointF(target.x() - 10, target.y()), QPointF(target.x() + 10, target.y()))
        p.drawLine(QPointF(target.x(), target.y() - 10), QPointF(target.x(), target.y() + 10))
        p.setFont(font(11, True))
        marker = QRectF(max(x + 3, min(target.x() - 19, x + w - 41)),
                        max(y + 36, target.y() - 33), 38, 18)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(242, 248, 253, 240))
        p.drawRoundedRect(marker, 4, 4)
        p.setPen(QColor(BLUE))
        p.drawText(marker, Qt.AlignCenter, "前瞻")

        # Keep the yaw cue inside the observed near segment at an endpoint.
        endpoint = self.source.result.track.endpoint_y
        marker_y = .88 if endpoint is None else max(.88, (endpoint + .94) / 2)
        start = QPointF(x + w / 2, y + marker_y*h)
        scale = max(.01, self.source.config.turn_limit)
        delta = min(48., w*.17) * max(-1., min(1., yaw / scale))
        end = QPointF(start.x() - delta, start.y())
        p.setPen(QPen(QColor("#ffffff"), 5, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(start, end)
        p.setPen(QPen(QColor(BLUE), 2.5, Qt.SolidLine, Qt.RoundCap))
        if abs(yaw) <= .015:
            distance = min(24., h*.10)
            if endpoint is not None:
                distance = min(distance, max(1., h*(marker_y-endpoint)/2))
            end = QPointF(start.x(), start.y() - distance)
        p.drawLine(start, end)
        direction = -1 if yaw > .015 else 1
        tip = QPainterPath(end)
        if abs(yaw) <= .015:
            tip.lineTo(end.x() - 4, end.y() + 7)
            tip.lineTo(end.x() + 4, end.y() + 7)
        else:
            half_height = 4 if endpoint is None else min(4., max(1., h*(.94-endpoint)/4))
            tip.lineTo(end.x() - direction*7, end.y() - half_height)
            tip.lineTo(end.x() - direction*7, end.y() + half_height)
        tip.closeSubpath()
        p.setBrush(QColor(BLUE))
        p.drawPath(tip)


class SpeedPlot(QWidget):
    """Bounded visual history of rehearsal-only forward speed and yaw."""
    def __init__(self):
        super().__init__()
        self.samples = deque(maxlen=320)
        self.setMinimumHeight(60)
        self.setToolTip("青绿实线为目标前进速度（m/s），蓝色虚线为目标转向（rad/s）。"
                        "两条曲线分别缩放，中线为零；正转向为左转")

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        area = QRectF(self.rect()).adjusted(2, 2, -2, -2)
        p.setFont(font(12))
        for left, color, style, text in (
            (area.left() + 4, MINT, Qt.SolidLine, "前进 m/s"),
            (area.left() + 135, BLUE, Qt.DashLine, "转向 rad/s"),
        ):
            p.setPen(QPen(QColor(color), 2.5, style, Qt.RoundCap))
            p.drawLine(QPointF(left, area.top() + 9), QPointF(left + 23, area.top() + 9))
            p.setPen(QColor(GRAY))
            p.drawText(QPointF(left + 31, area.top() + 13), text)
        plot = area.adjusted(22, 24, -4, -5)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#f5f8fb"))
        p.drawRoundedRect(plot, 5, 5)
        zero = plot.center().y()
        for yy in (plot.top(), plot.bottom()):
            p.setPen(QPen(QColor("#dce5ef"), 1, Qt.DotLine))
            p.drawLine(QPointF(plot.left(), yy), QPointF(plot.right(), yy))
        p.setPen(QPen(QColor("#a3b3c4"), 1.2, Qt.DashLine))
        p.drawLine(QPointF(plot.left(), zero), QPointF(plot.right(), zero))
        p.setPen(QColor(GRAY))
        p.drawText(QPointF(area.left() + 4, zero + 4), "0")
        if len(self.samples) < 2:
            p.drawText(plot, Qt.AlignCenter, "开始预演后显示目标速度曲线")
            p.end()
            return
        values = list(self.samples)
        top_speed = max(.3, max(vx for _, vx, _ in values) * 1.15)
        limit_yaw = max(.3, max(abs(yaw) for _, _, yaw in values) * 1.15)
        p.setBrush(Qt.NoBrush)
        for index, color, limit, style in (
            (1, QColor(MINT), top_speed, Qt.SolidLine),
            (2, QColor(BLUE), limit_yaw, Qt.DashLine),
        ):
            p.setPen(QPen(color, 2.4, style, Qt.RoundCap, Qt.RoundJoin))
            path = QPainterPath()
            for n, item in enumerate(values):
                xx = plot.left() + (plot.width() * n / max(1, len(values) - 1))
                raw = item[index]
                normalized = (raw / limit + 1) / 2
                yy = plot.bottom() - normalized * plot.height()
                (path.moveTo if n == 0 else path.lineTo)(xx, yy)
            p.drawPath(path)
        p.end()


class _ContinuedVideo:
    """Resume an already decoded source at its selected image without seeking."""
    def __init__(self, source, frame, paused_at):
        self.source = source
        self.initial = frame
        self.paused_at = max(frame.received, paused_at)
        self.offset = None
        self.dropout = False

    @property
    def error(self):
        return self.source.error

    @property
    def done(self):
        return self.initial is None and self.source.done

    def frame(self, now):
        if self.offset is None:
            self.offset = now - self.paused_at
        if self.initial is not None:
            frame, self.initial = self.initial, None
        else:
            frame = self.source.frame(now - self.offset)
            self.dropout = self.source.dropout
        if frame is None:
            return None
        # Mirror the decoder's one-microsecond tolerance for PTS rounding.
        stamp = frame.received + self.offset
        return replace(frame, received=now if 0 < stamp - now <= 1e-6 else stamp)

    def close(self):
        self.initial = None
        self.source.close()


class LinePage(QWidget):
    def __init__(self):
        super().__init__()
        self.tracker = LineTracker()
        self.stream = self.generation = None
        self.selected_color = None
        self.anchor = None
        self._white_needs_selection = False
        self._white_loss_reason = ""
        self._video_selection_frame = None
        self._preview_clock = 0.
        self._auto_track_settings = None
        self.live_sample = None
        self.live_mode = False
        self._roi_values = {False: 45, True: 60}
        self.valid_count = 0
        self.replay_source = None
        self.preview_source = None
        self.rehearsal = None
        self.video_path = None
        self._last_result_stamp = None
        self._replay_frame = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.scroll = QScrollArea(self)
        self.scroll.setObjectName("lineScroll")
        self.scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        content = QWidget()
        root = QVBoxLayout(content)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)
        root.setSizeConstraint(QLayout.SizeConstraint.SetMinimumSize)
        outer.addWidget(self.scroll)
        self.scroll.setWidget(content)
        self.source = SampleSurface()
        self.source.sampled.connect(self.sample)
        self.toggle = button("开启视频", symbol="video")
        self.toggle.clicked.connect(self.toggle_video)
        self.mask = MaskSurface(self.source)
        self.status = label("")

        run_panel, run_col = panel(pad=6, gap=6)
        self.run_col = run_col
        root.addWidget(run_panel)
        self.run_row = QBoxLayout(QBoxLayout.LeftToRight)
        self.run_row.setSpacing(8)
        run_col.addLayout(self.run_row)
        self.scenario = QComboBox()
        for title, value in (("合成·连续路线", "course"), ("合成·丢线", "loss"),
                             ("合成·分叉", "fork"), ("合成·断流", "timeout"),
                             ("白线·多候选跟踪", "track"), ("白线·目标丢失", "track_loss"),
                             ("白线·接近断点", "track_end"), ("白线·连续过弯", "track_turns")):
            self.scenario.addItem(title, value)
        self.scenario.setToolTip("选择合成回放场景。画面由程序生成并经过同一循迹识别器")
        self.scenario.setMinimumWidth(144)
        self.scenario.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.scenario.currentIndexChanged.connect(self._use_synthetic)
        self.video_button = button("选择本地视频", symbol="folder")
        self.video_button.clicked.connect(self.choose_video)
        self.play_button = button("开始预演", "primary", "play", WHITE)
        self.play_button.clicked.connect(self.toggle_replay)
        self.replay_status = label("离线预演可使用合成场景或本地视频", "replayStatus")
        self.replay_status.setWordWrap(True)
        self.replay_status.setMinimumWidth(0)
        self.replay_status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.run_row.addWidget(self.scenario, 1)
        self.run_row.addWidget(self.video_button)
        self.run_row.addWidget(self.play_button)
        self.trapezoid = QCheckBox("梯形识别区")
        self.trapezoid.setChecked(True)
        self.trapezoid.setToolTip("中央梯形上宽 30%、下宽 70%。取消勾选可检查画面全宽")
        self.trapezoid.toggled.connect(self.configure)
        self.trapezoid.hide()
        self.run_row.addWidget(self.trapezoid)
        self.run_row.addWidget(self.toggle)
        run_col.addWidget(self.replay_status)

        images = QHBoxLayout()
        images.setSpacing(10)
        root.addLayout(images, 1)
        for symbol, title, surface, caption in (
            ("video", "前视画面", self.source, "点击近处白线选线，点击彩色线取色"),
            ("route", "二值图", self.mask, "绿点目标　蓝线候选　黄色预测 / 尽头　虚线搜索范围"),
        ):
            card, col = panel(pad=12, gap=8)
            card.setMinimumWidth(0)
            images.addWidget(card, 1)
            head = heading(symbol, title)
            if surface is self.mask:
                head.addWidget(self.status, alignment=Qt.AlignVCenter)
            head.addStrut(30)
            col.addLayout(head)
            surface.setMinimumSize(180, 282)
            surface.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
            col.addWidget(surface, 1)
            note = label(caption, "muted")
            note.setWordWrap(True)
            note.setMinimumWidth(0)
            note.setMinimumHeight(24)
            note.setAlignment(Qt.AlignLeft | Qt.AlignTop)
            col.addWidget(note)

        options, col = panel(pad=6, gap=6)
        root.addWidget(options)
        self.parameter_row = QBoxLayout(QBoxLayout.LeftToRight)
        self.parameter_row.setSpacing(16)
        col.addLayout(self.parameter_row)
        row = QHBoxLayout()
        row.setSpacing(7)
        self.parameter_row.addLayout(row)
        row.addWidget(label("标线颜色"))
        self.swatch = label("", "swatch")
        self.swatch.setFixedSize(22, 22)
        row.addWidget(self.swatch)
        self.color = label("待取色", "muted")
        self.color.setMinimumWidth(65)
        row.addWidget(self.color)
        self.tolerance = QSlider(Qt.Horizontal)
        self.roi_top = QSlider(Qt.Horizontal)
        for name, field, low, high, default in (
            ("颜色容差", self.tolerance, 2, 50, self.tracker.config.tolerance),
            ("识别区上沿", self.roi_top, 15, 80, self.tracker.config.roi_top),
        ):
            row = QHBoxLayout()
            row.setSpacing(7)
            self.parameter_row.addLayout(row, 1)
            row.addWidget(label(name))
            field.setObjectName("lineRange")
            field.setRange(low, high)
            field.setValue(round(100 * default))
            field.setMinimumSize(66, 28)
            field.setMaximumWidth(185)
            field.setAccessibleName(name)
            value = label(f"{field.value()}%")
            value.setMinimumWidth(37)
            field.valueChanged.connect(lambda n, out=value: out.setText(f"{n}%"))
            field.valueChanged.connect(self.configure)
            row.addWidget(field, 3)
            row.addWidget(value)
        self.roi_top.setToolTip("占画面高度的比例，下沿固定在 94%")
        self.tolerance.setToolTip("数值越高，匹配的颜色范围越宽")
        col.addWidget(divider())
        self.details = QBoxLayout(QBoxLayout.LeftToRight)
        self.details.setSpacing(5)
        col.addLayout(self.details)
        self.reason = label("")
        self.details.addWidget(self.reason, 1)
        self.metrics = label("", "muted")
        self.metrics.setToolTip("偏差按画面全宽计算，帧龄从本机收到该帧起算")
        self.details.addWidget(self.metrics, 1)
        for field in (self.reason, self.metrics):
            field.setWordWrap(True)
            field.setMinimumWidth(0)
            field.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.plot = SpeedPlot()
        col.addWidget(self.plot)
        self.clear()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # Keep controls compact at laptop widths, and allow narrow windows to wrap.
        narrow = self.width() < 650
        direction = QBoxLayout.TopToBottom if narrow else QBoxLayout.LeftToRight
        self.run_row.setDirection(direction)
        self.parameter_row.setDirection(direction)
        self.details.setDirection(QBoxLayout.TopToBottom if self.width() < 860
                                  else QBoxLayout.LeftToRight)

    def _set_replay_button(self, running):
        self.play_button.setText("停止预演" if running else "开始预演")
        self.play_button.setObjectName("" if running else "primary")
        self.play_button.setIcon(icon("stop" if running else "play", GRAY if running else WHITE))
        style = self.play_button.style()
        style.unpolish(self.play_button)
        style.polish(self.play_button)
        self.play_button.update()

    def _forget_selection(self):
        self._set_guidance(None)
        self.source.frozen_replay = False
        self.mask.held_end = False
        self.anchor = None
        self.live_sample = None
        self._video_selection_frame = None
        self._white_needs_selection = bool(self.selected_color and is_white(self.selected_color))
        self._white_loss_reason = ""
        self.tracker.configure(replace(self.tracker.config, anchor=None))
        self.source.config = self.tracker.config
        self.source.target = None

    def _show_color(self):
        if self.selected_color is None:
            self.swatch.setStyleSheet("")
            self.color.setText("待取色")
        else:
            self.swatch.setStyleSheet(f"background: rgb{self.selected_color}; border: 1px solid #95a7ba;")
            self.color.setText(QColor(*self.selected_color).name().upper())

    def _restore_track_settings(self):
        if self._auto_track_settings is None:
            return
        color, config, top = self._auto_track_settings
        self._auto_track_settings = None
        self.selected_color = color
        self.tracker.configure(replace(config, anchor=None))
        self._forget_selection()
        self._show_color()
        self.roi_top.setValue(top)

    def clear(self):
        self.stop_rehearsal("页面切换")
        if self.preview_source is not None:
            self.preview_source.close()
            self.preview_source = None
        self.stream = self.generation = None
        self._restore_track_settings()
        self._forget_selection()
        self.toggle.setEnabled(False)
        self.toggle.setText("开启视频")
        self.show_pair(None, None, "离线模式可用合成画面或本地视频预演")

    def set_live_mode(self, enabled):
        if self.live_mode == enabled:
            return
        self._restore_track_settings()
        self._roi_values[self.live_mode] = self.roi_top.value()
        self.live_mode = enabled
        self._forget_selection()
        for action in (self.scenario, self.video_button, self.play_button):
            action.setVisible(not enabled)
        self.trapezoid.setVisible(enabled)
        if self.roi_top.value() == self._roi_values[enabled]:
            self.configure()
        else:
            self.roi_top.setValue(self._roi_values[enabled])  # also updates its percentage label

    def _use_synthetic(self, _index):
        if self.replay_source is not None:
            self.stop_rehearsal("已切换回放源")
        if self.preview_source is not None:
            self.preview_source.close()
            self.preview_source = None
        self.video_path = None
        self._restore_track_settings()
        self._forget_selection()
        self.show_pair(None, None, "已切换回放源，等待画面")
        if hasattr(self, "video_button"):
            self.video_button.setText("选择本地视频")
        if self.replay_source is None:
            self.replay_status.setText("离线预演可使用合成场景或本地视频")

    def choose_video(self):
        if self.video_path:
            self.stop_rehearsal("已取消本地视频")
            if self.preview_source is not None:
                self.preview_source.close()
                self.preview_source = None
            self.video_path = None
            self._forget_selection()
            self.show_pair(None, None, "已取消本地视频，等待画面")
            self.video_button.setText("选择本地视频")
            self.replay_status.setText("已选择合成场景")
            return
        filename, _ = QFileDialog.getOpenFileName(
            self, "选择循迹回放视频", "", "视频文件 (*.mp4 *.mkv *.mov *.avi *.webm);;所有文件 (*)",
            options=QFileDialog.Option.DontUseNativeDialog)
        if not filename:
            return
        self.stop_rehearsal("已更换回放源")
        self._restore_track_settings()
        self._forget_selection()
        self.video_path = Path(filename)
        try:
            self.preview_source = VideoReplay(self.video_path)
        except Exception as exc:
            self.video_path = None
            self.video_button.setText("选择本地视频")
            self.replay_status.setText(f"视频无法打开：{exc}")
            return
        self.video_button.setText("取消本地视频")
        self.show_pair(None, None, "本地视频已选择。点击白线选定目标后开始预演")
        self.replay_status.setText(self.video_path.name)

    def toggle_replay(self):
        if self.replay_source is not None:
            self.stop_rehearsal("用户停止预演")
            return
        self.start_rehearsal(monotonic())

    def start_rehearsal(self, now=None):
        now = monotonic() if now is None else now
        resume = (self.video_path is not None and self.preview_source is not None
                  and self._video_selection_frame is not None and self.anchor is not None
                  and not self._white_needs_selection)
        continued = self.preview_source if resume else None
        selected = self._video_selection_frame if resume else None
        paused_at = self._preview_clock
        selected_config = self.tracker.config if resume else None
        if resume:
            self.preview_source = None
        self.stop_rehearsal("重新开始预演", update_button=False, keep_preview=True)
        if self.preview_source is not None:
            self.preview_source.close()
            self.preview_source = None
        self.live_sample = None
        white_scenario = self.video_path is None and self.scenario.currentData() in (
            "track", "track_loss", "track_end", "track_turns")
        if not resume:
            if not white_scenario:
                self._restore_track_settings()
            self._forget_selection()
        if white_scenario:
            if self._auto_track_settings is None:
                self._auto_track_settings = (self.selected_color, self.tracker.config, self.roi_top.value())
            self.roi_top.setValue(60)
            self.selected_color = (235, 235, 235)
            self.anchor = (.5, .865)
            self._white_needs_selection = False
            self._white_loss_reason = ""
            self._show_color()
        config = selected_config if resume else replace(
            self.tracker.config, color=self.selected_color or self.tracker.config.color,
            tolerance=self.tolerance.value() / 100, roi_top=self.roi_top.value() / 100,
            trapezoid=white_scenario, anchor=self.anchor,
        )
        try:
            self.replay_source = (_ContinuedVideo(continued, selected, paused_at) if resume else
                                  VideoReplay(self.video_path) if self.video_path else
                                  SyntheticReplay(fps=10, scenario=self.scenario.currentData()))
        except Exception as exc:
            self.replay_status.setText(f"无法开始预演：{exc}")
            return
        self.rehearsal = Rehearsal(config)
        if not resume:
            self.tracker.configure(config)
        self.source.config = config
        self.show_pair(None, None, "等待预演画面")
        self.source.target = None
        self.source.turn_limit = config.turn_limit
        self.plot.samples.clear()
        self.plot.update()
        self._last_result_stamp = None
        self._replay_frame = None
        self._set_replay_button(True)
        self._advance_replay(now)
        if resume and self._replay_frame is not None:
            # Same selected pixels, rebased only to the resumed offline clock.
            self.tracker.select(self._replay_frame, config)

    def stop_rehearsal(self, reason="预演已停止", update_button=True, keep_preview=False):
        source, self.replay_source = self.replay_source, None
        if source is not None:
            source.close()
            self._forget_selection()
            self.show_pair(None, None, reason)
        self._last_result_stamp = None
        self._replay_frame = None
        self.source.target = None
        if self.rehearsal is not None and self.rehearsal.target is not None:
            self.rehearsal.target = None
            self.rehearsal.reason = reason
        self.rehearsal = None
        if not keep_preview and self.video_path and self.preview_source is None:
            try:
                self.preview_source = VideoReplay(self.video_path)
            except Exception:
                self.preview_source = None
        if hasattr(self, "plot"):
            self.plot.update()
        if update_button and hasattr(self, "play_button"):
            self._set_replay_button(False)
        if hasattr(self, "replay_status") and reason != "页面切换":
            self.replay_status.setText(reason)

    def _advance_replay(self, now):
        if self.replay_source is None:
            return
        try:
            frame = self.replay_source.frame(now)
        except Exception as exc:
            self._end_replay(f"视频读取失败：{exc}")
            return
        if frame is not None:
            self._replay_frame = frame
        if self.video_path is not None:
            if self.replay_source.error:
                self._end_replay(f"视频读取失败：{self.replay_source.error}")
            elif self.replay_source.done:
                self._end_replay("视频播放结束，预演已停止")

    def _end_replay(self, message):
        source, self.replay_source = self.replay_source, None
        if source is not None:
            source.close()
        result = self.source.result
        preserve = (self.tracker.config.anchor is not None and result is not None
                    and not result.valid and self.source.frame is self.tracker.result_frame)
        self._forget_selection()
        if preserve:
            self.source.frozen_replay = True
            self.source.live = False
            self.reason.setText("重新预演可从头检查目标线")
            self.metrics.setText("离线回放 · 已暂停在断点帧" if result.at_endpoint else
                                 "离线回放 · 已暂停在丢线帧")
            badge(self.status, "到达断点" if result.at_endpoint else "跟踪中断", RED)
            message = message.split("，请重新点选")[0] + "，预演已停止"
        else:
            self.show_pair(None, None, message)
        self._last_result_stamp = None
        self._replay_frame = None
        self.source.target = None
        self._set_replay_button(False)
        self.replay_status.setText(message)
        if self.rehearsal is not None:
            self.rehearsal.target = None
            self.rehearsal.reason = message

    def toggle_video(self):
        if self.stream and self.stream.available:
            self.stream.request(not self.stream.enabled)

    def sample(self, color):
        self.selected_color = color
        self._show_color()
        context = self.source.sample_context
        if is_white(color):
            if context is None:
                self._forget_selection()
                self._show_detection(None, "请在左图点击目标白线，绑定当前画面")
                return
            frame, self.anchor = context
            self._white_needs_selection = False
            self._white_loss_reason = ""
            config = replace(
                self.tracker.config, color=color, anchor=self.anchor,
                tolerance=self.tolerance.value() / 100, roi_top=self.roi_top.value() / 100,
                trapezoid=(self.trapezoid.isChecked() if self.live_mode
                           else self._auto_track_settings is not None),
            )
            self.tracker.select(frame, config)
            self.source.config = config
            self.source.target = None
            self.live_sample = ((self.stream, self.generation)
                                if self.live_mode and self.source.live else None)
            if self.video_path and self.preview_source is not None:
                self._video_selection_frame = frame
                self.replay_status.setText("已暂停在选线画面 · 点击开始预演从此处继续")
            if self.replay_source is not None:
                self.rehearsal = Rehearsal(config)
                self._last_result_stamp = None
            self._show_detection(None, "已选择目标白线，正在锁定…")
            self.source.update()
            return
        self.anchor = None
        self._white_needs_selection = False
        self._white_loss_reason = ""
        self._video_selection_frame = None
        self.live_sample = (self.stream, self.generation) if self.live_mode and self.source.live else None
        self.configure()

    def configure(self):
        white = bool(self.selected_color and is_white(self.selected_color))
        if white:
            # Geometry/threshold changes invalidate the old click. Never seed a
            # fresh tracker from that point in a later, potentially different frame.
            paused = self._video_selection_frame if self.preview_source is not None else None
            if self.replay_source is not None:
                self.stop_rehearsal("参数已更新，请重新点击目标白线")
            self._forget_selection()
            self._video_selection_frame = paused
            self._white_loss_reason = "参数已更新，请在当前原图重新点击目标白线"
        self.tracker.configure(replace(
            self.tracker.config, color=self.selected_color or self.tracker.config.color,
            tolerance=self.tolerance.value() / 100, roi_top=self.roi_top.value() / 100,
            trapezoid=(self.trapezoid.isChecked() if self.live_mode
                       else self._auto_track_settings is not None), anchor=None,
        ))
        self.source.target = None
        self.source.config = self.tracker.config
        if self.source.stale_age_ms is not None:
            self.show_pair(None, None, "参数已更新，等待新鲜画面")
        elif self.source.frame:
            self.show_pair(self.source.frame, None, "参数已更新，请重新点击目标白线" if white else
                           "识别中…" if self.selected_color else "点击左图中的标线取色")
        self.source.update()

    def show_pair(self, frame, result, message):
        """Paired playback and resets. Live frames have their own display clock."""
        self.source.stale_age_ms = None
        if frame is None:
            self.source.target = None
        self.source.live = self.replay_source is None and self.preview_source is None
        self.source.display(frame, message)
        self._show_detection(result, message if frame else "等待识别结果")

    def _show_detection(self, result, message):
        changed = (result is not self.source.result or message != self.mask.message
                   or self.mask.stale_age_ms is not None)
        self.mask.stale_age_ms = None
        self._set_guidance(result)
        if changed and result is None:
            self.valid_count = 0
            self.metrics.clear()
            badge(self.status, "待识别", GRAY)
            self.reason.setText(message if self.source.frame else "等待前视画面")
        elif changed:
            previous = self.source.result
            if not result.valid:
                self.valid_count = 0
            elif previous is None or not previous.valid:
                self.valid_count = 1
            elif result.received != previous.received:
                gap = result.received - previous.received
                self.valid_count = self.valid_count + 1 if 0 < gap <= MAX_FRAME_AGE else 1
            white = bool(self.selected_color and is_white(self.selected_color))
            approaching = result.approaching_end
            state = ("接近断点" if approaching else "已锁定" if white else "已识别") if result.valid else "无效"
            if self.status.text() != state:
                badge(self.status, state, AMBER if approaching else MINT if result.valid else RED)
            self.reason.setText(result.message)
        if changed:
            self.source.result = result
            self.mask.received = result.received if result is not None else None
            self.mask.display_mask(result.mask if result is not None else None, message)
            if not self.source.live:
                self.source.update()

    def _set_guidance(self, result):
        preview = _white_guidance(result, self.source.config)
        text = ""
        if preview is not None:
            point, _yaw, caption = preview
            text = (f"{caption} · 前瞻 X {point[0]:.0%} / Y {point[1]:.0%}"
                    "\n基于当前识别参数估算，实际运动以控制器输出为准。")
        if self.mask.guidance != preview:
            self.mask.guidance = preview
            self.mask.setToolTip(text)
            self.mask.update()

    def _lose_white_selection(self, reason=""):
        if self.selected_color is not None and is_white(self.selected_color):
            self._set_guidance(None)
            self.anchor = None
            self.live_sample = None
            self._video_selection_frame = None
            self._white_needs_selection = True
            result = self.tracker.result
            self._white_loss_reason = (reason or (result.message if result is not None else "")
                                       or "白线跟踪已失效，请在当前原图重新点击目标白线")
            self.source.target = None
            self.valid_count = 0

    def _waiting_for_white_selection(self):
        return bool(self.selected_color and is_white(self.selected_color)
                    and (self.anchor is None or self._white_needs_selection))

    def _refresh_camera(self, frame, now, message):
        """Publish the latest transport snapshot without waiting on detection."""
        shown = frame if frame is not None else self.source.frame
        self.source.live = True
        self.source.fresh = frame is not None and 0 <= now - frame.received <= MAX_FRAME_AGE
        self.source.display(shown, "" if shown else message)
        age = now - shown.received if shown else 0.
        stale = round(age * 1000) if age > MAX_FRAME_AGE else None
        previous = self.source.stale_age_ms
        if stale != previous and (stale is None or previous is None or stale // 100 != previous // 100):
            self.source.stale_age_ms = stale
            self.source.update()

    def _refresh_detection(self, frame, now):
        """Poll the single worker without blocking or replacing the camera frame."""
        if not self.selected_color:
            self._show_detection(None, "点击左图中的标线取色")
            return
        if self._waiting_for_white_selection():
            if self.mask.held_end:
                # The last confirmed end is a reference image. The live source
                # and its freshness checks still run independently.
                return
            self.source.target = None
            self.valid_count = 0
            if self.status.text() != "待重选":
                badge(self.status, "待重选", AMBER)
            self.reason.setText(self._white_loss_reason or "请在当前原图重新点击目标白线")
            if self.mask.received is not None and now - self.mask.received > MAX_FRAME_AGE:
                self.source.result = None
                age = max(0, round((now - self.mask.received) * 1000))
                previous = self.mask.stale_age_ms
                if previous is None or age // 100 != previous // 100:
                    self.mask.stale_age_ms = age
                    self.mask.update()
                self.metrics.setText(f"连续有效 0 帧     结果已过期 {age} ms")
            else:
                self.metrics.clear()
            return
        if (is_white(self.selected_color)
                and (frame is None or not 0 <= now - frame.received <= MAX_FRAME_AGE)):
            self._lose_white_selection("视频已过期，请在画面恢复后重新点击目标白线")
            self.tracker.reset()
            self.source.result = None
            self._set_guidance(None)
            if self.mask.received is not None:
                self.mask.stale_age_ms = max(0, round((now - self.mask.received) * 1000))
                self.mask.update()
            self.reason.setText("视频已过期，请在画面恢复后重新点击目标白线")
            badge(self.status, "待重选", AMBER)
            return
        self.tracker.update(frame, now)
        result = self.tracker.result
        if self.tracker.lost:
            self._lose_white_selection()
        if result is None:
            self.source.target = None
            self._set_guidance(None)
            waiting = "识别中…" if self.source.fresh else "等待新鲜画面"
            if self.mask.received is None:
                self._show_detection(None, waiting)
                return
            self.source.result = None
            self.valid_count = 0
            age = max(0, round((now - self.mask.received) * 1000))
            previous = self.mask.stale_age_ms
            if previous is None:
                badge(self.status, "非实时", AMBER)
            self.reason.setText("识别结果已过期，" + waiting)
            if previous is None or age // 100 != previous // 100:
                self.mask.stale_age_ms = age
                self.mask.update()
                self.metrics.setText(f"连续有效 0 帧     横向偏差 —     结果已过期 {age} ms")
            return
        self._show_detection(result, "")
        age = round((now - result.received) * 1000)
        offset = f"{result.error * 50:+.1f}%" if result.valid else "—"
        self.metrics.setText(f"连续有效 {self.valid_count} 帧     横向偏差 {offset}     识别帧龄 {age} ms")

    def refresh(self, stream, now=None):
        realtime_clock = now is None
        now = monotonic() if realtime_clock else now
        generation = getattr(stream, "generation", None)
        if stream is not self.stream or generation != self.generation:
            self.clear()
            self.stream, self.generation = stream, generation
        if self.replay_source is not None:
            self._advance_replay(now)
            if self.replay_source is not None:
                if self._waiting_for_white_selection():
                    self.source.target = None
                    self.show_pair(self._replay_frame, None,
                                   self._white_loss_reason or "请点击目标白线后继续预演")
                    self.replay_status.setText("离线预演 · 等待点击目标白线")
                    return
                if self._replay_frame is not None and self._replay_frame.received != self._last_result_stamp:
                    self.tracker.update(self._replay_frame, now)
                elif getattr(self.replay_source, "dropout", False):
                    self.tracker.update(None, now)
                result = self.tracker.result
                if self.tracker.lost:
                    self._lose_white_selection()
                is_new_result = result is not None and result.received != self._last_result_stamp
                if is_new_result:
                    self._last_result_stamp = result.received
                    self.show_pair(self.tracker.result_frame, result, "")
                    age = max(0, round((now - result.received) * 1000))
                    offset = f"{result.error * 50:+.1f}%" if result.valid else "—"
                    count = self.rehearsal.valid_count + (1 if result.valid else 0)
                    self.metrics.setText(
                        f"连续有效 {count} 帧     横向偏差 {offset}     帧龄 {age} ms")
                dropout = bool(getattr(self.replay_source, "dropout", False))
                target = self.rehearsal.update(None if dropout else result, now)
                self.source.target = target
                self.source.turn_limit = self.rehearsal.config.turn_limit
                if self.rehearsal.stopped:
                    reason = self.rehearsal.reason
                    self._end_replay(reason)
                if is_new_result or (self.rehearsal and self.rehearsal.stopped):
                    self.plot.samples.append((now, target.vx if target else 0., target.yaw if target else 0.))
                    self.plot.update()
                self.replay_status.setText(
                    f"离线预演{' · 接近断点' if result and result.approaching_end else ''}"
                    f" · {self.rehearsal.valid_count} 个连续有效帧 · "
                    f"目标 {target.vx:.2f} m/s · 转向 {target.yaw:+.2f} rad/s"
                    if target is not None else
                    (self.rehearsal.reason if self.rehearsal and self.rehearsal.stopped else "离线预演 · 等待识别"))
            return
        if self.preview_source is not None:
            if self._video_selection_frame is not None:
                # The file decoder remains bounded by its existing queue while
                # the selected image is paused. Only poll the selection worker.
                frame = self._video_selection_frame
                self.tracker.update(frame, self._preview_clock)
                if self.tracker.lost:
                    self._lose_white_selection()
                result = self.tracker.result
                self.show_pair(frame, result, "已暂停选线画面，点击开始预演从此处继续")
                return
            self._preview_clock = now
            frame = self.preview_source.frame(now)
            if frame is not None:
                self.show_pair(frame, None, self._white_loss_reason or
                               "本地视频预览。点击白线选定目标，或点击彩色标线取色")
            elif self.preview_source.error:
                self.replay_status.setText(f"视频读取失败：{self.preview_source.error}")
                self.preview_source.close()
                self.preview_source = None
            elif self.preview_source.done:
                self.replay_status.setText("视频预览结束，可重新开始预演" if self.source.frame
                                           else "视频没有可播放的画面")
                self.preview_source.close()
                self.preview_source = None
            return
        available = bool(stream and stream.available)
        enabled = available and stream.enabled
        self.toggle.setEnabled(available)
        toggle_text = "关闭视频" if enabled else "开启视频"
        if self.toggle.text() != toggle_text:
            self.toggle.setText(toggle_text)
        frame = stream.frame if enabled else None
        if self.source.frozen_replay and not enabled:
            return
        if enabled and not self.live_mode:
            mode = "实机视频预览 · 识别结果仅供查看，不会自动循迹"
            if self.replay_status.text() != mode:
                self.replay_status.setText(mode)
        elif self.replay_status.text().startswith("实机视频"):
            self.replay_status.setText("实机视频已关闭" if stream else "实机视频已断开")
        # The transport may publish a new frame during the control/UI work above.
        # Read the frame first, then sample its age on the same monotonic clock.
        if realtime_clock:
            now = monotonic()
        if not enabled:
            if self.anchor is not None or self.live_sample is not None:
                self._forget_selection()
            self.tracker.update(None, now)
            message = stream.message if stream else "离线模式可用合成画面或本地视频预演"
            self.show_pair(None, None, message)
            return
        self._refresh_camera(frame, now, stream.message)
        self._refresh_detection(frame, now)
