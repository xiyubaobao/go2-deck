"""Colour line tracking in image coordinates; no device or Qt calls."""
from colorsys import rgb_to_hsv
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from math import isfinite

import numpy as np

from .motion import Velocity
from .finish_distance import FinishDistance
from .track_lines import BANDS, EdgeSearch, TrackEnd, TrackLost, TrackModel, find_track, near_stop_y

MAX_FRAME_AGE = .30


def is_white(color):
    """White and shaded white paint have low saturation and unstable hue."""
    _, saturation, value = rgb_to_hsv(*(c / 255 for c in color))
    return saturation < .20 and value >= .35


@dataclass(frozen=True)
class LineConfig:
    color: tuple = (230, 45, 45)
    tolerance: float = .18
    roi_top: float = .45
    speed: float = .30
    turn_limit: float = .60
    gain: float = .85
    duration: float | None = 30.  # None for continuous live tracking.
    trapezoid: bool = False
    anchor: tuple[float, float] | None = None

    def __post_init__(self):
        if (len(self.color) != 3 or any(type(v) is not int or not 0 <= v <= 255 for v in self.color)
                or not all(isfinite(v) for v in (self.tolerance, self.roi_top, self.gain))
                or not all(type(v) in (int, float) and isfinite(v) and v > 0
                           for v in (self.speed, self.turn_limit))
                or not .02 <= self.tolerance <= .5 or not .15 <= self.roi_top <= .8
                or not .1 <= self.gain <= 3
                or (self.duration is not None and not 1 <= self.duration <= 120)
                or type(self.trapezoid) is not bool):
            raise ValueError("循迹参数超出允许范围")
        if self.anchor is not None and (
                not isinstance(self.anchor, tuple) or len(self.anchor) != 2
                or not all(type(v) in (int, float) and 0 <= v <= 1 for v in self.anchor)
                or not is_white(self.color)):
            raise ValueError("请在画面中选取白色标线")


def roi_bounds(config: LineConfig, y: float) -> tuple[float, float]:
    """Normalised horizontal ground bounds; y is a full-image height fraction."""
    if not isfinite(y):
        raise ValueError("识别区域高度坐标无效")
    if not config.trapezoid:
        return 0., 1.
    depth = max(0., min(1., (float(y) - config.roi_top) / (.94 - config.roi_top)))
    half_width = .15 + .20 * depth
    return float(.5 - half_width), float(.5 + half_width)


@dataclass(frozen=True)
class LineResult:
    received: float
    valid: bool
    message: str
    points: tuple = ()  # normalised image coordinates, near to far
    error: float = 0.
    heading: float = 0.
    mask: np.ndarray | None = field(default=None, compare=False, repr=False)
    failed_band: tuple[float, float] | None = None  # normalised top, bottom
    track: TrackModel | None = None
    at_endpoint: bool = False
    confirmed_end: bool = False
    end_y: float | None = None
    previous_stamp: float | None = None

    @property
    def approaching_end(self):
        return self.valid and self.track is not None and self.track.endpoint_y is not None

    @property
    def brake_promptly(self):
        return self.approaching_end or bool(self.valid and self.track and (
            self.track.fit_kind == "corner" or self.track.edge_exit))


def rgb_array(frame):
    if frame.stride < frame.width * 3:
        raise ValueError("RGB 行跨度不足")
    return np.ndarray((frame.height, frame.width, 3), dtype=np.uint8,
                      buffer=frame.pixels, strides=(frame.stride, 3, 1))


def _white_background(light, row_floor):
    """Compensate for a side-lit floor without sampling inside the stripe."""
    width = light.shape[1]
    span = max(2, width // 20)
    # Mean luminance 5–10% of the frame width to either side. Use the
    # darker side so one adjacent white lane cannot raise both references.
    padded = np.pad(light, ((0, 0), (2 * span, 2 * span)), mode="reflect")
    sums = np.cumsum(np.pad(padded, ((0, 0), (1, 0))), axis=1)
    windows = (sums[:, span:] - sums[:, :-span]) / span
    local = np.minimum(windows[:, :width], windows[:, -width:])
    return np.maximum(row_floor, local)


def _segment(pixels, config):
    """HSV with hue in turns, so distance is circular across the red boundary."""
    h, s, v = rgb_to_hsv(*(c / 255 for c in config.color))
    tol = config.tolerance
    r, g, b = np.moveaxis(pixels.astype(np.float32) / 255, -1, 0)
    value = np.maximum(np.maximum(r, g), b)
    chroma = value - np.minimum(np.minimum(r, g), b)
    if s < .2 or v < .1:
        # Hue is unstable on neutral tape. In shadow a white stripe can still
        # be distinguished by its contrast against the floor on the same row.
        neutral = chroma <= .2 * np.maximum(.3, value)
        match = np.abs(value - v) <= tol
        if config.anchor is not None:
            # Adaptive recovery for shaded paint must not turn a brighter
            # patch of floor into a second branch. Keep the direct colour
            # match for actual paint, including wide crossing marks.
            light = .299 * r + .587 * g + .114 * b
            row_floor = np.median(light, axis=1, keepdims=True)
            background = _white_background(light, row_floor)
            contrast = light - background
            match |= (light > .25) & (contrast > np.maximum(.075, background * .30))
            return match & neutral & (light > row_floor + .045)
        floor = np.median(value, axis=1, keepdims=True)
        if v >= .75:
            match |= (value > .30) & (value > floor * 1.4) & (value - floor > .12)
            match &= value > floor + .04
        elif v <= .25:
            match &= value < floor - .04
        return match & neutral

    span = np.maximum(chroma, 1e-6)
    sector = np.where(value == r, (g - b) / span,
                      np.where(value == g, 2 + (b - r) / span, 4 + (r - g) / span))
    distance = np.abs((sector / 6 - h + .5) % 1 - .5)
    # Tolerance 0.18 allows about 16 degrees either side of the sample.
    saturated = chroma >= value * max(.15, s - .20 - tol)
    return (distance <= tol / 4) & saturated & (value > .1)


def _stripe_runs(mask, *, follow_diagonals=False):
    """Clean isolated specks, then return horizontal runs [start, end) by row."""
    # Fill just one missing row per column when both sides agree. Do not join
    # adjacent columns: two close lines must remain two separate candidates.
    mask[1:-1] |= mask[:-2] & mask[2:]
    padded = np.pad(mask, ((0, 0), (1, 1)))
    rows, edges = np.nonzero(padded[:, 1:] != padded[:, :-1])
    rows, start, end = rows[::2], edges[::2], edges[1::2]
    sizes = end - start
    keep = sizes >= 2
    # A two- or three-pixel run can be a thin line or a compression speck.
    # Check nearby columns three rows away in either direction for continuity.
    thin = keep & (sizes <= 3)
    if thin.any():
        padded = np.pad(mask, 3)
        support = padded[:-6] | padded[6:]
        center = (start[thin] + end[thin]) // 2
        neighborhood = center[:, None] + np.arange(7)
        backed = support[rows[thin, None], neighborhood].any(axis=1)
        if follow_diagonals and not backed.all():
            # A distant diagonal can move 2–3 pixels per row. Check for a
            # sloping run of paint on three consecutive rows without dilating
            # the mask or joining any separate stripes.
            y = rows[thin][~backed, None, None, None]
            x = center[~backed, None, None, None]
            dy = np.array([-1, 1])[None, :, None, None] * np.arange(1, 4)
            dx = np.array([-3, -2, 2, 3])[None, None, :, None] * np.arange(1, 4)
            padded = np.pad(mask, ((3, 3), (10, 10)))
            paint = padded[y + 3 + dy, x + 10 + dx]
            backed[~backed] = paint.all(axis=3).any(axis=(1, 2))
        keep[thin] = backed
    if not keep.all():
        for offset in range(3):
            remove = ~keep & (sizes > offset)
            mask[rows[remove], start[remove] + offset] = 0
    return rows[keep], start[keep], end[keep]


def detect_line(frame, config, previous=None):
    # Bound work regardless of camera resolution, honouring decoder row padding.
    raw = rgb_array(frame)
    tracking = config.anchor is not None
    max_w, max_h = (640, 360) if tracking else (320, 240)
    step = max(1, int(np.ceil(max(frame.width / max_w, frame.height / max_h))))
    rgb = raw[::step, ::step]
    height, width = rgb.shape[:2]
    if height < 30 or width < 30:
        return LineResult(frame.received, False, "画面尺寸不足")
    top, bottom = int(height * config.roi_top), int(height * .94)
    if bottom - top < (BANDS if tracking else 7):
        return LineResult(frame.received, False, "识别区域高度不足")
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[top:bottom] = _segment(rgb[top:bottom], config) * np.uint8(255)

    # Record complete runs before masking the ROI so a wide patch at its edge
    # cannot masquerade as a narrow lane marking.
    rows, start, end = _stripe_runs(mask, follow_diagonals=tracking)
    clipped = np.zeros(height, bool)
    edge_search = None
    if config.trapezoid:
        bounds = np.array([roi_bounds(config, y / (height - 1)) for y in range(height)])
        left = np.ceil(bounds[:, 0] * (width - 1)).astype(int)
        right = np.floor(bounds[:, 1] * (width - 1)).astype(int) + 1
        if tracking:
            edge_search = EdgeSearch(rows, start, end, left, right, mask)
        intersects = (end > left[rows]) & (start < right[rows])
        rows, start, end = rows[intersects], start[intersects], end[intersects]
        inside = (start > left[rows]) & (end < right[rows])
        np.logical_or.at(clipped, rows, ~inside)
        columns = np.arange(width)[None, :]
        mask[(columns < left[:, None]) | (columns >= right[:, None])] = 0
    if tracking:
        if not config.trapezoid:
            inside = (start > 0) & (end < width)
        try:
            if previous is not None and (not previous.valid or previous.track is None
                    or not 0 < frame.received - previous.received <= MAX_FRAME_AGE):
                raise TrackLost("原线跟踪中断")
            model = find_track(rgb, rows[inside], start[inside], end[inside], top, bottom,
                               config, frame.received, previous, edge_search=edge_search)
        except TrackLost as exc:
            region = None
            endpoint = isinstance(exc, TrackEnd)
            if endpoint:
                region = (near_stop_y(config.roi_top), .94)
            elif exc.y is not None:
                region = (max(config.roi_top, exc.y - .02), min(.94, exc.y + .02))
            return LineResult(frame.received, False, f"{exc}，请重新点选白线",
                              mask=mask, failed_band=region, at_endpoint=endpoint,
                              confirmed_end=endpoint and exc.confirmed,
                              end_y=exc.endpoint_y if endpoint else None,
                              previous_stamp=previous.received if endpoint and previous else None)
        n = len(model.points)
        near = float(np.mean([p[0] for p in model.points[:max(1, round(n * 4 / BANDS))]]))
        far = float(np.mean([p[0] for p in model.points[-max(1, round(n * 5 / BANDS)):]]))
        status = "白线已锁定" if model.endpoint_y is None else "接近断点 · 沿近处白线减速"
        if model.edge_exit:
            status = "白线已锁定 · 沿原线扩展识别区"
        message = f"{status} · 实测 {sum(model.observed)}/{n} 段"
        return LineResult(frame.received, True, message, model.points,
                          (near - .5) * 2, (far - near) * 2, mask, track=model)
    counts = np.bincount(rows, minlength=height)
    widths = np.zeros(height, int)
    np.maximum.at(widths, rows, end - start)
    centers = np.full(height, np.nan)
    centers[rows] = (start + end - 1) / (2 * (width - 1))
    boundaries = np.linspace(top, bottom, 8, dtype=int)
    points = []
    for band in reversed(range(7)):
        lo, hi = boundaries[band:band + 2]
        region = (float(lo / height), float(hi / height))
        reason = None
        if np.any(widths[lo:hi] > width * .28):
            reason = "标线过宽"
        elif np.any(counts[lo:hi] > 1):
            reason = "标线分叉或存在多条线"
        elif np.any(counts[lo:hi] == 0):
            reason = "标线中断" if np.any(counts) else "未检测到标线"
        elif np.any(clipped[lo:hi]):
            reason = "标线超出识别区域边界"
        elif mask[lo:hi, 0].any() or mask[lo:hi, -1].any():
            reason = "标线超出画面边界"
        else:
            x = float(np.median(centers[lo:hi]))
            # Include the boundary with the previous, nearer band.
            if (np.any(np.abs(np.diff(centers[lo:min(hi + 1, bottom)])) > .10)
                    or (points and abs(x - points[-1][0]) > .20)):
                reason = "标线位置跳变"
        if reason:
            return LineResult(frame.received, False, reason, tuple(points), mask=mask, failed_band=region)
        points.append((x, float((lo + hi - 1) / (2 * (height - 1)))))
    near = float(np.mean([p[0] for p in points[:2]]))
    far = float(np.mean([p[0] for p in points[-3:]]))
    # Image right is robot right; positive robot yaw is left.
    error, heading = (near - .5) * 2, (far - near) * 2
    if abs(error) > .85:
        return LineResult(frame.received, False, "路线偏离过大", tuple(points), error, heading,
                          mask, (float(boundaries[-3] / height), bottom / height))
    return LineResult(frame.received, True, "已识别连续路线", tuple(points), error, heading, mask)


def lookahead_point(result: LineResult) -> tuple[float, float] | None:
    """Choose a measured point on the current piece only, never the extrapolation."""
    if not result.valid or not result.track or not result.points:
        return None
    fraction = .90 if result.track.fit_kind == "corner" else .82
    index = fraction * (len(result.points) - 1)
    seen = (i for i, observed in enumerate(result.track.observed) if observed)
    closest = min(seen, key=lambda i: abs(i - index), default=None)
    return result.points[closest] if closest is not None else None


def line_velocity(result: LineResult, config: LineConfig, *, limit_offset=False) -> Velocity:
    """Unsmoothed velocity for a validated line, in the robot's coordinate frame."""
    if not result.valid:
        raise ValueError(result.message or "标线识别无效")
    curvature = result.track.curvature if result.track else 0.
    if not all(isfinite(v) for v in (result.error, result.heading, curvature)):
        raise ValueError("标线偏差或走向异常")
    heading = result.heading
    point = lookahead_point(result)
    if point is not None:
        # Fuse the broad far-band average with one measured point beyond
        # the bend. Preserve near-centre correction when the stripe is offset.
        preview = (point[0] - .5) * 2 - result.error
        weight = .65 if result.track.fit_kind == "corner" else .35
        heading += weight * (preview - heading)
    demand = config.gain * (result.error + 1.4 * heading + .30 * curvature)
    yaw = float(np.clip(-demand, -config.turn_limit, config.turn_limit))
    slowdown = abs(demand)
    if limit_offset:
        # A bend back toward centre may cancel yaw despite a large near offset.
        slowdown = max(slowdown, abs(config.gain * result.error))
    speed = config.speed * max(.25, 1. - min(1., slowdown / config.turn_limit) * .75)
    if result.track:
        speed *= 1. - min(.45, abs(curvature) * 1.5)
        if result.track.fit_kind == "corner":
            speed *= .70
        elif result.track.edge_exit:
            speed *= .85
        if result.approaching_end:
            stop = near_stop_y(config.roi_top)
            remaining = (stop - result.track.endpoint_y) / (stop - config.roi_top)
            if not 0 < remaining <= 1:
                raise ValueError("白线断点进入最近段")
            # Taper towards the same slow approach used for the final straight.
            # Keep the existing curvature/steering reductions and gear ceiling.
            slow_ratio = min(.5, FinishDistance.NOMINAL_SPEED / config.speed)
            speed *= slow_ratio + (1. - slow_ratio) * remaining**1.5
    return Velocity(speed, 0., yaw)


class LineTracker:
    """One bounded background job, latest frame only; never replay a frame queue."""
    def __init__(self, config=None):
        self.config = config or LineConfig()
        self.result = self.result_frame = None
        self._pool = self._job = self._frame = None
        self._generation = 0
        self._closed = False
        self._selection = None
        self.lost = False

    def configure(self, config):
        self.config = config
        self.reset()
        self.lost = False

    def select(self, frame, config):
        """Bind a new selection to the exact displayed frame, even with a job in flight."""
        if config.anchor is None:
            raise ValueError("未指定目标白线")
        self.configure(config)
        self._selection = frame
        self.update(frame, frame.received)

    def reset(self):
        self._generation += 1
        self._selection = None
        self.lost = self.config.anchor is not None
        self.result = self.result_frame = self._frame = None

    def update(self, frame, now):
        if self._closed:
            return
        if frame is None or not 0 <= now - frame.received <= MAX_FRAME_AGE:
            if self._frame is not None or self.result is not None or self._selection is not None:
                self.reset()
            return
        if self.lost:
            return
        tracking = self.config.anchor is not None
        if self._job and self._job.done():
            job, self._job = self._job, None
            try:
                generation, result = job.result()
                if generation == self._generation and 0 <= now - result.received <= MAX_FRAME_AGE:
                    # Preserve the exact source image even if a newer frame is ready.
                    self.result, self.result_frame = result, self._frame
                    if tracking and not result.valid:
                        self.lost = True
                        return
                elif generation == self._generation and tracking:
                    self.reset()
                    return
            except Exception:
                if tracking and self._frame is not None:
                    self.reset()
                    return
                self.result = self.result_frame = None
        if self.result is not None and not 0 <= now - self.result.received <= MAX_FRAME_AGE:
            if tracking:
                self.reset()
                return
            self.result = self.result_frame = None
        if not self._job and self._selection is not None:
            frame, self._selection = self._selection, None
            if not 0 <= now - frame.received <= MAX_FRAME_AGE:
                self.reset()
                return
        if not self._job and frame is not self._frame:
            if tracking and self.result and frame.received == self.result.received:
                return
            self._frame = frame
            if self._pool is None:
                self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="Go2-Line")
            args = (self.result,) if tracking else ()
            self._job = self._pool.submit(self._detect, frame, self.config, self._generation, *args)

    @staticmethod
    def _detect(frame, config, generation, previous=None):
        return generation, detect_line(frame, config, previous)

    def command(self, now):
        result = self.result
        if result is None or not 0 <= now - result.received <= MAX_FRAME_AGE:
            raise ValueError("循迹画面或识别结果过期")
        if not result.valid:
            raise ValueError(result.message)
        return line_velocity(result, self.config)

    def close(self):
        self._closed = True
        self.reset()
        if self._pool:
            self._pool.shutdown(wait=False, cancel_futures=True)
