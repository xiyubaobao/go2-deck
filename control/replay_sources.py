"""Offline frame inputs for line-following rehearsal. No UI or motion access."""
from dataclasses import dataclass, replace
from math import isfinite
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Thread

import numpy as np

from communication.video import PreviewFrame, convert_frame
from .line_follow import MAX_FRAME_AGE


@dataclass(frozen=True)
class ReplayEvent:
    """One virtual source tick. A missing frame models a transient video gap."""
    now: float
    frame: PreviewFrame | None


def _validated_clock(start_at, fps):
    if type(start_at) not in (int, float) or not isfinite(start_at):
        raise ValueError("回放起始时间必须是有限数")
    if type(fps) is not int or not 1 <= fps <= 120:
        raise ValueError("回放帧率必须在 1 到 120 之间")
    return float(start_at)


def _synthetic_frame(kind, stamp, width, height, fps):
    """Render a solid-colour stripe into a real RGB24 PreviewFrame."""
    y, x = np.mgrid[:height, :width]
    x = x.astype(np.float32) / (width - 1)
    y = y.astype(np.float32) / (height - 1)
    floor = np.clip(143 + 40 * y - 45 * (x - .5) ** 2, 0, 255)
    rgb = np.stack((floor - 6, floor, floor + 5), axis=-1).astype(np.uint8)
    distance = np.clip((1 - y) / .7, 0, 1)
    radius = .033 - .026 * distance
    center = np.full_like(x, .5)
    if kind in ("left", "right"):
        center += (-1 if kind == "left" else 1) * .27 * distance**2
        stripe = np.abs(x - center) <= radius
    elif kind == "fork":
        stripe = np.abs(np.abs(x - .5) - np.maximum(0, .7 - y) * .67) <= radius
    elif kind == "loss":
        stripe = np.zeros((height, width), dtype=bool)
    else:
        stripe = np.abs(x - center) <= radius
    if kind != "loss":
        rgb[stripe & (y >= .30)] = (230, 45, 45)
    pixels = np.ascontiguousarray(rgb)
    return PreviewFrame(width, height, width * 3, pixels.tobytes(), stamp, fps)


def _track_frame(elapsed, stamp, width, height, fps, *, close_line=False, lost=False,
                 gap_near=None):
    """White running-track paint on red rubber, with no detector knowledge.

    The target starts under (.5, .865). The extra close line in ``track_loss``
    exists before the fault and survives it unchanged; losing the target must
    never be confused with running out of matching white pixels.
    """
    y, x = np.mgrid[:height, :width]
    x = x.astype(np.float32) / (width - 1)
    y = y.astype(np.float32) / (height - 1)
    depth = np.clip((y - .30) / .64, 0., 1.)
    ground = np.clip((y - .60) / .34, 0., 1.)
    grain = 1.7 * np.sin(213 * x + 71 * y) + 1.2 * np.sin(347 * y - 39 * x)
    rgb = np.stack((146 + 24 * y + grain, 52 + 12 * y + grain,
                    46 + 10 * y + grain), axis=-1).astype(np.uint8)

    # Continuous S-bends, with the nearby paint moving less than the far field.
    bend = .105 * np.sin(2 * np.pi * elapsed / 12.)
    sway = .035 * np.sin(2 * np.pi * elapsed / 16.)
    center = .5 + sway + bend * np.clip((.94 - y) / .64, 0., 1.) ** 2
    # At 320px: about 3-4px near y=.60, 8px at the click point, and 9-10px below.
    radius = .002 + .0033 * np.clip((y - .30) / .30, 0., 1.) + .0097 * ground
    target = (np.abs(x - center) <= radius) & (y >= .30)
    if gap_near is not None:
        # One missing stretch of the SAME centre stripe, not loss of the whole
        # line. Keep the far continuation and the shrinking near part separate.
        target &= (y < gap_near - .12) | (y > gap_near)
    white = np.zeros((height, width), dtype=bool)
    if not lost:
        white |= target

    # Adjacent lane boundaries converge in perspective. Bending brings portions
    # of the neighbouring lanes into the central .60-.94 trapezoid.
    lane_spacing = .115 + .20 * depth
    for side in (-1, 1):
        white |= (np.abs(x - center - side * lane_spacing) <= radius * .85) & (y >= .30)
    if close_line:
        # 7.5-9.5% of image width throughout the detection area, independently
        # painted on every frame, both before and after target disappearance.
        white |= (np.abs(x - center - (.075 + .020 * ground)) <= radius * .8) & (y >= .30)

    # Moving short transverse ticks and small white patches are genuine pixels,
    # not a fault flag. They do not cover the target or the close surviving line.
    mark_y = .44 + ((elapsed * .055 + .18) % .53)
    white |= ((np.abs(y - mark_y) <= .005) & (x >= center + .12)
              & (x <= center + .19))
    block_y = .48 + ((elapsed * .041 + .30) % .47)
    white |= ((np.abs(y - block_y) <= .009) & (np.abs(x - center + .105) <= .008))
    rgb[white] = (235, 235, 235)
    pixels = np.ascontiguousarray(rgb)
    return PreviewFrame(width, height, width * 3, pixels.tobytes(), stamp, fps)


def _turn_track_frame(elapsed, stamp, width, height, fps):
    """A repeatable white-line turn course, rendered independently of detection.

    The near stripe stays at x=.5.  A left hinge at y=.75 comes into view and
    recedes, then a right quadratic bend leaves the nominal central trapezoid
    while its paint remains continuous in the full camera image.
    """
    phase = elapsed % 20.
    left = max(0., min(1., (phase - 2.) / 3., (9. - phase) / 3.))
    right = max(0., min(1., (phase - 10.) / 3., (17. - phase) / 3.))

    y, x = np.mgrid[:height, :width]
    x = x.astype(np.float32) / (width - 1)
    y = y.astype(np.float32) / (height - 1)
    grain = 1.6 * np.sin(177 * x + 63 * y) + 1.1 * np.cos(293 * y - 31 * x)
    rgb = np.stack((147 + 23 * y + grain, 51 + 12 * y + grain,
                    45 + 10 * y + grain), axis=-1).astype(np.uint8)
    # Keep drawing along the tangent above the ROI so that the picture
    # doesn't falsely suggest a second corner at the top of the trapezoid.
    far = np.maximum(0., (.94 - y) / .34)
    bend = np.minimum(far, 1.) ** 2 + 2 * np.maximum(0., far - 1.)
    center = .5 - .80 * left * np.maximum(0., .75 - y) + .24 * right * bend
    # At 320px this leaves 7-9 pixels across the selected paint, including the
    # distant leg.  Neighbouring paint is separate throughout the course.
    radius = .011 + .002 * np.clip((y - .6) / .34, 0., 1.) - .008 * np.maximum(0., far - 1.)
    white = (np.abs(x - center) <= radius) & (y >= .30)
    spacing = .18 + .15 * (y - .6) / .34
    for side in (-1, 1):
        white |= (np.abs(x - center - side * spacing) <= radius * .85) & (y >= .30)
    rgb[white] = (235, 235, 235)
    pixels = np.ascontiguousarray(rgb)
    return PreviewFrame(width, height, width * 3, pixels.tobytes(), stamp, fps)


class SyntheticReplaySource:
    """Deterministic colour-line course and fault scenarios."""

    SCENARIOS = frozenset(("course", "loss", "fork", "timeout", "track", "track_loss", "track_end",
                           "track_turns"))
    COURSE = ((2., "straight"), (2., "left"), (2., "straight"),
              (2., "right"), (2., "recovery"))

    def __init__(self, *, width=320, height=180, fps=10, start_at=0.,
                 scenario="course", fault_after=2.):
        if type(width) is not int or type(height) is not int or not (64 <= width <= 1920 and 64 <= height <= 1080):
            raise ValueError("合成画面尺寸超出允许范围")
        self.start_at = _validated_clock(start_at, fps)
        if scenario not in self.SCENARIOS:
            raise ValueError("未知的合成回放场景")
        if type(fault_after) not in (int, float) or not isfinite(fault_after) or fault_after < 0:
            raise ValueError("异常场景起始时间必须是有限非负数")
        self.width, self.height, self.fps = width, height, fps
        self.scenario, self.fault_after = scenario, float(fault_after)
        self._index, self._closed = 0, False
        self.phase = "straight"

    def read(self):
        if self._closed:
            raise RuntimeError("合成回放源已关闭")
        stamp = self.start_at + self._index / self.fps
        elapsed = self._index / self.fps
        self._index += 1
        return self._event_at(elapsed, stamp)

    def _event_at(self, elapsed, stamp):
        """Share rendering and fault timing with the caller-clock replay."""
        if self.scenario == "track_turns":
            self.phase = "track_turns"
            return ReplayEvent(stamp, _turn_track_frame(
                elapsed, stamp, self.width, self.height, self.fps))
        if self.scenario in ("track", "track_loss", "track_end"):
            lost = self.scenario == "track_loss" and elapsed >= self.fault_after
            gap_near = None
            if self.scenario == "track_end" and elapsed >= self.fault_after:
                # Default 10fps: .0075 image height per frame. At t=6.4s the
                # endpoint is .925, leaving .015 of the .94-bottom ROI visible;
                # at 6.6s it leaves the ROI. Hold the final gap, never loop it.
                gap_near = min(.955, .595 + .075 * (elapsed - self.fault_after))
            self.phase = ("track_loss" if lost else
                          "track_end" if gap_near is not None else "track")
            return ReplayEvent(stamp, _track_frame(
                elapsed, stamp, self.width, self.height, self.fps,
                close_line=self.scenario == "track_loss", lost=lost, gap_near=gap_near))
        if elapsed >= self.fault_after and self.scenario == "timeout":
            self.phase = "timeout"
            return ReplayEvent(stamp, None)
        if elapsed >= self.fault_after and self.scenario in ("loss", "fork"):
            kind = self.scenario
            self.phase = kind
        else:
            within = elapsed % sum(duration for duration, _ in self.COURSE)
            kind = "straight"
            for duration, candidate in self.COURSE:
                if within < duration:
                    kind = candidate
                    break
                within -= duration
            self.phase = kind
        image_kind = "straight" if kind == "recovery" else kind
        return ReplayEvent(stamp, _synthetic_frame(image_kind, stamp, self.width, self.height, self.fps))

    def close(self):
        self._closed = True

    def __enter__(self):
        if self._closed:
            raise RuntimeError("合成回放源已关闭")
        return self

    def __exit__(self, *_):
        self.close()


class SyntheticReplay:
    """A non-blocking synthetic source driven by the caller's playback clock.

    ``frame(now)`` emits at most one frame and returns ``None`` between ticks.
    The first call establishes the playback origin, so ``now`` may be any
    monotonic-seconds value used by the UI. Frame timestamps are the exact
    caller clock values passed to ``frame``.
    """

    def __init__(self, *, width=320, height=180, fps=10, scenario="course",
                 fault_after=2.):
        self._source = SyntheticReplaySource(width=width, height=height, fps=fps,
                                             scenario=scenario, fault_after=fault_after)
        self._origin = None
        self._last_emitted_bucket = None
        self._last_now = None
        self._closed = False

    @property
    def done(self):
        # Synthetic course and fault streams are deliberately reusable streams.
        return self._closed

    def frame(self, now):
        if self._closed:
            return None
        if type(now) not in (int, float) or not isfinite(now):
            raise ValueError("回放时钟必须是有限数")
        now = float(now)
        if self._last_now is not None and now < self._last_now:
            raise ValueError("回放时钟未递增")
        self._last_now = now
        if self._origin is None:
            self._origin = now
        elapsed = now - self._origin
        index = int(elapsed * self._source.fps + 1e-9)
        if index == self._last_emitted_bucket:
            return None
        self._last_emitted_bucket = index
        return self._source._event_at(index / self._source.fps, now).frame

    def close(self):
        self._closed = True
        self._source.close()


@dataclass(frozen=True)
class _QueuedFrame:
    media_time: float
    frame: PreviewFrame


class VideoReplay:
    """Background-decoded local video with non-blocking playback pacing.

    The decoder owns a small queue and exits when exhausted or closed. The UI
    calls ``frame(now)`` on its timer. At most one queued frame is returned per
    call. The first frame anchors media time to the first actual playback poll.
    Later frames retain their PTS-derived receive time, even if decoding falls
    behind. ``dropout`` flags an absent or stale frame. ``done`` becomes true at
    EOF or after close. Decoder failures are retained in ``error``.
    """

    def __init__(self, path, *, queue_size=3):
        if type(queue_size) is not int or not 1 <= queue_size <= 30:
            raise ValueError("视频回放缓存大小超出允许范围")
        try:
            import av
        except ImportError as exc:
            raise RuntimeError("本地视频回放需要 PyAV") from exc
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        self._av = av
        self._path = path
        self._queue = Queue(maxsize=queue_size)
        self._stop = Event()
        self._done = Event()
        self._origin = None
        self._stash = None
        self._closed = False
        self._error = None
        self._last_now = None
        self._last_output = None
        self.dropout = False
        self.dropped_frames = 0
        self._thread = Thread(target=self._decode, name="Go2-VideoReplay", daemon=True)
        self._thread.start()

    @property
    def done(self):
        return self._done.is_set() and self._queue.empty() and self._stash is None

    @property
    def error(self):
        return self._error

    def _decode(self):
        container = None
        try:
            container = self._av.open(str(self._path), mode="r")
            stream = next((s for s in container.streams if s.type == "video"), None)
            if stream is None:
                raise ValueError("文件中没有视频轨道")
            rate = stream.average_rate
            try:
                numeric_rate = float(rate) if rate else 0.
            except (TypeError, ValueError, ZeroDivisionError):
                numeric_rate = 0.
            fps = (max(1, min(120, round(numeric_rate)))
                   if isfinite(numeric_rate) and numeric_rate > 0 else 30)
            origin = None
            previous = None
            for decoded in container.decode(stream):
                if self._stop.is_set():
                    break
                pts = decoded.pts
                base = decoded.time_base or stream.time_base
                if pts is not None and base is not None:
                    media_time = float(pts * base)
                elif previous is None:
                    media_time = 0.
                else:
                    media_time = previous + 1 / fps
                if not isfinite(media_time) or (previous is not None and media_time <= previous):
                    raise ValueError("视频时间戳无效或未递增")
                if origin is None:
                    origin = media_time
                media_time -= origin
                image = convert_frame(decoded, media_time, fps)
                item = _QueuedFrame(media_time, image)
                while not self._stop.is_set():
                    try:
                        self._queue.put(item, timeout=.05)
                        break
                    except Full:
                        continue
                previous = media_time + (origin or 0.)
                self._last_media = media_time
        except Exception as exc:
            if not self._stop.is_set():
                self._error = exc
        finally:
            if container is not None:
                try:
                    container.close()
                except Exception:
                    pass
            self._done.set()

    def frame(self, now):
        if self._closed:
            self.dropout = True
            return None
        if type(now) not in (int, float) or not isfinite(now):
            raise ValueError("回放时钟必须是有限数")
        now = float(now)
        if self._last_now is not None and now < self._last_now:
            raise ValueError("回放时钟未递增")
        self._last_now = now
        self.dropout = False
        item = self._stash
        if item is None:
            try:
                item = self._queue.get_nowait()
            except Empty:
                if self._last_output is not None and now - self._last_output > MAX_FRAME_AGE:
                    self.dropout = True
                return None
        if self._origin is None:
            self._origin = now - item.media_time
            elapsed = item.media_time
        else:
            elapsed = now - self._origin
        self._stash = None
        # Keep a frame whose media timestamp is still in the future. A one-item
        # stash avoids blocking the UI while preserving order and pacing.
        if item.media_time > elapsed + 1e-6:
            self._stash = item
            return None
        stamp = self._origin + item.media_time
        age = now - stamp
        self.dropout = age > MAX_FRAME_AGE
        if self.dropout:
            self.dropped_frames += 1
        self._last_output = stamp
        return replace(item.frame, received=stamp)

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        if getattr(self, "_stash", None) is not None:
            self._stash = None
        if self._thread.is_alive():
            self._thread.join(timeout=.5)


class VideoReplaySource:
    """Synchronous finite PyAV decoder for local video files."""

    def __init__(self, path, *, start_at=0.):
        if type(start_at) not in (int, float) or not isfinite(start_at):
            raise ValueError("回放起始时间必须是有限数")
        try:
            import av
        except ImportError as exc:
            raise RuntimeError("本地视频回放需要 PyAV") from exc
        self.start_at = float(start_at)
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        self._container = av.open(str(path), mode="r")
        self._stream = next((s for s in self._container.streams if s.type == "video"), None)
        if self._stream is None:
            self._container.close()
            self._container = None
            raise ValueError("文件中没有视频轨道")
        rate = self._stream.average_rate
        try:
            numeric_rate = float(rate) if rate else 0.
        except (TypeError, ValueError, ZeroDivisionError):
            numeric_rate = 0.
        self._fps = (max(1, min(120, round(numeric_rate))) if isfinite(numeric_rate) and numeric_rate > 0 else 30)
        self._frames = iter(self._container.decode(self._stream))
        self._origin = self._last_time = None
        self._closed = self._eof = False

    def read(self):
        if self._closed:
            raise RuntimeError("本地视频回放源已关闭")
        if self._eof:
            return None
        try:
            decoded = next(self._frames)
        except StopIteration:
            self._eof = True
            self._release()
            return None
        except Exception:
            self.close()
            raise
        try:
            pts = decoded.pts
            base = decoded.time_base or self._stream.time_base
            if pts is not None and base is not None:
                media_time = float(pts * base)
            elif self._last_time is None:
                media_time = 0.
            else:
                media_time = self._last_time + 1 / self._fps
            if not isfinite(media_time) or (self._last_time is not None and media_time <= self._last_time):
                raise ValueError("视频时间戳无效或未递增")
            if self._origin is None:
                self._origin = media_time
            stamp = self.start_at + media_time - self._origin
            image = convert_frame(decoded, stamp, self._fps)
            self._last_time = media_time
            return ReplayEvent(stamp, image)
        except Exception:
            self.close()
            raise

    def _release(self):
        if self._container is not None:
            self._container.close()
            self._container = None

    def close(self):
        if not self._closed:
            self._closed = True
            self._release()

    def __enter__(self):
        if self._closed:
            raise RuntimeError("本地视频回放源已关闭")
        return self

    def __exit__(self, *_):
        self.close()
