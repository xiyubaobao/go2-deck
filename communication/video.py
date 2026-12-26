"""Latest-frame preview. All track and channel operations run on the WebRTC loop."""
import asyncio
from collections import deque
from dataclasses import dataclass
from time import monotonic


FIRST_FRAME_TIMEOUT = 6.0
STALE_AFTER = 1.0


@dataclass(frozen=True, eq=False)
class PreviewFrame:
    width: int
    height: int
    stride: int
    pixels: bytes
    received: float
    fps: int


def convert_frame(frame, received, fps):
    rgb = frame.reformat(format="rgb24")
    plane = rgb.planes[0]
    # The immutable copy owns the pixels after the decoder releases its buffer.
    return PreviewFrame(rgb.width, rgb.height, plane.line_size, bytes(plane), received, fps)


class VideoStream:
    """One per connection. Never issue motion commands or save camera frames."""

    def __init__(self, log):
        self.log = log
        self.available = False
        self.enabled = False
        self.message = "视频通道不可用"
        self.frame = None
        self._loop = None
        self._channel = None
        self._reader = None
        self._conversion = None
        self._pending = None
        self._times = deque()
        self._generation = 0
        self._since = 0.
        self._stalled = False
        self._conversion_ms = None
        self._stats_task = None
        self._next_report = 0.
        self._timer = None

    @property
    def generation(self):
        """Changes on each video reset, including rapid off/on cycles."""
        return self._generation

    def attach(self, channel):
        if channel is None:
            self.log("WARN", "设备未提供视频通道")
            return
        try:
            self._loop = asyncio.get_running_loop()
            channel.add_track_callback(self._read)
        except Exception as exc:
            self.log("WARN", f"注册视频通道失败（{type(exc).__name__}）")
            return
        self._channel = channel
        self.available = True
        self.message = "视频已关闭"

    def request(self, enabled):
        """Qt entry point. Never run SDK methods in the GUI thread."""
        if self.available:
            try:
                self._loop.call_soon_threadsafe(self._switch, enabled)
            except RuntimeError:
                pass  # session already closed

    def _switch(self, enabled):
        if not self.available or self.enabled == enabled:
            return
        self._reset()
        try:
            self._channel.switchVideoChannel(enabled)
        except Exception as exc:
            self.message = "视频切换失败，请检查连接" if enabled else "关闭未确认，请断开连接"
            self.log("WARN", f"{self.message}（{type(exc).__name__}）")
            if not enabled:
                self.available = False
            return
        self.enabled = enabled
        self.message = "等待首帧…" if enabled else "视频已关闭"
        self.log("INFO", "请求开启前置视频" if enabled else "已请求关闭前置视频")
        if enabled:
            self._since = monotonic()
            self._timer = self._loop.call_later(.25, self._watch)

    def _reset(self):
        self._generation += 1
        self.enabled = False
        self.frame = self._pending = None
        self._times.clear()
        self._stalled = False
        self._conversion_ms = None
        self._next_report = 0.
        if self._stats_task:
            self._stats_task.cancel()
            self._stats_task = None
        if self._timer:
            self._timer.cancel()
            self._timer = None

    def _watch(self):
        if not self.enabled:
            return
        now = monotonic()
        if self.frame and now - self.frame.received > STALE_AFTER and not self._stalled:
            # Keep only the last published image, with its original timestamp.
            self._stalled = True
            self.message = "视频中断，画面已过期，等待恢复"
            self.log("WARN", "视频超过 1 秒未刷新，已冻结最后一帧")
            self.report_gap(now)
        elif self.frame is None and now - self._since > FIRST_FRAME_TIMEOUT:
            self._switch(False)
            if self.available:
                self.message = "首帧超时，请重新开启视频"
            self.log("WARN", "未收到可显示的视频首帧")
            return
        self._timer = self._loop.call_later(.25, self._watch)

    def report_gap(self, now):
        """Rate-limit diagnostics shared by the feedback and video watchdogs."""
        if not self.enabled or now < self._next_report:
            return
        self._next_report = now + 5.
        last = f"{(now - self._times[-1])*1000:.0f} ms" if self._times else "未收帧"
        cost = f"{self._conversion_ms:.1f} ms" if self._conversion_ms is not None else "未完成"
        self.log("INFO", f"视频诊断 · 最近解码帧距今 {last} · 上次 RGB 转换耗时 {cost}")
        pc = getattr(self._channel, "pc", None)
        if pc is not None and hasattr(pc, "getStats"):
            self._stats_task = asyncio.create_task(self._report_rtp(pc))

    async def _report_rtp(self, pc):
        # Only numeric summaries. Never wait for diagnostics on the motion path.
        try:
            async with asyncio.timeout(.5):
                report = await pc.getStats()
            for item in report.values():
                if item.type == "inbound-rtp" and item.kind == "video":
                    self.log("INFO", f"视频 RTP · 累计收包 {item.packetsReceived} · "
                             f"丢包 {item.packetsLost} · 抖动 {item.jitter*1000:.1f} ms · "
                             f"重传请求 {item.nackCount}")
        except Exception as exc:
            self.log("INFO", f"视频统计不可用（{type(exc).__name__}）")

    async def _read(self, track):
        # The driver invokes this callback once per track, not once per frame.
        # Keep draining while off so a later on/off cycle cannot replay old frames.
        if not self.available:
            return
        if self._reader and self._reader is not asyncio.current_task():
            self._reader.cancel()
        self._reader = asyncio.current_task()
        batch = 0
        try:
            while self.available:
                frame = await track.recv()
                if self.enabled:
                    now = monotonic()
                    self._times.append(now)
                    while self._times and self._times[0] <= now - 1:
                        self._times.popleft()
                    self._pending = (frame, now, len(self._times), self._generation)
                    if self._conversion is None or self._conversion.done():
                        self._conversion = asyncio.create_task(self._convert())
                # recv() suspends on an empty queue. Coalesce already decoded
                # bursts before conversion, but yield regularly under backlog.
                batch += 1
                if batch >= 8:
                    batch = 0
                    await asyncio.sleep(0)
        except Exception as exc:
            if self.enabled:
                self._switch(False)
                if self.available:
                    self.message = "视频轨道已结束，请重新连接"
                self.log("WARN", f"视频轨道结束（{type(exc).__name__}）")
        finally:
            if self._reader is asyncio.current_task():
                self._reader = None

    async def _convert(self):
        while self._pending is not None:
            raw, stamp, fps, generation = self._pending
            self._pending = None
            try:
                started = monotonic()
                image = await asyncio.to_thread(convert_frame, raw, stamp, fps)
            except Exception as exc:
                if generation == self._generation:
                    self._switch(False)
                    if self.available:
                        self.message = "视频转换失败，请重新开启"
                    self.log("WARN", f"视频转换失败（{type(exc).__name__}）")
                continue
            if generation != self._generation:
                continue
            now = monotonic()
            self._conversion_ms = (now - started) * 1000
            if now - stamp > STALE_AFTER:
                continue
            if self._stalled or self.frame is None:
                event = ("视频恢复" if self._stalled else
                         f"收到视频首帧（开启耗时 {(now - self._since)*1000:.0f} ms）")
                self.log("INFO", f"{event} · {image.width} × {image.height}")
            self._stalled = False
            self.message = "实时画面"
            self.frame = image

    def close(self):
        if self.enabled:
            self._switch(False)
        else:
            self._reset()
        self.available = False
        for task in (self._reader, self._conversion):
            if task and not task.done():
                task.cancel()
        self._channel = None
