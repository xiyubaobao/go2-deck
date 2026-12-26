"""In-memory recognition measurements; no device, image, or logging output."""
from math import isfinite

from .line_follow import MAX_FRAME_AGE, LineResult


def _clock(value):
    if isinstance(value, bool):
        return None
    try:
        return float(value) if isfinite(value) else None
    except (TypeError, ValueError, OverflowError):
        return None


class LineMetrics:
    """Count fresh, increasing frame timestamps within one measurement run.

    Frame age starts at the application's local receive timestamp. It is not
    camera capture age or end-to-end latency. No result or image is retained.
    """

    def __init__(self, started: float):
        started = _clock(started)
        if started is None or started < 0:
            raise ValueError("统计开始时间无效")
        self.started = started
        self.count = 0
        self.valid = 0
        self.max_age_ms = 0.
        self.max_offset_pct = 0.
        self.max_gap_ms = 0.
        self.last_stamp: float | None = None
        self._last_now = started

    def add(self, result: LineResult, now: float) -> bool:
        now = _clock(now)
        stamp = _clock(getattr(result, "received", None))
        if (now is None or stamp is None or now < self._last_now or stamp < self.started
                or not 0 <= now - stamp <= MAX_FRAME_AGE
                or (self.last_stamp is not None and stamp <= self.last_stamp)):
            return False
        # Detection normally guarantees finite errors. Do not let a malformed
        # valid result corrupt the report's maximum offset.
        offset = None
        if result.valid:
            offset = _clock(result.error)
            if offset is None:
                return False
        self.count += 1
        self.max_age_ms = max(self.max_age_ms, (now - stamp) * 1000)
        if self.last_stamp is not None:
            self.max_gap_ms = max(self.max_gap_ms, (stamp - self.last_stamp) * 1000)
        if result.valid:
            self.valid += 1
            self.max_offset_pct = max(self.max_offset_pct, abs(offset) * 50)
        self.last_stamp = stamp
        self._last_now = now
        return True

    def summary(self, now: float) -> str:
        clock = _clock(now)
        # A bad reporting clock cannot erase time already measured by add().
        ended = self._last_now if clock is None else max(clock, self._last_now)
        elapsed = ended - self.started
        valid_pct = self.valid / self.count * 100 if self.count else 0.
        hz = self.count / elapsed if elapsed > 0 else 0.
        return (
            f"耗时 {elapsed:.1f} s · 样本 {self.count} · 识别有效率 {valid_pct:.1f}% · "
            f"检测帧率 {hz:.1f} Hz · 最大帧龄 {self.max_age_ms:.0f} ms · "
            f"最长间隔 {self.max_gap_ms:.0f} ms · 最大横偏 {self.max_offset_pct:.1f}%"
            "（帧龄为本机接收后，非端到端）"
        )
