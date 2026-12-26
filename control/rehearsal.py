"""One offline line-following rehearsal. No transport or controller access."""
from math import isfinite

from .line_follow import MAX_FRAME_AGE, LineConfig, LineResult, line_velocity
from .motion import ZERO, Velocity, ramp_following

REQUIRED_FRAMES = 3


class Rehearsal:
    """Advance only on new frames. A stopped run cannot be resumed."""

    def __init__(self, config: LineConfig):
        self.config = config
        self.target: Velocity | None = None
        self.valid_count = 0
        self.reason = ""
        self._received = self._last_now = None

    @property
    def stopped(self):
        return bool(self.reason)

    def _stop(self, reason):
        self.target = None
        self.valid_count = 0
        self.reason = reason

    def update(self, result: LineResult | None, now: float) -> Velocity | None:
        if self.stopped:
            return None
        if not isfinite(now) or (self._last_now is not None and now < self._last_now):
            return self._stop("预演时钟异常")
        self._last_now = now
        if result is None:
            if self._received is not None:
                self._stop("循迹画面或识别结果中断")
            return None

        stamp = result.received
        if not isfinite(stamp) or stamp > now or (self._received is not None and stamp < self._received):
            return self._stop("画面时间戳异常")
        if now > stamp + MAX_FRAME_AGE:
            return self._stop("循迹画面或识别结果过期")
        if not result.valid:
            return self._stop(result.message or "标线识别无效")
        if not isfinite(result.error) or not isfinite(result.heading):
            return self._stop("标线偏差或走向异常")
        if stamp == self._received:
            return self.target
        if self._received is not None and stamp > self._received + MAX_FRAME_AGE:
            return self._stop("画面间隔过长")

        previous, self._received = self._received, stamp
        self.valid_count += 1
        if self.valid_count < REQUIRED_FRAMES:
            return None

        # Match the controller's ramp rates, using replay time instead of UI ticks.
        dt = stamp - previous
        current = self.target or ZERO
        goal = line_velocity(result, self.config, limit_offset=True)
        self.target = ramp_following(current, goal, dt, result.brake_promptly)
        return self.target
