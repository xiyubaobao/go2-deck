"""Measured-velocity finish segment for a live line trial.

This module deliberately has no transport dependency.  It accepts only the
controller's verified velocity feedback and integrates that feedback's time
stamps; commanded speed is never used as a distance estimate.
"""
from math import hypot, isfinite

from .motion import Velocity


class FinishDistance:
    """Bounded, straight finish segment with a conservative early stop point."""

    TARGET_DISTANCE = .50
    NOMINAL_SPEED = .17
    MAX_COMMAND_SPEED = .18
    MAX_FEEDBACK_AGE = .18
    MAX_SAMPLE_GAP = .18
    MAX_CONTROL_GAP = .20
    BRAKE_DECELERATION = .60
    CONTROL_MARGIN = .20
    FIXED_MARGIN = .02
    MAX_MEASURED_SPEED = .35
    MAX_LATERAL_SPEED = .05
    MAX_YAW_SPEED = .20
    MAX_LATERAL_DISTANCE = .035
    MAX_TURN_ANGLE = .12
    MIN_PROGRESS_SPEED = .015
    NO_PROGRESS_TIME = .45
    MAX_DURATION = 8.0

    def __init__(self, now, stamp, measured):
        self.distance = 0.0
        self.reason = ""
        self.finished = False
        self._last_now = self._number(now, "控制时钟无效")
        self._last_stamp = self._number(stamp, "速度反馈时间戳无效")
        self._last_velocity = self._validate_measurement(measured)
        self._lateral_distance = self._turn_angle = 0.
        self._started = self._last_now
        self._still_since = self._last_stamp if measured.vx <= self.MIN_PROGRESS_SPEED else None
        self._validate_clock(self._last_now, self._last_stamp)

    @staticmethod
    def _number(value, message):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
            raise ValueError(message)
        return float(value)

    def _validate_clock(self, now, stamp):
        if now < 0 or stamp < 0:
            self._finish("收尾失败：时钟无效")
        if stamp > now:
            self._finish("收尾失败：速度反馈时间超前")
        if now - stamp > self.MAX_FEEDBACK_AGE:
            self._finish("收尾失败：速度反馈已过期")

    def _validate_measurement(self, measured):
        if not isinstance(measured, Velocity):
            self._finish("收尾失败：速度反馈格式无效")
        values = (measured.vx, measured.vy, measured.yaw)
        if not all(isinstance(value, (int, float)) and not isinstance(value, bool)
                   and isfinite(value) for value in values):
            self._finish("收尾失败：速度反馈不是有限数")
        vx, vy, yaw = map(float, values)
        if vx < -.02 or hypot(vx, vy) > self.MAX_MEASURED_SPEED:
            self._finish("收尾失败：前进速度异常")
        if abs(vy) > self.MAX_LATERAL_SPEED:
            self._finish("收尾失败：横向速度异常")
        if abs(yaw) > self.MAX_YAW_SPEED:
            self._finish("收尾失败：转向速度异常")
        return Velocity(vx, vy, yaw)

    def _finish(self, reason):
        self.finished = True
        self.reason = str(reason)
        raise ValueError(self.reason)

    def _stop_distance(self, speed, feedback_age):
        # Reserve braking distance plus one feedback/control period and a small
        # fixed margin.  This is an image-independent safety estimate, not a
        # promise of the robot's physical stopping point.
        return (self.FIXED_MARGIN + speed * (self.CONTROL_MARGIN + feedback_age)
                + speed * speed / (2.0 * self.BRAKE_DECELERATION))

    def advance(self, now, stamp, measured, speed_limit):
        """Consume one feedback sample and return a bounded straight command.

        Repeated timestamps return the same safe command and add no distance.
        Every failure latches ``finished`` so a caller cannot resume by sending
        another sample.
        """
        if self.finished:
            raise ValueError(self.reason or "收尾已结束")
        try:
            now = self._number(now, "控制时钟无效")
            stamp = self._number(stamp, "速度反馈时间戳无效")
            speed_limit = self._number(speed_limit, "档位速度上限无效")
        except ValueError as exc:
            self._finish("收尾失败：" + str(exc))
        if speed_limit <= 0:
            self._finish("收尾失败：档位速度上限无效")
        if now < self._last_now:
            self._finish("收尾失败：控制时钟倒退")
        if stamp < self._last_stamp:
            self._finish("收尾失败：速度反馈时间戳倒退")
        if now - self._last_now > self.MAX_CONTROL_GAP:
            self._finish("收尾失败：控制周期中断")
        self._validate_clock(now, stamp)
        velocity = self._validate_measurement(measured)
        if now - self._started > self.MAX_DURATION:
            self._finish("收尾失败：收尾超时")
        if stamp == self._last_stamp:
            # A duplicate sample is not a new distance observation, but its
            # current age still has to satisfy the freshness gate above.
            if velocity != self._last_velocity:
                self._finish("收尾失败：同一时间戳的速度反馈不一致")
            self._last_now = now
            return self._command(now, stamp, velocity, speed_limit)
        if stamp - self._last_stamp > self.MAX_SAMPLE_GAP:
            self._finish("收尾失败：速度反馈间隔过长")
        dt = stamp - self._last_stamp
        previous = self._last_velocity
        self.distance += (hypot(previous.vx, previous.vy) + hypot(velocity.vx, velocity.vy)) * .5 * dt
        self._lateral_distance += (abs(previous.vy) + abs(velocity.vy)) * .5 * dt
        self._turn_angle += (abs(previous.yaw) + abs(velocity.yaw)) * .5 * dt
        self._last_stamp, self._last_velocity, self._last_now = stamp, velocity, now
        if self._lateral_distance > self.MAX_LATERAL_DISTANCE:
            self._finish("收尾失败：累计横向偏移过大")
        if self._turn_angle > self.MAX_TURN_ANGLE:
            self._finish("收尾失败：累计转向过大")
        if velocity.vx <= self.MIN_PROGRESS_SPEED:
            if self._still_since is None:
                self._still_since = stamp
            if stamp - self._still_since >= self.NO_PROGRESS_TIME:
                self._finish("收尾失败：长时间没有前进")
        else:
            self._still_since = None
        return self._command(now, stamp, velocity, speed_limit)

    def _command(self, now, stamp, velocity, speed_limit):
        speed = max(hypot(velocity.vx, velocity.vy), self.NOMINAL_SPEED)
        stop_before = self.TARGET_DISTANCE - self._stop_distance(speed, now - stamp)
        if self.distance >= stop_before:
            self._finish("收尾完成：已达到预留制动距离")
        return Velocity(min(self.NOMINAL_SPEED, self.MAX_COMMAND_SPEED, speed_limit), 0., 0.)


__all__ = ["FinishDistance"]
