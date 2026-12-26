"""A live walk uses the console profile selected at startup for the whole run."""
from dataclasses import replace
from math import isfinite

from .finish_distance import FinishDistance
from .line_follow import MAX_FRAME_AGE, is_white, line_velocity
from .line_metrics import LineMetrics
from .motion import Speeds
from .track_lines import near_stop_y


MAX_OFFSET = .10  # fraction of the image width, not a physical distance


def observation_error(tracker, stream, now):
    """Use identical checks for button availability, takeover and each command."""
    result, frame, latest = tracker.result, tracker.result_frame, stream.frame
    if (result is None or frame is None or latest is None
            or not frame.received == result.received <= latest.received <= now + .02
            or not 0 <= now - result.received <= MAX_FRAME_AGE):
        return "画面或识别结果已过期"
    if not result.valid:
        return result.message or "标线识别无效"
    white = is_white(tracker.config.color)
    if white and (tracker.config.anchor is None or tracker.lost or not result.track
                  or result.track.points != result.points or not result.track.supported(tracker.config.roi_top)
                  or not isfinite(result.track.curvature)):
        return "目标白线未锁定，请重新点选"
    if ((not white and len(result.points) != 7)
            or not all(0 <= x <= 1 and 0 <= y <= 1 for x, y in result.points)
            or not isfinite(result.error) or not isfinite(result.heading)):
        return "中心点不完整或走向异常"
    offset = result.error / 2
    if abs(offset) > MAX_OFFSET:
        side = "右" if offset > 0 else "左"
        return (f"近处标线偏{side} {abs(offset):.1%}，横向偏差超限（上限 {MAX_OFFSET:.0%}）。"
                "请先让画面中线对准近处标线，再启动实走。")
    return ""


class LineTrial:
    """The tracker and session are fixed. Only Controller may dispatch a command."""

    def __init__(self, client, tracker, now):
        self.client = client
        self.stream = client.video
        self.generation = self.stream.generation
        self.tracker = tracker
        self._settings = tracker.config
        self.config = None
        self.requested_at = now
        self.metrics = LineMetrics(now)
        self.walk_started = None
        self.closed = False
        self._last_stamp = None
        self._selection = None
        self._last_now = now
        self.finish = None
        self._end_result = None
        self._last_video = None
        self._approach = None
        self.last_report = None
        self.check(now)

    @property
    def result(self):
        return self.tracker.result

    def bind_profile(self, profile: Speeds):
        if self.config is not None or self.closed:
            raise ValueError("本次循迹已使用")
        self.config = replace(self._settings, speed=profile.forward, turn_limit=profile.turn,
                              duration=None)

    def _check_session(self, now):
        c, stream = self.client, self.stream
        if (self.closed or not c.real or not c.connected or c.stopping or c.feedback_missing
                or c.video is not stream or stream.generation != self.generation
                or not stream.available or not stream.enabled
                or self.tracker.config is not self._settings):
            raise ValueError("连接、视频或识别参数变化")
        if not isfinite(now) or now < self._last_now:
            raise ValueError("测试时钟异常")
        self._last_now = now
        if self.walk_started is None and not c.ready_to_arm():
            raise ValueError("请保持静止并等待速度反馈稳定")

    def check(self, now):
        self._check_session(now)
        result = self.result
        error = observation_error(self.tracker, self.stream, now)
        if result is not None:
            self.metrics.add(result, now)
        if error:
            raise ValueError(error)
        if result.track:
            if self._selection is None:
                self._selection = result.track.selected_at
            elif self._selection != result.track.selected_at:
                raise ValueError("跟踪目标已更换")
        if self._last_stamp is not None and not 0 <= result.received - self._last_stamp <= MAX_FRAME_AGE:
            raise ValueError("识别帧倒退或间隔过长")
        self._last_stamp = result.received
        if self.walk_started is not None:
            self._approach = result if result.approaching_end else None
        return result

    def begin_walk(self, now):
        if self.config is None or self.walk_started is not None or not self.client.avoidance.ready:
            raise ValueError("档位或避障控制未就绪，或实走已启动")
        self.check(now)
        self.walk_started = now
        self.metrics = LineMetrics(now)

    def _finish_command(self, now, feedback):
        """Only a fresh, positively identified end can hand off once to odometry."""
        self._check_session(now)
        result = self.result
        video = self.stream.frame
        if (not self.tracker.lost or result is None or not result.confirmed_end
                or not result.at_endpoint or result.valid or self._selection is None):
            raise ValueError("未确认原线终点，停止实走")
        if (video is None or not -.02 <= now - video.received <= MAX_FRAME_AGE
                or (self._last_video is not None
                    and not 0 <= video.received - self._last_video <= MAX_FRAME_AGE)):
            raise ValueError("收尾视频中断或已过期")
        self._last_video = video.received
        if feedback is None:
            raise ValueError("收尾缺少实测速度反馈")
        stamp, measured = feedback
        if self.finish is None:
            frame, last = self.tracker.result_frame, self._approach
            self.metrics.add(result, now)
            if (frame is None or not frame.received == result.received <= video.received
                    or not 0 <= now - result.received <= MAX_FRAME_AGE
                    or last is None or last.received != result.previous_stamp
                    or not self.walk_started <= last.received < result.received
                    or result.received - last.received > MAX_FRAME_AGE
                    or last.track.selected_at != self._selection
                    or len(last.track.endpoint_history) < 3
                    or last.track.endpoint_history[-3][0] < self.walk_started
                    or result.end_y is None
                    or not near_stop_y(self.config.roi_top) <= result.end_y <= .94):
                raise ValueError("终点与本次实走不连续，停止实走")
            if abs(last.error) / 2 > .06 or abs(last.heading) > .04:
                raise ValueError("终点偏差过大，取消直行收尾")
            if measured.vx < .03:
                raise ValueError("终点处未确认前进，取消里程收尾")
            self.finish = FinishDistance(now, stamp, measured)
            self._end_result = result
        elif result is not self._end_result:
            raise ValueError("收尾期间跟踪结果变化")
        return self.finish.advance(now, stamp, measured, self.config.speed)

    def command(self, now, *, feedback=None):
        if self.walk_started is None:
            raise ValueError("循迹实走未启动")
        if not self.client.avoidance.ready:
            raise ValueError("避障控制未就绪")
        if self.finish is not None or (self.result is not None and self.result.confirmed_end):
            command = self._finish_command(now, feedback)
        else:
            result = self.check(now)
            command = line_velocity(result, self.config, limit_offset=True)
        if not (0 < command.vx <= self.config.speed and command.vy == 0
                and abs(command.yaw) <= self.config.turn_limit):
            raise ValueError("循迹目标超出当前档位")
        return command
