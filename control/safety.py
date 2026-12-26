from collections import deque
from enum import Enum
from math import isfinite
from time import monotonic

from communication.base import Client
from .keyboard import MODIFIERS
from .motion import DEFAULT_PROFILES, DIRECTIONS, GEAR_NAMES, ZERO, ramp_following

PERIOD_MS = 20
MAX_GAP = 0.20
MAX_AGE = 0.60
MAX_CLAIM_WAIT = 1.0


class State(Enum):
    OFFLINE = "未连接"
    CONNECTING = "连接中"
    LOCKED = "待命"
    STARTING = "实走接管中"
    MOVING = "运动中"
    FAULT = "故障锁定"


class Controller:
    """Single writer for all motion commands. Call tick using monotonic seconds."""

    def __init__(self, client: Client, log=lambda level, message: None, profiles=DEFAULT_PROFILES):
        self.client = client
        self.log = log
        self.profiles = profiles
        self.gear = 1
        self.state = State.OFFLINE
        self.target = self.measured = ZERO
        self.started = self.last_tick = None
        self.sent = deque()
        self.fault_reason = ""
        self.last_lock_reason = ""
        self._reset_input()
        self.following = None
        self.follow_started = None

    def _reset_input(self):
        self.manual_ready = False
        self._manual_request = False
        self.manual_control = False

    @property
    def authorized(self):
        return self._manual_request or self.active

    def start_following(self, tracker, now):
        """Request one run. The tick loop alone can turn a grant into movement."""
        if (self.state != State.LOCKED or self.authorized or self.client.stopping
                or not self.client.connected or not self.client.ready_to_arm()):
            return False
        try:
            if self.client.real:
                from .line_trial import LineTrial
                if (not isinstance(tracker, LineTrial) or tracker.client is not self.client
                        or tracker.walk_started is not None or tracker.closed
                        or not 0 <= now - tracker.requested_at < MAX_CLAIM_WAIT):
                    return False
                tracker.check(now)
                tracker.bind_profile(self.speeds)
                guard = self.client.avoidance
                if self.manual_control:
                    if not guard.ready:
                        return False
                elif not guard.request("接管"):
                    return False
            else:
                tracker.command(now)
        except ValueError:
            return False
        self._reset_input()
        self.last_lock_reason = ""
        self.state = State.STARTING
        self.last_tick = now
        self.following = tracker
        self.follow_started = None if self.client.real else now
        config = tracker.config
        self.client.motion_timeout = None if config.duration is None else config.duration + .1
        mode = f"{self.gear} 档 · 持续运行" if config.duration is None else f"时限 {config.duration:.0f} s"
        self.log("INFO", f"请求视觉循迹 · {mode} · 前进 {config.speed:.2f} m/s · "
                 f"转向 {config.turn_limit:.2f} rad/s · 当前设备步态")
        return True

    @property
    def active(self):
        return self.state in (State.STARTING, State.MOVING)

    @property
    def speeds(self):
        return self.profiles[self.gear - 1]

    @property
    def can_shift(self):
        return (self.state in (State.LOCKED, State.MOVING) and self.following is None
                and self.client.connected and (not self.client.stopping or self.manual_control))

    def select_gear(self, gear):
        if gear not in (1, 2, 3) or not self.can_shift:
            return False
        if gear != self.gear:
            self.gear = gear
            self.log("INFO", f"切换至 {gear} 档 · {GEAR_NAMES[gear - 1]}，前进 {self.speeds.forward:.2f} m/s")
        return True

    def connect(self, now):
        if self.state != State.OFFLINE:
            return
        try:
            self.client.connect(now)
        except Exception as error:
            self._fault(f"连接失败：{error}", try_stop=False)
            return
        if self.client.real:
            self.state = State.CONNECTING
            self.log("INFO", "正在连接 Go2，等待模式及速度反馈")
            return
        self._connected()

    def _connected(self):
        self.gear = 1
        self.state = State.LOCKED
        self.last_tick = None
        self._reset_input()
        self.fault_reason = ""
        self.log("INFO", self.client.name + "已连接，避障就绪后可按方向键驾驶")

    def disconnect(self):
        self.lock("断开连接")
        self.client.disconnect()
        self.state = State.OFFLINE
        self.gear = 1
        self.measured = ZERO
        self.sent.clear()
        self.log("INFO", "已请求断开" + self.client.name)

    def _end_following(self):
        if self.client.real and self.following is not None:
            self.following.closed = True
        self.following = self.follow_started = None
        self.client.motion_timeout = None

    def _stop(self):
        self.target = ZERO
        self.started = None
        self.sent.clear()
        try:
            return self.client.stop()
        except Exception:
            return False
        finally:
            self._end_following()

    def _fault(self, reason, *, try_stop=True):
        self._reset_input()
        self.state = State.FAULT
        if try_stop:
            if not self._stop():
                reason += "，停止未确认"
        else:
            self._end_following()
        self._relinquish()
        self.fault_reason = reason
        self.log("ERROR", reason + "，请检查后重新连接")

    def _relinquish(self):
        if self.client.real and self.client.avoidance is not None:
            self.client.avoidance.relinquish()

    def lock(self, reason, *, released=False):
        pending = self._manual_request
        self._reset_input()
        if not self.active:
            self._relinquish()
            if pending:
                self.log("INFO" if released else "WARN", "取消手动接管 · " + reason)
            return
        self.state = State.LOCKED
        self.last_lock_reason = reason
        if not self._stop():
            self._fault("停止未确认", try_stop=False)
            return
        self._relinquish()
        self.log("INFO" if released else "WARN", "已请求停止 · " + reason)

    def _start_when_ready(self, now):
        trial, guard = self.following, self.client.avoidance
        try:
            if now - trial.requested_at >= MAX_CLAIM_WAIT:
                raise ValueError("实走接管超时")
            if not guard.wanted or guard.enabled is not True:
                raise ValueError("实走接管失败")
            if not guard.ready:
                trial.check(now)
                return False
            trial.begin_walk(now)
        except ValueError as exc:
            self.lock(str(exc))
            return False
        self.follow_started = now
        self.log("INFO", f"已取得避障控制权，按 {self.gear} 档开始循迹实走")
        return True

    def _manual_command(self, keys):
        directions = keys & DIRECTIONS
        command = self.speeds.command(directions)
        guard = self.client.avoidance if self.client.real else None
        if self.client.real and (guard is None or guard.enabled is not True
                                 or self.manual_control and not guard.ready
                                 or self._manual_request and not guard.wanted):
            if self.authorized or self.manual_control:
                self.lock("避障控制未就绪")
            self.manual_ready = not directions
            return None
        if command == ZERO:
            if self._manual_request and not directions:
                self.lock("运动输入归零", released=True)
            elif self.state == State.MOVING:
                # Stop the robot, but keep the verified source for the next key.
                self.state = State.LOCKED
                if not self._stop():
                    self._fault("停止未确认", try_stop=False)
                    return None
                self.log("INFO", "运动输入归零，已请求停车")
            if not directions:
                self.manual_ready = True
            return None
        if not self.manual_ready:
            return None
        if guard is None or self.manual_control:
            return command
        if not self._manual_request:
            if guard.action or guard.claimed or not guard.request("手动接管"):
                return None
            self._manual_request = True
            self.log("INFO", "手动驾驶，正在接管避障控制")
        if not guard.ready:
            return None
        self._manual_request = False
        self.manual_control = True
        return command

    def tick(self, now: float, keys: set[str], focused=True, *, pause=""):
        if self.state in (State.OFFLINE, State.FAULT):
            return
        if self.state == State.CONNECTING:
            if self.client.connecting:
                return
            if not self.client.connected:
                self._fault(self.client.error or "连接失败", try_stop=False)
                return
            self._connected()
        gap = 0 if self.last_tick is None else now - self.last_tick
        self.last_tick = now
        if not self.client.connected:
            self._fault(self.client.error or self.client.name + "连接中断")
            return
        inhibited = pause or not focused or bool(keys & ({"SPACE", "ESC"} | MODIFIERS))
        if inhibited:
            self.lock(pause or ("窗口失焦" if not focused else "停止键或修饰键"))
            if self.state == State.FAULT:
                return
        elif (self.authorized or self.manual_control or keys & DIRECTIONS) and not 0 <= gap <= MAX_GAP:
            self.lock("控制循环超时")
            return
        try:
            stamp, self.measured = self.client.feedback(now)
            # The WebRTC thread can publish between the keyboard poll and this snapshot.
            checked_at = monotonic() if self.client.real and stamp > now else now
            if checked_at - now > MAX_GAP:
                self.lock("控制循环超时")
                return
            age = checked_at - stamp
            if self.client.real and (self.client.feedback_missing or age > MAX_AGE):
                self.lock("速度反馈延迟，等待恢复")
                return
            if not -.02 <= age <= MAX_AGE or not all(
                isfinite(value) for value in vars(self.measured).values()
            ):
                self._fault("速度反馈超时或无效")
                return
        except Exception as error:
            self._fault(f"读取反馈失败：{error}")
            return
        if inhibited:
            return
        if self.client.stopping:
            # Normal key-up is not a fault. Never queue a direction while awaiting StopMove.
            if not self.manual_control or not self.client.avoidance.ready or self.client.stop_warning:
                self.lock("正在停车")
            return
        if self.following and keys & DIRECTIONS:
            self.lock("手动运动键介入，取消实走")
            return
        if self.following and self.follow_started is None and not self._start_when_ready(now):
            return
        if (self.following and self.following.config.duration is not None
                and now - self.follow_started >= self.following.config.duration):
            self.lock("循迹任务到达时限")
            return
        if self.following:
            try:
                if self.client.real:
                    command = self.following.command(checked_at, feedback=(stamp, self.measured))
                else:
                    command = self.following.command(now)
            except ValueError as exc:
                self.lock(str(exc))
                return
            if not self.client.real or self.following.finish is None:
                command = ramp_following(self.target, command, gap, self.following.result.brake_promptly)
        else:
            command = self._manual_command(keys)
            if command is None:
                return
        if command == ZERO:
            if self.state == State.MOVING:
                self.lock("循迹速度归零")
            return
        try:
            self.client.move(command)
        except Exception as error:
            if self.client.real and self.client.connected and (
                    not self.client.avoidance.ready or self.client.feedback_missing):
                self.lock("运动条件已变化")
                return
            self._fault(f"运动指令发送失败：{error}")
            return
        if self.state != State.MOVING:
            self.started = now
            self.state = State.MOVING
        if command != self.target:
            self.log("MOVE", f"目标速度   VX {command.vx:+.2f}   VY {command.vy:+.2f}   Yaw {command.yaw:+.2f}")
        self.target = command
        self.sent.append(now)
        while self.sent and self.sent[0] <= now - 1:
            self.sent.popleft()
