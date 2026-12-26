"""Go2 LocalAP / LocalSTA transport. Only the worker touches the data channel."""
import asyncio
from ipaddress import IPv4Address, IPv4Network
import json
import math
import os
from pathlib import Path
import re
from threading import Event, Lock, Thread
from time import monotonic, monotonic_ns

from control.motion import ZERO, Velocity
from .avoidance import Avoidance, move_packet
from .battery import monitor as monitor_battery
from .errors import LinkError, describe_error
from .lidar_stream import LidarStream
from .video import VideoStream


def hotspot_ip(value: str) -> str:
    """Require an explicit LAN address. An empty field must never select LocalAP."""
    try:
        ip = IPv4Address(value.strip())
    except ValueError:
        raise LinkError("请填写移动热点中 Go2 的 IPv4 地址") from None
    if not any(ip in IPv4Network(block) for block in (
        "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"
    )):
        raise LinkError("请填写 Windows 热点分配给 Go2 的局域网地址")
    return str(ip)


def local_connection(ip=None):
    if ip is not None:
        ip = hotspot_ip(ip)
    path = Path(os.environ.get("GO2_KEY_FILE", r"D:\Go2Lab\go2_key_new.txt"))
    try:
        key = path.read_text(encoding="utf-8-sig").strip()
    except (OSError, UnicodeError):
        raise LinkError("无法读取设备密钥文件，请检查 GO2_KEY_FILE") from None
    if not re.fullmatch(r"[a-fA-F0-9]{32}", key):
        raise LinkError("设备密钥格式错误，需 32 位十六进制字符")
    try:
        from unitree_webrtc_connect import UnitreeWebRTCConnection, WebRTCConnectionMethod
    except ImportError:
        raise LinkError("缺少 WebRTC 依赖，请运行 setup.bat") from None
    if ip is not None:
        return UnitreeWebRTCConnection(WebRTCConnectionMethod.LocalSTA, ip=ip, aes_128_key=key)
    return UnitreeWebRTCConnection(WebRTCConnectionMethod.LocalAP, aes_128_key=key)


SPORT = "rt/api/sport/request"
STATE = "rt/lf/sportmodestate"
SWITCHER = "rt/api/motion_switcher/request"
FEEDBACK_LIMIT = .60
FEEDBACK_RESUBSCRIBE_AFTER = 3.
STOP_ACK_TIMEOUT = 2.
STOP_STILL_TIMEOUT = 3.
STOP_WARN_AFTER = 1.5
NO_MOTION_TIMEOUT = 1.5


def stationary(v):
    return math.hypot(v.vx, v.vy) < .03 and abs(v.yaw) < .05


class WebRTCClient:
    name = "Go2 实机"
    real = True

    def __init__(self, factory=None, *, ip=None, log=None):
        self.factory = factory if factory is not None else lambda: local_connection(ip)
        self.log = log or (lambda level, text: None)
        self.video = VideoStream(self.log)
        self.battery: tuple[float, int] | None = None
        self.lidar = LidarStream(self.log)
        self.stage = "初始化"
        self.stage_start = monotonic()
        self.connected = False
        self.connecting = False
        self.error = ""
        self._quit = Event()
        self._lock = Lock()
        self._pending = None
        self.stopping = False
        self.stop_warning = ""
        self._stop_retried = False
        self.feedback_missing = False
        self._resubscribe_attempted = False
        self._moving = False
        self.motion_timeout: float | None = None
        self._feedback = (0., ZERO)
        self._idle_since = None
        self.thread = None
        self.avoidance = Avoidance(self)
        self._request_id = (monotonic_ns() // 1_000_000) % 2147483647

    def connect(self, now):
        if self.thread is not None:
            raise LinkError("请重新创建连接")
        self.connecting = True
        self.thread = Thread(target=self._run, name="Go2-WebRTC", daemon=True)
        self.thread.start()

    def disconnect(self):
        self._quit.set()
        self.stop()
        self.avoidance.relinquish()

    def feedback(self, now):
        return self._feedback

    def move(self, velocity):
        with self._lock:
            if (not self.connected or self.stopping or self._quit.is_set() or not self.avoidance.ready
                    or self.feedback_missing or monotonic() - self._feedback[0] > FEEDBACK_LIMIT):
                raise LinkError("当前无法发送运动指令")
            # Latest sample only. Never drain a backlog after a stall.
            self._pending = (monotonic(), velocity)

    def stop(self):
        with self._lock:
            self._pending = None
            if self._moving:
                self.stopping = True
            return self.connected and not self.error

    def inhibit_motion(self, reason):
        """Latch motion off without tearing down a healthy data channel."""
        with self._lock:
            self._pending = None
            self.avoidance.wanted = False
            if self._moving:
                self.stopping = True
        self.log("WARN", reason + "，停止并锁定，保留通信连接")

    def _check_feedback(self, now):
        age = now - self._feedback[0]
        if age > FEEDBACK_LIMIT and not self.feedback_missing:
            self.feedback_missing = True
            self._idle_since = None
            self.inhibit_motion(f"速度反馈中断，最后一帧距今 {age*1000:.0f} ms")
            self.video.report_gap(now)
        elif age <= FEEDBACK_LIMIT and self.feedback_missing:
            self.feedback_missing = False
            self._resubscribe_attempted = False
            self.log("INFO", "速度反馈已恢复，停稳后请松开运动键再重新按下")

    def _recover_feedback(self, age):
        # A missing telemetry topic need not mean that the data channel is dead.
        # Keep the existing callback live. Never unsubscribe or queue retries.
        if (not self.feedback_missing or age < FEEDBACK_RESUBSCRIBE_AFTER
                or self._resubscribe_attempted or self._quit.is_set()
                or self._moving or self.stopping or self.avoidance.claimed
                or self.avoidance.wanted or getattr(self.pub.channel, "bufferedAmount", 0)):
            return
        self._resubscribe_attempted = True
        try:
            self.pub.subscribe(STATE, self._on_feedback)
        except Exception as exc:
            self.log("WARN", f"重新订阅速度反馈失败（{type(exc).__name__}），保持锁定，等待恢复")
        else:
            self.log("WARN", f"速度反馈中断 {age:.1f} 秒，已请求重新订阅，保持锁定并等待恢复")

    def _on_feedback(self, message):
        try:
            data = message.get("data", message)
            x, y = data["velocity"][:2]
            v = Velocity(float(x), float(y), float(data["yaw_speed"]))
            if not all(map(math.isfinite, vars(v).values())):
                return
            now = monotonic()
            previous = self._feedback[0]
            if previous and now - previous > FEEDBACK_LIMIT:
                # A late frame can arrive before the pump wakes after a loop stall.
                self._check_feedback(now)
                self.log("WARN", f"速度反馈间隔 {(now-previous)*1000:.0f} ms")
            self._feedback = (now, v)
            self._idle_since = (self._idle_since or now) if stationary(v) else None
        except (KeyError, ValueError, TypeError, AttributeError, OverflowError):
            return  # Invalid samples do not renew the watchdog.

    def ready_for_manual(self):
        return (self.connected and not self.stopping and not self.feedback_missing
                and monotonic() - self._feedback[0] < FEEDBACK_LIMIT)

    def ready_to_arm(self):
        since = self._idle_since
        return self.ready_for_manual() and since is not None and monotonic() - since >= 1

    def _run(self):
        try:
            asyncio.run(self._session())
        except Exception as exc:
            self.error = " · ".join(filter(None, (self.error, f"{self.stage}失败 · {describe_error(exc)}")))
            if self.stage == "设备配置与通信库初始化":
                self.log("ERROR", self.error)
        finally:
            self.connected = self.connecting = False

    def _stage(self, stage):
        self.stage = stage
        self.stage_start = monotonic()
        self.log("INFO", f"开始 · {stage}")

    def _done(self):
        self.log("INFO", f"完成 · {self.stage}（{(monotonic() - self.stage_start)*1000:.0f} ms）")

    def _next_id(self):
        # The installed SDK matches responses by ID across all topics.
        self._request_id = self._request_id % 2147483647 + 1
        return self._request_id

    def _send_velocity(self, velocity):
        self.pub.channel.send(move_packet(velocity, self._next_id()))

    async def _rpc(self, topic, api, timeout, parameter=None):
        options = {"api_id": api, "id": self._next_id()}
        if parameter is not None:
            options["parameter"] = parameter
        try:
            result = await asyncio.wait_for(self.pub.publish_request_new(topic, options), timeout)
        finally:
            # SDK 2.3.0 retains cancelled futures and tries to resolve late replies.
            resolver = getattr(self.pub, "future_resolver", None)
            callbacks = getattr(resolver, "pending_callbacks", None)
            if isinstance(callbacks, dict):
                callbacks.pop(options["id"], None)
        data = result["data"]
        code = data["header"]["status"]["code"]
        if type(code) is not int or code != 0:
            raise LinkError(f"设备拒绝请求 {api}，返回码 {code if type(code) is int else '无效'}")
        return data.get("data")

    def _open(self):
        pc = getattr(self.conn, "pc", None)
        return (self.pub.channel.readyState == "open" and self.conn.datachannel.data_channel_opened
                and getattr(pc, "connectionState", None) not in ("failed", "closed")
                and getattr(pc, "iceConnectionState", None) not in ("failed", "closed"))

    async def _init_link(self):
        self._stage("WebRTC 握手")
        await asyncio.wait_for(self.conn.connect(), 40)
        self.video.attach(getattr(self.conn, "video", None))
        self._done()
        self._stage("数据通道验证")
        self.pub = self.conn.datachannel.pub_sub
        async with asyncio.timeout(8):
            while not self._open():
                await asyncio.sleep(.05)
        self._done()
        self._stage("MCF 模式检查")
        mode = await self._rpc(SWITCHER, 1001, 5)
        if isinstance(mode, str):
            mode = json.loads(mode)
        if not isinstance(mode, dict) or mode.get("name") != "mcf":
            raise LinkError("当前设备未处于 MCF 模式，本程序不会自动切换")
        self._done()
        self._stage("等待首帧速度反馈")
        self.pub.subscribe(STATE, self._on_feedback)
        try:
            async with asyncio.timeout(5):
                while not self._feedback[0]:
                    await asyncio.sleep(.05)
        except TimeoutError:
            raise LinkError("未收到有效速度反馈，禁止运动") from None
        self._done()

    async def _stop_and_verify(self):
        start = monotonic()
        self.avoidance.zero()
        self.log("INFO", "发送 StopMove，等待设备回执与静止反馈")
        phase = "StopMove 回执"
        try:
            try:
                await self._rpc(SPORT, 1003, STOP_ACK_TIMEOUT)
            except TimeoutError:
                # A single lost acknowledgement need not destroy the session.
                # Only retry here if we still see fresh, stationary telemetry.
                stamp, measured = self._feedback
                if (self._quit.is_set() or not self.connected or not self._open()
                        or monotonic() - stamp > FEEDBACK_LIMIT or not stationary(measured)):
                    raise
                self.inhibit_motion("StopMove 首次回执超时，已观察到静止，补发一次停车请求")
                self._stop_retried = True
                self.avoidance.zero()
                phase = "StopMove 第二次回执"
                await self._rpc(SPORT, 1003, 1.)
            ack = monotonic()
            phase = "回执后的静止反馈"
            async with asyncio.timeout(STOP_STILL_TIMEOUT):
                while True:
                    stamp, measured = self._feedback
                    if stamp > ack and monotonic() - stamp < FEEDBACK_LIMIT and stationary(measured):
                        break
                    await asyncio.sleep(.02)
        except Exception as exc:
            self.log("ERROR", f"停车确认失败 · {phase} · 总耗时 {(monotonic()-start)*1000:.0f} ms · "
                     f"反馈距今 {(monotonic()-self._feedback[0])*1000:.0f} ms · {describe_error(exc)}")
            raise LinkError("停车未确认，请立即使用原配遥控器接管") from None
        self.log("INFO", f"已收到 StopMove 回执和静止反馈 · 回执 {(ack-start)*1000:.0f} ms · "
                 f"静止等待 {(stamp-ack)*1000:.0f} ms · 总耗时 {(monotonic()-start)*1000:.0f} ms")
        with self._lock:
            self._moving = self.stopping = False
            self._stop_retried = False
            self.stop_warning = ""
            self._pending = None

    async def _wait_for_stop(self):
        # Only the motion dispatch path is paused. Polls must run through BOTH
        # the StopMove RPC and the subsequent wait for fresh, stationary feedback.
        start = monotonic()
        check = asyncio.create_task(self._stop_and_verify())
        try:
            while not check.done():
                now = monotonic()
                self._check_feedback(now)
                self.avoidance.advance()
                if now - start >= STOP_WARN_AFTER and not self.stop_warning:
                    self.stop_warning = "停车仍未确认，请立即用遥控器接管"
                    self.inhibit_motion(self.stop_warning)
                    self.avoidance.zero()
                await asyncio.wait({check}, timeout=.02)
        finally:
            await check

    async def _pump(self):
        last = started = 0.
        limit = None
        unresponsive = None
        while not self._quit.is_set():
            now = monotonic()
            stamp, measured = self._feedback
            if not self._open():
                raise LinkError("WebRTC 数据通道已关闭或验证失效")
            self._check_feedback(now)
            self.avoidance.advance()
            if self.stopping:
                await self._wait_for_stop()
                unresponsive = None
                continue
            if self.feedback_missing:
                self._recover_feedback(now - stamp)
                await asyncio.sleep(.02)
                continue
            # Manual and live vision control both require fresh commands.
            if self._moving and (now - last > .2 or (limit is not None and now - started >= limit)):
                raise LinkError("运动指令超时，控制已锁定")
            with self._lock:
                pending, self._pending = self._pending, None
                if pending and not self.stopping and not self._quit.is_set():
                    if not self.avoidance.ready:
                        # A deadline or a UI lock may have intervened since advance().
                        if self._moving:
                            self.stopping = True
                        self.avoidance.wanted = False
                        continue
                    last, velocity = pending
                    if now - last > .15:
                        raise LinkError("运动输入已过期")
                    if not self._moving:
                        # Only explicitly timed tasks have a duration limit.
                        limit = self.motion_timeout
                        if limit is not None and not (math.isfinite(limit) and 1 <= limit <= 120.1):
                            raise LinkError("运动任务时限无效")
                        started = now
                    self._moving = True
                    self._send_velocity(velocity)
            if self._moving:
                unresponsive = (unresponsive or now) if stationary(measured) else None
                if unresponsive and now - unresponsive > NO_MOTION_TIMEOUT:
                    self.inhibit_motion("持续未检测到运动，请检查障碍物和设备状态")
                    continue
            await asyncio.sleep(.005)

    async def _session(self):
        battery_task = None
        self._stage("设备配置与通信库初始化")
        self.conn = self.factory()
        self._done()
        if self._quit.is_set():
            return
        try:
            init = asyncio.create_task(self._init_link())
            while not init.done() and not self._quit.is_set():
                await asyncio.sleep(.05)
            if self._quit.is_set():
                self.log("INFO", f"已取消连接 · {self.stage}")
                init.cancel()
                await asyncio.gather(init, return_exceptions=True)
                return
            await init
            self.lidar.attach(self.conn.datachannel)
            self.connected = True
            self.connecting = False
            self.stage = "运动通信"
            self.stage_start = monotonic()
            battery_task = asyncio.create_task(monitor_battery(self))
            await self._pump()
        except Exception as exc:
            self.log("ERROR", f"{self.stage}异常，持续 {(monotonic()-self.stage_start):.2f} s · {describe_error(exc)}")
            raise
        finally:
            self.connected = False
            if battery_task:
                battery_task.cancel()
            try:
                if self._moving and not self._stop_retried:
                    await self._stop_and_verify()
            finally:
                await self.avoidance.close()
                self.lidar.close()
                self.video.close()
                if battery_task:
                    await asyncio.gather(battery_task, return_exceptions=True)
                self.battery = None
                try:
                    await asyncio.wait_for(self.conn.disconnect(), 2)
                    self.log("INFO", "WebRTC 会话已关闭")
                except Exception:
                    if not self.error:
                        self.error = "断开连接未确认，请检查设备"
