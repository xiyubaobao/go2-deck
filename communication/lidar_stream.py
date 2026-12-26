"""Go2 live LiDAR preview. No motion or obstacle-avoidance service commands."""
import asyncio
from collections import deque
from dataclasses import dataclass
import json
from math import atan2, hypot, isfinite
from time import monotonic

import numpy as np

from .lidar import Pose, Scan, project

CLOUD = "rt/utlidar/voxel_map_compressed"
POSE = "rt/utlidar/robot_pose"
SWITCH = "rt/utlidar/switch"
FIRST_TIMEOUT = 6.
STALE_AFTER = 1.
MAX_SKEW = .1
INTERVAL = .1


@dataclass(frozen=True)
class RadarFrame:
    scan: Scan
    received: float
    hz: int
    timing: str


def _header(data):
    header = data.get("header", {})
    name = str(data.get("frame_id") or header.get("frame_id", "")).lstrip("/")
    stamp = data.get("stamp", header.get("stamp"))
    if isinstance(stamp, dict):
        stamp = float(stamp["sec"]) + float(stamp.get("nanosec", 0)) * 1e-9
    elif stamp is not None:
        stamp = float(stamp)
        # Some Go2 voxel messages round epoch seconds to whole seconds or worse.
        if stamp.is_integer() and stamp > 1e8:
            stamp = None
    if stamp is not None and (not isfinite(stamp) or stamp <= 0):
        stamp = None
    return name, stamp


def parse_pose(message):
    data = message["data"]
    for _ in range(4):
        if isinstance(data, str):
            data = json.loads(data)
        elif isinstance(data, dict) and "data" in data and "pose" not in data:
            data = data["data"]
        else:
            break
    name, stamp = _header(data)
    pose = data.get("pose", data)
    pose = pose.get("pose", pose)
    pos, q = pose["position"], pose["orientation"]
    x, y = float(pos["x"]), float(pos["y"])
    a, b, c, d = (float(q.get("x", 0)), float(q.get("y", 0)), float(q["z"]), float(q["w"]))
    norm = hypot(a, b, c, d)
    if not (.9 < norm < 1.1 and isfinite(x) and isfinite(y)):
        raise ValueError("invalid pose")
    yaw = atan2(2*(d*c + a*b), norm*norm - 2*(b*b + c*c))
    return name, stamp, Pose(x, y, yaw)


def match_pose(data, received, poses):
    name, stamp = _header(data)
    if name != "odom":
        return None, "坐标未确认"
    best, timing, skew = None, "位姿未同步", MAX_SKEW
    for arrival, (frame, time, pose) in reversed(poses):
        if frame != name or abs(arrival - received) > MAX_SKEW:
            continue
        stamped = stamp is not None and time is not None
        delta = abs(stamp - time) if stamped else abs(arrival - received)
        if delta <= skew:
            best, skew = pose, delta
            timing = "设备时间" if stamped else "接收时间"
    return best, timing


class DeferredDecoder:
    """The SDK calls decode synchronously before dispatching subscriptions."""
    def __init__(self, previous):
        self.previous = previous

    def decode(self, payload, data):
        if "src_size" in data and "origin" in data and "resolution" in data:
            return {"compressed": payload}
        return self.previous.decode(payload, data)


def decode_scan(data, pose):
    body = data["data"]
    if "compressed" in body:
        from unitree_webrtc_connect.lidar.lidar_decoder_native import LidarDecoder
        size, resolution = data["src_size"], data["resolution"]
        origin = np.asarray(data["origin"], dtype=float)
        if (type(size) is not int or not 0 < size <= 262144 or not .001 <= resolution <= 1
                or origin.shape != (3,) or not np.isfinite(origin).all()):
            raise ValueError("invalid voxel metadata")
        body = LidarDecoder().decode(body["compressed"], data)
    points = np.asarray(body["points"])
    if points.ndim == 1:
        points = points.reshape(-1, 3)
    scan = project(points, pose)
    # Keep Qt's point conversion bounded even for dense rooms. Preserve the nearest point.
    if len(scan.xy) > 3200:
        order = np.argsort(np.hypot(*scan.xy.T))
        sample = np.linspace(0, len(order)-1, 3200, dtype=int)
        scan = Scan(scan.total, scan.xy[order[sample]], pose, scan.nearest)
    return scan


class LidarStream:
    def __init__(self, log):
        self.log = log
        self.available = self.enabled = False
        self.message = "雷达通道不可用"
        self.frame = None
        self._channel = self._loop = self._task = None
        self._subscriptions = {}
        self._poses = deque(maxlen=80)
        self._times = deque(maxlen=120)
        self._pending = None
        self._traffic = None
        self._last_pose_log = 0.
        self._decoder = None

    def attach(self, channel):
        pub = getattr(channel, "pub_sub", None)
        if not (callable(getattr(channel, "disableTrafficSaving", None)) and
                all(callable(getattr(pub, op, None)) for op in
                    ("subscribe", "unsubscribe", "publish_without_callback"))):
            self.log("WARN", "通信库缺少雷达订阅接口")
            return
        self._channel = channel
        self._loop = asyncio.get_running_loop()
        self.available = True
        self.message = "雷达预览已关闭"

    def request(self, enabled):
        if self.available:
            try:
                self._loop.call_soon_threadsafe(self._switch, enabled)
            except RuntimeError:
                pass

    def _switch(self, enabled):
        if not self.available or enabled == self.enabled:
            return
        if not enabled:
            self._stop("雷达预览已关闭")
            return
        self.enabled = True
        self.message = "等待雷达首帧…"
        self.log("INFO", "请求订阅雷达点云与位姿")
        self._task = asyncio.create_task(self._run())

    def _stop(self, message):
        self.enabled = False
        self.frame = self._pending = None
        self._poses.clear()
        self._times.clear()
        self.message = message
        if self._task and self._task is not asyncio.current_task():
            self._task.cancel()
        self._task = None
        pub = self._channel.pub_sub
        for topic, callback in self._subscriptions.items():
            try:
                pub.unsubscribe(topic)
            except Exception:
                self.log("WARN", "雷达取消订阅未确认")
            # v2.3.0 sends unsubscribe but retains the local callback.
            callbacks = getattr(pub, "subscriptions", None)
            if isinstance(callbacks, dict) and callbacks.get(topic) is callback:
                callbacks.pop(topic)
        self._subscriptions.clear()
        # The robot's LiDAR may be shared with onboard avoidance. Never send 'off'.
        self.log("INFO", "已停止雷达预览")

    def _pose(self, message):
        try:
            self._poses.append((monotonic(), parse_pose(message)))
        except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
            self._poses.clear()

    def _cloud(self, message):
        now = monotonic()
        self._times.append(now)
        while self._times[0] <= now - 1:
            self._times.popleft()
        self._pending = (now, message, len(self._times))

    def _subscribe(self, topic, handler):
        task = self._task

        def callback(message):
            if self._task is task and self.enabled:
                handler(message)

        self._subscriptions[topic] = callback
        self._channel.pub_sub.subscribe(topic, callback)

    def _notice(self, text):
        if self.message != text:
            self.log("WARN", text)
        self.frame = None
        self.message = text

    async def _prepare_traffic(self):
        # v2.3.0 resolves this unnumbered request by topic. Cancelling its Future
        # on a quick off/on could prevent a later reply from reaching the new reader.
        try:
            return await self._channel.disableTrafficSaving(True) is True
        except Exception as exc:
            self.log("WARN", f"雷达流量设置失败（{type(exc).__name__}）")
            return False

    async def _run(self):
        start = monotonic()
        last = 0.
        sends = 0
        try:
            if self._traffic is None:
                self._traffic = asyncio.create_task(self._prepare_traffic())
            try:
                async with asyncio.timeout(3):
                    ok = await asyncio.shield(self._traffic)
            except TimeoutError:
                self._traffic = None
                self._stop("雷达流量设置超时，请重试")
                self.log("WARN", self.message)
                return
            if not ok:
                self._traffic = None
                self._stop("雷达流量设置失败，请重试")
                self.log("WARN", self.message)
                return
            if self._task is not asyncio.current_task():
                return
            if self._decoder is None and hasattr(self._channel, "decoder"):
                self._decoder = DeferredDecoder(self._channel.decoder)
                self._channel.decoder = self._decoder
            self._subscribe(POSE, self._pose)
            self._subscribe(CLOUD, self._cloud)
            while self.enabled:
                now = monotonic()
                if not last and now - start > FIRST_TIMEOUT:
                    self.log("WARN", "雷达首帧超时，检查设备及固件话题")
                    self._stop("首帧超时，请查看日志并重试")
                    return
                if not self._times and sends < 3 and now - start >= sends * .3:
                    self._channel.pub_sub.publish_without_callback(SWITCH, "on")
                    sends += 1
                if self.frame and now - self.frame.received > STALE_AFTER:
                    self._notice("雷达断流，等待恢复")
                if self._pending:
                    stamp, message, hz = self._pending
                    self._pending = None
                    try:
                        data = message["data"]
                        pose, timing = match_pose(data, stamp, self._poses)
                        scan = await asyncio.to_thread(decode_scan, data, pose)
                    except Exception as exc:
                        self._notice(f"雷达数据无效（{type(exc).__name__}）")
                    else:
                        if monotonic() - stamp <= STALE_AFTER:
                            if not last:
                                self.log("INFO", f"雷达首帧 · {scan.total} 点 · {(monotonic()-start)*1000:.0f} ms")
                            elif not self.frame:
                                self.log("INFO", "雷达数据恢复")
                            if not self.frame or (self.frame.timing != timing and now - self._last_pose_log > 2):
                                self.log("INFO" if pose else "WARN", f"雷达位姿 · {timing}")
                                self._last_pose_log = now
                            self.frame = RadarFrame(scan, stamp, hz, timing)
                            last = stamp
                            self.message = "暂无有效点云" if not len(scan.xy) else timing
                await asyncio.sleep(max(.005, INTERVAL - (monotonic() - now)))
        except Exception as exc:
            self.log("WARN", f"开启雷达失败（{type(exc).__name__}）")
            self._stop("雷达订阅失败，请查看日志并重试")

    def close(self):
        self.available = False
        if self.enabled:
            self._stop("雷达预览已关闭")
        if self._traffic:
            self._traffic.cancel()
            self._traffic = None
        if self._decoder and self._channel.decoder is self._decoder:
            self._channel.decoder = self._decoder.previous
        self._decoder = None
        self._channel = None
