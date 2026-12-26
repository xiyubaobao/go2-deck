"""Go2 native avoidance. Only the WebRTC thread performs device I/O."""
import asyncio
import json
from time import monotonic

from control.motion import ZERO
from .errors import LinkError, describe_error

AVOID = "rt/api/obstacles_avoid/request"
SET, GET, MOVE, SOURCE = 1001, 1002, 1003, 1004
POLL_INTERVAL = .30
POLL_TIMEOUT = .5
MAX_AGE = 1.0
CLAIMS = ("接管", "手动接管")


def move_packet(v, request_id):
    return json.dumps({"type": "msg", "topic": AVOID, "data": {
        "header": {"identity": {"id": request_id, "api_id": MOVE},
                   "policy": {"priority": 0, "noreply": True}},
        "parameter": json.dumps({"x": v.vx, "y": v.vy, "yaw": v.yaw, "mode": 0},
                                allow_nan=False),
        "binary": []
    }})


class Avoidance:
    """One per session. A pending or unconfirmed grant never permits movement."""
    def __init__(self, client):
        self.client = client
        self.enabled = None
        self.action = "查询"
        self.wanted = False
        self.claimed = False
        self.granted = False
        self.checked = 0.
        self._task = None

    @property
    def ready(self):
        return (self.granted and self.wanted and self.enabled is True
                and monotonic() - self.checked < MAX_AGE)

    def _can_request(self, action):
        return self.client.ready_for_manual() if action == "手动接管" else self.client.ready_to_arm()

    def request(self, action):
        c = self.client
        with c._lock:
            if (self.action or self.claimed or self.wanted or c._moving or c._pending
                    or c._quit.is_set() or not self._can_request(action)):
                return False
            if action in CLAIMS:
                if self.enabled is not True:
                    return False
                self.wanted = True
            elif action not in ("开启", "关闭", "查询"):
                return False
            self.action = action
            return True

    def relinquish(self):
        with self.client._lock:
            self.wanted = False

    async def _read(self, timeout=2):
        data = await self.client._rpc(AVOID, GET, timeout)
        if isinstance(data, str):
            data = json.loads(data)
        value = data.get("enable") if isinstance(data, dict) else None
        if type(value) is not bool:
            raise ValueError("invalid avoidance state")
        self.enabled = value
        self.checked = monotonic()
        return value

    async def _configure(self, action):
        c = self.client
        try:
            if action in ("开启", "关闭"):
                if not c.ready_to_arm() or c._quit.is_set():
                    raise RuntimeError("no longer stationary")
                await c._rpc(AVOID, SET, 2, {"enable": action == "开启"})
            enabled = await self._read()
            c.log("INFO", "原生避障开关回读 · " + ("开启" if enabled else "关闭"))
            if action in ("开启", "关闭") and enabled != (action == "开启"):
                c.log("WARN", "原生避障开关与请求不符，以回读为准")
            if action not in CLAIMS or not enabled or not self.wanted or c._quit.is_set():
                return
            if not self._can_request(action):
                c.log("WARN", "控制条件变化，取消接管")
                return
            # A timeout may still mean the device changed command source.
            self.claimed = True
            await c._rpc(AVOID, SOURCE, 1, {"is_remote_commands_from_api": True})
            if not self.wanted or c._quit.is_set():
                return
            if await self._read(POLL_TIMEOUT) and self.wanted and self._can_request(action):
                self.granted = True
                c.log("INFO", "避障控制权请求成功，已复查开关")
        except Exception as exc:
            self.enabled = None
            c.log("WARN", f"原生避障{action}失败，保持锁定 · {describe_error(exc)}")
        finally:
            if action in CLAIMS and not self.granted:
                self.wanted = False
            self.action = ""

    async def _monitor(self):
        start = monotonic()
        try:
            if not await self._read(POLL_TIMEOUT):
                self.client.log("ERROR", "设备避障开关已关闭，停止控制")
            elif monotonic() - start >= .25:
                self.client.log("WARN", f"避障复查延迟 {(monotonic()-start)*1000:.0f} ms")
        except Exception as exc:
            self.enabled = None
            self.client.log("ERROR", f"避障复查失败（{(monotonic()-start)*1000:.0f} ms） · {describe_error(exc)}")

    def zero(self):
        # Do not let a failed zero packet suppress StopMove or source release.
        for _ in range(3):
            try:
                self.client._send_velocity(ZERO)
            except Exception:
                self.client.log("ERROR", "避障零速度发送异常，请检查实机")

    async def _release(self):
        self.granted = False
        self.zero()
        try:
            await self.client._rpc(AVOID, SOURCE, 1, {"is_remote_commands_from_api": False})
        except Exception as exc:
            self.client.log("ERROR", "归还控制权失败 · " + describe_error(exc))
            raise RuntimeError("release failed") from None
        self.claimed = False
        self.client.log("INFO", "已收到归还避障控制权回执")

    def advance(self):
        """Called from the worker pump. Never await a poll on the motion path."""
        c = self.client
        if self.granted and self.wanted and not self.ready:
            age = (monotonic() - self.checked) * 1000
            if self.enabled is True:
                self.enabled = None
            c.inhibit_motion(f"避障状态失效，上次确认距今 {age:.0f} ms")
        if self._task:
            if not self._task.done():
                return
            if self._task.exception():
                raise LinkError("控制权归还未确认，请立即检查设备")
            self._task = None
        if self.claimed and not self.wanted:
            if not c._moving and not c.stopping:
                self._task = asyncio.create_task(self._release())
            elif c.stopping and self.granted and monotonic() - self.checked >= POLL_INTERVAL:
                self._task = asyncio.create_task(self._monitor())
        elif self.action:
            self._task = asyncio.create_task(self._configure(self.action))
        elif self.granted and monotonic() - self.checked >= POLL_INTERVAL:
            self._task = asyncio.create_task(self._monitor())

    async def close(self):
        self.wanted = False
        self.granted = False
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
        if self.claimed:
            try:
                await self._release()
            except Exception:
                self.client.error = "控制权归还未确认，请立即检查设备"
