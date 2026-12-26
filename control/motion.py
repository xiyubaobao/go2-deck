from dataclasses import dataclass
from math import hypot
from sys import float_info


@dataclass(frozen=True)
class Velocity:
    vx: float = 0.0
    vy: float = 0.0
    yaw: float = 0.0


ZERO = Velocity()


def ramp_following(current: Velocity, goal: Velocity, dt: float, brake_promptly: bool) -> Velocity:
    """Ramp starts and turns. Respect lower targets at endpoints and sharp bends."""
    def approach(value, target, step):
        return value + max(-step, min(step, target - value))

    vx = approach(current.vx, goal.vx, .6 * dt)
    if brake_promptly:
        vx = min(vx, goal.vx)
    return Velocity(vx, 0., approach(current.yaw, goal.yaw, 1.5 * dt))


DIRECTIONS = frozenset("WSADJL")
GEAR_NAMES = ("低速", "中速", "高速")
AXES = ("forward", "reverse", "lateral", "turn")


@dataclass(frozen=True)
class Speeds:
    forward: float = 0.60
    reverse: float = 0.50
    lateral: float = 0.50
    turn: float = 1.00
    gear: int = 1

    def __post_init__(self):
        if type(self.gear) is not int or self.gear not in (1, 2, 3):
            raise ValueError("未知速度档位")
        for axis in AXES:
            value = getattr(self, axis)
            if type(value) not in (int, float) or not 0 < value <= float_info.max:
                raise ValueError("速度必须为有限正数")

    def command(self, keys: set[str]) -> Velocity:
        x = ("W" in keys) - ("S" in keys)
        y = ("A" in keys) - ("D" in keys)
        z = ("J" in keys) - ("L" in keys)
        scale = max(1.0, hypot(x, y))
        return Velocity(x * (self.forward if x >= 0 else self.reverse) / scale,
                        y * self.lateral / scale, z * self.turn)


DEFAULT_PROFILES = (Speeds(), Speeds(1.00, .65, .65, 1.6, 2), Speeds(1.5, 1.00, 1.00, 2.50, 3))
