from typing import Protocol

from control.motion import Velocity
from .avoidance import Avoidance


class Client(Protocol):
    """Non-blocking interface. Timestamps use the controller's monotonic clock."""
    connected: bool
    name: str
    real: bool
    connecting: bool
    error: str
    stopping: bool
    motion_timeout: float | None
    feedback_missing: bool
    stop_warning: str
    avoidance: Avoidance | None

    def connect(self, now: float) -> None: ...
    def disconnect(self) -> None: ...
    def ready_to_arm(self) -> bool: ...
    def feedback(self, now: float) -> tuple[float, Velocity]: ...
    def move(self, velocity: Velocity) -> None: ...
    def stop(self) -> bool: ...
