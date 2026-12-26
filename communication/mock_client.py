from control.motion import ZERO, Velocity


class MockClient:
    """In-memory command echo, with switches for offline fault tests."""
    name = "模拟器"
    real = connecting = stopping = False
    feedback_missing = False
    stop_warning = ""
    error = ""
    avoidance = None
    motion_timeout = None

    def ready_to_arm(self):
        return self.connected

    def __init__(self):
        self.connected = False
        self.velocity = ZERO
        self.timestamp = 0.0
        self.moves = self.stops = 0
        self.freeze_feedback = False
        self.stop_ok = True

    def connect(self, now: float):
        self.connected = True
        self.velocity = ZERO
        self.timestamp = now

    def disconnect(self):
        self.connected = False
        self.velocity = ZERO

    def feedback(self, now: float) -> tuple[float, Velocity]:
        if not self.freeze_feedback:
            self.timestamp = now
        return self.timestamp, self.velocity

    def move(self, velocity: Velocity):
        if not self.connected:
            raise ConnectionError("模拟器断开")
        self.velocity = velocity
        self.moves += 1

    def stop(self) -> bool:
        self.stops += 1
        if not self.connected or not self.stop_ok:
            return False
        self.velocity = ZERO
        return True
