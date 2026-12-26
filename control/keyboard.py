import ctypes

from .motion import DIRECTIONS

VK = {key: ord(key) for key in DIRECTIONS | set("QE123")}
VK.update(SPACE=0x20, ESC=0x1B, SHIFT=0x10, CTRL=0x11, ALT=0x12,
          LWIN=0x5B, RWIN=0x5C, LEFT=0x25, UP=0x26, RIGHT=0x27, DOWN=0x28)
ALIASES = {"LEFT": "A", "UP": "W", "RIGHT": "D", "DOWN": "S", "Q": "J", "E": "L"}
MODIFIERS = {"SHIFT", "CTRL", "ALT", "LWIN", "RWIN"}


class WindowsKeyboard:
    def __init__(self):
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._pressed = user32.GetAsyncKeyState
        self._pressed.argtypes = [ctypes.c_int]
        self._pressed.restype = ctypes.c_short
        self._foreground = user32.GetForegroundWindow
        self._foreground.restype = ctypes.c_void_p

    def foreground(self, hwnd: int) -> bool:
        return self._foreground() == hwnd

    def read(self) -> set[str]:
        return {ALIASES.get(key, key) for key, code in VK.items() if self._pressed(code) & 0x8000}
