"""Per-run UTF-8 logs. No Qt or file I/O in the producer threads."""
from collections import deque
from datetime import datetime
from pathlib import Path
from uuid import uuid4
from queue import SimpleQueue
import re
from threading import Lock, Thread
from typing import NamedTuple

LOG_DIRECTORY = Path(__file__).resolve().parent / "log"
VIEW_LIMIT = 1000
LEVELS = ("INFO", "MOVE", "WARN", "ERROR")
SENSITIVE = re.compile(
    r"(?i)(?:password|access[_ -]?token|authorization|aes[_ -]?(?:128[_ -]?)?key|密码|令牌|密钥)"
    r"""["']?\s*[:=：]\s*.+|[a-f0-9]{32,}"""
)


class Entry(NamedTuple):
    timestamp: str
    level: str
    message: str

    def line(self):
        return "\t".join(self) + "\n"


def read_tail(path):
    rows = deque(maxlen=VIEW_LIMIT)
    with path.open(encoding="utf-8-sig", errors="replace") as stream:
        for line in stream:
            fields = line.rstrip("\r\n").split("\t", 2)
            if len(fields) == 3 and fields[1] in LEVELS:
                rows.append(Entry(*fields))
    return list(rows)


class StationLog:
    def __init__(self, directory=LOG_DIRECTORY):
        self.directory = directory
        self.physical_directory = directory
        filename = f"go2-{datetime.now():%Y%m%d-%H%M%S-%f}-{uuid4().hex[:10]}.log"
        self.path = directory / filename
        self._rows = deque(maxlen=VIEW_LIMIT)
        self._lock = Lock()
        self._queue = SimpleQueue()
        self._closed = False
        self.count = 0
        self.failure = ""
        self.saved = 0
        self._writer = Thread(target=self._write, name="Go2-Log", daemon=True)
        self._writer.start()

    def append(self, level, message):
        message = SENSITIVE.sub("[已隐藏]", str(message))
        message = " ".join(message.split())[:1024]
        with self._lock:
            if self._closed:
                return
            entry = Entry(datetime.now().isoformat(" ", "milliseconds"), level, message)
            self._rows.append(entry)
            self.count += 1
            if not self.failure:
                self._queue.put(entry)

    def since(self, position):
        with self._lock:
            n = self.count - position
            return self.count, list(self._rows)[-n:] if n > 0 else []

    def _write(self):
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            with self.path.open("x", encoding="utf-8", buffering=1) as stream:
                # Explorer runs outside Store Python's per-app filesystem redirection.
                self.physical_directory = self.path.resolve().parent
                while (row := self._queue.get()) is not None:
                    stream.write(row.line())
                    self.saved += 1
        except OSError as error:
            self.failure = f"自动保存失败（{type(error).__name__}），请手动导出"

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._queue.put(None)
        self._writer.join(timeout=3)
        if self._writer.is_alive():
            self.failure = "写入超时，末尾日志可能未保存"
