"""Store only the three presets. Never restore an active gear or armed state."""
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from .motion import AXES, Speeds


def validate(profiles):
    if tuple(item.gear for item in profiles) != (1, 2, 3):
        raise ValueError("请配置完整的三个档位")
    return profiles


def load_profiles(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or len(data) != 3:
        raise ValueError("无效的速度配置")
    for row in data:
        if not isinstance(row, dict) or set(row) != {*AXES, "gear"}:
            raise ValueError("速度配置字段错误")
    return validate(tuple(Speeds(**row) for row in data))


def save_profiles(path, profiles):
    data = [asdict(item) for item in validate(profiles)]
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete_on_close=False) as tmp:
        json.dump(data, tmp, indent=2)
        tmp.close()
        Path(tmp.name).replace(path)
