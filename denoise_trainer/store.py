"""Where the app keeps its files, and safe reading and writing of small JSON files."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def data_dir() -> Path:
    """The app's own folder (settings, cache, runs). `DENOISE_TRAINER_DATA` moves it, for tests."""
    d = Path(os.environ.get("DENOISE_TRAINER_DATA") or ROOT / "data")
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_json(path: Path, value) -> None:
    """Replace the file in one step, so a crash or power cut leaves the old one or the new one, never half of one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(value, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    for attempt in range(20):  # another process may have the file open for a moment
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            import time

            time.sleep(0.05)


def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


class Settings:
    """The user's choices: photo folders, cache place, export name."""

    def __init__(self):
        self.path = data_dir() / "settings.json"
        self.values = {"folders": [], "cache": str(data_dir() / "cache"), "polite": False} | (read_json(self.path) or {})

    def __getitem__(self, k):
        return self.values[k]

    def get(self, k, default=None):
        return self.values.get(k, default)

    def __setitem__(self, k, v):
        self.values[k] = v
        write_json(self.path, self.values)

    @property
    def cache(self) -> Path:
        return Path(self.values["cache"])


def free_bytes(path: Path) -> int:
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    return shutil.disk_usage(p).free


def size_text(n: float) -> str:
    for unit in ("bytes", "KB", "MB", "GB", "TB"):
        if n < 1000 or unit == "TB":
            return f"{n:.0f} {unit}" if unit in ("bytes", "KB", "MB") or n >= 100 else f"{n:.1f} {unit}"
        n /= 1000
    return ""


def time_text(seconds: float) -> str:
    s = int(round(seconds))
    if s < 60:
        return f"{s} seconds" if s != 1 else "1 second"
    if s < 3600:
        m = round(s / 60)
        return f"{m} minutes" if m != 1 else "1 minute"
    if s < 36 * 3600:
        h, m = divmod(round(s / 60), 60)
        return f"{h} h {m:02d} min"
    return f"{s / 86400:.1f} days"
