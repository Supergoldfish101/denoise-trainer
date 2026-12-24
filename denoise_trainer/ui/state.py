"""What the window knows, read from the small files the worker leaves behind."""

from __future__ import annotations

import shutil
from pathlib import Path

from ..presets import PRESETS, SHOWN
from ..store import Settings, data_dir, read_json


class State:
    def __init__(self):
        self.settings = Settings()
        self.reload()

    def reload(self) -> None:
        d = data_dir()
        self.photos = read_json(d / "photos.json") or {}
        self.index = read_json(self.settings.cache / "cache.json") or {}
        self.speed = read_json(d / "speed.json") or {}
        self.compare = read_json(d / "compare" / "compare.json") or {}
        self.export = read_json(d / "export.json") or {}
        self.runs = {k: read_json(self.run_folder(k) / "run.json") or {} for k in SHOWN}

    @staticmethod
    def run_folder(key: str) -> Path:
        return data_dir() / "runs" / key

    @property
    def needs(self) -> dict[str, dict]:
        return {n["key"]: n for n in self.photos.get("needs", [])}

    def files(self, role: str) -> list[dict]:
        return [p for p in self.photos.get("photos", []) if p["role"] == role]

    @property
    def scanned(self) -> bool:
        return bool(self.photos.get("photos"))

    @property
    def prepared(self) -> bool:
        return bool(self.index.get("clean")) and self.index.get("complete", False)

    @property
    def best_run(self) -> str | None:
        """The run to export: the last one the user worked on that has a save."""
        have = [k for k in SHOWN if self.runs[k].get("samples")]
        chosen = self.settings.get("preset")
        return chosen if chosen in have else (have[-1] if have else None)

    def part(self, key: str) -> float:
        r = self.runs.get(key) or {}
        return r.get("samples", 0) / PRESETS[key].samples

    def forget_run(self, key: str) -> None:
        """Delete the app's own saves of one run (never photos)."""
        shutil.rmtree(self.run_folder(key), ignore_errors=True)
        self.reload()
