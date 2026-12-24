"""Starts the background worker and passes on what it says."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, Signal

from ..store import ROOT


def python() -> str:
    """The project's own Python. Qt starts it without a console window, because the app has none itself."""
    own = ROOT / ".venv" / "Scripts" / "python.exe"
    return str(own if own.exists() else Path(sys.executable).with_name("python.exe"))


class Runner(QObject):
    """One background task at a time."""

    event = Signal(dict)
    ended = Signal(str, dict)  # task, the last event ({"event": "finished" ...} or {"event": "failed", "text": ...})

    def __init__(self, parent=None):
        super().__init__(parent)
        self.process: QProcess | None = None
        self.task = ""
        self._rest = b""
        self._last: dict | None = None
        self._errors = b""

    @property
    def busy(self) -> bool:
        return self.process is not None

    def start(self, task: str, **args) -> bool:
        if self.busy:
            return False
        p = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUTF8", "1")
        env.remove("PYTHONHOME")
        p.setProcessEnvironment(env)
        p.setWorkingDirectory(str(ROOT))
        p.readyReadStandardOutput.connect(self._read)
        p.readyReadStandardError.connect(self._read_errors)
        p.finished.connect(self._finished)
        p.errorOccurred.connect(self._failed_to_start)
        self.process, self.task, self._rest, self._last, self._errors = p, task, b"", None, b""
        p.start(python(), ["-m", "denoise_trainer.worker", task, "--listen", *(f"{k}={v}" for k, v in args.items() if v is not None)])
        return True

    def tell(self, order: str) -> None:
        if self.process:
            self.process.write((order + "\n").encode())

    def stop(self) -> None:
        self.tell("stop")

    def wait(self, ms: int) -> bool:
        return self.process is None or self.process.waitForFinished(ms)

    def _read(self) -> None:
        self._rest += bytes(self.process.readAllStandardOutput())
        *lines, self._rest = self._rest.split(b"\n")
        for line in lines:
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("event") in ("finished", "failed"):
                self._last = e
            else:
                self.event.emit(e)

    def _read_errors(self) -> None:
        self._errors = (self._errors + bytes(self.process.readAllStandardError()))[-4000:]

    def _failed_to_start(self, error) -> None:
        if error == QProcess.FailedToStart:
            self._end({"event": "failed", "text": "The background worker could not start. Close the app and open it with “Open Denoise Trainer.cmd”, which repairs the setup."})

    def _finished(self, code: int, _status) -> None:
        self._read()
        self._end(self._last or {"event": "failed", "text": f"The background worker stopped unexpectedly (code {code}). "
                                 "Your last save is safe. Details are in data\\log.txt."})

    def _end(self, last: dict) -> None:
        if self.process is None:
            return
        if last["event"] == "failed" and self._errors:
            from ..store import data_dir

            with open(data_dir() / "log.txt", "ab") as f:
                f.write(b"\n" + self._errors + b"\n")
        task, p = self.task, self.process
        self.process, self.task = None, ""
        p.deleteLater()
        self.ended.emit(task, last)
