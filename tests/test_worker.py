"""The background worker, run the way the window runs it: as a process, with a pipe for orders that stays open."""

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


class Worker:
    def __init__(self, data: Path, task: str, **args):
        env = os.environ | {"DENOISE_TRAINER_DATA": str(data), "PYTHONUTF8": "1"}
        self.p = subprocess.Popen([sys.executable, "-m", "denoise_trainer.worker", task, "--listen", *(f"{k}={v}" for k, v in args.items())],
                                  cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")
        self.timer = threading.Timer(90, self.p.kill)  # a worker that hangs fails the test and does not hang it
        self.timer.start()

    def events(self):
        for line in self.p.stdout:
            yield json.loads(line)
        self.p.wait()
        self.timer.cancel()
        self.p.stdin.close()

    def order(self, text: str) -> None:
        self.p.stdin.write(text + "\n")
        self.p.stdin.flush()


@pytest.fixture
def data(tmp_path, photo_set):
    folder = tmp_path / "data"
    folder.mkdir()
    (folder / "settings.json").write_text(json.dumps({"folders": [{"path": str(photo_set[0]), "role": "auto", "shutter": ""}]}))
    return folder


def test_scan_and_prepare_finish_while_the_order_pipe_is_open(data):
    before = {f: (f.stat().st_mtime_ns, f.stat().st_size) for f in _photos(data)}
    *_, last = Worker(data, "scan").events()
    assert last["event"] == "finished", last
    found = json.loads((data / "photos.json").read_text())
    assert found["photos"] and not found["problem"] and found["plan"]["bytes_new"] > 0
    *steps, last = Worker(data, "prepare").events()
    assert last["event"] == "finished" and not last["stopped"] and any(e["event"] == "progress" for e in steps)
    assert {f: (f.stat().st_mtime_ns, f.stat().st_size) for f in _photos(data)} == before, "photos must never be touched"


def test_stop_and_a_closed_window_both_end_the_work(data):
    for end in ("order", "close"):
        w = Worker(data, "scan")
        w.order("stop") if end == "order" else w.p.stdin.close()
        *_, last = w.events()
        assert last["event"] == "finished"


def test_a_problem_is_told_in_words(tmp_path):
    *_, last = Worker(tmp_path, "prepare").events()
    assert last["event"] == "failed" and last["text"] and "Traceback" not in last["text"]


def _photos(data):
    folder = Path(json.loads((data / "settings.json").read_text())["folders"][0]["path"])
    return sorted(folder.iterdir())
