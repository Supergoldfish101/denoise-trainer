"""Does the heavy work in a process of its own, so the window never stalls and a crash here cannot take it down.

`python -m denoise_trainer.worker TASK [key=value ...]` prints one JSON object per line. With `--listen` it takes
orders on standard input (`stop`, `polite on`, `polite off`) and stops, saving first, when that closes: that is how it
notices that the window has gone.
"""

from __future__ import annotations

import ctypes
import json
import os
import shutil
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

from .store import Settings, data_dir, read_json, write_json

_stop, _polite = threading.Event(), threading.Event()
_say_lock = threading.Lock()


def say(event: dict) -> None:
    with _say_lock:
        try:
            sys.stdout.write(json.dumps(event) + "\n")
            sys.stdout.flush()
        except (OSError, ValueError):  # nobody is reading any more
            _stop.set()


def _own_orders():
    """Take the order pipe off standard input, and leave an empty one there.

    Windows makes anything that touches a pipe wait while someone else is reading it. NumPy and PyTorch touch standard
    input as they load, so with the listener reading it they would never finish loading.
    """
    orders = os.fdopen(os.dup(0), encoding="utf-8", errors="replace")
    nothing = os.open(os.devnull, os.O_RDONLY)
    os.dup2(nothing, 0)
    os.close(nothing)
    return orders


def _listen(orders) -> None:
    for line in orders:
        order = line.strip()
        if order == "stop":
            _stop.set()
        elif order.startswith("polite"):
            (_polite.set if order.endswith("on") else _polite.clear)()
    _stop.set()


class _Awake:
    """Keeps Windows from going to sleep while this runs. The screen may still turn off."""

    def __enter__(self):
        if sys.platform == "win32":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)

    def __exit__(self, *_):
        if sys.platform == "win32":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


def _progress(what: str):
    last = [0.0]

    def report(i: int, n: int, text: str = ""):
        now = time.monotonic()
        if now - last[0] > 0.1 or i >= n:
            last[0] = now
            say({"event": "progress", "what": what, "at": i, "of": n, "text": text})

    return report


def found_photos():
    from .photos import Photo

    return [Photo(**p) for p in (read_json(data_dir() / "photos.json") or {}).get("photos", [])]


def scan(_: dict) -> dict:
    from . import photos, prepare

    s = Settings()
    found = photos.scan([photos.Folder(**f) for f in s["folders"]], data_dir() / "seen.json", _progress("scan"), _stop.is_set,
                        leave_out=s.get("leave_out", ()))
    if _stop.is_set():
        return {"stopped": True}
    plan = prepare.plan(found, s.cache)
    result = {"photos": [vars(p) | {"stats": {k: v for k, v in p.stats.items() if k != "grid"}} for p in found],
              "needs": [vars(n) | {"missing": n.missing, "enough": n.enough} for n in photos.checklist(found)],
              "shutters": photos.dark_shutters(found), "problem": photos.can_prepare(found),
              "plan": vars(plan) | {"fits": plan.fits}, "when": datetime.now().isoformat(timespec="seconds")}
    write_json(data_dir() / "photos.json", result)
    return {}


def prepare_(_: dict) -> dict:
    from . import photos, prepare

    found = found_photos()
    problem = photos.can_prepare(found)
    if problem:
        raise RuntimeError(problem)
    index = prepare.build(found, Settings().cache, _progress("prepare"), _stop.is_set)
    return {"stopped": not index["complete"] and _stop.is_set(), "problems": index["problems"]}


def _cuda() -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot use the graphics card. Check that the NVIDIA driver is installed, then try again.")


def speed(_: dict) -> dict:
    from . import prepare
    from .presets import PRESETS, SHOWN
    from .train import measure_speed

    _cuda()
    cache = Settings().cache
    index = prepare.load(cache)
    out = {}
    for i, key in enumerate(SHOWN):
        if _stop.is_set():
            return {"stopped": True}
        say({"event": "progress", "what": "speed", "at": i, "of": len(SHOWN), "text": PRESETS[key].name})
        out[key] = measure_speed(cache, index, PRESETS[key])
        write_json(data_dir() / "speed.json", out)
    return {"speed": out}


def train(args: dict) -> dict:
    from . import prepare
    from .presets import PRESETS
    from .train import Trainer

    _cuda()
    cache = Settings().cache
    index = prepare.load(cache)
    if not index:
        raise RuntimeError("Prepare the photos first.")
    run = Path(args["run"])
    with _Awake():
        done = Trainer(run, cache, index, PRESETS[args["preset"]], say, _stop.is_set, _polite.is_set).train()
    return {"finished": done}


def export_(args: dict) -> dict:
    from . import export, lightcraft
    from .presets import PRESETS
    from .train import load_layers

    layers, info = load_layers(Path(args["run"]))
    preset = PRESETS[info["preset"]]
    part = info["samples"] / preset.samples
    text = (f"Trained by you on {info.get('photos', 0)} of your own Sony A1 II photos and {info.get('dark', 0)} lens-cap frames. "
            f"Preset: {preset.name}, {min(part, 1):.0%} complete.")
    now = datetime.now()
    m = export.manifest(args.get("name") or "My A1 II denoiser", now.strftime("%Y.%m.%d-%H%M"), text)
    folder = Path(args.get("to") or data_dir() / "models" / m["id"])
    # An id of its own for every export: LightCraft then takes a newer model without the older one being removed first,
    # and photos that were developed with the older one keep it.
    m["id"] = f"{m['id'][:48].strip('-')}-{now:%Y%m%d%H%M%S}"
    fresh = folder.with_name(folder.name + ".new")
    shutil.rmtree(fresh, ignore_errors=True)
    say({"event": "progress", "what": "export", "at": 1, "of": 3, "text": "Writing the model"})
    path = export.write(fresh, layers, m)
    say({"event": "progress", "what": "export", "at": 2, "of": 3, "text": "Testing it in LightCraft"})
    check = lightcraft.LightCraft().check(path)
    result = vars(check) | {"seconds": check.seconds_for_a_photo(), "manifest": m, "part": part, "folder": str(folder), "preset": preset.name}
    if check.ok:  # an earlier good export is only replaced by another good one
        folder.mkdir(parents=True, exist_ok=True)
        for f in fresh.iterdir():
            f.replace(folder / f.name)
        write_json(data_dir() / "export.json", result)
    shutil.rmtree(fresh, ignore_errors=True)
    return {"check": result}


def compare_(args: dict) -> dict:
    from . import compare, prepare

    cache = Settings().cache
    report = _progress("compare")
    compare.run(prepare.load(cache), cache, Path(args["model"]) if args.get("model") else None, data_dir() / "compare", report, _stop.is_set)
    return {"stopped": _stop.is_set()}


TASKS = {"scan": scan, "prepare": prepare_, "speed": speed, "train": train, "export": export_, "compare": compare_}


def main(argv: list[str]) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    task = argv[0]
    args = dict(a.split("=", 1) for a in argv[1:] if "=" in a)
    if args.get("polite") == "on":
        _polite.set()
    if "--listen" in argv:
        threading.Thread(target=_listen, args=(_own_orders(),), daemon=True).start()
    try:
        say({"event": "finished", "task": task} | TASKS[task](args))
        return 0
    except Exception as e:  # noqa: BLE001 - everything that goes wrong is told to the window, and kept in the log
        with open(data_dir() / "log.txt", "a", encoding="utf-8") as f:
            f.write(f"\n--- {datetime.now():%Y-%m-%d %H:%M:%S} {task}\n{traceback.format_exc()}")
        text = str(e) or type(e).__name__
        if "out of memory" in text.lower():
            text = "The graphics card has no memory left. Close other programs that use it, then press Resume."
        say({"event": "failed", "task": task, "text": text})
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
