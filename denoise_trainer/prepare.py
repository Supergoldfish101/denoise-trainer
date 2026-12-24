"""Step 2: measure the camera's noise and cut the photos into a fast patch cache.

Reading a 50 MP raw takes the best part of a second, far too slow to do while training. So the most useful squares of
each photo are cut out once and kept as plain arrays, which training can read at the speed of the disk.
One file per photo, written whole or not at all, so preparing can be stopped and carried on.
"""

from __future__ import annotations

import hashlib
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from . import arw, noise, photos
from .photos import CLEAN, DARK, NOISY, TEST, Photo
from .store import free_bytes, read_json, write_json

CACHE_VERSION = 2
SHRUNK_VERSION = 2  # how photos that are made smaller first are made smaller
FACTS_VERSION = 2  # how lens-cap frames are measured
CLEAN_SIDE, CLEAN_EACH = 640, 48  # squares of the full mosaic, uint16
DARK_SIDE, DARK_EACH = 512, 32  # int16, black taken off
SPARE = 2 << 30  # disk space always left free
HOLDOUT_PART, HOLDOUT_MIN, HOLDOUT_MAX = 0.05, 3, 12
EYE_ISO, EYE_MOST = 1600, 6  # ordinary high-ISO photos to compare by eye


@dataclass
class Plan:
    clean: int
    dark: int
    new_files: int
    bytes_total: int
    bytes_new: int
    bytes_free: int

    @property
    def fits(self) -> bool:
        return self.bytes_new + SPARE <= self.bytes_free


def _key(p: Photo) -> str:
    made = f"|{SHRUNK_VERSION}" if p.role == CLEAN and p.shrink > 1 else ""
    return hashlib.sha256(f"{p.path}|{p.size}|{p.stamp}|{CACHE_VERSION}{made}".encode()).hexdigest()[:20]


def _file(cache: Path, p: Photo) -> Path:
    return cache / ("clean" if p.role == CLEAN else "dark") / f"{_key(p)}.npy"


def _expected(p: Photo) -> int:
    w, h = p.info["crop"][2], p.info["crop"][3]
    if p.role == CLEAN:
        w, h = w // p.shrink, h // p.shrink
        return min(CLEAN_EACH, max(1, (w // CLEAN_SIDE) * (h // CLEAN_SIDE))) * CLEAN_SIDE ** 2 * 2
    return min(DARK_EACH, max(1, (w // DARK_SIDE) * (h // DARK_SIDE))) * DARK_SIDE ** 2 * 2


def plan(found: list[Photo], cache: Path) -> Plan:
    use = [p for p in found if p.role in (CLEAN, DARK)]
    new = [p for p in use if not _file(cache, p).exists()]
    return Plan(sum(p.role == CLEAN for p in use), sum(p.role == DARK for p in use), len(new), sum(map(_expected, use)),
                sum(map(_expected, new)), free_bytes(cache))


def _save(path: Path, a: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        np.save(f, a)
    os.replace(tmp, path)


_one_at_a_time = threading.Lock()


def shrunk(area: np.ndarray, by: int) -> np.ndarray:
    """The raw picture the camera would have taken with `by` times fewer pixels across, and with much less noise."""
    import torch
    import torch.nn.functional as F

    from . import synth

    device = "cuda" if torch.cuda.is_available() else "cpu"
    edge, strip = 16 * by, 256 * by
    h, w = (n // (2 * by) * (2 * by) for n in area.shape)
    out = []
    with _one_at_a_time, torch.inference_mode():  # strips, and one photo at a time: a whole one would take gigabytes
        for y in range(0, h, strip):
            top, end = max(y - edge, 0), min(y + strip, h)
            x = (torch.from_numpy(area[top:min(end + edge, h), :w].astype(np.float32)).to(device)[None] - arw.BLACK) / synth.RANGE
            small = synth.mosaic(F.avg_pool2d(synth.demosaic(x), by))[0] * synth.RANGE + arw.BLACK
            out.append(small[(y - top) // by:(end - top) // by].round().clamp(0, 16383).cpu().numpy().astype(np.uint16))
    return np.concatenate(out)


def cut_clean(area: np.ndarray, seed: int) -> np.ndarray:
    """The squares worth learning from: mostly the most detailed, plus some at random so that skies count too."""
    h, w = area.shape
    s = CLEAN_SIDE
    if h < s or w < s:
        raise arw.RawFileError("The photo is too small to cut into training squares.")
    spots = [(int(y) & ~1, int(x) & ~1) for y in np.linspace(0, h - s, h // s) for x in np.linspace(0, w - s, w // s)]
    detail = []
    for y, x in spots:
        g = np.sqrt(np.maximum(area[y:y + s:2, x + 1:x + s:2].astype(np.float32) - arw.BLACK, 0) + 4)
        burnt = float((area[y:y + s:4, x + 1:x + s:4] > arw.WHITE - 200).mean())
        detail.append(float(np.abs(g[1:, 1:] - g[:-1, :-1]).mean()) * (1 - burnt) - (1e3 if burnt > 0.6 else 0))
    order = sorted(range(len(spots)), key=lambda i: -detail[i])
    order = [i for i in order if detail[i] > -500] or order[:1]
    best = order[: CLEAN_EACH * 3 // 4]
    rest = order[CLEAN_EACH * 3 // 4:]
    np.random.default_rng(seed).shuffle(rest)
    return np.stack([area[y:y + s, x:x + s] for y, x in (spots[i] for i in best + rest[: CLEAN_EACH - len(best)])])


def cut_dark(area: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    h, w = area.shape
    s = DARK_SIDE
    if h < s or w < s:
        raise arw.RawFileError("The frame is too small to cut into squares.")
    n = min(DARK_EACH, (h // s) * (w // s))
    at = [(int(rng.integers(0, h - s + 1)) & ~1, int(rng.integers(0, w - s + 1)) & ~1) for _ in range(n)]
    return np.stack([area[y:y + s, x:x + s] for y, x in at]).astype(np.int32).__sub__(arw.BLACK).astype(np.int16)


def hold_out(clean: list[Photo]) -> set[str]:
    """A few photos that are never trained on: they check progress and make the live pictures. Shots taken within two
    minutes of each other tend to show the same thing, so such a group is held out whole or not at all. Photos with
    detail all over come first, because an empty sky is no test."""
    if len(clean) < 3:
        return set()
    want = 1 if len(clean) < 12 else max(HOLDOUT_MIN, min(HOLDOUT_MAX, round(len(clean) * HOLDOUT_PART)))
    groups: list[list[Photo]] = []
    for q in sorted(clean, key=photos.taken_at):
        if groups and photos.taken_at(q) - photos.taken_at(groups[-1][-1]) < 120:
            groups[-1].append(q)
        else:
            groups.append([q])
    held: list[str] = []
    small = [g for g in groups if len(g) <= want]
    np.random.default_rng(1).shuffle(small)
    middle = np.median([q.stats["busy"] for q in clean])
    for g in sorted(small, key=lambda g: np.mean([q.stats["busy"] for q in g]) < 0.8 * middle):
        if len(held) + len(g) <= want:
            held += [q.path for q in g]
    if held:
        return set(held)
    return {clean[int((i + 0.5) * len(clean) / want)].path for i in range(want)}  # all of it is one long series


def _for_the_eye(found: list[Photo]) -> list[Photo]:
    """High-ISO photos from different shoots and at different ISOs, noisiest first."""
    pool = sorted((q for q in found if q.role == NOISY and q.iso >= EYE_ISO and q.stats["clipped"] < 0.05), key=lambda q: (-q.iso, q.path))
    chosen: list[Photo] = []
    for fresh in (lambda q, c: q.iso != c.iso and q.info["taken"][:10] != c.info["taken"][:10], lambda q, c: q.iso != c.iso, lambda q, c: q is not c):
        for q in pool:
            if len(chosen) < EYE_MOST and all(fresh(q, c) for c in chosen):
                chosen.append(q)
    return sorted(chosen, key=lambda q: -q.iso)


def build(found: list[Photo], cache: Path, progress: Callable[[int, int], None] | None = None,
          stop: Callable[[], bool] = lambda: False, workers: int | None = None) -> dict:
    """Make whatever is missing, then write `cache.json`. Returns its contents (also when stopped early, with what
    there is)."""
    p = plan(found, cache)
    if not p.fits:
        from .store import size_text

        raise arw.RawFileError(f"Not enough disk space: this needs {size_text(p.bytes_new + SPARE)} and {size_text(p.bytes_free)} is free.")
    use = [q for q in found if q.role in (CLEAN, DARK)]
    facts: dict[str, dict] = (read_json(cache / f"dark_facts{FACTS_VERSION}.json") or {})
    problems: dict[str, str] = {}

    def one(q: Photo) -> bool:
        path, key = _file(cache, q), _key(q)
        if stop():
            return path.exists()
        if path.exists() and (q.role == CLEAN or key in facts):
            return True
        try:
            info = q.raw_info()
            area = arw.read_mosaic(info)[arw.image_area(info)]
            seed = int(key[:8], 16)
            if q.role == CLEAN:
                _save(path, cut_clean(shrunk(area, q.shrink) if q.shrink > 1 else area, seed))
            else:
                facts[key] = noise.dark_facts((arw.planes(area).astype(np.float32) - info.black) / (info.white - info.black))
                _save(path, cut_dark(area, seed))
            return True
        except (arw.RawFileError, OSError) as e:
            problems[q.path] = str(e)
            return False

    ready: list[Photo] = []
    with ThreadPoolExecutor(workers or min(6, max(2, (os.cpu_count() or 4) // 2))) as pool:
        for i, (q, ok) in enumerate(zip(use, pool.map(one, use))):
            if ok:
                ready.append(q)
            if progress:
                progress(i + 1, len(use))
    write_json(cache / f"dark_facts{FACTS_VERSION}.json", facts)
    estimates = [(q.iso, q.stats["noise_a"]) for q in found if q.stats and not photos.looks_dark(q.stats) and q.stats["p99"] > photos.DIM_P99]
    model = noise.fit(estimates, [(q.iso, facts[_key(q)]) for q in ready if q.role == DARK and _key(q) in facts])
    clean = [q for q in ready if q.role == CLEAN]
    held = hold_out(clean)
    row = lambda q: {"file": str(_file(cache, q).relative_to(cache)), "photo": q.path, "iso": q.iso, "own_iso": q.own_iso,
                     "white_balance": list(q.info["white_balance"])}
    index = {"version": CACHE_VERSION, "complete": len(ready) == len(use) and not stop(), "problems": problems,
             "clean": [row(q) for q in clean if q.path not in held], "holdout": [row(q) for q in clean if q.path in held],
             "dark": [row(q) for q in ready if q.role == DARK], "noise": model.as_dict(),
             "test": [{"photo": q.path, "iso": q.iso, "scene": q.scene, "light": q.light} for q in found if q.role == TEST],
             "eye": [{"photo": q.path, "iso": q.iso} for q in _for_the_eye(found)]}
    write_json(cache / "cache.json", index)
    return index


def load(cache: Path) -> dict | None:
    index = read_json(cache / "cache.json")
    return index if index and index.get("version") == CACHE_VERSION else None
