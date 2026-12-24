"""Looks through the user's folders, sorts the raws and says which can be used, and why the others can not.

Nothing here writes to, moves or renames a photo. Results are remembered (by path, size and date) so a second look
at the same folders is quick.
"""

from __future__ import annotations

import io
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from . import arw, noise
from .store import read_json, write_json

SCAN_VERSION = 4

# what a photo turned out to be
CLEAN = "clean"  # base-ISO photo: a training target
DARK = "dark"  # lens-cap frame: the camera's own noise
TEST = "test"  # part of a tripod scene: kept out of training
NOISY = "noisy"  # ordinary high-ISO photo: shows the strength of the noise, and is good for comparing by eye
UNUSED = "unused"

AUTO, SHUTTERS = "auto", ("mechanical", "electronic")

BASE_ISO_MAX = 200  # clean enough to learn from as it is
# Above that a photo is shrunk first, which averages its noise away: by two, 36 % of it is left (as at ISO 230 for a shot at
# ISO 640), by four 12 % (as at ISO 240 for ISO 2000). Most sports and wildlife photos are taken at these ISOs, so without
# them the model would hardly see the colours and textures it is meant for.
SHRINK = ((BASE_ISO_MAX, 1), (640, 2), (2000, 4))
NOISE_LEFT = {1: 1.0, 2: 0.36, 4: 0.12}
CLEAN_ISO_MAX = SHRINK[-1][0]
HIGH_ISO_MIN = 1600  # a tripod scene needs at least one frame at or above this
DARK_ISOS = (100, 200, 400, 640, 1600, 6400, 12800, 25600)
DARK_EACH, DARK_EACH_MIN = 20, 5
CLEAN_GOAL, CLEAN_MIN = 300, 30
TEST_GOAL, TEST_MIN = 10, 1

CLIPPED_MAX = 0.15  # more of the picture than this at pure white: not a good target
DIM_P99 = 0.02  # 99 % of the picture below this part of white: too dark to be clean
SHARP_MIN = 0.31  # a perfectly smooth picture scores 0.25; blur of about 2.5 pixels scores this


@dataclass
class Photo:
    path: str
    size: int
    stamp: int
    info: dict = field(default_factory=dict)
    stats: dict = field(default_factory=dict)
    role: str = UNUSED
    why: str = ""
    shutter: str = ""
    scene: int = -1
    light: float = 1.0  # in a tripod scene: how much brighter it was exposed than the ISO 100 shot

    @property
    def iso(self) -> int:
        return self.info.get("iso", 0)

    @property
    def shrink(self) -> int:
        return shrink_for(self.iso)

    @property
    def own_iso(self) -> float:
        """The ISO that a clean photo's grain is like once it is shrunk."""
        return self.iso * NOISE_LEFT[self.shrink]

    @property
    def usable(self) -> bool:
        return self.role != UNUSED

    def raw_info(self) -> arw.Info:
        return arw.Info(**{k: tuple(v) if isinstance(v, list) else v for k, v in self.info.items()})


@dataclass
class Folder:
    path: str
    role: str = AUTO  # auto, clean, dark or test
    shutter: str = ""  # for lens-cap folders: mechanical or electronic


def shrink_for(iso: int) -> int:
    """How much smaller a photo has to be made to serve as a clean one."""
    return next((f for most, f in SHRINK if iso <= most), 1)


def find_raws(folder: str | Path) -> list[Path]:
    found = []
    for base, dirs, names in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if not d.startswith((".", "$")))
        found += [Path(base) / n for n in sorted(names) if n.lower().endswith((".arw", ".arq")) and not n.startswith(".")]
    return found


def _sharpness(green: np.ndarray, a: float, b: float) -> tuple[float, float]:
    """How much of the finest detail is there next to the detail one step coarser, in the picture's most detailed
    tiles. Out-of-focus or shaken pictures have coarse detail but almost none of the finest. Second value: the part of
    the picture that has any detail at all, which is little for a bird or a plane in an empty sky."""
    h, w = (n // 128 * 128 for n in green.shape)
    if h == 0 or w == 0:
        return 0.0, 0.0
    g = np.sqrt(np.maximum(green[:h, :w], 0) + 1e-4)  # detail in shadows and highlights counts alike
    level = np.maximum(green[:h, :w].reshape(h // 128, 128, w // 128, 128).mean((1, 3)), 1e-4)
    noise_var = (a * level + b) / 2 * 0.25 / (level + 1e-4)  # of the average of two greens, after the square root

    def energy(v, step):
        d = (v[0::2, 0::2] - v[0::2, 1::2] - v[1::2, 0::2] + v[1::2, 1::2]) / 2
        e = (v[0::2, 0::2] - v[0::2, 1::2] + v[1::2, 0::2] - v[1::2, 1::2]) / 2
        f = (v[0::2, 0::2] + v[0::2, 1::2] - v[1::2, 0::2] - v[1::2, 1::2]) / 2
        t = d * d + e * e + f * f
        n = 128 // step // 2
        return t.reshape(h // 128, n, w // 128, n).mean((1, 3))

    fine = np.maximum(energy(g, 1) - 3 * 1.1 * noise_var, 0)
    half = (g[0::2, 0::2] + g[0::2, 1::2] + g[1::2, 0::2] + g[1::2, 1::2]) / 4
    coarse = np.maximum(energy(half, 2) - 3 * noise_var / 4, 0)
    busy = coarse >= np.quantile(coarse, 0.85)
    ratio = fine[busy] / np.maximum(coarse[busy], 1e-9)
    return float(np.quantile(ratio, 0.75)), float((coarse > 2 * 3 * noise_var / 4).mean())


def _grid(p: np.ndarray, rows: int = 16, cols: int = 24) -> np.ndarray:
    h, w = p.shape[-2] // rows * rows, p.shape[-1] // cols * cols
    return p[..., :h, :w].reshape(*p.shape[:-2], rows, h // rows, cols, w // cols).mean((-3, -1))


def _matches_preview(green: np.ndarray, jpeg: bytes) -> float:
    """Likeness (-1 to 1) of the decoded raw to the camera's own preview, on a coarse grid."""
    from PIL import Image

    img = Image.open(io.BytesIO(jpeg))
    img.draft("L", (480, 320))
    j = np.asarray(img.convert("L"), np.float32)
    if j.shape[1] / j.shape[0] - green.shape[1] / green.shape[0] > 0.02:  # letterboxed 16:9 previews
        return 1.0
    a, b = _grid(np.maximum(green, 0) ** (1 / 2.2)).ravel(), _grid(j).ravel()
    if a.std() < 1e-4 or b.std() < 1:
        return 1.0
    return float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])


def measure(info: arw.Info) -> dict:
    """The numbers the sorting needs, from the raw data."""
    mosaic, jpeg = arw.read_mosaic_and_preview(info)
    rows, cols = arw.image_area(info)
    p = arw.planes(mosaic[rows, cols]).astype(np.float32)
    clipped = float((p >= info.white - 200).any(0).mean())
    p = (p - info.black) / (info.white - info.black)
    green = (p[1] + p[2]) / 2
    coarse = p[:, ::4, ::4]
    tiles = _grid(p)
    sigma = noise.robust_sigma(p[:, ::2, ::2])
    a, b = noise.estimate(p)
    s = {"median": float(np.median(coarse)), "p99": float(np.quantile(coarse[1], 0.99)), "clipped": clipped, "sigma": sigma,
         "tile_low": float(np.quantile(tiles, 0.02)), "tile_high": float(np.quantile(tiles, 0.98)), "tile_max": float(tiles.max()),
         "noise_a": a, "noise_b": b, "grid": np.round(tiles.mean(0), 5).ravel().tolist()}
    f = shrink_for(info.iso)  # sharp at the size it would be used at
    h, w = (n // f * f for n in green.shape)
    small = green[:h, :w].reshape(h // f, f, w // f, f).mean((1, 3)) if f > 1 else green
    s["sharp"], s["busy"] = _sharpness(small, a / f ** 2, b / f ** 2)
    s["tile_cells"] = int(p[0].size / tiles[0].size)
    s["preview"] = _matches_preview(green, jpeg) if jpeg and s["p99"] > 0.01 else 1.0
    return s


def _header_reason(info: arw.Info) -> str:
    if info.model != arw.CAMERA:
        return f"Taken with another camera ({info.model or 'unknown'}). Only {arw.CAMERA_NAME} photos can be used."
    if info.kind == arw.LOSSLESS_SMALL:
        return "Lossless size M or S. The camera has already processed these. Shoot size L instead."
    if info.kind == arw.PIXEL_SHIFT:
        return "A combined pixel-shift file. Use normal single shots."
    if info.kind not in arw.TRAINABLE:
        return "This kind of raw file is not known to the app."
    if info.iso <= 0:
        return "The file does not say which ISO was used."
    return ""


def looks_dark(s: dict) -> bool:
    """A lens-cap frame, or one that would be if no light had leaked in: nothing in it but noise near black."""
    return s["median"] < 0.004 and s["tile_max"] < 0.02 and s["p99"] < 0.02 + 6 * s["sigma"]


def light_leak(s: dict) -> bool:
    """A true lens-cap frame is equally black everywhere, apart from the noise that is left in a tile's average."""
    chance = 8 / np.sqrt(4 * s["tile_cells"])  # how far the averages of tiles this size differ by luck alone
    return _spread(s) > max(4e-4, (0.06 + chance) * s["sigma"]) or abs(s["median"]) > max(6e-4, 0.25 * s["sigma"])


def _spread(s: dict) -> float:
    low, high = np.quantile(s["grid"], (0.02, 0.98))
    return float(high - low)


def _smooth(s: dict) -> bool:
    """Whether the brightness only drifts across the frame, as leaking light does, and has no picture in it."""
    g = np.asarray(s["grid"]).reshape(16, 24)
    y, x = np.mgrid[-1:1:16j, -1:1:24j]
    m = np.stack([np.ones_like(x), x, y, x * y, x * x, y * y], -1).reshape(-1, 6)
    left = g.ravel() - m @ np.linalg.lstsq(m, g.ravel(), rcond=None)[0]
    return float(left.std()) < 0.4 * float(g.std())


def _judge(p: Photo, wanted: str) -> None:
    s, iso = p.stats, p.iso
    p.role, p.why = UNUSED, ""
    if s["preview"] < 0.6:
        p.why = "The raw data does not match the camera's own preview, so the file was not read correctly."
        return
    dim_picture = looks_dark(s) and light_leak(s) and not _smooth(s)
    if wanted == DARK or (wanted == AUTO and looks_dark(s) and not dim_picture):
        if not looks_dark(s):
            p.why = "This is in your lens-cap folder, but it has a picture in it. Was the cap on?"
        elif light_leak(s):
            p.why = "Light is leaking into this lens-cap frame. Cover the viewfinder and mount, or shoot in a dark room."
        else:
            p.role = DARK
        return
    if iso > CLEAN_ISO_MAX and wanted == CLEAN:
        p.why = f"ISO {iso}. Clean photos need ISO 100 to {CLEAN_ISO_MAX}, and the lower the better."
    elif s["p99"] < DIM_P99:
        p.why = "Too dark to be of use." if iso > BASE_ISO_MAX else "Too dark. Clean photos need a normal, bright exposure."
    elif iso > CLEAN_ISO_MAX or (iso > BASE_ISO_MAX and wanted == TEST):
        p.role = NOISY
    elif s["clipped"] > CLIPPED_MAX:
        p.why = f"Overexposed: {s['clipped']:.0%} of the picture is pure white."
    elif s["sharp"] < SHARP_MIN:
        p.why = "Blurry: out of focus or shaken. It has no fine detail to learn from."
    else:
        p.role = CLEAN
    if iso > BASE_ISO_MAX and wanted == AUTO and p.role == UNUSED and s["p99"] >= DIM_P99:
        p.role, p.why = NOISY, ""  # no good to learn from, but it still shows the noise


def taken_at(p: Photo) -> float:
    try:
        return datetime.strptime(p.info.get("taken", ""), "%Y:%m:%d %H:%M:%S").timestamp()
    except ValueError:
        return p.stamp / 1e9


def _same_scene(a: Photo, b: Photo, limit: float = 0.95) -> bool:
    """Shots of one real scene scored 0.982 or more, different scenes 0.57 at most. They are not nearer to 1 because the
    A1 II's corners are up to 40 % darker at ISO 12800 than at ISO 100."""
    x, y = (np.maximum(np.asarray(q.stats["grid"]), 0) for q in (a, b))
    if x.std() < 1e-4 or y.std() < 1e-4:
        return False
    return float(np.corrcoef(np.sqrt(x), np.sqrt(y))[0, 1]) > limit


def _light_against(a: Photo, b: Photo) -> float:
    """How much brighter `a` was exposed than `b`, a shot of the same view."""
    x, y = (np.asarray(q.stats["grid"]) for q in (a, b))
    fair = (x > 0.002) & (y > 0.002) & (x < 0.7) & (y < 0.7)
    return float(np.median(x[fair] / y[fair])) if fair.sum() >= 20 else 1.0


def _find_scenes(photos: list[Photo], wanted: dict[str, str]) -> None:
    """Tripod scenes: the same framing at base ISO and at high ISO, taken within a quarter of an hour."""
    pool = sorted((p for p in photos if p.stats and wanted[p.path] in (AUTO, TEST) and not looks_dark(p.stats) and p.stats["preview"] >= 0.6),
                  key=taken_at)
    taken: set[str] = set()
    scene = 0
    for base in pool:
        if base.iso > BASE_ISO_MAX or base.path in taken:
            continue
        near = [q for q in pool if q.path not in taken and abs(taken_at(q) - taken_at(base)) < 900 and (q is base or _same_scene(base, q))]
        if not any(q.iso >= HIGH_ISO_MIN for q in near):
            continue
        for q in near:
            taken.add(q.path)
            q.role, q.scene, q.why, q.light = TEST, scene, "", _light_against(q, base)
        scene += 1
    for p in pool:
        if wanted[p.path] == TEST and p.path not in taken:
            p.role = UNUSED
            p.why = "No match for this test photo. A tripod scene needs one shot at ISO 100 and others at high ISO, framed the same."


def scan(folders: list[Folder], memory: Path, progress: Callable[[int, int], None] | None = None,
         stop: Callable[[], bool] = lambda: False, workers: int | None = None, leave_out: Iterable[str] = ()) -> list[Photo]:
    """Read and judge every raw in the folders. `memory` is a JSON file with earlier results. `leave_out`: files that are
    not to be learned from, because they show the same things as a tripod scene: that would make the exam too easy."""
    old = read_json(memory) or {}
    known = {r["path"]: r for r in old.get("photos", [])} if old.get("version") == SCAN_VERSION else {}
    wanted: dict[str, str] = {}
    shutter: dict[str, str] = {}
    todo: list[Path] = []
    for f in folders:
        for p in find_raws(f.path):
            if str(p) not in wanted:
                todo.append(p)
                wanted[str(p)], shutter[str(p)] = f.role, f.shutter

    def one(path: Path) -> Photo:
        st = path.stat()
        was = known.get(str(path))
        if was and was["size"] == st.st_size and was["stamp"] == st.st_mtime_ns:
            return Photo(path=str(path), size=st.st_size, stamp=st.st_mtime_ns, info=was["info"], stats=was["stats"],
                         why="" if was["stats"] else was["why"])
        photo = Photo(path=str(path), size=st.st_size, stamp=st.st_mtime_ns)
        if stop():
            return photo
        try:
            info = arw.read_info(path)
            photo.info = info.as_dict()
            photo.why = _header_reason(info)
            if not photo.why:
                photo.stats = measure(info)
        except (arw.RawFileError, OSError, ValueError) as e:
            photo.why = str(e) if isinstance(e, arw.RawFileError) else f"The file could not be read ({e})."
        return photo

    left_out = set(leave_out)
    photos: list[Photo] = []
    # each decode holds about half a gigabyte for a moment
    with ThreadPoolExecutor(workers or min(8, max(2, (os.cpu_count() or 4) // 2))) as pool:
        for i, p in enumerate(pool.map(one, todo)):
            photos.append(p)
            if progress:
                progress(i + 1, len(todo))
            if stop():
                pool.shutdown(cancel_futures=True)
                break
    write_json(memory, {"version": SCAN_VERSION, "photos": [asdict(p) for p in photos]})
    for p in photos:
        p.shutter = shutter[p.path]
        if p.stats:
            _judge(p, wanted[p.path])
        if p.path in left_out and p.role == CLEAN:
            p.role, p.why = UNUSED, "Left out: it shows the same things as one of your tripod test scenes."
    _find_scenes(photos, wanted)
    return photos


@dataclass
class Need:
    """One line of the checklist."""

    key: str
    title: str
    have: int
    goal: int
    minimum: int

    @property
    def missing(self) -> int:
        return max(self.goal - self.have, 0)

    @property
    def enough(self) -> bool:
        return self.have >= self.minimum


def checklist(photos: list[Photo]) -> list[Need]:
    roles = Counter(p.role for p in photos)
    scenes = {p.scene for p in photos if p.role == TEST}
    out = [Need("clean", "Clean photos", roles[CLEAN], CLEAN_GOAL, CLEAN_MIN)]
    per_iso = Counter(p.iso for p in photos if p.role == DARK)
    for iso in sorted(set(DARK_ISOS) | set(per_iso)):
        out.append(Need(f"dark{iso}", f"Lens-cap frames at ISO {iso}", per_iso[iso], DARK_EACH if iso in DARK_ISOS else 0,
                        DARK_EACH_MIN if iso in DARK_ISOS else 0))
    out.append(Need("test", "Tripod test scenes", len(scenes), TEST_GOAL, TEST_MIN))
    return out


def dark_shutters(photos: list[Photo]) -> dict[str, int]:
    """Lens-cap frames per shutter type ('' = the user has not said)."""
    c: dict[str, int] = defaultdict(int)
    for p in photos:
        if p.role == DARK:
            c[p.shutter] += 1
    return dict(c)


def can_prepare(photos: list[Photo]) -> str:
    """Empty when there is enough to go on, else what is missing."""
    clean = sum(p.role == CLEAN for p in photos)
    if clean == 0:
        return "Add at least a few clean photos first, at ISO 100 if you can."
    return ""
