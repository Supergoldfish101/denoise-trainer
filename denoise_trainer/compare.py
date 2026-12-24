"""Step 4: the same photos through LightCraft with the new model, LightCraft's own denoiser and no denoising.

Everything is developed by stock LightCraft with the same settings, so what is compared is what the user would get.
Test photos are the tripod scenes (a real high-ISO shot against the ISO 100 shot of the same view, lined up and made
equally bright, because tripods get nudged and daylight changes). Without any, photos
held back from training get measured noise added, which has a perfect reference but is not a real high-ISO shot. Some of
the user's ordinary high-ISO photos come along too: nothing to score them against, but the best thing to look at.
The camera's own JPEG, which every raw carries, is shown beside them but not scored: its colours and tones are the
camera's, not LightCraft's.
Only the user's own model, LightCraft's built-in denoiser and, if the user has it, the freely licensed RawNIND are used.
"""

from __future__ import annotations

import io
import shutil
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from . import align, arw, fakeraw
from .lightcraft import BUILTIN, LightCraft, installed_rawnind
from .noise import NoiseModel
from .photos import BASE_ISO_MAX, HIGH_ISO_MIN
from .store import write_json

MIDDLE = (3072, 2048)  # the part that is shown and scored, at full size
WIDER = (3584, 2560)  # of a real reference, which still has to be lined up
MADE_ISOS = (3200, 12800)
EYE_MOST = 3  # ordinary photos that come along
AT_ONCE = 3  # LightCrafts side by side; each needs about 2 GB of memory


@dataclass
class Shot:
    name: str
    noisy: str
    reference: str  # empty: only to be judged by eye
    iso: int
    made: bool  # noise was added by the app
    light: float = 1.0  # how much brighter the noisy shot was exposed than the reference
    pictures: dict[str, str] = field(default_factory=dict)  # method -> JPEG
    scores: dict[str, dict] = field(default_factory=dict)
    camera_nr: str = ""  # the camera's noise reduction setting, for its own JPEG


def read_tiff16(path: Path) -> np.ndarray:
    """LightCraft's 16-bit RGB TIFF as `[h, w, 3]` uint16."""
    data = Path(path).read_bytes()
    t = arw._Tiff(data)
    d = t.ifd(t.first)
    w, h, rows = d[0x100][0], d[0x101][0], d[0x116][0]
    compression, predictor = d.get(0x103, [1])[0], d.get(0x13D, [1])[0]
    if d[0x102] != [16, 16, 16] or compression not in (1, 8, 32946):
        raise ValueError("unexpected TIFF layout")
    parts = []
    for i, (at, n) in enumerate(zip(d[0x111], d[0x117])):
        b = data[at:at + n]
        b = zlib.decompress(b) if compression != 1 else b
        a = np.frombuffer(b, t.end + "u2").reshape(min(rows, h - i * rows), w, 3)
        parts.append(np.cumsum(a, axis=1, dtype=np.uint16) if predictor == 2 else a)
    return np.concatenate(parts).astype(np.uint16)


def middle(a: np.ndarray, size: tuple[int, int] = MIDDLE) -> np.ndarray:
    h, w = a.shape[:2]
    cw, ch = min(size[0], w) & ~1, min(size[1], h) & ~1
    y, x = (h - ch) // 2 & ~1, (w - cw) // 2 & ~1
    return a[y:y + ch, x:x + cw]


def _blocks(a: np.ndarray, n: int = 16) -> np.ndarray:
    h, w = a.shape[0] // n * n, a.shape[1] // n * n
    return a[:h, :w].reshape(h // n, n, w // n, n, *a.shape[2:])


def _fine(a: np.ndarray, n: int) -> np.ndarray:
    """What is left after taking away an n x n average (n odd)."""
    k = n // 2
    p = np.pad(a, ((k + 1, k), (k + 1, k), (0, 0)), mode="reflect")
    c = p.cumsum(0, dtype=np.float64).cumsum(1)
    return a - ((c[n:, n:] - c[:-n, n:] - c[n:, :-n] + c[:-n, :-n]) / (n * n)).astype(np.float32)


def _broad(a: np.ndarray, n: int = 17) -> np.ndarray:
    """Only what changes slowly across the picture: averages over about 270 pixels, block by block."""
    b = _blocks(a).mean((1, 3))
    n = min(n, (min(b.shape[:2]) - 1) | 1)
    return (b - _fine(b, n)).repeat(16, 0).repeat(16, 1)


def score(out: np.ndarray, ref: np.ndarray) -> dict:
    """`noise`: how much grain is left in the smooth areas. `detail`: how much of the reference's fine detail is there
    in the busy areas. `likeness`: overall, in dB. Differences in overall brightness and colour are taken out first, and
    so are broad ones across the picture: daylight changes between two shots, and is not the denoiser's doing."""
    out, ref = out.astype(np.float32) / 65535, ref.astype(np.float32) / 65535
    h, w = min(out.shape[0], ref.shape[0]), min(out.shape[1], ref.shape[1])
    out, ref = out[:h, :w], ref[:h, :w]
    a, b = _blocks(out).mean((1, 3)), _blocks(ref).mean((1, 3))
    for c in range(3):
        slope, offset = np.polyfit(a[..., c].ravel(), b[..., c].ravel(), 1) if a[..., c].std() > 1e-3 else (1.0, 0.0)
        out[..., c] = out[..., c] * slope + offset
    fo, fr = _fine(out, 5), _fine(ref, 5)
    energy = (_blocks(fr) ** 2).mean((1, 3, 4))
    calm, busy = energy <= np.quantile(energy, 0.3), energy >= np.quantile(energy, 0.8)
    same = (_blocks(fo) * _blocks(fr)).mean((1, 3, 4))
    # grain and blotches, up to 17 pixels: what is in the picture but not, at any strength, in the reference
    go, gr = _blocks(_fine(out, 17)).transpose(0, 2, 1, 3, 4)[calm], _blocks(_fine(ref, 17)).transpose(0, 2, 1, 3, 4)[calm]
    noise = max(float((go ** 2).mean() - (go * gr).mean() ** 2 / max(float((gr ** 2).mean()), 1e-12)), 0.0)
    off = (out - ref)[: h // 16 * 16, : w // 16 * 16]
    return {"noise": float(np.sqrt(noise)), "detail": float(same[busy].sum() / max(energy[busy].sum(), 1e-12)),
            "likeness": float(-10 * np.log10(((off - _broad(off)) ** 2).mean() + 1e-12))}


def camera_picture(s: Shot, like: np.ndarray) -> np.ndarray | None:
    """The camera's own JPEG of the same part as `like`, moved by whole pixels so that it stays exactly as sharp."""
    from PIL import Image

    try:
        found = arw.camera_jpeg(s.noisy)
        if not found:
            return None
        whole = np.rot90(np.asarray(Image.open(io.BytesIO(found[0])).convert("RGB")), found[2]).astype(np.uint16) * 257
    except (OSError, ValueError, arw.RawFileError):  # only something to look at: never a reason to stop
        return None
    if whole.shape[0] < like.shape[0] or whole.shape[1] < like.shape[1]:
        return None
    s.camera_nr = found[1]
    same = middle(whole, like.shape[1::-1])
    move = align.measure(same, like)
    if move is None or np.abs(move.shift).max() > 100:
        return same.copy()
    return align.moved(middle(whole, WIDER), align.Move(np.round(move.shift), np.zeros((2, 2)), 0.0), like.shape[:2])


def summary(shots: list[Shot]) -> dict[str, dict]:
    """Per method, over all shots: noise removed and detail kept, both next to the photo without denoising."""
    out: dict[str, dict] = {}
    for method in dict.fromkeys(m for s in shots for m in s.scores):
        rows = [(s.scores[method], s.scores["none"]) for s in shots if method in s.scores and "none" in s.scores]
        if rows:
            out[method] = {"noise_removed": float(np.clip(np.mean([1 - a["noise"] / max(n["noise"], 1e-9) for a, n in rows]), 0, 1)),
                           "detail_kept": float(np.clip(np.mean([a["detail"] / max(n["detail"], 1e-9) for a, n in rows]), 0, 1.5)),
                           "likeness": float(np.mean([a["likeness"] for a, _ in rows]))}
    return out


def make_noisy(photo: str, iso: int, index: dict, cache: Path, folder: Path, white_balance: list[float], seed: int = 0) -> tuple[Path, Path]:
    """The middle of a held-back clean photo, as is and with measured noise added, both as raw files in the app's own
    folder."""
    rng = np.random.default_rng(seed)
    model = NoiseModel.from_dict(index["noise"])
    info = arw.read_info(photo)
    m = middle(arw.read_mosaic(info)[arw.image_area(info)])
    h, w = m.shape
    span = info.white - info.black
    x = np.clip((m.astype(np.float32) - info.black) / span * 0.6, 0, 1)
    a = model.shot(iso)
    dark = [r for r in index["dark"]]
    if dark:
        near = min({r["iso"] for r in dark}, key=lambda v: abs(np.log(v / iso)))
        files = [r["file"] for r in dark if r["iso"] == near]
        d = np.zeros((h, w), np.float32)
        for y in range(0, h, 512):
            for c in range(0, w, 512):
                f = np.load(cache / files[rng.integers(len(files))], mmap_mode="r")
                part = d[y:y + 512, c:c + 512]
                part[:] = f[rng.integers(len(f))][: part.shape[0], : part.shape[1]]
        d *= model.read_sigma(iso) / model.read_sigma(near) / span
    else:
        d = rng.normal(0, model.read_sigma(iso), (h, w)).astype(np.float32)
    noisy = rng.poisson(x / a) * a + d
    raw = lambda v: np.clip(np.rint(v * span + info.black), 0, info.white).astype(np.uint16)
    wb = tuple(int(round(1024 * v)) for v in (white_balance[0], 1, 1, white_balance[2]))
    stem = f"{Path(photo).stem}_{iso}"
    return (fakeraw.write_arw(folder / f"{stem}_noisy.arw", raw(noisy), iso=iso, white_balance=wb),
            fakeraw.write_arw(folder / f"{stem}_clean.arw", raw(x), iso=100, white_balance=wb))


def choose(index: dict, cache: Path, folder: Path, most: int = 10) -> list[Shot]:
    """Real tripod scenes first, made-up noise on held-back photos only when there are none, then ordinary photos."""
    scenes: dict[int, list[dict]] = {}
    for r in index["test"]:
        scenes.setdefault(r["scene"], []).append(r)
    shots = []
    for k, rows in sorted(scenes.items()):
        base = min(rows, key=lambda r: r["iso"])
        high = sorted((r for r in rows if r["iso"] >= HIGH_ISO_MIN), key=lambda r: -r["iso"])
        pick = high[len(shots) % 2 if len(high) > 1 else 0]  # by turns the highest ISO and the one below it
        shots.append(Shot(f"Scene {k + 1}, ISO {pick['iso']}", pick["photo"], base["photo"], pick["iso"], False,
                          light=pick.get("light", 1.0)))
    if not shots:
        for i, r in enumerate(sorted(index["holdout"] or index["clean"], key=lambda r: r["iso"] > BASE_ISO_MAX)[:2]):
            iso = MADE_ISOS[i % len(MADE_ISOS)]
            noisy, clean = make_noisy(r["photo"], iso, index, cache, folder, r.get("white_balance", [1, 1, 1]), i)
            shots.append(Shot(f"{Path(r['photo']).stem}, noise like ISO {iso}", str(noisy), str(clean), iso, True))
    eye = [Shot(f"{Path(r['photo']).stem}, ISO {r['iso']} (by eye)", r["photo"], "", r["iso"], False) for r in index.get("eye", [])]
    room = most - min(len(eye), EYE_MOST)
    if len(shots) > room:  # spread over all of them; two in a row, so that both ISOs stay in
        first = np.linspace(0, len(shots) - 2, (room + 1) // 2).round().astype(int) // 2 * 2
        shots = [shots[i] for i in sorted({j for f in first for j in (int(f), int(f) + 1)})][:room]
    return shots + eye[:EYE_MOST]


def run(index: dict, cache: Path, model_folder: Path | None, out: Path, progress: Callable[[int, int, str], None] = lambda *_: None,
        stop: Callable[[], bool] = lambda: False, home: Path | None = None, rawnind: bool = True) -> dict:
    """Develop every test photo each way, score them and write `compare.json`."""
    from PIL import Image

    final, out = out, out.with_name(out.name + ".new")  # the last results stay until there are new ones
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    lc = LightCraft(home)
    lc.clear()
    methods = {"none": None, "builtin": BUILTIN}
    names = {"none": "No denoising", "builtin": "LightCraft built-in", "reference": "ISO 100 reference", "camera": "Camera's JPEG"}
    if model_folder:
        methods["mine"] = lc.install(model_folder)
        names["mine"] = "Your model"
    other = installed_rawnind() if rawnind else None
    if other:
        methods["rawnind"] = lc.install_file(other)
        names["rawnind"] = "RawNIND"
    shots = choose(index, cache, out)
    jobs = [(i, s, method) for i, s in enumerate(shots) for method in ("reference", *methods) if method != "reference" or s.reference]

    def develop(job: tuple[int, Shot, str]) -> np.ndarray | None:
        i, s, method = job
        if stop():
            return None
        tif = out / f"{i}_{method}.tif"
        clean = method == "reference"
        lc.render(Path(s.reference if clean else s.noisy), tif, methods.get(method), exposure=float(np.log2(s.light)) if clean else 0)
        a = read_tiff16(tif)
        a = middle(a, WIDER if clean and not s.made else MIDDLE).copy()
        tif.unlink()
        return a

    def save(i: int, s: Shot, method: str, a: np.ndarray) -> None:
        path = out / f"{i}_{method}.jpg"
        Image.fromarray((a >> 8).astype(np.uint8)).save(path, quality=95, subsampling=0)
        s.pictures[method] = path.name

    refs: dict[int, np.ndarray] = {}
    pool, beside, cameras = ThreadPoolExecutor(AT_ONCE), ThreadPoolExecutor(2), []
    try:
        results = pool.map(develop, jobs)
        for done, (i, s, method) in enumerate(jobs):
            progress(done, len(jobs), f"{s.name}: {names[method]}")
            a = next(results)
            if a is None:
                break
            if method == "reference":
                refs[i] = a
                if not s.made:
                    continue
            elif method == "none" and i in refs and not s.made:  # comes right after the reference
                move = align.measure(middle(refs[i]), a)
                if move is not None and move.good:
                    refs[i] = align.moved(refs[i], move, a.shape[:2])
                    save(i, s, "reference", refs[i])
                else:
                    save(i, s, "reference", middle(refs.pop(i)))
                    s.name += " (by eye)"
            if i in refs:
                s.scores[method] = score(a, refs[i])
            save(i, s, method, a)
            if method == "none" and not s.made:
                cameras.append((i, s, beside.submit(camera_picture, s, a)))
        for i, s, found in cameras:
            if not stop() and (jpeg := found.result()) is not None:
                save(i, s, "camera", jpeg)
    finally:
        pool.shutdown(cancel_futures=True)
        beside.shutdown(cancel_futures=True)
    shots = [s for s in shots if set(methods) <= set(s.pictures)]  # when stopped half-way, only whole ones count
    result = {"names": names, "shots": [asdict(s) for s in shots], "summary": summary(shots), "made": any(s.made for s in shots),
              "seen": not index["test"] and not index["holdout"]}
    write_json(out / "compare.json", result)
    if shots:
        shutil.rmtree(final, ignore_errors=True)
        out.rename(final)
    else:
        shutil.rmtree(out, ignore_errors=True)
    return result
