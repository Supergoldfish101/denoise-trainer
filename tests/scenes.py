"""Generated pictures and raw files for the tests. None of this is real camera data."""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from denoise_trainer import arw, fakeraw, noise  # noqa: E402

A_PER_ISO = 2.4e-7  # this pretend sensor's light noise, a little different from the app's typical value
RANGE = arw.WHITE - arw.BLACK


def scene(seed: int, h: int = 1040, w: int = 1552) -> np.ndarray:
    """Linear camera RGB `[h, w, 3]` in 0..1 with edges, fine texture, lines, dots and smooth areas."""
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (w, h), tuple(int(v) for v in rng.integers(60, 180, 3)))
    draw = ImageDraw.Draw(img)
    for _ in range(140):
        c = tuple(int(v) for v in rng.integers(15, 245, 3))
        x, y, r = rng.integers(0, w), rng.integers(0, h), int(rng.integers(10, 220))
        kind = rng.integers(0, 4)
        if kind == 0:
            draw.ellipse([x - r, y - r // 2, x + r, y + r // 2], fill=c)
        elif kind == 1:
            draw.polygon([(int(x + r * np.cos(t)), int(y + r * np.sin(t))) for t in np.sort(rng.uniform(0, 6.28, 5))], fill=c)
        elif kind == 2:
            for k in range(0, r, 5):
                draw.line([(x + k, y), (x + k + r // 3, y + r)], fill=c, width=2)
        else:
            draw.text((int(x), int(y)), "The quick brown fox 0123456789", fill=c)
    v = np.asarray(img, np.float32) / 255
    spectrum = np.fft.rfft2(rng.normal(0, 1, (h, w)))
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None]
    texture = np.fft.irfft2(spectrum / np.maximum(np.hypot(fy, fx), 0.004) ** 0.7, (h, w)).astype(np.float32)
    where = np.fft.irfft2(np.fft.rfft2(rng.normal(0, 1, (h, w))) * (np.hypot(fy, fx) < 0.004), (h, w))
    v *= 1 + 0.35 * (texture / texture.std() * 0.5 * (where > 0))[..., None]
    lin = np.clip(v, 0.004, 1.0) ** 2.2 * np.array([0.42, 0.85, 0.5], np.float32)
    return lin.astype(np.float32)


def blur(rgb: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur (wraps round at the edges, which does not matter here)."""
    h, w = rgb.shape[:2]
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None]
    keep = np.exp(-2 * (np.pi * sigma) ** 2 * (fy ** 2 + fx ** 2))[..., None]
    return np.fft.irfft2(np.fft.rfft2(rgb, axes=(0, 1)) * keep, (h, w), axes=(0, 1)).astype(np.float32)


def mosaic_of(rgb: np.ndarray) -> np.ndarray:
    m = rgb[..., 1].copy()
    m[0::2, 0::2], m[1::2, 1::2] = rgb[0::2, 0::2, 0], rgb[1::2, 1::2, 2]
    return m


def read_noise(shape, iso: int, rng) -> np.ndarray:
    s = noise.typical_read_sigma(iso)
    hot = (rng.random(shape) < 2e-5) * rng.uniform(5, 40, shape) * s
    return rng.normal(0, s, shape) + rng.normal(0, 0.12 * s, (shape[0], 1)) + rng.normal(0, 0.05 * s, (1, shape[1])) + hot


def exposed(signal: np.ndarray, iso: int, seed: int) -> np.ndarray:
    """What the pretend sensor records (uint16) for a true mosaic."""
    rng = np.random.default_rng(seed)
    a = A_PER_ISO * iso
    v = rng.poisson(np.clip(signal, 0, None) / a) * a + read_noise(signal.shape, iso, rng)
    return np.clip(np.rint(v * RANGE + arw.BLACK), 0, arw.WHITE).astype(np.uint16)


def dark(iso: int, seed: int, h: int = 1040, w: int = 1552) -> np.ndarray:
    return exposed(np.zeros((h, w), np.float32), iso, seed)


def make_set(root: Path, clean: int = 6, darks: int = 3, isos=(100, 1600, 6400, 25600), scenes: int = 1, odd: bool = True) -> dict[str, str]:
    """A folder of generated raws; returns file name -> what the app should make of it."""
    root.mkdir(parents=True, exist_ok=True)
    jobs, expect = [], {}

    def add(name, want, make, **kw):
        expect[name] = want
        jobs.append(lambda: fakeraw.write_arw(root / name, make(), margin=8, **kw))

    def at(minutes):
        return f"2026:12:20 {9 + minutes // 60:02d}:{minutes % 60:02d}:00"

    for i in range(clean):
        add(f"clean{i:03d}.arw", "clean", lambda i=i: exposed(mosaic_of(scene(i)), 100, i), iso=100, taken=at(i), lossless=i % 3 == 0)
    for iso in isos:
        for k in range(darks):
            add(f"dark{iso}_{k}.arw", "dark", lambda iso=iso, k=k: dark(iso, 1000 * k + iso), iso=iso, taken=at(100 + k))
    for s in range(scenes):
        for iso in (100, 6400, 25600):
            add(f"scene{s}_{iso}.arw", "test", lambda s=s, iso=iso: exposed(mosaic_of(scene(500 + s)), iso, 7 * s + iso), iso=iso, taken=at(200 + 20 * s))
    if odd:
        add("odd_blurry.arw", "Blurry", lambda: exposed(mosaic_of(blur(scene(90), 6)), 100, 1), iso=100, taken=at(400))
        add("odd_dim.arw", "Too dark", lambda: exposed(mosaic_of(scene(91)) * 0.015, 100, 1), iso=100, taken=at(401))
        add("odd_clipped.arw", "Overexposed", lambda: exposed(np.minimum(mosaic_of(scene(92)) * 9, 1.1), 100, 1), iso=100, taken=at(402))
        add("odd_highiso.arw", "noisy", lambda: exposed(mosaic_of(scene(93)), 12800, 1), iso=12800, taken=at(403))
        leak = lambda: np.linspace(0, 0.004, 1552, dtype=np.float32)[None] * np.ones((1040, 1), np.float32)
        add("odd_leak.arw", "Light is leaking", lambda: exposed(leak(), 1600, 1), iso=1600, taken=at(404))
        small = lambda: np.full((64, 64), 600, np.uint16)
        add("odd_camera.arw", "another camera", small, model="ILCE-7M4")
        add("odd_medium.arw", "M or S", small, compression=7, photometric=6)
        add("lossy_clean.arw", "clean", lambda: exposed(mosaic_of(scene(94)), 100, 1)[:, :1536], iso=100, taken=at(405), lossy=True)
        add("lossy_dark.arw", "dark", lambda: dark(6400, 77)[:, :1536], iso=6400, taken=at(406), lossy=True)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda j: j(), jobs))
    return expect
