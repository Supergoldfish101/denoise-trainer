"""Lines up two shots of the same tripod scene.

Touching the camera to change the ISO moves it a little. On the user's first 18 scenes the picture shifted by up to 23
pixels between shots, sometimes with a trace of zoom or turn. Scores that look at fine detail mean nothing until that is
undone. The shift is measured on small squares all over the picture; one smooth movement (shift, zoom, turn) is fitted
through them, and what does not follow it (`rest`) tells whether things moved by themselves or the tripod itself went.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SIDE, STEP = 256, 192  # squares, on the picture at half size
ALIKE = 0.6  # a square with less likeness than this has no detail to go by, or something moved in it
REST_MAX = 0.3  # pixels; beyond this, fine detail no longer falls on the same place
ENOUGH = 6  # squares for a zoom and a turn; with fewer, only a shift is taken


@dataclass
class Move:
    """Where a point of the first picture went in the second: `shift + slope @ (y, x)`, in pixels, from the middle."""

    shift: np.ndarray  # y, x
    slope: np.ndarray  # 2 x 2
    rest: float  # typical distance of the squares from that, in pixels

    @property
    def good(self) -> bool:
        return self.rest <= REST_MAX

    def at(self, y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return tuple(self.shift[k] + self.slope[k, 0] * y + self.slope[k, 1] * x for k in (0, 1))


def _waves(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    return np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None]


def _structure(a: np.ndarray) -> np.ndarray:
    """Without the broad brightness, which may differ, and without the finest grain."""
    y, x = _waves(*a.shape)
    r2 = 2 * np.pi ** 2 * (y * y + x * x)
    return np.fft.irfft2(np.fft.rfft2(a) * (np.exp(-r2 * 1.5 ** 2) - np.exp(-r2 * 6 ** 2)), a.shape)


def _square_shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """How far `b` is shifted against `a` (y, x, to a small part of a pixel), and how alike they then are."""
    a, b = _structure(a), _structure(b)
    n = a.shape[0]
    w = np.outer(np.hanning(n), np.hanning(n))
    likely = np.fft.irfft2(np.fft.rfft2(b * w) * np.conj(np.fft.rfft2(a * w)), a.shape)
    d = np.array(np.unravel_index(likely.argmax(), likely.shape), float)
    d[d >= n / 2] -= n
    y, x = _waves(n, n)
    fa = np.fft.rfft2(a)
    moved = lambda: np.fft.irfft2(fa * np.exp(-2j * np.pi * (y * d[0] + x * d[1])), a.shape)
    for _ in range(4):  # from the nearest whole pixel to the exact place
        m = moved()
        gy, gx = np.gradient(m)
        e = (b - m) * w
        h = np.array([[(gy * gy * w).sum(), (gy * gx * w).sum()], [(gy * gx * w).sum(), (gx * gx * w).sum()]])
        d -= np.linalg.pinv(h, rcond=1e-6) @ np.array([(gy * e).sum(), (gx * e).sum()])
    m = moved()
    return d[0], d[1], float((m * b * w).sum() / max(np.sqrt((m * m * w).sum() * (b * b * w).sum()), 1e-12))


def _half(a: np.ndarray) -> np.ndarray:
    """Brightness at half size, as `[h, w]` floats of ordinary size (0..1)."""
    h, w = (n & ~1 for n in a.shape[:2])
    g = a[:h, :w, 1].astype(np.float32) if a.ndim == 3 else a[:h, :w].astype(np.float32)
    return (g[0::2, 0::2] + g[0::2, 1::2] + g[1::2, 0::2] + g[1::2, 1::2]) / (4 * (65535 if a.dtype == np.uint16 else 1))


def measure(a: np.ndarray, b: np.ndarray) -> Move | None:
    """How the picture moved from `a` to `b` (same size). None when it cannot be told."""
    a, b = _half(a), _half(b)
    h, w = a.shape
    if h < SIDE or w < SIDE:
        return None
    found = []
    for y in np.linspace(0, h - SIDE, max(1, round((h - SIDE) / STEP) + 1)).astype(int):
        for x in np.linspace(0, w - SIDE, max(1, round((w - SIDE) / STEP) + 1)).astype(int):
            dy, dx, alike = _square_shift(a[y:y + SIDE, x:x + SIDE], b[y:y + SIDE, x:x + SIDE])
            if alike > ALIKE:
                found.append((2 * dy, 2 * dx, 2 * y + SIDE - h, 2 * x + SIDE - w))
    if len(found) < 2:
        return None
    f = np.array(found)
    shifts, places = f[:, :2], f[:, 2:]
    middle = np.median(shifts, axis=0)
    slope = np.zeros((2, 2))
    off = np.hypot(*(shifts - middle).T)
    if len(f) >= ENOUGH and np.ptp(places[:, 0]) and np.ptp(places[:, 1]):
        m = np.c_[np.ones(len(f)), places]
        keep = off <= max(3 * np.median(off), 0.2)
        for _ in range(6):  # squares in which something moved by itself drop out
            if keep.sum() < ENOUGH:
                break
            fit = np.linalg.lstsq(m[keep], shifts[keep], rcond=None)[0]
            left = np.hypot(*(shifts - m @ fit).T)
            keep = left <= max(3 * np.median(left), 0.2)
        else:
            if np.abs(fit[1:]).max() < 0.005:  # more than half a percent is not a nudged tripod but a poor fit
                middle, slope, off = fit[0], fit[1:].T, left
    return Move(middle, slope, float(np.median(off)))


def _lanczos(t: np.ndarray) -> np.ndarray:
    """Weights of the six pixels around a place `t` (0..1) past the third."""
    d = t[..., None] - np.arange(-2, 4)
    k = np.sinc(d) * np.sinc(d / 3)
    return (k / k.sum(-1, keepdims=True)).astype(np.float32)


def moved(a: np.ndarray, move: Move, size: tuple[int, int]) -> np.ndarray:
    """The middle `size` (rows, columns) of picture `a` `[h, w, 3]`, moved the way `move` says."""
    h, w = a.shape[:2]
    rows, cols = size
    top, left = (h - rows) // 2 & ~1, (w - cols) // 2 & ~1
    y, x = np.mgrid[0:rows, 0:cols].astype(np.float32)
    dy, dx = move.at(y + top - h / 2 + 0.5, x + left - w / 2 + 0.5)
    pad = int(np.ceil(np.abs(dy).max())) + 4
    # sideways first, on a few more rows than needed, then up and down: the same as both at once for such small turns
    y0, y1 = max(top - pad, 0), min(top + rows + pad, h)
    part = a[y0:y1].astype(np.float32)
    line = np.clip(np.arange(y0, y1) - top, 0, rows - 1)
    at = x[0] + left - dx[line]
    first = np.floor(at).astype(np.int64)
    k = _lanczos(at - first)
    row = np.arange(y1 - y0)[:, None]
    wide = sum(k[..., i, None] * part[row, np.clip(first + i - 2, 0, w - 1)] for i in range(6))
    at = y + top - y0 - dy
    first = np.floor(at).astype(np.int64)
    k = _lanczos(at - first)
    col = np.arange(cols)[None]
    out = sum(k[..., i, None] * wide[np.clip(first + i - 2, 0, y1 - y0 - 1), col] for i in range(6))
    return np.clip(np.rint(out), 0, 65535).astype(np.uint16) if a.dtype == np.uint16 else out
