"""The camera's noise: measuring it from photos and lens-cap frames, and the model that training uses.

All values are on the training scale (black 0, white 1). At a pixel of true brightness x the noise variance is
`a * x + b`: `a` comes from the light itself (it grows in step with ISO) and `b` from the camera (read noise).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Read from real A1 II photos (docs/FINDINGS.md). Used only until the user's own files give better numbers.
TYPICAL_A_PER_ISO = 2.05e-7
# From this ISO up the A1 II reads its pixels in a second, cleaner way. Noise on one side says nothing about the other.
GAIN_SWITCH = 640
_BLOCK = 16
_QUIET = 0.10
# Average of the quietest tenth of 16 x 16 blocks of pure noise, as a part of the true variance (tests/test_noise.py)
_QUIET_BIAS = 0.735


def robust_sigma(p: np.ndarray) -> float:
    """Noise level that ignores the few pixels that are far off (hot pixels, edges)."""
    p = p.reshape(-1)[:: max(1, p.size // 2_000_000)]
    return float(1.4826 * np.median(np.abs(p - np.median(p))))


def estimate(planes: np.ndarray) -> tuple[float, float]:
    """`(a, b)` read from an ordinary photo: the calmest patches at each brightness show the bare noise."""
    xs, ys = [], []
    for p in planes:
        h, w = ((n - 2) // _BLOCK * _BLOCK for n in p.shape)
        if h < 4 * _BLOCK or w < 4 * _BLOCK:
            continue
        # this filter cancels flat and evenly sloping brightness; white noise keeps 36 times its variance
        d = p[:, :-2] - 2 * p[:, 1:-1] + p[:, 2:]
        d = d[:-2] - 2 * d[1:-1] + d[2:]
        blocks = lambda v: v[:h, :w].reshape(h // _BLOCK, _BLOCK, w // _BLOCK, _BLOCK)
        var = (blocks(d) ** 2).mean((1, 3)).ravel() / 36
        mean = blocks(p[1:-1, 1:-1]).mean((1, 3)).ravel()
        ok = mean < 0.8
        var, mean = var[ok], mean[ok]
        if len(var) < 200:
            continue
        order = np.argsort(mean)
        for part in np.array_split(order, min(16, len(order) // 200)):
            quiet = part[np.argsort(var[part])[: max(4, int(len(part) * _QUIET))]]
            xs.append(float(mean[quiet].mean()))
            ys.append(float(var[quiet].mean()) / _QUIET_BIAS)
    if len(xs) < 4:
        return 0.0, 0.0
    x, y = np.asarray(xs), np.asarray(ys)
    weight = 1 / np.maximum(y, 1e-10)
    for _ in range(6):  # texture only ever adds to a point, so points above the line count for less
        m = np.stack([x, np.ones_like(x)], 1) * weight[:, None]
        (a, b), *_ = np.linalg.lstsq(m, y * weight, rcond=None)
        b = max(b, 0.0)
        a = max(a, 0.0)
        r = y - (a * x + b)
        weight = np.where(r > 0, 0.35, 1.0) / np.maximum(a * x + b, 1e-10)
    return float(a), float(b)


def dark_facts(planes: np.ndarray) -> dict:
    """Read noise of one lens-cap frame, and how much of it is lines (banding) rather than single pixels."""
    p = planes - np.median(planes, axis=(1, 2), keepdims=True)
    # the median method only moves in whole raw steps, far too coarse at low ISO; so it only decides what counts as a
    # hot pixel, and the rest is measured directly
    rough = max(float(np.sqrt(np.mean([robust_sigma(q) ** 2 for q in p]))), 1 / 15871)
    limited = np.clip(p, -5 * rough, 5 * rough)
    sigma = float(np.sqrt(np.mean([q[::2, ::2].var() for q in limited])))
    rows = float(np.sqrt(max(np.mean([q.mean(1).var() for q in limited]) - sigma ** 2 / p.shape[2], 0)))
    cols = float(np.sqrt(max(np.mean([q.mean(0).var() for q in limited]) - sigma ** 2 / p.shape[1], 0)))
    hot = float((p > max(8 * sigma, 0.002)).mean())
    return {"sigma": sigma, "rows": rows, "cols": cols, "hot": hot, "offset": float(np.median(planes))}


@dataclass
class NoiseModel:
    """What was measured, and what training uses in between."""

    a_per_iso: float = TYPICAL_A_PER_ISO
    a_measured: bool = False
    a_photos: int = 0
    read: dict[int, dict] = field(default_factory=dict)  # ISO -> averaged dark_facts, with "frames"

    def shot(self, iso: float) -> float:
        return self.a_per_iso * iso

    def read_sigma(self, iso: float) -> float:
        """Read noise at any ISO: the typical curve, moved to go through what was measured on the same side of the
        camera's switch."""
        isos = [i for i in sorted(self.read) if (i >= GAIN_SWITCH) == (iso >= GAIN_SWITCH)]
        if not isos:
            return typical_read_sigma(iso)
        off = [np.log(max(self.read[i]["sigma"], 1e-7) / typical_read_sigma(i)) for i in isos]
        return typical_read_sigma(iso) * float(np.exp(np.interp(np.log(iso), np.log(isos), off)))

    def sigma_at(self, iso: float, brightness: float) -> float:
        return float(np.sqrt(self.shot(iso) * brightness + self.read_sigma(iso) ** 2))

    def as_dict(self) -> dict:
        return {"a_per_iso": self.a_per_iso, "a_measured": self.a_measured, "a_photos": self.a_photos,
                "read": {str(k): v for k, v in self.read.items()}, "typical": {str(i): typical_read_sigma(i) for i in (100, 400, 640, 1600, 6400, 25600)}}

    @staticmethod
    def from_dict(d: dict) -> "NoiseModel":
        return NoiseModel(d["a_per_iso"], d["a_measured"], d["a_photos"], {int(k): v for k, v in d["read"].items()})


def typical_read_sigma(iso: float) -> float:
    """The A1 II's read noise as real photos show it, used only where there are no lens-cap frames."""
    return max(1.2, iso * (0.0033 if iso >= GAIN_SWITCH else 0.0140)) / (16383 - 512)


def reach(isos) -> dict[int, tuple[float, float]]:
    """The range of ISOs each measured one stands in for: half-way to its neighbours, never across the switch. Above
    the switch the noise simply grows with ISO, so the lowest one there reaches all the way down to it."""
    out = {}
    for high in (False, True):
        side = sorted({int(i) for i in isos if (i >= GAIN_SWITCH) == high})
        for k, i in enumerate(side):
            low_end = (side[k - 1] * i) ** 0.5 if k else (GAIN_SWITCH if high else min(i, max(100, i / 2 ** 0.5)))
            high_end = (side[k + 1] * i) ** 0.5 if k + 1 < len(side) else (i * 2 ** 0.5 if high else max(i, min(GAIN_SWITCH - 1, i * 2 ** 0.5)))
            out[i] = (float(low_end), float(high_end))
    return out


def fit(photo_estimates: list[tuple[int, float]], darks: list[tuple[int, dict]]) -> NoiseModel:
    """Combine `(ISO, a)` read from photos and `(ISO, dark_facts)` from lens-cap frames."""
    m = NoiseModel()
    # a real camera is within a factor of four of the typical value; anything outside that is a failed reading
    found = [(iso, a / iso) for iso, a in photo_estimates if iso > 0 and TYPICAL_A_PER_ISO / 4 < a / iso < TYPICAL_A_PER_ISO * 4]
    # fine texture can only push a reading up. At high ISO the noise drowns it out, so those photos tell the most; at low
    # ISO the lower readings are nearest the truth
    for lowest, part in ((6400, 0.5), (1600, 0.4), (0, 0.3)):
        slopes = [s for iso, s in found if iso >= lowest]
        if len(slopes) >= 3:
            m.a_per_iso, m.a_measured, m.a_photos = float(np.quantile(slopes, part)), True, len(slopes)
            break
    by_iso: dict[int, list[dict]] = {}
    for iso, facts in darks:
        by_iso.setdefault(iso, []).append(facts)
    for iso, facts in sorted(by_iso.items()):
        m.read[iso] = {k: float(np.median([f[k] for f in facts])) for k in facts[0]} | {"frames": len(facts)}
    return m
