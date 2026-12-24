"""The training choices the user sees.

Batch size, learning rate and the quick test's network come from equal-time runs on real photos (docs/FINDINGS.md)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Preset:
    key: str
    name: str
    text: str
    width: int
    batch: int
    samples: int  # squares of 256 x 256 pixels to train on in all
    rate: float


PRESETS = {
    p.key: p
    for p in (
        Preset("tiny", "Self-check", "A few seconds, only to check that everything works.", 16, 8, 1_600, 1e-3),
        Preset("quick", "Quick test", "Shows that your photos work. The result is only a rough denoiser.", 32, 32, 100_000, 9e-4),
        Preset("standard", "Standard", "The one to use. Quick on each photo, too. You can pause at any time.", 32, 32, 8_000_000, 9e-4),
    )
}
SHOWN = ("quick", "standard")
