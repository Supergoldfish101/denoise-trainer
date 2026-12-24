"""The A1 II's lossy "Compressed" raw step, so that training can show the model what it does to a picture.

What the format does, as its public descriptions and the files themselves show: values go through a curve onto 11 bits
(steps of 2 in the shadows, up to 32 in the highlights). Then each 16 neighbours of one colour in a row are stored as
their largest and smallest value, exactly, and 14 steps of 7 bits between them. When the 16 differ a lot, as at a hard
edge, those steps become coarse, and the camera rounds down to them (measured on real files, see docs/FINDINGS.md).
"""

from __future__ import annotations

import numpy as np

KNEES = (2000, 2600, 3225, 3525, 4095)  # tag 0x7010 of A1 II files, / 4: where the curve's steps double


def curve() -> np.ndarray:
    """Raw value of each of the 2048 codes."""
    step = np.zeros(4096, np.int32)
    at = 1
    for i, k in enumerate(KNEES):
        step[at:k + 1] = 1 << i
        at = k + 1
    return np.cumsum(step)[::2]


CURVE = curve()
# the code nearest to each raw value
CODE = np.clip(np.searchsorted((CURVE[1:] + CURVE[:-1]) / 2, np.arange(16384), side="right"), 0, 2047).astype(np.int32)


def pack(codes: np.ndarray) -> tuple[np.ndarray, ...]:
    """What is stored for blocks of 16 codes `[..., 16]`: largest, smallest, where they are, step size (a shift), and
    the 7-bit steps of all 16."""
    low, high = codes.min(-1, keepdims=True), codes.max(-1, keepdims=True)
    shift = sum((high - low >= limit).astype(np.int32) for limit in (128, 256, 512, 1024))
    return high, low, codes.argmax(-1)[..., None], codes.argmin(-1)[..., None], shift, (codes - low) >> shift


def squeeze(mosaic: np.ndarray) -> np.ndarray:
    """What comes back out of a Compressed raw for a mosaic of raw values (uint16). Whole blocks of 32 columns only; a
    remainder at the right edge is left as it is."""
    h, w = mosaic.shape
    w32 = w // 32 * 32
    codes = CODE[np.minimum(mosaic[:, :w32], 16383)].reshape(h, -1, 16, 2).swapaxes(2, 3)
    high, low, at_high, at_low, shift, steps = pack(codes)
    back = low + (steps << shift)
    np.put_along_axis(back, at_high, high, -1)
    np.put_along_axis(back, at_low, low, -1)
    out = mosaic.copy()
    out[:, :w32] = CURVE[back].swapaxes(2, 3).reshape(h, w32)
    return out
