"""The network, written down once as a list of layers with their starting weights.

Training (`model.py`) and the ONNX export (`export.py`) both work from this list, so what is trained is what LightCraft
gets. Only layers that stock LightCraft runs on the graphics card are used: 3x3 and 1x1 convolutions, 2x2 up-convolution,
2x2 max pooling, a two-input join that feeds a convolution, leaky ReLU, and pixel shuffle at the end. Channel counts are
multiples of 4, and `f + x` is written as a 1x1 convolution over the join of f and x, because LightCraft's graphics
code has no plain addition.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SLOPE = 0.2


@dataclass
class Layer:
    op: str  # conv, up, pool or shuffle
    src: tuple[int, ...]  # which tensors it reads: 0 is the input, n the output of layer n
    weight: np.ndarray | None = None  # conv [out, in, k, k]; up [in, out, 2, 2]
    bias: np.ndarray | None = None
    leaky: bool = False


def bilinear_demosaic() -> np.ndarray:
    """`[12, 4, 3, 3]`: from RGGB planes to R, G, B at the four pixels of a cell, by averaging the nearest samples."""
    w = np.zeros((12, 4, 3, 3), np.float32)
    for p, (py, px) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):  # where each plane's sample sits in its cell
        colour = (0, 1, 1, 2)[p]
        for sy in range(2):
            for sx in range(2):
                for j in range(-1, 2):
                    for i in range(-1, 2):
                        dy, dx = abs(2 * j + py - sy), abs(2 * i + px - sx)
                        if colour == 1:
                            v = 1.0 if dy + dx == 0 else (0.25 if dy + dx == 1 else 0.0)
                            if (sy + sx) % 2 == 1:  # a green pixel keeps its own sample
                                v = 1.0 if dy + dx == 0 else 0.0
                        else:
                            v = max(0.0, 1 - dy / 2) * max(0.0, 1 - dx / 2)
                        w[colour * 4 + 2 * sy + sx, p, j + 1, i + 1] = v
    return w


def bayer_unet(width: int, seed: int = 0, blocks: int = 2) -> list[Layer]:
    """A four-level U-Net from packed RGGB `[4, t, t]` to camera RGB `[3, 2t, 2t]`. It starts as a plain demosaic."""
    if width < 16 or width % 4:
        raise ValueError("the width must be a multiple of 4 and at least 16")
    rng = np.random.default_rng(seed)
    layers: list[Layer] = []

    def add(op, src, weight=None, leaky=False):
        out = None if weight is None else (weight.shape[1] if op == "up" else weight.shape[0])
        layers.append(Layer(op, src, None if weight is None else weight.astype(np.float32), None if out is None else np.zeros(out, np.float32), leaky))
        return len(layers)

    def he(cout, cin, k, gain=1.0):
        return rng.normal(0, gain * np.sqrt(2 / ((1 + SLOPE ** 2) * cin * k * k)), (cout, cin, k, k))

    def passes(c, extra):
        """1x1 over a join of `extra` new channels f and the c channels x to carry on: starts as just x, so the whole
        network starts as a clean demosaic and learns what to change."""
        w = np.zeros((c, extra + c, 1, 1))
        w[np.arange(c), extra + np.arange(c), 0, 0] = 1
        return w

    def block(x, c):
        f = add("conv", (x,), he(c, c, 3), True)
        f = add("conv", (f,), he(c, c, 3), True)
        return add("conv", (f, x), passes(c, c))

    first = he(width, 4, 3) * np.resize([1.0, 4.0, 16.0], width)[:, None, None, None]  # shadows need a closer look
    first[:12] = bilinear_demosaic()
    x = add("conv", (0,), first)
    c, skips = width, []
    for _ in range(3):
        for _ in range(blocks):
            x = block(x, c)
        skips.append((x, c))
        x = add("pool", (x,))
        w = he(2 * c, c, 1, 0.5)
        w[:c] = np.eye(c)[:, :, None, None]
        x = add("conv", (x,), w)
        c *= 2
    for _ in range(blocks):
        x = block(x, c)
    for skip, cs in reversed(skips):
        up = add("up", (x,), rng.normal(0, np.sqrt(1 / c), (c, cs, 2, 2)))
        x, c = add("conv", (up, skip), passes(cs, cs)), cs
        for _ in range(blocks):
            x = block(x, c)
    last = np.zeros((12, width, 1, 1))
    last[np.arange(12), np.arange(12)] = 1
    x = add("conv", (x,), last)
    add("shuffle", (x,))
    return layers


def weights(layers: list[Layer]) -> int:
    return sum(v.size for n in layers for v in (n.weight, n.bias) if v is not None)
