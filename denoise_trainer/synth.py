"""Makes training pairs on the graphics card: a clean picture, and the same picture as the camera would record it at a
high ISO and LightCraft would hand it to the model.

Light noise is drawn from a Poisson distribution at the strength measured for each ISO. The camera's own noise is not
imitated but taken from real lens-cap frames, so banding, hot pixels and fixed patterns are the real ones. Half of the
pictures then go through the camera's lossy Compressed step, so the model knows both kinds of raw.

LightCraft corrects colour fringes before it denoises: from the lens's own table in the raw it moves red and blue by a
fraction of a pixel, more towards the edges, mixing neighbours as it goes. That softens their noise and makes it blotchy,
so most training pictures go through the same step. Without it a model leaves most of the grain near the edges of a photo.

Some pictures get shapes in strong colours painted in, before the noise. A photographer's sharpest low-ISO photos can
all be nearly grey (snow, rock, fur), and a model that never saw thin red lettering turns it orange.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from . import arw, lossy
from .network import bilinear_demosaic
from .noise import GAIN_SWITCH, reach

RANGE = arw.WHITE - arw.BLACK
SIDE = 256  # training squares, in pixels of the full mosaic
MARGIN = 8
LOSSY_PART = 0.5
PAINTED_PART = 0.4
FRINGE_PART = 0.8  # the others are like the middle of a photo, or a lens without a table
# What the A1 II's own high-ISO tripod shots show next to noise that is only Poisson (docs/FINDINGS.md): it is a little
# stronger, and each pixel's is slightly like that of the pixels beside, above and below it. A model that has never met
# that takes the pattern for fine texture, and keeps it.
STRONGER = 1.08
_BESIDE, _ABOVE = 0.0048, 0.0030
# part of plain noise that the loss's fine-texture filter still finds in a clean picture: shrunk by two, and full size
FINE_LEFT = (0.27, 0.51)
LEVEL, LEVEL_FLOOR = 17, 0.002  # `demosaic` compares colours over squares of 34 pixels
_TABLE_FROM, _TABLE_STEPS = 50, 256  # read noise from ISO 50 up, in steps of 1/256 stop


def pack(m: torch.Tensor) -> torch.Tensor:
    """Mosaic `[n, h, w]` to RGGB planes `[n, 4, h/2, w/2]`."""
    return torch.stack([m[:, 0::2, 0::2], m[:, 0::2, 1::2], m[:, 1::2, 0::2], m[:, 1::2, 1::2]], 1)


def mosaic(rgb: torch.Tensor) -> torch.Tensor:
    """RGB `[n, 3, h, w]` to an RGGB mosaic."""
    m = rgb[:, 1].clone()
    m[:, 0::2, 0::2], m[:, 1::2, 1::2] = rgb[:, 0, 0::2, 0::2], rgb[:, 2, 1::2, 1::2]
    return m


def moved(x: torch.Tensor, by: torch.Tensor, mode: str) -> torch.Tensor:
    """`x` `[n, h, w]` read `by` `[n, 2]` pixels further down and to the right, between pixels too; edges are repeated."""
    n, h, w = x.shape
    rows, cols = (torch.arange(k, device=x.device, dtype=torch.float32) for k in (h, w))
    y, z = (rows + by[:, :1]) * 2 / (h - 1) - 1, (cols + by[:, 1:]) * 2 / (w - 1) - 1
    grid = torch.stack([z[:, None, :].expand(n, h, w), y[:, :, None].expand(n, h, w)], 3)
    return F.grid_sample(x[:, None], grid, mode=mode, padding_mode="border", align_corners=True)[:, 0]


def cfa_masks(h: int, w: int, device) -> torch.Tensor:
    """`[3, h, w]`: 1 where the mosaic holds that colour."""
    k = torch.zeros(3, h, w, device=device)
    k[0, 0::2, 0::2] = k[1, 0::2, 1::2] = k[1, 1::2, 0::2] = k[2, 1::2, 1::2] = 1
    return k


def demosaic(m: torch.Tensor) -> torch.Tensor:
    """A careful demosaic for clean, low-noise mosaics (0 = black): green along the calmer direction, then red and blue
    through their difference from green. Published methods (Hamilton and Adams 1997; colour-difference interpolation).

    Differences only carry over from one pixel to the next when a grey thing has the same value in all three colours. In
    a raw it has not: red and blue are much weaker. So they are first brought to the level that green has around them;
    without that, thin dark lines on a bright ground come out green, and the model learns it."""
    n, h, w = m.shape
    around = lambda v: F.avg_pool2d(F.avg_pool2d(v, (LEVEL, 1), 1, (LEVEL // 2, 0), count_include_pad=False), (1, LEVEL), 1, (0, LEVEL // 2), count_include_pad=False)
    red, green1, green2, blue = around(pack(m)).clamp(min=0).add(LEVEL_FLOOR).unbind(1)
    green = (green1 + green2) / 2
    level = F.interpolate(torch.stack([green / red, torch.ones_like(green), green / blue], 1), scale_factor=2, mode="bilinear")
    m = (m[:, None] * level * cfa_masks(h, w, m.device)).sum(1)
    x = F.pad(m[:, None], (4, 4, 4, 4), mode="reflect")
    masks = cfa_masks(h + 8, w + 8, m.device)
    right, left, up, down = (torch.roll(x, s, d) for s, d in ((-1, 3), (1, 3), (1, 2), (-1, 2)))
    r2, l2, u2, d2 = (torch.roll(x, s, d) for s, d in ((-2, 3), (2, 3), (2, 2), (-2, 2)))
    gh, gv = (left + right) / 2 + (2 * x - l2 - r2) / 4, (up + down) / 2 + (2 * x - u2 - d2) / 4
    ch = (left - right).abs() + (2 * x - l2 - r2).abs()
    cv = (up - down).abs() + (2 * x - u2 - d2).abs()
    smooth = lambda v: F.avg_pool2d(v, 5, 1, 2)
    ch, cv = smooth(ch) + 1e-5, smooth(cv) + 1e-5
    wh = cv ** 2 / (cv ** 2 + ch ** 2)
    low, high = torch.minimum(torch.minimum(left, right), torch.minimum(up, down)), torch.maximum(torch.maximum(left, right), torch.maximum(up, down))
    guess = wh * gh + (1 - wh) * gv
    guess = torch.minimum(torch.maximum(guess, low - (high - low)), high + (high - low))
    g = torch.where(masks[1] > 0, x, guess)
    k = x.new_tensor([[0.25, 0.5, 0.25], [0.5, 1.0, 0.5], [0.25, 0.5, 0.25]])[None, None]
    out = [g]
    for c in (0, 2):
        diff = F.conv2d((x - g) * masks[c], k, padding=1)
        out.append(torch.where(masks[c] > 0, x, g + diff))
    rgb = torch.cat([out[1], out[0], out[2]], 1)
    return rgb[:, :, 4:-4, 4:-4] / level


@dataclass
class Batch:
    noisy: torch.Tensor  # [n, 4, SIDE/2, SIDE/2], what LightCraft would feed the model
    clean: torch.Tensor  # [n, 3, SIDE, SIDE]
    sure: torch.Tensor  # [n, 3, SIDE, SIDE], how far each clean value can be trusted
    iso: torch.Tensor
    grain: torch.Tensor | None = None  # [n, 3, SIDE, SIDE], variance of the clean photo's own fine grain


class Maker:
    """Turns pools of clean squares and lens-cap squares, both on the card, into batches."""

    def __init__(self, noise_model, device, seed: int = 0):
        self.a_per_iso = noise_model.a_per_iso * STRONGER
        self.noise = noise_model
        self.device = device
        self.g = torch.Generator(device).manual_seed(seed)
        self.order = torch.Generator().manual_seed(seed)  # for choices the processor makes
        self.reach = reach(noise_model.read)
        sides = {i >= GAIN_SWITCH for i in self.reach}
        # sides of the camera's switch without any lens-cap frame: (lowest ISO, highest ISO, part of the pictures)
        self.gaps = [g for high, g in ((False, (100.0, GAIN_SWITCH - 1.0, 0.25)), (True, (float(GAIN_SWITCH), 25600.0, 0.75))) if high not in sides]
        # look-up tables on the card, so that no step has to wait for the processor
        self.sigmas = torch.tensor([noise_model.read_sigma(_TABLE_FROM * 2 ** (k / _TABLE_STEPS)) for k in range(12 * _TABLE_STEPS)], device=device)
        self.isos = torch.tensor(sorted(self.reach) or [100], dtype=torch.float32, device=device)
        self.ends = torch.tensor([self.reach[i] for i in sorted(self.reach)] or [(100.0, 100.0)], device=device)
        self.code = torch.from_numpy(lossy.CODE).to(device).long()
        self.curve = torch.from_numpy(lossy.CURVE).to(device).float()

    def rand(self, *shape, low=0.0, high=1.0):
        return torch.rand(*shape, device=self.device, generator=self.g) * (high - low) + low

    def _crops(self, x: torch.Tensor, side: int, even: bool) -> torch.Tensor:
        """One random square from each picture `[n, c, h, w]`."""
        n, _, h, w = x.shape
        step = 2 if even else 1
        ys = (self.rand(n) * ((h - side) // step + 1)).long() * step
        xs = (self.rand(n) * ((w - side) // step + 1)).long() * step
        idx = torch.arange(side, device=self.device)
        rows, cols = (ys[:, None] + idx)[:, :, None], (xs[:, None] + idx)[:, None, :]
        return x[torch.arange(n, device=self.device)[:, None, None], :, rows, cols].permute(0, 3, 1, 2)

    def clean(self, squares: torch.Tensor, half: bool) -> tuple[torch.Tensor, torch.Tensor]:
        """Clean RGB from raw squares `[n, 640, 640]` (uint16 values as float).

        `half`: demosaic and shrink by two. Every pixel then has all three colours for real, with less noise, which is
        what teaches demosaicing. Otherwise full size, where only the recorded colour of each pixel is certain."""
        x = (squares - arw.BLACK) / RANGE
        n = len(x)
        if half:
            rgb = self._crops(F.avg_pool2d(demosaic(x), 2), SIDE, False)
            return self._turned(rgb, 0), torch.ones_like(rgb)
        x = self._crops(x[:, None], SIDE + 2 * MARGIN + 2, True)
        # mirroring swaps the colours of the pattern; starting one pixel later puts red first again, so every recorded
        # value stays a recorded value
        rgb = demosaic(self._turned(x, 1)[:, 0, :-2, :-2])[:, :, MARGIN:-MARGIN, MARGIN:-MARGIN]
        sure = (cfa_masks(SIDE, SIDE, self.device) * 0.75 + 0.25)[None].expand(n, -1, -1, -1)
        return rgb, sure

    def _turned(self, x: torch.Tensor, shift: int) -> torch.Tensor:
        """Each picture mirrored and turned at random; mirrored axes are then moved by `shift`."""
        n = len(x)
        for d in (2, 3):
            x = torch.where((self.rand(n) < 0.5)[:, None, None, None], torch.roll(x.flip(d), -shift, d), x)
        return torch.where((self.rand(n) < 0.5)[:, None, None, None], x.transpose(2, 3), x)

    def light(self, n: int) -> torch.Tensor:
        """Other light: dimmer exposures (what high ISO is used for) and shifted colours, as factors `[n, 3, 1, 1]`."""
        gain = 2 ** -(self.rand(n, 1, 1, 1) ** 1.5 * 5)
        bright = self.rand(n, 1, 1, 1) < 0.15
        gain = torch.where(bright, 1 + self.rand(n, 1, 1, 1), gain)  # a few with burnt highlights
        colour = 2 ** (self.rand(n, 3, 1, 1, low=-0.6, high=0.6) * (self.rand(n, 1, 1, 1) < 0.7))
        return gain * colour

    def paint(self, rgb: torch.Tensor) -> torch.Tensor:
        """Strong colours in the shapes of another picture's bright parts, as factors `[n, 3, h, w]` of at most 1. Only
        factors, so every recorded value of a full-size square stays a recorded value."""
        n = len(rgb)
        other = rgb.roll(1, 0).flip(3).mean(1, keepdim=True)
        # smoothed first, or its noise would become coloured speckle that the model is told to keep
        other = F.avg_pool2d(F.pad(other, (3, 3, 3, 3), mode="reflect"), 7, 1).clamp(min=1e-4).log2()
        at = (self.rand(n, 1) * other[0].numel()).long()
        level = other.flatten(1).gather(1, at)[:, :, None, None]
        shape = torch.sigmoid((other - level) * 2 ** self.rand(n, 1, 1, 1, low=2, high=6))
        inside, outside = (2 ** -(self.rand(n, 3, 1, 1) * 3.5) for _ in range(2))
        inside, outside = inside / inside.amax(1, keepdim=True), outside / outside.amax(1, keepdim=True)
        outside = torch.where(self.rand(n, 1, 1, 1) < 0.5, torch.ones_like(outside), outside)
        painted = inside * shape + outside * (1 - shape)
        return torch.where(self.rand(n, 1, 1, 1) < PAINTED_PART, painted, torch.ones_like(painted))

    def fringes(self, n: int) -> torch.Tensor:
        """How far LightCraft moves red and blue `[n, 2 colours, 2]`, in steps of their own grid (two pixels): both along
        the line from the picture's middle, each by its own amount."""
        way = self.rand(n, 1) * 2 * math.pi
        far = self.rand(n, 2, low=-1) * (self.rand(n, 1) < FRINGE_PART)
        return torch.stack([far * way.sin(), far * way.cos()], 2)

    def record(self, rgb: torch.Tensor, iso: torch.Tensor, dark: torch.Tensor, by: torch.Tensor, lossy_part: float = 0.0, offset: int = 0) -> torch.Tensor:
        """What LightCraft feeds the model `[n, 4, h/2, w/2]` for true pictures `rgb`, when it moves red and blue `by`
        (from `fringes`). The lens had them displaced the other way, so that they end up where `rgb` has them."""
        seen = rgb.clone()
        for c, k in ((0, 0), (2, 1)):
            seen[:, c] = moved(rgb[:, c], -2 * by[:, k], "bicubic").clamp(max=1.0)
        still = (by == 0).all(2).all(1)[:, None, None, None]
        noisy = self.expose(mosaic(torch.where(still, rgb, seen)), iso, dark)
        if lossy_part:
            noisy = torch.where((self.rand(len(rgb)) < lossy_part)[:, None, None], self.squeeze(noisy, offset), noisy)
        planes = pack(noisy)
        fixed = planes.clone()
        for c, k in ((0, 0), (3, 1)):
            fixed[:, c] = moved(planes[:, c], by[:, k], "bilinear")
        return torch.where(still, planes, fixed)

    def expose(self, m: torch.Tensor, iso: torch.Tensor, dark: torch.Tensor) -> torch.Tensor:
        """What the camera records (0..1 scale) for true mosaics `[n, h, w]` at each ISO, given lens-cap squares."""
        a = (self.a_per_iso * iso)[:, None, None]
        light = m.clamp(min=0)
        noise = torch.poisson(light / a, generator=self.g) * a - light
        near = lambda d: torch.roll(noise, 1, d) + torch.roll(noise, -1, d)
        noise = noise + _BESIDE * near(2) + _ABOVE * near(1)
        v = m + noise + dark
        return ((v * RANGE).round() / RANGE).clamp(-arw.BLACK / RANGE, 1.0)

    def squeeze(self, v: torch.Tensor, offset: int = 0) -> torch.Tensor:
        """`lossy.squeeze` for a stack of mosaics on the 0..1 scale, with the 32-column blocks starting `offset` (even)
        columns to the left of the picture."""
        x = (v * RANGE + arw.BLACK).round().long().clamp(0, 16383)
        n, h, w = x.shape
        right = -(w + offset) % 32
        x = torch.cat([x[..., :2].repeat(1, 1, offset // 2), x, x[..., -2:].repeat(1, 1, right // 2)], 2)
        c = self.code[x].view(n, h, -1, 16, 2).transpose(3, 4)
        (high, at_high), (low, at_low) = c.max(-1, keepdim=True), c.min(-1, keepdim=True)
        shift = sum((high - low >= limit).long() for limit in (128, 256, 512, 1024))
        back = low + ((c - low) >> shift << shift)
        back = back.scatter(-1, at_high, high).scatter(-1, at_low, low)
        out = self.curve[back].transpose(3, 4).reshape(n, h, -1)[..., offset:offset + w]
        return (out - arw.BLACK) / RANGE

    def made_up_dark(self, iso: torch.Tensor, side: int) -> torch.Tensor:
        """Stand-in for ISOs without any lens-cap frames: plain noise with slight rows."""
        s = self.sigmas[((iso / _TABLE_FROM).log2() * _TABLE_STEPS).round().long().clamp(0, len(self.sigmas) - 1)][:, None, None]
        n = len(iso)
        plain = torch.randn(n, side, side, device=self.device, generator=self.g)
        rows = torch.randn(n, side, 1, device=self.device, generator=self.g) * 0.05
        return (plain + rows) * s

    def batch(self, squares: torch.Tensor, dark: torch.Tensor | None, dark_iso: torch.Tensor | None, own_iso: torch.Tensor) -> Batch:
        """`squares` [n, 640, 640] and `dark` [n, 512, 512] as raw numbers. Half the batch is shrunk, half full size.
        `own_iso` [n]: the ISO that the clean squares' own grain is like."""
        n = len(squares)
        k = n // 2 if n > 1 else int(torch.rand(1, generator=self.order) < 0.5)
        parts = [self.clean(p.float(), half) for p, half in ((squares[:k], True), (squares[k:], False)) if len(p)]
        rgb, sure = torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
        left = torch.tensor([FINE_LEFT[0]] * k + [FINE_LEFT[1]] * (n - k), device=self.device)[:, None, None, None]
        factor = self.light(n) * self.paint(rgb)
        rgb = rgb * factor
        grain = left * self.a_per_iso * own_iso[:, None, None, None] * factor * rgb.clamp(min=0)
        if dark is None:
            iso = 100 * 2 ** (self.rand(n) * 8)
            d = self.made_up_dark(iso, SIDE)
        else:  # between the ISOs that were measured, the nearest one is stretched or shrunk
            ends = self.ends[torch.searchsorted(self.isos, dark_iso).clamp(max=len(self.isos) - 1)]
            iso = ends[:, 0] * (ends[:, 1] / ends[:, 0]) ** self.rand(n)
            d = self._crops(dark[:, None].float(), SIDE, True)[:, 0] * (iso / dark_iso)[:, None, None] / RANGE
            for low, high, part in self.gaps:
                other = low * (high / low) ** self.rand(n)
                use = self.rand(n) < part
                iso = torch.where(use, other, iso)
                d = torch.where(use[:, None, None], self.made_up_dark(other, SIDE), d)
        rgb = rgb.clamp(max=1.0)
        offset = int(torch.randint(16, (1,), generator=self.order)) * 2
        return Batch(self.record(rgb, iso, d, self.fringes(n), LOSSY_PART, offset), rgb, sure, iso, grain)


def bilinear(noisy: torch.Tensor) -> torch.Tensor:
    """The plain picture a noisy input shows, for the before/after view."""
    w = torch.from_numpy(bilinear_demosaic()).to(noisy)
    return F.pixel_shuffle(F.conv2d(F.pad(noisy, (1, 1, 1, 1), mode="reflect"), w), 2)
