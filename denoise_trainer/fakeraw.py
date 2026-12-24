"""Writes generated A1 II-style raw files, for tests and for noisy copies of held-out photos in Compare.

Three layouts, as the camera writes them: uncompressed 14-bit words, lossless compressed L (512 x 512 tiles, each a
lossless JPEG of four half-size colour planes), and lossy Compressed (see `lossy.py`). These files are generated, not real A1 II photos.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from . import arw, lossy as lossy_step

_SIZES = {2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 8: 2, 1: 1}


def _entry_bytes(kind: int, value) -> tuple[int, bytes]:
    if kind == 2:
        b = value.encode("latin-1") + b"\0"
        return len(b), b
    if kind == 5:
        return len(value), b"".join(struct.pack("<II", *v) for v in value)
    code = {1: "B", 3: "H", 4: "I", 7: "B", 8: "h"}[kind]
    return len(value), struct.pack(f"<{len(value)}{code}", *value)


def _ifd(entries: dict, at: int) -> bytes:
    """An IFD placed at offset `at`, its long values right after it."""
    head = struct.pack("<H", len(entries))
    extra_at = at + 2 + 12 * len(entries) + 4
    extra = b""
    for tag in sorted(entries):
        kind, value = entries[tag]
        n, b = _entry_bytes(kind, value)
        head += struct.pack("<HHI", tag, kind, n)
        if len(b) <= 4:
            head += b.ljust(4, b"\0")
        else:
            head += struct.pack("<I", extra_at + len(extra))
            extra += b + (b"\0" if len(b) & 1 else b"")
    return head + struct.pack("<I", 0) + extra


def _huffman_spec() -> tuple[bytes, list[tuple[int, int]]]:
    """A fixed table for difference sizes 0..14: (DHT counts and symbols, [(code, length)])."""
    lengths = [3, 3, 3, 3, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]  # Kraft sum below 1, no all-ones code
    order = sorted(range(15), key=lambda s: (lengths[s], s))
    codes, code, last = [(0, 0)] * 15, 0, 0
    for s in order:
        code <<= lengths[s] - last
        last = lengths[s]
        codes[s] = (code, last)
        code += 1
    counts = bytes(sum(1 for v in lengths if v == n) for n in range(1, 17))
    return counts + bytes(order), codes


def _lossless_jpeg(frame: np.ndarray) -> bytes:
    """Lossless JPEG (predictor 1, 14 bit) of `[4, h, w]`, components interleaved."""
    n, h, w = frame.shape
    v = frame.astype(np.int32)
    pred = np.empty_like(v)
    pred[:, :, 1:] = v[:, :, :-1]
    pred[:, 1:, 0] = v[:, :-1, 0]
    pred[:, 0, 0] = 1 << 13
    diff = (v - pred).transpose(1, 2, 0).ravel()
    size = np.zeros(diff.shape, np.int64)
    mag = np.abs(diff)
    for bit in range(14):
        size += mag >= (1 << bit)
    spec, codes = _huffman_spec()
    code = np.array([c for c, _ in codes], np.uint64)[size]
    length = np.array([b for _, b in codes], np.int64)[size]
    extra = np.where(diff >= 0, diff, diff + (1 << size) - 1).astype(np.uint64)
    word = (code << size.astype(np.uint64)) | extra
    total = length + size
    ends = np.cumsum(total)
    bits = np.zeros(int(ends[-1] + 7) & ~7, np.uint8)
    bits[int(ends[-1]):] = 1
    starts = ends - total
    for k in range(int(total.max())):
        use = total > k
        bits[starts[use] + k] = (word[use] >> (total[use] - 1 - k).astype(np.uint64)) & np.uint64(1)
    body = np.packbits(bits)
    stuffed = np.insert(body, np.flatnonzero(body == 0xFF) + 1, 0).tobytes()
    sof = struct.pack(">BHHB", 14, h, w, n) + b"".join(bytes([i, 0x11, 0]) for i in range(n))
    sos = bytes([n]) + b"".join(bytes([i, 0]) for i in range(n)) + bytes([1, 0, 0])
    segment = lambda marker, b: marker + struct.pack(">H", len(b) + 2) + b
    return (b"\xff\xd8" + segment(b"\xff\xc4", b"\0" + spec) + segment(b"\xff\xc3", sof) + segment(b"\xff\xda", sos)
            + stuffed + b"\xff\xd9")


def _lossy_rows(mosaic: np.ndarray) -> bytes:
    """Lossy Compressed: 16 bytes for each 16 neighbours of one colour in a row. The width must be a multiple of 32."""
    h, w = mosaic.shape
    codes = lossy_step.CODE[np.minimum(mosaic, 16383)].reshape(h, -1, 16, 2).swapaxes(2, 3).reshape(-1, 16)
    high, low, at_high, at_low, _, steps = lossy_step.pack(codes)
    same = at_high == at_low  # all equal: the two must still name different pixels
    at_low = np.where(same, 1, at_low)
    k = np.arange(16)[None]
    steps = steps[(k != at_high) & (k != at_low)].reshape(-1, 14)
    fields = np.concatenate([high, low, at_high, at_low, steps], 1)
    widths = [11, 11, 4, 4] + [7] * 14
    bits = np.concatenate([(fields[:, i:i + 1] >> np.arange(n)) & 1 for i, n in enumerate(widths)], 1).astype(np.uint8)
    return np.packbits(bits, axis=1, bitorder="little").tobytes()


def write_arw(path: str | Path, mosaic: np.ndarray, *, iso: int = 100, seconds: tuple[int, int] = (1, 100),
              taken: str = "2026:12:22 12:00:00", model: str = arw.CAMERA, lossless: bool = False, lossy: bool = False,
              white_balance: tuple[int, int, int, int] = (2100, 1024, 1024, 1700), margin: int = 0,
              compression: int | None = None, photometric: int = 32803, preview: bytes | None = None) -> Path:
    """Write an RGGB uint16 mosaic (black included) as an ARW-style file. `compression` and `photometric` can be set
    to values the pixels do not have, to make header-only examples of files that must be refused. As in the camera's own
    files, a lossless raw is filled up with zeros to whole tiles and its header gives that larger size."""
    h, w = mosaic.shape
    crop_w, crop_h = w - 2 * margin, h - 2 * margin
    if lossless:
        mosaic = np.pad(mosaic, ((0, -h % 512), (0, -w % 512)))
        h, w = mosaic.shape
    raw = {0xFE: (4, [0]), 0x100: (4, [w]), 0x101: (4, [h]), 0x102: (3, [14]), 0x103: (3, [compression or (7 if lossless else 32767 if lossy else 1)]),
           0x106: (3, [photometric]), 0x115: (3, [1]), 0x11C: (3, [1]), 0x828D: (3, [2, 2]), 0x828E: (1, [0, 1, 1, 2]),
           0x7310: (3, [arw.BLACK] * 4), 0x7313: (8, list(white_balance)),
           0x74C7: (4, [margin, margin]), 0x74C8: (4, [crop_w, crop_h])}
    if lossless:
        tiles = []
        for y in range(0, h, 512):
            for x in range(0, w, 512):
                tiles.append(_lossless_jpeg(arw.planes(mosaic[y:y + 512, x:x + 512])))
        raw |= {0x142: (4, [512]), 0x143: (4, [512])}
        where, sizes = 0x144, 0x145
    else:
        tiles = [_lossy_rows(mosaic) if lossy else mosaic.astype("<u2").tobytes()]
        raw |= {0x116: (4, [h])} | ({0x7010: (3, [8000, 10400, 12900, 14100])} if lossy else {})
        where, sizes = 0x111, 0x117
    exif = {0x829A: (5, [seconds]), 0x829D: (5, [(56, 10)]), 0x8827: (3, [min(iso, 65535)]), 0x8833: (4, [iso]),
            0x9003: (2, taken), 0x920A: (5, [(50, 1)]), 0xA434: (2, "Generated test lens")}
    main = {0xFE: (4, [1]), 0x10F: (2, "SONY"), 0x110: (2, model), 0x112: (3, [1]), 0x132: (2, taken),
            0x14A: (4, [0]), 0x8769: (4, [0])}
    if preview:
        main |= {0x201: (4, [0]), 0x202: (4, [len(preview)])}
    raw[where], raw[sizes] = (4, [0] * len(tiles)), (4, [len(t) for t in tiles])
    main_at = 8
    raw_at = main_at + len(_ifd(main, 0))
    exif_at = raw_at + len(_ifd(raw, 0))
    at = (exif_at + len(_ifd(exif, 0)) + 4095) & ~4095
    offsets = []
    data_at = at
    for t in tiles:
        offsets.append(at)
        at += len(t) + (len(t) & 1)
    if preview:
        main[0x201] = (4, [at])
        tiles.append(preview)
    main[0x14A], main[0x8769], raw[where] = (4, [raw_at]), (4, [exif_at]), (4, offsets)
    head = b"II*\0" + struct.pack("<I", main_at) + _ifd(main, main_at) + _ifd(raw, raw_at) + _ifd(exif, exif_at)
    path = Path(path)
    with open(path, "wb") as f:
        f.write(head.ljust(data_at, b"\0"))
        for t in tiles:
            f.write(t + (b"\0" if len(t) & 1 else b""))
    return path
