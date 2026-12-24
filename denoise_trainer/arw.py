"""Reading Sony raws: the facts in the header, and the sensor values.

Header reading is our own small TIFF reader, so sorting hundreds of photos does not decode them all.
Sensor values come from LibRaw (through rawpy). Black, white and scale follow LightCraft exactly:
`(value - black) / (white - black)`, not white balanced, so training sees what LightCraft will feed the model.
Photos are only ever opened for reading.
"""

from __future__ import annotations

import io
import struct
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

CAMERA = "ILCE-1M2"
CAMERA_NAME = "Sony A1 II"
BLACK = 512
WHITE = 16383

UNCOMPRESSED = "uncompressed"
LOSSLESS = "lossless L"
LOSSLESS_SMALL = "lossless M or S"
LOSSY = "lossy compressed"
PIXEL_SHIFT = "pixel shift"
UNKNOWN = "unknown"
TRAINABLE = (UNCOMPRESSED, LOSSLESS, LOSSY)

_TYPES = {1: (1, "B"), 2: (1, "s"), 3: (2, "H"), 4: (4, "I"), 5: (8, "II"), 6: (1, "b"), 7: (1, "B"),
          8: (2, "h"), 9: (4, "i"), 10: (8, "ii"), 11: (4, "f"), 12: (8, "d"), 13: (4, "I")}
_MAX_VALUES = 65536


class RawFileError(Exception):
    """The file cannot be used; the message is written for the user."""


@dataclass
class Info:
    path: str
    make: str = ""
    model: str = ""
    kind: str = UNKNOWN
    width: int = 0
    height: int = 0
    crop: tuple[int, int, int, int] = (0, 0, 0, 0)  # x, y, width, height
    black: float = BLACK
    white: float = WHITE
    iso: int = 0
    seconds: float = 0.0
    aperture: float = 0.0
    focal: float = 0.0
    lens: str = ""
    taken: str = ""  # "YYYY:MM:DD HH:MM:SS"
    pattern: tuple[int, ...] = (0, 1, 1, 2)
    white_balance: tuple[float, float, float] = (1.0, 1.0, 1.0)

    def as_dict(self) -> dict:
        return asdict(self)


class _Tiff:
    def __init__(self, data: bytes):
        if len(data) < 8 or data[:2] not in (b"II", b"MM"):
            raise RawFileError("This is not a Sony raw file.")
        self.data = data
        self.end = "<" if data[:2] == b"II" else ">"
        if struct.unpack_from(self.end + "H", data, 2)[0] != 42:
            raise RawFileError("This is not a Sony raw file.")
        self.first = struct.unpack_from(self.end + "I", data, 4)[0]

    def ifd(self, at: int) -> dict[int, list]:
        out: dict[int, list] = {}
        if at <= 0 or at + 2 > len(self.data):
            return out
        count = struct.unpack_from(self.end + "H", self.data, at)[0]
        for i in range(min(count, 512)):
            entry = at + 2 + 12 * i
            if entry + 12 > len(self.data):
                break
            tag, kind, n = struct.unpack_from(self.end + "HHI", self.data, entry)
            size, code = _TYPES.get(kind, (0, ""))
            if not size or n == 0 or n > _MAX_VALUES:
                continue
            where = entry + 8 if size * n <= 4 else struct.unpack_from(self.end + "I", self.data, entry + 8)[0]
            if where + size * n > len(self.data):
                continue
            if kind == 2:
                out[tag] = [self.data[where:where + n].split(b"\0")[0].decode("latin-1").strip()]
                continue
            values = struct.unpack_from(self.end + code * n, self.data, where)
            if kind in (5, 10):
                values = [a / b if b else 0.0 for a, b in zip(values[::2], values[1::2])]
            out[tag] = list(values)
        return out


def _one(ifd: dict, tag: int, default=0):
    v = ifd.get(tag)
    return v[0] if v else default


def _raw_kind(raw: dict) -> str:
    compression, photometric, samples = _one(raw, 0x103, 1), _one(raw, 0x106), _one(raw, 0x115, 1)
    if samples == 4:
        return PIXEL_SHIFT
    if samples == 3 or photometric in (6, 34892):
        return LOSSLESS_SMALL
    if compression == 1:
        return UNCOMPRESSED
    if compression == 7:
        return LOSSLESS
    if compression in (32766, 32767):
        return LOSSY
    return UNKNOWN


def read_info(path: str | Path, header_bytes: int = 4 << 20) -> Info:
    """Camera, settings and raw type from the header. Reads the start of the file only (more if the header needs it)."""
    path = Path(path)
    size = path.stat().st_size
    with open(path, "rb") as f:
        data = f.read(min(size, header_bytes))
        info = _parse(path, data)
        if info is None and size > len(data):
            f.seek(0)
            info = _parse(path, f.read())
    if info is None:
        raise RawFileError("No raw picture was found in this file.")
    return info


def _parse(path: Path, data: bytes) -> Info | None:
    t = _Tiff(data)
    main = t.ifd(t.first)
    raws = [r for r in (t.ifd(at) for at in main.get(0x14A, [])) if _one(r, 0x100) and _one(r, 0x101)]
    raws = [r for r in raws if _one(r, 0x106) in (32803, 6, 34892, 32892) and _one(r, 0xFE) == 0] or raws
    if not raws and _one(main, 0x106) == 32803:
        raws = [main]
    if not raws:
        return None
    raw = max(raws, key=lambda r: _one(r, 0x100) * _one(r, 0x101))
    exif = t.ifd(_one(main, 0x8769))
    w, h = int(_one(raw, 0x100)), int(_one(raw, 0x101))
    iso = int(_one(exif, 0x8827))
    if iso in (0, 65535):  # the old tag stops at 65535
        iso = int(_one(exif, 0x8833) or _one(exif, 0x8832) or iso)
    black = raw.get(0x7310)
    levels = raw.get(0x7313) or [1, 1, 1, 1]
    green = (levels[1] + levels[2]) / 2 if len(levels) == 4 and levels[1] and levels[2] else 1.0
    origin, extent = raw.get(0x74C7) or raw.get(0xC61F), raw.get(0x74C8) or raw.get(0xC620)
    crop = (0, 0, w, h)
    if origin and extent and len(origin) == 2 and len(extent) == 2:
        x, y, cw, ch = (int(v) for v in (*origin, *extent))
        if cw > 0 and ch > 0 and x + cw <= w and y + ch <= h:
            crop = (x, y, cw, ch)
    return Info(
        path=str(path), make=str(_one(main, 0x10F, "")), model=str(_one(main, 0x110, "")), kind=_raw_kind(raw),
        width=w, height=h, crop=crop, black=float(np.mean(black)) if black else float(BLACK), white=float(WHITE), iso=iso,
        seconds=float(_one(exif, 0x829A)), aperture=float(_one(exif, 0x829D)), focal=float(_one(exif, 0x920A)),
        lens=str(_one(exif, 0xA434, "")), taken=str(_one(exif, 0x9003, "") or _one(main, 0x132, "")),
        pattern=tuple(int(v) for v in raw.get(0x828E, (0, 1, 1, 2))),
        white_balance=(levels[0] / green, 1.0, levels[3] / green) if len(levels) == 4 else (1.0, 1.0, 1.0))


def _renamed(info: Info) -> io.BytesIO:
    """A copy in memory in which the camera is called ILCE-1. LibRaw 0.22 can silently give an empty picture for
    lossless files when it does not know the camera's name; the A1 uses the same layout and is on its list."""
    data = bytearray(Path(info.path).read_bytes())
    t = _Tiff(bytes(data[:4 << 20]))
    count = struct.unpack_from(t.end + "H", data, t.first)[0]
    for i in range(count):
        entry = t.first + 2 + 12 * i
        tag, _, n = struct.unpack_from(t.end + "HHI", data, entry)
        if tag == 0x110 and n > 4:
            at = struct.unpack_from(t.end + "I", data, entry + 8)[0]
            data[at:at + n] = b"ILCE-1".ljust(n, b"\0")
            return io.BytesIO(bytes(data))
    raise RawFileError("The camera name could not be found in this file.")


def _decode(info: Info, want_preview: bool) -> tuple[np.ndarray, bytes | None]:
    import rawpy

    if info.kind not in TRAINABLE:
        raise RawFileError(f"This raw is {info.kind}, which cannot be used for training.")
    if tuple(info.pattern) != (0, 1, 1, 2):
        raise RawFileError("The colour filter layout is not the one the A1 II has.")

    def read(source) -> tuple[np.ndarray, bytes | None]:
        # `source` must stay alive until the file is closed: rawpy lets go of a file in memory after the raw data is
        # read, and LibRaw would then take the preview from memory that is no longer there (a crash)
        preview = None
        with rawpy.imread(source) as raw:
            if want_preview:
                try:
                    thumb = raw.extract_thumb()
                    if thumb.format == rawpy.ThumbFormat.JPEG:
                        preview = bytes(thumb.data)
                except rawpy.LibRawError:
                    pass
            return np.array(raw.raw_image, dtype=np.uint16, copy=True), preview

    empty = lambda m: m[::16, ::16].max() == m[::16, ::16].min()
    try:
        mosaic, preview = read(info.path)
        if empty(mosaic) and info.kind == LOSSLESS and info.model == CAMERA:
            copy = _renamed(info)
            mosaic, preview = read(copy)
            del copy
    except rawpy.LibRawError as e:
        raise RawFileError(f"The raw data could not be read ({e}).") from e
    if mosaic.shape != (info.height, info.width):
        raise RawFileError(f"The raw data has an unexpected size ({mosaic.shape[1]} × {mosaic.shape[0]}).")
    if empty(mosaic):
        raise RawFileError("The raw data came out empty, so this file could not be read correctly.")
    return mosaic, preview


def read_mosaic(info: Info) -> np.ndarray:
    """The whole sensor frame as recorded (uint16, black included)."""
    return _decode(info, False)[0]


def read_mosaic_and_preview(info: Info) -> tuple[np.ndarray, bytes | None]:
    """The sensor frame, and the JPEG preview the camera stored beside it (None when there is none)."""
    return _decode(info, True)


NOISE_REDUCTION = {0: "off", 1: "low", 2: "normal", 3: "high", 256: "auto"}


def camera_jpeg(path: str | Path) -> tuple[bytes, str, int] | None:
    """The camera's own full-size picture stored in the raw, its High ISO NR setting (empty when not known), and how
    many quarter turns to the left bring it upright."""
    with open(path, "rb") as f:
        data = f.read(4 << 20)
        t = _Tiff(data)
        number = lambda at, code="I": struct.unpack_from(t.end + code, data, at)[0]
        at, found, seen = t.first, [], set()
        while at and at not in seen and at + 2 <= len(data):
            seen.add(at)
            d = t.ifd(at)
            if 0x201 in d and 0x202 in d:
                found.append((d[0x202][0], d[0x201][0]))
            end = at + 2 + 12 * number(at, "H")
            at = number(end) if end + 4 <= len(data) else 0
        if not found:
            return None
        size, start = max(found)
        f.seek(start)
        jpeg = f.read(size)
    if len(jpeg) < size or jpeg[:2] != b"\xff\xd8":
        return None
    setting = ""
    exif = _one(t.ifd(t.first), 0x8769)
    for i in range(number(exif, "H") if exif else 0):  # the maker's notes are too long for `ifd` to list
        entry = exif + 2 + 12 * i
        if number(entry, "H") == 0x927C:
            notes = number(entry + 8)
            notes += 12 if data[notes:notes + 4] == b"SONY" else 0
            setting = NOISE_REDUCTION.get(_one(t.ifd(notes), 0x2009, None), "")
    return jpeg, setting, {3: 2, 6: 3, 8: 1}.get(_one(t.ifd(t.first), 0x112, 1), 0)


def image_area(info: Info) -> tuple[slice, slice]:
    """Rows and columns of the picture itself, starting on a red photosite and even in size."""
    x, y, w, h = info.crop
    x0, y0 = x + (x & 1), y + (y & 1)
    w, h = (x + w - x0) & ~1, (y + h - y0) & ~1
    return slice(y0, y0 + h), slice(x0, x0 + w)


def planes(mosaic: np.ndarray) -> np.ndarray:
    """RGGB mosaic (even size) to four half-size planes `[R, G1, G2, B]`."""
    return np.stack([mosaic[0::2, 0::2], mosaic[0::2, 1::2], mosaic[1::2, 0::2], mosaic[1::2, 1::2]])
