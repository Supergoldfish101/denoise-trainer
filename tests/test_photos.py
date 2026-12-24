"""Reading raws and sorting them, on generated files in the A1 II's two trainable layouts."""

import hashlib
from pathlib import Path

import numpy as np
import pytest
import scenes

from denoise_trainer import arw, fakeraw, lossy, photos


@pytest.mark.parametrize("iso", [100, 12800])
def test_the_lossy_step_is_the_one_the_raw_reader_undoes(tmp_path, iso):
    m = scenes.exposed(scenes.mosaic_of(scenes.scene(3, 512, 1536)), iso, 1)
    info = arw.read_info(fakeraw.write_arw(tmp_path / "a.arw", m, iso=iso, lossy=True, margin=8))
    assert info.kind == arw.LOSSY
    back = arw.read_mosaic(info)
    assert np.array_equal(back, lossy.squeeze(m)), "LibRaw and lossy.py must agree on every pixel"
    assert (lossy.squeeze(back) == back).mean() > 0.99
    noise = np.sqrt(scenes.A_PER_ISO * iso * np.maximum(m.astype(float) - arw.BLACK, 1) / scenes.RANGE) * scenes.RANGE
    assert 0 < np.abs(back.astype(int) - m).mean() < noise.mean(), "it must stay below the light noise"


@pytest.mark.parametrize("lossless", [False, True])
def test_raw_values_come_back_exactly(tmp_path, lossless):
    m = scenes.exposed(scenes.mosaic_of(scenes.scene(3, 1040, 1552)), 3200, 1)
    m[:30, :30], m[40:60, 40:60] = arw.WHITE, 0
    info = arw.read_info(fakeraw.write_arw(tmp_path / "a.arw", m, iso=3200, lossless=lossless, margin=8))
    assert (info.model, info.iso, info.black, info.crop) == ("ILCE-1M2", 3200, 512, (8, 8, 1536, 1024))
    assert info.kind == (arw.LOSSLESS if lossless else arw.UNCOMPRESSED)
    back = arw.read_mosaic(info)
    assert back.shape == ((1536, 2048) if lossless else m.shape) and np.array_equal(back[:1040, :1552], m)


def test_a_preview_can_be_read_together_with_a_lossless_raw(tmp_path):
    """The first real Lossless photo crashed the reader here: the copy in memory was let go too early."""
    import io

    from PIL import Image

    jpeg = io.BytesIO()
    Image.effect_noise((800, 600), 60).convert("RGB").save(jpeg, "JPEG")
    m = scenes.exposed(scenes.mosaic_of(scenes.scene(3, 1040, 1552)), 400, 1)
    p = fakeraw.write_arw(tmp_path / "a.arw", m, iso=400, lossless=True, margin=8, preview=jpeg.getvalue())
    for _ in range(5):
        back, preview = arw.read_mosaic_and_preview(arw.read_info(p))
        junk = [bytearray(p.stat().st_size) for _ in range(8)]  # reuses memory that was given back
        same = np.array_equal(np.asarray(Image.open(io.BytesIO(preview))), np.asarray(Image.open(jpeg)))
        assert same and np.array_equal(back[:1040, :1552], m) and junk


REAL = Path(__file__).resolve().parents[1] / "data" / "samples"


@pytest.mark.skipif(not (REAL / "DSC05940.ARW").exists(), reason="the user's own test photos are not here")
def test_the_first_real_uncompressed_and_lossless_frames_agree():
    """Two lens-cap frames of one camera, minutes apart: its hot pixels must be in the same places."""
    frames = []
    for name, kind in (("DSC05939.ARW", arw.UNCOMPRESSED), ("DSC05940.ARW", arw.LOSSLESS)):
        info = arw.read_info(REAL / name)
        assert info.kind == kind
        m, preview = arw.read_mosaic_and_preview(info)
        assert preview[:2] == b"\xff\xd8"
        area = m[arw.image_area(info)]
        assert area.shape == (5760, 8640) and np.median(area) == 512
        frames.append(area > 512 + 25)
    a, b = frames
    assert (a & b).sum() > 20 * max((a & np.roll(b, 1, 1)).sum(), 1)


def test_an_empty_decode_is_refused(tmp_path):
    """LibRaw gives an all-black picture, without an error, for a lossless layout it does not know."""
    info = arw.read_info(fakeraw.write_arw(tmp_path / "a.arw", np.full((512, 512), 512, np.uint16)))
    with pytest.raises(arw.RawFileError, match="empty"):
        arw.read_mosaic(info)


def test_iso_above_65535_is_read(tmp_path):
    p = fakeraw.write_arw(tmp_path / "a.arw", np.zeros((64, 64), np.uint16), iso=102400)
    assert arw.read_info(p).iso == 102400


@pytest.mark.parametrize("data", [b"", b"II*\0", b"not a raw at all", b"II*\0\xff\xff\xff\x7f", bytes(4096)])
def test_broken_files_get_a_message_not_a_crash(tmp_path, data):
    (tmp_path / "x.arw").write_bytes(data)
    (found,) = photos.scan([photos.Folder(str(tmp_path))], tmp_path / "m.json")
    assert found.role == photos.UNUSED and found.why


def test_every_kind_of_photo_is_sorted(photo_set, tmp_path):
    root, expect = photo_set
    before = {p.name: (p.stat().st_mtime_ns, hashlib.md5(p.read_bytes()).hexdigest()) for p in root.iterdir()}
    found = {Path(p.path).name: p for p in photos.scan([photos.Folder(str(root))], tmp_path / "m.json")}
    assert found.keys() == expect.keys()
    wrong = {n: (p.role, p.why) for n, p in found.items()
             if (p.role != expect[n] if expect[n] in ("clean", "dark", "test", "noisy") else p.role != "unused" or expect[n] not in p.why)}
    assert not wrong
    after = {p.name: (p.stat().st_mtime_ns, hashlib.md5(p.read_bytes()).hexdigest()) for p in root.iterdir()}
    assert after == before, "the user's photos must never change"


def test_a_second_look_reuses_the_first_and_notices_changes(tmp_path, monkeypatch):
    folder = tmp_path / "p"
    folder.mkdir()
    for i in range(2):
        fakeraw.write_arw(folder / f"{i}.arw", scenes.exposed(scenes.mosaic_of(scenes.scene(i)), 100, i))
    seen = []
    real = photos.measure
    monkeypatch.setattr(photos, "measure", lambda i: seen.append(Path(i.path).name) or real(i))
    for _ in range(2):
        photos.scan([photos.Folder(str(folder))], tmp_path / "m.json")
    assert sorted(seen) == ["0.arw", "1.arw"]
    fakeraw.write_arw(folder / "1.arw", scenes.exposed(scenes.mosaic_of(scenes.scene(7)), 100, 7), iso=125)
    photos.scan([photos.Folder(str(folder))], tmp_path / "m.json")
    assert seen[2:] == ["1.arw"]


def test_the_checklist_counts_what_is_missing(photo_set, tmp_path):
    root, _ = photo_set
    found = photos.scan([photos.Folder(str(root), shutter="mechanical")], tmp_path / "m.json")
    needs = {n.key: n for n in photos.checklist(found)}
    assert needs["clean"].have == 7 and needs["clean"].missing == photos.CLEAN_GOAL - 7
    assert needs["dark1600"].have == 3 and not needs["dark1600"].enough
    assert needs["dark640"].have == 0
    assert needs["test"].have == 1 and needs["test"].enough
    assert photos.dark_shutters(found) == {"mechanical": 13}
    assert photos.can_prepare(found) == "" and photos.can_prepare([])


def test_a_real_looking_tripod_scene_is_kept_together(tmp_path):
    """As on the A1 II: the tripod was nudged (4 pixels of 1552 are like 22 of 8640), the
    corners are much darker at ISO 12800, and the shutter ran out of speed."""
    view = scenes.mosaic_of(scenes.scene(31)) * 0.3
    h, w = view.shape
    y, x = np.mgrid[-1:1:h * 1j, -1:1:w * 1j]
    corners = 1 - 0.42 * np.clip((np.hypot(x, y) / np.sqrt(2) - 0.4) / 0.6, 0, 1)
    shots = {100: view, 3200: np.roll(view, (2, -4), (0, 1)), 12800: np.roll(view, (-2, 4), (0, 1)) * corners * 1.85}
    for iso, m in shots.items():
        fakeraw.write_arw(tmp_path / f"{iso}.arw", scenes.exposed(m.astype(np.float32), iso, iso), iso=iso, taken="2026:12:20 09:00:00")
    fakeraw.write_arw(tmp_path / "other.arw", scenes.exposed(scenes.mosaic_of(scenes.scene(32)) * 0.3, 12800, 1), iso=12800, taken="2026:12:20 09:01:00")
    found = {Path(p.path).stem: p for p in photos.scan([photos.Folder(str(tmp_path))], tmp_path / "m.json")}
    assert [found[k].role for k in ("100", "3200", "12800", "other")] == [photos.TEST] * 3 + [photos.NOISY]
    assert found["3200"].light == pytest.approx(1, abs=0.03) and found["12800"].light == pytest.approx(1.7, abs=0.2)


def test_photos_up_to_iso_2000_are_clean_once_shrunk(tmp_path):
    """Sports and wildlife shots: sharp at the size they are used at, even when a little soft at full size."""
    (tmp_path / "any").mkdir()
    (tmp_path / "clean").mkdir()
    soft = lambda i: scenes.mosaic_of(scenes.blur(scenes.scene(i), 1.5)) * 0.4
    for name, iso, m in (("a640", 640, scenes.mosaic_of(scenes.scene(41)) * 0.4), ("a2000", 2000, soft(42)), ("a2500", 2500, soft(43)),
                         ("ablur", 1600, scenes.mosaic_of(scenes.blur(scenes.scene(44), 24)) * 0.4)):
        fakeraw.write_arw(tmp_path / "any" / f"{name}.arw", scenes.exposed(m.astype(np.float32), iso, iso), iso=iso, taken=f"2026:12:20 09:{iso % 60:02d}:00")
    fakeraw.write_arw(tmp_path / "clean" / "c3200.arw", scenes.exposed(soft(45).astype(np.float32), 3200, 5), iso=3200, taken="2026:12:20 11:00:00")
    found = {Path(p.path).stem: p for p in photos.scan([photos.Folder(str(tmp_path / "any")), photos.Folder(str(tmp_path / "clean"), "clean")], tmp_path / "m.json")}
    assert {k: v.role for k, v in found.items()} == {"a640": "clean", "a2000": "clean", "a2500": "noisy", "ablur": "noisy", "c3200": "unused"}
    assert "ISO 100 to 2000" in found["c3200"].why
    assert (found["a640"].shrink, found["a2000"].shrink) == (2, 4) and found["a2000"].own_iso == pytest.approx(240)


def test_photos_on_the_leave_out_list_are_not_learned_from(tmp_path):
    for i in range(2):
        fakeraw.write_arw(tmp_path / f"{i}.arw", scenes.exposed(scenes.mosaic_of(scenes.scene(i)), 100, i))
    for skip in ([str(tmp_path / "1.arw")], []):  # and it can be taken back
        found = photos.scan([photos.Folder(str(tmp_path))], tmp_path / "m.json", leave_out=skip)
        assert [p.role for p in found] == ["clean", "unused" if skip else "clean"] and bool(skip) == ("tripod" in found[1].why)
