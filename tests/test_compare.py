"""Scores must reward removing noise and punish smearing detail, and the whole comparison must run in LightCraft."""

import io
import struct

import numpy as np
import pytest
import scenes
from test_export import M, smoothing

from denoise_trainer import align, arw, compare, export, lightcraft, photos, prepare


@pytest.fixture(scope="module")
def pair():
    ref = np.clip(scenes.scene(21, 512, 768) ** (1 / 2.2), 0, 1)
    noisy = np.clip(ref + np.random.default_rng(0).normal(0, 0.06, ref.shape), 0, 1)
    return (noisy * 65535).astype(np.uint16), (ref * 65535).astype(np.uint16)


def test_scores_tell_noise_from_detail(pair):
    noisy, ref = pair
    smeared = (scenes.blur(noisy / 65535, 2.5).clip(0, 1) * 65535).astype(np.uint16)
    n, r, s = compare.score(noisy, ref), compare.score(ref, ref), compare.score(smeared, ref)
    assert r["noise"] < 1e-4 and r["detail"] == pytest.approx(1, abs=0.01)
    assert n["detail"] == pytest.approx(1, abs=0.1) and n["noise"] > 0.04
    assert s["noise"] < n["noise"] / 3 and s["detail"] < 0.6


def test_a_brightness_difference_does_not_count(pair):
    _, ref = pair
    assert compare.score((ref * 0.8 + 900).astype(np.uint16), ref)["likeness"] > 60


def warped(rgb, shift, zoom=0.0, turn=0.0):
    """The picture after the camera was nudged."""
    move = align.Move(np.array(shift, float), np.array([[zoom, -turn], [turn, zoom]]), 0.0)
    return align.moved(rgb, move, rgb.shape[:2])


@pytest.mark.parametrize("shift, zoom, turn", [((0, 0), 0, 0), ((13.13, -18.93), 0, 0), ((-1.9, 8.98), 3e-4, 0), ((0.6, 2.4), -1e-4, 2e-4)])
def test_a_nudged_tripod_is_measured_and_undone(shift, zoom, turn):
    clean = np.clip(scenes.blur(scenes.scene(22, 1040, 1552), 0.8) ** (1 / 2.2), 0, 1)
    to16 = lambda v: (np.clip(v, 0, 1) * 65535).astype(np.uint16)
    b = warped(to16(clean), shift, zoom, turn)
    light = np.linspace(0.85, 1.1, b.shape[1])[None, :, None]  # the daylight changed too
    noisy = to16(b / 65535 * light + np.random.default_rng(3).normal(0, 0.05, b.shape))
    m = align.measure(to16(clean), noisy)
    assert m.good and np.abs(m.shift - shift).max() < 0.1
    assert np.abs(m.slope - [[zoom, -turn], [turn, zoom]]).max() < 1.5e-4  # 0.1 pixel at the edge
    size = (832, 1344)
    found, true = align.moved(to16(clean), m, size), compare.middle(b, size[::-1])
    assert compare.score(true, found)["detail"] > 0.97
    assert compare.score((true * light[:, 104:-104]).clip(0, 65535).astype(np.uint16), found)["likeness"] > 32
    if any(shift):
        assert compare.score(true, compare.middle(to16(clean), size[::-1]))["detail"] < 0.8, "without lining up, detail looks lost"


def test_a_shift_goes_the_right_way():
    a = np.clip(scenes.scene(23, 1040, 1552) ** (1 / 2.2), 0, 1)
    m = align.measure(a, np.roll(a, (6, -10), (0, 1)))
    assert np.allclose(m.shift, (6, -10), atol=0.05) and m.rest < 0.05
    assert np.abs(align.moved(a, m, (800, 1200)) - compare.middle(np.roll(a, (6, -10), (0, 1)), (1200, 800))).mean() < 0.01


def test_what_cannot_be_lined_up_is_not_scored():
    a = np.clip(scenes.scene(24, 1040, 1552) ** (1 / 2.2), 0, 1)
    assert align.measure(a, np.clip(scenes.scene(25, 1040, 1552) ** (1 / 2.2), 0, 1)) is None or not align.measure(a, scenes.scene(25, 1040, 1552)).good
    near = a.copy()  # near and far things move by different amounts when the tripod itself is moved
    for k in range(0, 1552, 194):
        near[:, k:k + 194] = np.roll(a, ((k // 194) % 3 * 2, 0), (0, 1))[:, k:k + 194]
    m = align.measure(a, near)
    assert m is None or not m.good
    assert align.measure(np.full((600, 600), 0.4), np.full((600, 600), 0.4)) is None, "nothing to go by"


def raw_with_jpeg(path, picture, nr, orientation=1):
    """The parts of a Sony raw that say where the camera's own JPEG is: two picture lists and the maker's notes."""
    from PIL import Image

    b = io.BytesIO()
    Image.fromarray(picture).save(b, "JPEG", quality=97, subsampling=0)
    jpeg = b.getvalue()
    tag = lambda t, kind, n, v: struct.pack("<HHI", t, kind, n) + (struct.pack("<HH", v, 0) if kind == 3 else struct.pack("<I", v))
    ifd = lambda tags, then=0: struct.pack("<H", len(tags)) + b"".join(tags) + struct.pack("<I", then)
    exif, notes, second, at = 100, 200, 300, 400
    parts = {8: ifd([tag(0x112, 3, 1, orientation), tag(0x201, 4, 1, at), tag(0x202, 4, 1, 4), tag(0x8769, 4, 1, exif)], second),
             exif: ifd([tag(0x8827, 3, 1, 12800), tag(0x927C, 7, 90_000, notes)]), notes: ifd([tag(0x2009, 3, 1, nr)]),
             second: ifd([tag(0x201, 4, 1, at), tag(0x202, 4, 1, len(jpeg))])}
    data = bytearray(b"II*\0" + struct.pack("<I", 8)).ljust(at, b"\0")
    for k, p in parts.items():
        data[k:k + len(p)] = p
    path.write_bytes(bytes(data) + jpeg)
    return str(path)


@pytest.mark.parametrize("orientation, turns", [(1, 0), (6, 3), (8, 1)])
def test_the_cameras_own_jpeg_is_found_turned_and_lined_up(tmp_path, orientation, turns):
    upright = (np.clip(scenes.blur(scenes.scene(26, 1040, 1552), 0.8) ** (1 / 2.2), 0, 1) * 255).astype(np.uint8)
    p = raw_with_jpeg(tmp_path / "a.arw", np.rot90(upright, -turns), 2, orientation)
    s = compare.Shot("a", p, "", 12800, False)
    like = compare.middle(np.roll(upright, (3, -5), (0, 1)).astype(np.uint16) * 257, (1344, 832))
    out = compare.camera_picture(s, like)
    assert s.camera_nr == "normal" and out.shape == like.shape
    assert np.abs(out.astype(float) - like).mean() / 257 < 2, "in the same place"
    assert arw.camera_jpeg(p)[1:] == ("normal", turns)


def test_a_raw_without_a_camera_jpeg_is_no_problem(tmp_path):
    (tmp_path / "b.arw").write_bytes(b"II*\0" + struct.pack("<IHI", 8, 0, 0))
    assert compare.camera_picture(compare.Shot("b", str(tmp_path / "b.arw"), "", 6400, False), np.zeros((64, 64, 3), np.uint16)) is None


def test_the_shots_to_compare_cover_many_scenes_and_both_isos(tmp_path):
    test = [{"photo": f"{k}_{iso}.arw", "iso": iso, "scene": k, "light": 1 + iso / 1e5} for k in range(18) for iso in (100, 3200, 12800)]
    eye = [{"photo": f"eye{k}.arw", "iso": 6400} for k in range(6)]
    shots = compare.choose({"test": test, "eye": eye}, tmp_path, tmp_path)
    scored = [s for s in shots if s.reference]
    assert len(shots) == 10 and len(scored) == 7 and len({s.reference for s in scored}) == 7
    assert {s.iso for s in scored} == {3200, 12800} and all(s.reference.endswith("_100.arw") for s in scored)
    assert all(s.light == pytest.approx(1 + s.iso / 1e5) for s in scored)
    assert int(scored[-1].noisy.split("_")[0]) >= 15, "the last scenes count too"
    assert len(compare.choose({"test": test[:9], "eye": []}, tmp_path, tmp_path)) == 3


@pytest.mark.skipif(lightcraft.find_cli() is None, reason="LightCraft is not on this PC")
def test_the_whole_comparison_runs_in_lightcraft(photo_set, tmp_path):
    found = photos.scan([photos.Folder(str(photo_set[0]))], tmp_path / "m.json")
    index = prepare.build(found, tmp_path / "cache")
    export.write(tmp_path / "model", smoothing(), M)
    r = compare.run(index, tmp_path / "cache", tmp_path / "model", tmp_path / "out", home=tmp_path / "lc", rawnind=False)
    shot, eye = r["shots"]
    assert set(eye["pictures"]) == {"none", "builtin", "mine"} and not eye["scores"], "a photo without a clean twin is only shown"
    assert not r["made"] and set(shot["pictures"]) == {"reference", "none", "builtin", "mine"}
    assert all((tmp_path / "out" / f).stat().st_size > 10_000 for f in shot["pictures"].values())
    s = r["summary"]
    assert s["none"]["noise_removed"] == 0 and s["builtin"]["noise_removed"] > 0.5 and 0.1 < s["mine"]["noise_removed"]
    # without tripod scenes, noise is added to a held-back photo instead
    made = compare.choose(index | {"test": []}, tmp_path / "cache", tmp_path / "out")
    assert [m.made for m in made] == [True, False]
