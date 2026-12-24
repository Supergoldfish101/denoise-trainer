"""The patch cache: what goes in, that it can be stopped and carried on, and that it is honest about disk space."""

import numpy as np
import pytest

from denoise_trainer import arw, photos, prepare


@pytest.fixture(scope="module")
def found(photo_set, tmp_path_factory):
    return photos.scan([photos.Folder(str(photo_set[0]))], tmp_path_factory.mktemp("s") / "m.json")


def test_build_makes_the_cache_it_planned(found, tmp_path):
    before = prepare.plan(found, tmp_path)
    assert (before.clean, before.dark, before.new_files) == (7, 13, 20) and before.fits
    index = prepare.build(found, tmp_path)
    written = sum(p.stat().st_size for p in tmp_path.rglob("*.npy"))
    assert written == pytest.approx(before.bytes_total, rel=0.01)
    assert index["complete"] and len(index["clean"]) == 6 and len(index["holdout"]) == 1 and len(index["dark"]) == 13
    assert not {r["photo"] for r in index["clean"]} & ({r["photo"] for r in index["holdout"]} | {r["photo"] for r in index["test"]})
    assert index["noise"]["a_measured"] and set(index["noise"]["read"]) == {"100", "1600", "6400", "25600"}
    a = np.load(tmp_path / index["clean"][0]["file"], mmap_mode="r")
    assert a.dtype == np.uint16 and a.shape[1:] == (640, 640)
    src = arw.read_mosaic(arw.read_info(index["clean"][0]["photo"]))[8:-8, 8:-8]
    assert any(np.array_equal(a[0], src[y:y + 640, x:x + 640]) for y in range(0, 385, 2) for x in (0, 896)), "cut on a red photosite, unchanged"
    d = np.load(tmp_path / index["dark"][0]["file"])
    assert d.dtype == np.int16 and abs(float(np.median(d))) < 20
    assert prepare.plan(found, tmp_path).new_files == 0 and prepare.load(tmp_path) == index


def test_it_can_be_stopped_and_carried_on(found, tmp_path):
    calls = []
    index = prepare.build(found, tmp_path, progress=lambda i, n: calls.append(i), stop=lambda: len(calls) >= 5, workers=1)
    assert not index["complete"] and 0 < prepare.plan(found, tmp_path).new_files < 20
    assert prepare.build(found, tmp_path)["complete"]


def test_a_full_disk_is_noticed_before_writing(found, tmp_path, monkeypatch):
    monkeypatch.setattr(prepare, "free_bytes", lambda _: 1 << 30)
    assert not prepare.plan(found, tmp_path).fits
    with pytest.raises(arw.RawFileError, match="disk space"):
        prepare.build(found, tmp_path)
    assert not list(tmp_path.rglob("*.npy"))


def test_photos_of_the_same_moment_are_held_out_together(found):
    from dataclasses import replace

    base = next(p for p in found if p.role == photos.CLEAN)
    at = lambda i, minute: replace(base, path=f"{i}", info=base.info | {"taken": f"2026:12:04 12:{minute:02d}:{i % 60:02d}"})
    shots = [at(i, i // 20 * 5) for i in range(40)] + [at(100, 40), at(101, 50)]  # two long series and two single shots
    held = prepare.hold_out(shots)
    assert held == {"100", "101"}
    empty = replace(at(102, 55), stats=base.stats | {"busy": 0.01})
    assert "102" not in prepare.hold_out([*shots, at(103, 58), empty]), "an empty sky is no test"
    assert len(prepare.hold_out(shots[:20])) == prepare.HOLDOUT_MIN


def test_ordinary_high_iso_photos_are_kept_for_comparing(found, tmp_path):
    index = prepare.build(found, tmp_path)
    assert [r["iso"] for r in index["eye"]] == [12800]


@pytest.mark.parametrize("by", [2, 4])
def test_shrinking_keeps_the_picture_in_place_and_averages_the_noise(by):
    torch = pytest.importorskip("torch")
    from denoise_trainer import synth

    h, w = 1536, 1216
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    view = np.stack([4000 + 1500 * np.sin(x / 40 + c) * np.cos(y / 55 - c) for c in range(3)])  # each colour another picture
    m = synth.mosaic(torch.from_numpy(view)[None])[0].numpy()
    want = synth.mosaic(torch.from_numpy(view.reshape(3, h // by, by, w // by, by).mean((2, 4)))[None])[0].numpy()
    got = prepare.shrunk(m.round().astype(np.uint16), by)
    assert got.shape == (h // by, w // by) and got.dtype == np.uint16
    assert np.abs(got.astype(float) - want)[4:-4, 4:-4].max() < 12, "in place, colours right, no seams between strips"
    noise = np.random.default_rng(1).normal(0, 60, (h, w))
    left = prepare.shrunk((m + noise).round().astype(np.uint16), by).astype(float) - got
    assert left.var() / 60 ** 2 == pytest.approx(photos.NOISE_LEFT[by], rel=0.08)


def test_a_shrunk_photo_goes_into_the_cache(tmp_path):
    import scenes

    from denoise_trainer import fakeraw

    big = np.tile(scenes.mosaic_of(scenes.scene(51)) * 0.4, (2, 2))
    fakeraw.write_arw(tmp_path / "a.arw", scenes.exposed(big.astype(np.float32), 640, 1), iso=640)
    found = photos.scan([photos.Folder(str(tmp_path))], tmp_path / "m.json")
    before = prepare.plan(found, tmp_path / "c")
    index = prepare.build(found, tmp_path / "c")
    (row,) = index["clean"] + index["holdout"]
    a = np.load(tmp_path / "c" / row["file"])
    assert before.clean == 1 and a.nbytes == pytest.approx(before.bytes_total, rel=0.01) and a.shape[1:] == (640, 640)
    assert row["iso"] == 640 and row["own_iso"] == pytest.approx(230.4)
