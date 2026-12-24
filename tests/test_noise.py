"""Measuring noise: the numbers that go in must come out."""

import numpy as np
import pytest
import scenes

from denoise_trainer import arw, noise


def planes(m):
    return (arw.planes(m).astype(np.float32) - arw.BLACK) / scenes.RANGE


def test_the_quiet_block_constant_is_right():
    n = np.random.default_rng(0).normal(0, 1, (2050, 2050))
    d = n[:, :-2] - 2 * n[:, 1:-1] + n[:, 2:]
    d = d[:-2] - 2 * d[1:-1] + d[2:]
    v = np.sort((d.reshape(128, 16, 128, 16) ** 2).mean((1, 3)).ravel() / 36)
    assert v[: len(v) // 10].mean() == pytest.approx(noise._QUIET_BIAS, rel=0.02)


@pytest.mark.parametrize("iso", [1600, 12800])
def test_noise_is_read_from_an_ordinary_photo(iso):
    a, b = noise.estimate(planes(scenes.exposed(scenes.mosaic_of(scenes.scene(11, 2080, 3104)), iso, 5)))
    truth = np.sqrt(scenes.A_PER_ISO * iso * 0.18 + noise.typical_read_sigma(iso) ** 2)
    assert np.sqrt(a * 0.18 + b) == pytest.approx(truth, rel=0.25)


def test_dark_frame_facts():
    f = noise.dark_facts(planes(scenes.dark(6400, 3, 2080, 3104)))
    s = noise.typical_read_sigma(6400)
    assert f["sigma"] == pytest.approx(s, rel=0.05)
    assert f["rows"] == pytest.approx(0.12 * s, rel=0.25) and f["cols"] == pytest.approx(0.05 * s, rel=0.4)
    assert 0 < f["hot"] < 1e-4 and abs(f["offset"]) < 0.1 * s


@pytest.mark.parametrize("sigma", [1.3, 1.8, 2.3, 2.6])
def test_weak_camera_noise_is_not_rounded_to_whole_steps(sigma):
    m = np.rint(np.random.default_rng(1).normal(arw.BLACK, sigma, (2080, 3104)))
    want = np.sqrt(sigma ** 2 + 1 / 12) / scenes.RANGE
    assert noise.dark_facts(planes(m))["sigma"] == pytest.approx(want, rel=0.02)


def test_fit_and_in_between_isos():
    darks = [(iso, noise.dark_facts(planes(scenes.dark(iso, k)))) for iso in (100, 1600, 25600) for k in range(2)]
    m = noise.fit([(100, 2.5e-5), (1600, 4e-4), (6400, 1.7e-3), (100, 9.0)], darks)
    assert m.a_measured and m.a_photos == 3 and m.a_per_iso == pytest.approx(2.5e-7, rel=0.1)
    assert m.read[1600]["frames"] == 2
    assert m.read_sigma(1600) < m.read_sigma(6400) < m.read_sigma(25600)
    assert noise.NoiseModel.from_dict(m.as_dict()) == m


def test_nothing_is_carried_across_the_cameras_switch():
    m = noise.NoiseModel(read={i: {"sigma": 2 * noise.typical_read_sigma(i)} for i in (400, 1600)})
    for iso in (500, 640):
        assert m.read_sigma(iso) == pytest.approx(2 * noise.typical_read_sigma(iso))
    assert m.read_sigma(500) > 2 * m.read_sigma(640), "the camera is cleaner above its switch"
    r = noise.reach((100, 200, 400, 640, 1600, 6400, 12800, 25600))
    assert r[400][1] < noise.GAIN_SWITCH <= r[640][0] and r[100][0] == 100
    ends = [r[i] for i in sorted(r)]
    assert all(a[1] == pytest.approx(b[0]) or a[1] < 640 <= b[0] for a, b in zip(ends, ends[1:])), "no ISO is left out"
    assert noise.reach([1600]) == {1600: (640.0, pytest.approx(1600 * 2 ** 0.5))}


def test_high_iso_photos_decide_the_light_noise():
    m = noise.fit([(100, 3e-5)] * 20 + [(6400, 2e-7 * 6400), (12800, 2e-7 * 12800), (12800, 2.1e-7 * 12800)], [])
    assert m.a_per_iso == pytest.approx(2e-7, rel=0.01) and m.a_photos == 3


def test_without_measurements_typical_values_are_used_and_marked():
    m = noise.fit([], [])
    assert not m.a_measured and m.a_per_iso == noise.TYPICAL_A_PER_ISO and m.read_sigma(6400) == noise.typical_read_sigma(6400)
