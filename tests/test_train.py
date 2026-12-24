"""Noise making, the training loop, saving and resuming. Needs PyTorch and an NVIDIA card."""

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional
if not torch.cuda.is_available():
    pytest.skip("no NVIDIA card", allow_module_level=True)

from denoise_trainer import arw, export, lightcraft, network, photos, prepare, synth, train  # noqa: E402
from denoise_trainer.model import Net  # noqa: E402
from denoise_trainer.noise import NoiseModel  # noqa: E402
from denoise_trainer.presets import PRESETS  # noqa: E402

TINY = PRESETS["tiny"]


@pytest.fixture(scope="module")
def cache(photo_set, tmp_path_factory):
    folder = tmp_path_factory.mktemp("train")
    found = photos.scan([photos.Folder(str(photo_set[0]))], folder / "m.json")
    return folder / "cache", prepare.build(found, folder / "cache")


@pytest.fixture
def maker(cache):
    return synth.Maker(NoiseModel.from_dict(cache[1]["noise"]), torch.device("cuda"), 3)


# --- making noise -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("iso", [100, 1600, 25600])
@pytest.mark.parametrize("light", [0.002, 0.05, 0.4])
def test_noise_has_the_measured_strength(maker, iso, light):
    t = torch.full((4,), float(iso), device="cuda")
    read = maker.noise.read_sigma(iso)
    dark = torch.randn(4, 512, 512, device="cuda") * read
    v = maker.expose(torch.full((4, 512, 512), light, device="cuda"), t, dark)
    want = math.sqrt(maker.a_per_iso * iso * light + read ** 2 + (1 / synth.RANGE) ** 2 / 12)
    if light + 4 * want < 1 and light - 4 * want > -arw.BLACK / synth.RANGE:  # nothing is cut off
        assert float(v.std()) == pytest.approx(want, rel=0.03)
        assert float(v.mean()) == pytest.approx(light, abs=want / 100 + 2e-5)
    assert float(v.max()) <= 1 and float(v.min()) >= -arw.BLACK / synth.RANGE - 1e-6


def test_noise_is_slightly_like_its_neighbours_as_in_real_shots(maker):
    """Real ISO 3200 and 12800 tripod shots: 0.009 to 0.011 beside, 0.005 to 0.010 above, nothing further away."""
    light = torch.full((24, 512, 512), 0.1, device="cuda")
    v = maker.expose(light, torch.full((24,), 6400.0, device="cuda"), torch.zeros_like(light)) - 0.1
    like = lambda a, b: float((a * b).mean() / (v * v).mean())
    assert like(v[..., 1:], v[..., :-1]) == pytest.approx(0.0096, abs=0.002)
    assert like(v[:, 1:], v[:, :-1]) == pytest.approx(0.0060, abs=0.002)
    assert abs(like(v[..., 2:], v[..., :-2])) < 0.002 and abs(like(v[:, 1:, 1:], v[:, :-1, :-1])) < 0.002


def test_every_square_brings_the_iso_of_its_own_photo(tmp_path):
    from denoise_trainer.pools import Pools

    for k, iso in enumerate((100, 230, 230)):
        np.save(tmp_path / f"{k}.npy", np.full((4, 640, 640), 1000 + iso, np.uint16))
    rows = [{"file": f"{k}.npy", "iso": 640, "own_iso": iso} for k, iso in enumerate((100, 230, 230))]
    pools = Pools(tmp_path, {"clean": rows, "dark": []}, torch.device("cuda"), 1, 64, 64)
    g = torch.Generator("cuda").manual_seed(1)
    squares, dark, iso, own = pools.draw(400, g)
    pools.close()
    assert dark is None and torch.equal(squares[:, 0, 0].float() - 1000, own) and 0.15 < float((own == 100).float().mean()) < 0.55


def test_red_and_blue_are_moved_as_lightcraft_moves_them(maker):
    """LightCraft reads each red and blue value between the four nearest of its own colour, mixed by distance."""
    x = torch.rand(2, 40, 40, device="cuda")
    by = torch.tensor([[0.3, 0.6], [-0.7, 0.1]], device="cuda")
    out = synth.moved(x, by, "bilinear")
    for n in range(2):
        for r, c in ((5, 9), (20, 31), (30, 2)):
            y, z = r + float(by[n, 0]), c + float(by[n, 1])
            i, j = math.floor(y), math.floor(z)
            t, u = y - i, z - j
            want = (1 - t) * ((1 - u) * x[n, i, j] + u * x[n, i, j + 1]) + t * ((1 - u) * x[n, i + 1, j] + u * x[n, i + 1, j + 1])
            assert float(out[n, r, c]) == pytest.approx(float(want), abs=1e-4)


def test_moved_red_and_blue_land_on_the_clean_picture_with_softer_noise(maker):
    n = 16
    y, x = torch.meshgrid(torch.arange(256, device="cuda"), torch.arange(256, device="cuda"), indexing="ij")
    rgb = torch.stack([0.3 + 0.1 * torch.sin((x + a * y) / 15.0) for a in (0.5, 1.0, -0.7)]).expand(n, -1, -1, -1)
    by = torch.tensor([[[0.5, 0.5], [0.0, 0.5]]], device="cuda").expand(n, -1, -1)
    err = maker.record(rgb, torch.full((n,), 6400.0, device="cuda"), torch.zeros(n, 256, 256, device="cuda"), by) - synth.pack(synth.mosaic(rgb))
    err = err[:, :, 4:-4, 4:-4]
    plain = maker.record(rgb, torch.full((n,), 6400.0, device="cuda"), torch.zeros(n, 256, 256, device="cuda"), torch.zeros_like(by)) - synth.pack(synth.mosaic(rgb))
    left = err.std((0, 2, 3)) / plain.std((0, 2, 3))
    assert float(err.mean((0, 2, 3)).abs().max()) < 1e-3 and float(F.avg_pool2d(err.mean(0, keepdim=True), 12).abs().max()) < 6e-3
    assert [float(v) for v in left] == pytest.approx([0.5, 1.0, 1.0, 0.5 ** 0.5], abs=0.03)


def test_most_squares_have_red_and_blue_moved(maker):
    by = maker.fringes(4000)
    assert by.shape == (4000, 2, 2) and float(by.norm(dim=2).max()) <= 1
    assert float((by != 0).any(2).any(1).float().mean()) == pytest.approx(synth.FRINGE_PART, abs=0.03)
    assert float((by[:, 0, 0] * by[:, 1, 1] - by[:, 0, 1] * by[:, 1, 0]).abs().max()) < 1e-5  # along one line


def test_painted_colours_are_strong_and_only_ever_dim(maker):
    y, x = torch.meshgrid(torch.arange(256, device="cuda"), torch.arange(256, device="cuda"), indexing="ij")
    rgb = (0.3 + 0.2 * torch.sin(x / 9.0) * torch.cos(y / 14.0)).expand(400, 3, -1, -1)
    f = maker.paint(rgb)
    assert f.shape == rgb.shape and 0 < float(f.min()) and float(f.max()) <= 1 + 1e-6
    painted = (f != 1).flatten(1).any(1)
    assert float(painted.float().mean()) == pytest.approx(synth.PAINTED_PART, abs=0.08)
    red = (f[:, 0] > 2 * f[:, 1]) & (f[:, 0] > 2 * f[:, 2])
    assert float(red.float().mean()) > 0.02, "the clean photos themselves had 0.1 % of strong red"


@pytest.mark.parametrize("light", [0.01, 0.1, 0.5])
def test_the_clean_photos_own_grain_is_known(maker, light):
    """A flat wall photographed at the clean photos' ISO: all fine texture in it is grain, whatever was done to it since."""
    a = maker.a_per_iso * 140
    flat = torch.poisson(torch.full((64, 640, 640), light / a, device="cuda")) * a * synth.RANGE + arw.BLACK
    b = maker.batch(flat.round().int(), None, None, torch.full((64,), 140.0, device="cuda"))
    a = train.eye(b.clean)
    seen = (a - F.avg_pool2d(F.pad(a, (1, 1, 1, 1), mode="reflect"), 3, 1)) ** 2
    known = b.grain / (4 * (b.clean + train._SHADOW))
    whole = (b.clean.flatten(1).max(1).values < 0.95) & (b.clean.flatten(1).min(1).values > 0.004)  # neither burnt nor so dark that raw steps show
    for part in (slice(0, 32), slice(32, 64)):
        assert whole[part].sum() > 3 and float(seen[part][whole[part]].mean() / known[part][whole[part]].mean()) == pytest.approx(1, abs=0.15)


def test_a_smooth_answer_to_a_grainy_wall_is_not_marked_down(maker):
    a = maker.a_per_iso * 140
    flat = torch.poisson(torch.full((32, 640, 640), 0.15 / a, device="cuda")) * a * synth.RANGE + arw.BLACK
    b = maker.batch(flat.round().int(), None, None, torch.full((32,), 140.0, device="cuda"))
    smooth = F.avg_pool2d(F.pad(b.clean, (10, 10, 10, 10), mode="reflect"), 21, 1)
    asked = lambda out, b: float(train.loss_of(out, b, 1.0) - train.loss_of(out, b, 0.0))
    without = synth.Batch(b.noisy, b.clean, b.sure, b.iso)
    assert asked(smooth, b) < 0.4 * asked(smooth, without)


def test_recorded_colours_stay_in_their_places_when_mirrored(maker):
    # red sites hold 1000..1999, green 3000..3999, blue 5000..5999: any mix-up of the pattern shows
    g = np.random.default_rng(0)
    sq = g.integers(3000, 4000, (32, 640, 640))
    sq[:, 0::2, 0::2], sq[:, 1::2, 1::2] = g.integers(1000, 2000, (32, 320, 320)), g.integers(5000, 6000, (32, 320, 320))
    rgb, sure = maker.clean(torch.from_numpy(sq).cuda().float(), half=False)
    p = synth.pack(synth.mosaic(rgb)) * synth.RANGE + arw.BLACK
    for plane, low in zip(range(4), (1000, 3000, 3000, 5000)):
        assert float(p[:, plane].min()) > low - 0.5 and float(p[:, plane].max()) < low + 999.5
    trusted = synth.pack(synth.mosaic(sure))
    assert float(trusted.min()) == 1.0 and float(sure.min()) == 0.25


def test_batches_have_the_shapes_and_range_lightcraft_uses(maker, cache):
    n = 8
    for dark in (torch.zeros(n, 512, 512, device="cuda", dtype=torch.int16), None):
        b = maker.batch(torch.full((n, 640, 640), 3000, device="cuda", dtype=torch.int32), dark, torch.full((n,), 1600.0, device="cuda"), torch.full((n,), 100.0, device="cuda"))
        assert b.noisy.shape == (n, 4, 128, 128) and b.clean.shape == b.sure.shape == (n, 3, 256, 256)
        assert torch.isfinite(b.noisy).all() and float(b.clean.max()) <= 1 and float(b.noisy.max()) <= 1
        assert float(b.iso.min()) >= 99 and float(b.iso.max()) <= 102_500


def test_the_lossy_step_is_the_same_on_the_card(maker):
    import scenes

    from denoise_trainer import lossy

    m = scenes.exposed(scenes.mosaic_of(scenes.scene(4, 256, 512)), 1600, 2)
    v = (torch.from_numpy(m.astype(np.float32)).cuda()[None] - arw.BLACK) / synth.RANGE
    back = lambda t: (t[0] * synth.RANGE + arw.BLACK).round().cpu().numpy()
    assert np.array_equal(back(maker.squeeze(v)), lossy.squeeze(m))
    # blocks that start 10 columns further left: compare with the same thing done by hand
    assert np.array_equal(back(maker.squeeze(v[..., 22:], 22))[:, 10:], lossy.squeeze(m)[:, 32:])


def test_demosaic_of_a_smooth_picture_is_right():
    y, x = torch.meshgrid(torch.linspace(0, 1, 96), torch.linspace(0, 1, 96), indexing="ij")
    rgb = torch.stack([0.2 + 0.3 * x, 0.3 + 0.2 * y, 0.6 - 0.2 * x * y])[None].cuda()
    assert float((synth.demosaic(synth.mosaic(rgb)) - rgb)[..., 4:-4, 4:-4].abs().max()) < 2e-3


def test_thin_dark_lines_stay_grey():
    """In a raw, grey is not equal numbers. Lines a pixel wide once came out more than a stop too green."""
    grey = torch.ones(1, 1, 256, 256, device="cuda") * 0.9
    for at in range(20, 240, 24):
        grey[..., at] = grey[..., at + 8, :] = 0.15  # down and across
        grey[0, 0].diagonal(at - 128).fill_(0.15)
    grey = torch.nn.functional.avg_pool2d(torch.nn.functional.pad(grey, (1, 1, 1, 1), mode="reflect"), 3, 1) * 0.4 + grey * 0.6
    white = torch.tensor([0.34, 0.48, 0.17], device="cuda")[None, :, None, None]
    out = (synth.demosaic(synth.mosaic(grey * white)) / white)[..., 8:-8, 8:-8].clamp(min=1e-3).log2()
    tint = (out[:, 1] - (out[:, 0] + out[:, 2]) / 2)[grey[0, :, 8:-8, 8:-8] < 0.6]
    assert abs(float(tint.mean())) < 0.3, "it was 3.1 before the colours were brought to one level"


def test_recorded_values_come_through_the_demosaic_unchanged():
    m = torch.rand(2, 64, 64, device="cuda") * 0.8
    assert float((synth.mosaic(synth.demosaic(m)) - m).abs().max()) < 1e-5


def test_the_noise_table_agrees_with_the_model(maker):
    isos = torch.tensor([100.0, 500.0, 639.0, 641.0, 3200.0, 25600.0], device="cuda")
    d = maker.made_up_dark(isos, 1024)
    for k, iso in enumerate(isos.tolist()):
        assert float(d[k].std()) == pytest.approx(maker.noise.read_sigma(iso), rel=0.02)


# --- the network ------------------------------------------------------------------------------------------------------


def test_the_exported_file_gives_the_same_picture_as_the_trained_network():
    from onnx.reference import ReferenceEvaluator

    layers = network.bayer_unet(16, 2)
    net = Net(layers)
    model = export.to_onnx(net.layers(), 64)
    x = np.random.default_rng(1).random((1, 4, 64, 64), np.float32)
    (theirs,) = ReferenceEvaluator(model).run(None, {model.graph.input[0].name: x})
    with torch.no_grad():
        ours = net(torch.from_numpy(x)).numpy()
    assert np.abs(theirs - ours).max() < 1e-4


# --- training, saving, resuming ---------------------------------------------------------------------------------------


def make(cache, run, stop_after=None, preset=TINY):
    said = []
    t = train.Trainer(run, *cache, preset, said.append)
    if stop_after is not None:
        t.stop = lambda: t.samples >= stop_after
    return t, said


def test_pause_resume_finish_and_use_in_lightcraft(cache, tmp_path):
    run = tmp_path / "run"
    first, said = make(cache, run, stop_after=TINY.samples // 2)
    assert first.train() is False and said[-1]["state"] == "saved"
    assert first.samples == TINY.samples // 2
    again, said = make(cache, run)
    assert again.load() and again.samples == first.samples
    for k, v in first.average.items():
        assert torch.equal(v, again.average[k])
    a, b = first.opt.state_dict()["state"], again.opt.state_dict()["state"]
    assert all(torch.equal(a[i]["exp_avg"], b[i]["exp_avg"]) for i in a)
    again, said = make(cache, run)
    assert again.train() is True and again.samples == TINY.samples and said[-1]["state"] == "done"
    assert again.history[-1]["after"] > again.history[0]["after"] + 0.1, "200 steps must already teach it something"
    assert len(list((run / "pictures").glob("*.png"))) == 18
    layers, info = train.load_layers(run)
    assert info["samples"] == TINY.samples
    m = export.manifest("Test", "1", "generated pictures")
    path = export.write(tmp_path / "model", layers, m)
    if lightcraft.find_cli():
        c = lightcraft.LightCraft(tmp_path / "lc").check(path)
        assert c.ok and c.on_card, c


def test_a_damaged_save_falls_back_to_the_one_before(cache, tmp_path):
    t, _ = make(cache, tmp_path / "run")
    t.samples = 80
    t.save()
    t.samples = 160
    t.save()
    last = tmp_path / "run" / "last.pt"
    last.write_bytes(last.read_bytes()[: last.stat().st_size // 2])  # a power cut half-way
    again, _ = make(cache, tmp_path / "run")
    assert again.load() and again.samples == 80 and "damaged" in again.status.note
    assert train.load_layers(tmp_path / "run")[1]["samples"] == 80
    (tmp_path / "run" / "before.pt").write_bytes(b"")
    fresh, _ = make(cache, tmp_path / "run")
    assert not fresh.load() and fresh.samples == 0


def test_too_little_memory_makes_smaller_pieces_then_waits(cache, tmp_path, monkeypatch):
    t, said = make(cache, tmp_path / "run")
    monkeypatch.setattr(train.time, "sleep", lambda _: None)
    waits = iter([True, True, False])

    def step():
        if t.micro > 1 or next(waits):
            raise torch.cuda.OutOfMemoryError
        return 0.5

    t.step = step
    assert t.roomy_step() == 0.5 and t.micro == 1
    assert [e["state"] for e in said] == ["waiting", "waiting"]


def test_broken_numbers_go_back_to_the_last_save(cache, tmp_path):
    t, _ = make(cache, tmp_path / "run")
    t.samples = 80
    t.save()
    good = {k: v.clone() for k, v in t.net.state_dict().items()}
    with torch.no_grad():
        next(iter(t.net.parameters())).fill_(float("nan"))
    t.start()
    try:
        with pytest.raises(FloatingPointError):
            for _ in range(30):
                t.step()
    finally:
        t.pools.close()
    assert t._go_back() and t.slow_down == 0.5 and t.samples == 80
    assert all(torch.equal(v, good[k]) for k, v in t.net.state_dict().items())


def test_a_sliding_run_goes_back_to_its_best_save(cache, tmp_path):
    t = train.Trainer(tmp_path / "run", cache[0], cache[1], TINY)
    note = lambda n, score: (setattr(t, "samples", n), t.history.append({"samples": n, "before": 30.0, "after": score, "by_iso": {}}))
    note(80, 44.0)
    t.save()
    good = t.average["w.w0"].clone()
    t.average["w.w0"] += 1
    for n, score in ((160, 43.0), (240, 42.0)):  # two bad looks can be chance
        note(n, score)
        assert not t._sliding()
    t.save()  # the newest save is a bad one by now
    note(320, 42.5)
    assert t._sliding() and t._go_back(("best.pt", "last.pt", "before.pt"))
    assert t.samples == 80 and t.slow_down == 0.5 and torch.equal(t.average["w.w0"], good) and not t._sliding()
    t.save()
    t.load()
    assert t.slow_down == 0.5  # and it stays careful after a pause
