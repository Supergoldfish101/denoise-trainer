"""The exported file must follow stock LightCraft's rules, and LightCraft itself must accept it."""

import json

import numpy as np
import onnx
import pytest
from onnx import helper

from denoise_trainer import export, lightcraft, network

M = export.manifest("My A1 II denoiser", "1", "test")


@pytest.fixture(scope="module")
def layers():
    return network.bayer_unet(16)


def test_a_good_model_has_no_problems(layers):
    model = export.to_onnx(layers)
    assert export.problems(model, M) == []
    onnx.checker.check_model(model, full_check=True)
    assert sum(np.prod(t.dims) for t in model.graph.initializer) == network.weights(layers)


def test_width_48_is_about_the_tested_size():
    assert 9e6 < network.weights(network.bayer_unet(48)) < 12e6


def _broken(kind, layers):
    import copy

    n = copy.deepcopy(layers)
    m = dict(M)
    if kind == "channels":
        return export.to_onnx([network.Layer("conv", (0,), np.zeros((6, 4, 1, 1), np.float32), np.zeros(6, np.float32)),
                               network.Layer("conv", (1,), np.zeros((12, 6, 1, 1), np.float32), np.zeros(12, np.float32)), network.Layer("shuffle", (2,))]), m
    model = export.to_onnx(n)
    g = model.graph
    conv = next(x for x in g.node if x.op_type == "Conv")
    if kind == "add":
        g.node.insert(3, helper.make_node("Add", ["t1", "t1"], ["sum"]))
    elif kind == "relu":
        next(x for x in g.node if x.op_type == "LeakyRelu").op_type = "Relu"
    elif kind == "stride":
        next(a for a in conv.attribute if a.name == "strides").ints[:] = [2, 2]
    elif kind == "group":
        next(a for a in conv.attribute if a.name == "group").i = 2
    elif kind == "auto_pad":
        conv.attribute.append(helper.make_attribute("extra", 1))
    elif kind == "ending":
        del g.node[-1]
        g.output[0].name = g.node[-1].output[0]
    elif kind == "order":
        g.node[-1].attribute[1].s = b"DCR"
    elif kind == "tile":
        m["tile"] = 500
    elif kind == "large tile":
        m["tile"] = 2048
    elif kind == "overlap":
        m["overlap"] = 256
    elif kind == "id":
        m["id"] = "My Model"
    elif kind == "builtin":
        m["id"] = "builtin"
    return model, m


@pytest.mark.parametrize("kind", ["channels", "add", "relu", "stride", "group", "auto_pad", "ending", "order", "tile", "large tile", "overlap", "id", "builtin"])
def test_each_broken_rule_is_caught(kind, layers):
    model, m = _broken(kind, layers)
    assert export.problems(model, m)


def test_broken_weights_are_never_written(tmp_path, layers):
    import copy

    bad = copy.deepcopy(layers)
    bad[3].weight[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="broken"):
        export.write(tmp_path / "m", bad, M)
    assert not (tmp_path / "m").exists()


@pytest.mark.parametrize("name, want", [("My A1 II denoiser", "my-a1-ii-denoiser"), ("builtin", "my-builtin"), ("Ünï — ??", "n"), ("***", "my-denoiser")])
def test_ids_are_always_valid(name, want):
    assert export.manifest(name, "1", "")["id"] == want


def test_the_manifest_describes_the_file(tmp_path, layers):
    import hashlib

    p = export.write(tmp_path / "m", layers, M)
    m = json.loads((p.parent / "denoise-model.json").read_text(encoding="utf-8"))
    assert m["sha256"] == hashlib.sha256(p.read_bytes()).hexdigest() and m["sizeBytes"] == p.stat().st_size


def smoothing(width=16):
    """An untrained network that averages neighbours: LightCraft only installs models that lower noise."""
    layers = network.bayer_unet(width)
    w = layers[0].weight
    w[:12] = 0
    w[0:4, 0], w[4:8, 1:3], w[8:12, 3] = 1 / 9, 1 / 18, 1 / 9
    return layers


@pytest.mark.skipif(lightcraft.find_cli() is None, reason="LightCraft is not on this PC")
def test_stock_lightcraft_accepts_it_and_runs_it_on_the_card(tmp_path):
    r = lightcraft.LightCraft(tmp_path / "lc").check(export.write(tmp_path / "m", smoothing(), M))
    assert r.ok and r.on_card and "NVIDIA" in r.card and 0 < r.card_ms < r.cpu_ms, r


@pytest.mark.skipif(lightcraft.find_cli() is None, reason="LightCraft is not on this PC")
def test_a_model_that_does_not_denoise_is_reported_with_the_reason(tmp_path):
    layers = smoothing()
    layers[0].weight[:12] = 0
    layers[0].weight[np.arange(12), [0] * 4 + [1] * 4 + [3] * 4, 1, 1] = 1  # copies its input
    r = lightcraft.LightCraft(tmp_path / "lc").check(export.write(tmp_path / "m", layers, M))
    assert not r.ok and "noise" in r.why


@pytest.mark.skipif(lightcraft.find_cli() is None, reason="LightCraft is not on this PC")
def test_the_users_own_lightcraft_settings_are_not_used(tmp_path, monkeypatch):
    monkeypatch.setenv("LIGHTCRAFT_CONFIG_DIR", "C:/somewhere/else")
    env = lightcraft.LightCraft(tmp_path / "lc")._env()
    assert env["LIGHTCRAFT_CONFIG_DIR"] == str(tmp_path / "lc" / "config") and env["LIGHTCRAFT_DENOISE_MODELS"] == str(tmp_path / "lc" / "models")


def test_another_lightcraft_starts_with_empty_folders(tmp_path):
    """A library that a newer LightCraft wrote cannot be opened by an older one."""
    cli = tmp_path / lightcraft.CLI
    cli.write_bytes(b"new")
    mark = lightcraft.LightCraft(tmp_path / "lc", cli).home / "library" / "catalog.snap"
    mark.write_bytes(b"x")
    lightcraft.LightCraft(tmp_path / "lc", cli)
    assert mark.exists(), "the same LightCraft keeps its folders"
    cli.write_bytes(b"older")
    lightcraft.LightCraft(tmp_path / "lc", cli)
    assert not mark.exists() and mark.parent.is_dir()
