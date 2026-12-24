"""Step 5: writes the model as LightCraft wants it, and checks it against LightCraft's rules before LightCraft sees it."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .network import SLOPE, Layer

TILE, OVERLAP = 512, 64
MODEL_FILE, MANIFEST_FILE = "model.onnx", "denoise-model.json"
MAX_OPS, MAX_CHANNELS, MAX_WEIGHTS, MAX_BYTES = 512, 4096, 128 * 1024 * 1024, 2 << 30


def to_onnx(layers: list[Layer], tile: int = TILE) -> onnx.ModelProto:
    nodes, tensors, names = [], [], ["data"]
    for i, n in enumerate(layers):
        src, out = [names[s] for s in n.src], f"t{i + 1}"
        if n.weight is not None:
            if not (np.isfinite(n.weight).all() and np.isfinite(n.bias).all()):
                raise ValueError("The model has broken weights (not finite numbers) and cannot be exported.")
            tensors += [numpy_helper.from_array(n.weight.astype(np.float32), f"w{i}"), numpy_helper.from_array(n.bias.astype(np.float32), f"b{i}")]
        raw_out = out + "c" if n.leaky else out
        if n.op == "conv":
            k = n.weight.shape[2]
            if len(src) == 2:
                nodes.append(helper.make_node("Concat", src, [out + "j"], axis=1))
                src = [out + "j"]
            nodes.append(helper.make_node("Conv", [src[0], f"w{i}", f"b{i}"], [raw_out], dilations=[1, 1], group=1, kernel_shape=[k, k],
                                          pads=[k // 2] * 4, strides=[1, 1]))
        elif n.op == "up":
            nodes.append(helper.make_node("ConvTranspose", [src[0], f"w{i}", f"b{i}"], [raw_out], dilations=[1, 1], group=1,
                                          kernel_shape=[2, 2], pads=[0] * 4, strides=[2, 2]))
        elif n.op == "pool":
            nodes.append(helper.make_node("MaxPool", src, [out], kernel_shape=[2, 2], strides=[2, 2], pads=[0] * 4))
        elif n.op == "shuffle":
            nodes.append(helper.make_node("DepthToSpace", src, [out], blocksize=2, mode="CRD"))
        else:
            raise ValueError(n.op)
        if n.leaky:
            nodes.append(helper.make_node("LeakyRelu", [raw_out], [out], alpha=SLOPE))
        names.append(out)
    graph = helper.make_graph(nodes, "denoise", [helper.make_tensor_value_info("data", TensorProto.FLOAT, [1, 4, tile, tile])],
                              [helper.make_tensor_value_info(names[-1], TensorProto.FLOAT, [1, 3, 2 * tile, 2 * tile])], tensors)
    return helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 13)], producer_name="denoise-trainer")


def manifest(name: str, version: str, provenance: str, tile: int = TILE, overlap: int = OVERLAP, model_id: str | None = None) -> dict:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:64].strip("-") or "my-denoiser"
    return {"id": model_id or ("my-" + slug if slug == "builtin" else slug), "name": name[:80], "version": version[:40],
            "licence": {"name": "Private", "commercial": "yes", "notice": "Trained by you, on your own photos, for your own use."},
            "provenance": provenance[:1000], "domain": "bayerToRgb", "tile": tile, "overlap": overlap, "gain": {"kind": "none"}}


def problems(model: onnx.ModelProto, m: dict) -> list[str]:
    """Everything stock LightCraft would refuse, or run on the processor instead of the graphics card. Empty is good."""
    bad: list[str] = []
    say = lambda ok, text: None if ok else bad.append(text)
    tile, overlap = m.get("tile", 0), m.get("overlap", 0)
    say(bool(re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,63}", m.get("id", ""))) and m.get("id") != "builtin", "The id is not valid.")
    say(1 <= len(m.get("name", "")) <= 80 and 1 <= len(m.get("version", "")) <= 40, "The name or version is too long or empty.")
    say(64 <= tile <= 1024 and tile % 16 == 0, "The tile must be a multiple of 16 from 64 to 1024.")
    say(overlap % 2 == 0 and overlap >= 16 and 2 * overlap < tile, "The overlap must be even, at least 16 and under half the tile.")
    say(m.get("domain") == "bayerToRgb", "The model type is not one LightCraft knows.")
    gain = m.get("gain", {})
    say(gain.get("kind") == "none" or (gain.get("kind") == "matchMean" and 1e-6 <= gain.get("nominal", 0) <= 1e12 and 0 <= gain.get("max_deviation", -1) <= 0.5),
        "The gain is not valid.")
    g = model.graph
    say(len(g.input) == 1 and len(g.output) == 1, "There must be one input and one output.")
    dims = lambda v: [d.dim_value for d in v.type.tensor_type.shape.dim]
    say(dims(g.input[0]) == [1, 4, tile, tile] and dims(g.output[0]) == [1, 3, 2 * tile, 2 * tile], "The input or output has the wrong shape.")
    init = {t.name: t for t in g.initializer}
    say(len(init) == len(g.initializer), "Two weights share a name.")
    total = sum(int(np.prod(t.dims)) for t in g.initializer)
    say(total <= MAX_WEIGHTS and model.ByteSize() <= MAX_BYTES, "The model is too large.")
    readers = Counter(i for n in g.node for i in n.input)
    readers[g.output[0].name] += 1
    made = {n.output[0]: n for n in g.node}
    channels = {g.input[0].name: 4}
    ops = 0
    allowed = {"Conv": {"kernel_shape", "pads", "strides", "dilations", "group"}, "ConvTranspose": {"kernel_shape", "pads", "strides", "dilations", "group"},
               "MaxPool": {"kernel_shape", "pads", "strides"}, "Concat": {"axis"}, "LeakyRelu": {"alpha"}, "DepthToSpace": {"blocksize", "mode"}}
    for n in g.node:
        a = {x.name: helper.get_attribute_value(x) for x in n.attribute}
        out, src = n.output[0], n.input[0]
        if n.op_type not in allowed:
            bad.append("An addition layer would keep it off the graphics card." if n.op_type == "Add" else f"LightCraft cannot read the layer “{n.op_type}”.")
            channels[out] = channels.get(src, 0)
            continue
        say(set(a) <= allowed[n.op_type], f"A {n.op_type} layer has a setting LightCraft does not know.")
        say(all(i in channels or i in init for i in n.input), f"A {n.op_type} layer reads something that nothing makes.")
        if n.op_type == "Concat":
            say(a.get("axis") == 1 and len(n.input) == 2, "A join must be of two inputs, over the channels.")
            say(readers[out] == 1 and any(out in k.input and k.op_type == "Conv" for k in g.node), "A join must feed exactly one convolution.")
            channels[out] = sum(channels.get(i, 0) for i in n.input)
            continue
        if n.op_type == "LeakyRelu":
            # joined to the layer before it when nothing else reads that layer, else it counts as a layer of its own
            ops += not (readers[src] == 1 and src in made and made[src].op_type in ("Conv", "ConvTranspose"))
            channels[out] = channels.get(src, 0)
            continue
        ops += 1
        if n.op_type in ("Conv", "ConvTranspose"):
            w = init.get(n.input[1])
            if w is None or len(w.dims) != 4:
                bad.append(f"A {n.op_type} layer has no proper weights.")
                continue
            cout, cin, kh, kw = w.dims if n.op_type == "Conv" else (w.dims[1], w.dims[0], w.dims[2], w.dims[3])
            say(cin == channels.get(src), f"A {n.op_type} layer expects {cin} channels but gets {channels.get(src)}.")
            say(cin % 4 == 0 and cout % 4 == 0, "Channel counts must be multiples of 4 to run on the graphics card.")
            say(max(cin, cout) <= MAX_CHANNELS, "A layer has too many channels.")
            say(a.get("group", 1) == 1 and list(a.get("dilations", [1, 1])) == [1, 1], "Grouped or dilated layers are not supported.")
            if n.op_type == "Conv":
                say(kh == kw and kh in (1, 3) and list(a.get("strides", [1, 1])) == [1, 1] and list(a.get("pads", [0] * 4)) == [kh // 2] * 4,
                    "A convolution must be 1×1 or 3×3 and keep the picture's size.")
            else:
                say((kh, kw) == (2, 2) and list(a.get("strides", [])) == [2, 2] and list(a.get("pads", [0] * 4)) == [0] * 4, "An up-convolution must be 2×2 with stride 2.")
            say(np.isfinite(numpy_helper.to_array(w)).all(), "The model has broken weights (not finite numbers).")
            channels[out] = cout
        elif n.op_type == "MaxPool":
            say(list(a.get("kernel_shape", [])) == [2, 2] and list(a.get("strides", [])) == [2, 2], "Pooling must be 2×2.")
            channels[out] = channels.get(src, 0)
        else:
            say(a.get("blocksize") == 2 and a.get("mode") == b"CRD", "The last layer must be a pixel shuffle by 2 in CRD order.")
            channels[out] = channels.get(src, 0) // 4
    say(ops <= MAX_OPS, "The model has too many layers.")
    end = made.get(g.output[0].name)
    before = made.get(end.input[0]) if end is not None else None
    fine = end is not None and end.op_type == "DepthToSpace" and before is not None and before.op_type == "Conv"
    if fine:
        w = init.get(before.input[1])
        fine = w is not None and list(w.dims)[0] == 12 and list(w.dims)[2:] == [1, 1] and made.get(before.input[0], end).op_type != "Concat"
    say(fine, "It must end in a 1×1 convolution to 12 channels followed by a pixel shuffle.")
    return list(dict.fromkeys(bad))


def write(folder: Path, layers: list[Layer], m: dict) -> Path:
    """Write the two files LightCraft needs. Raises ValueError with the reason when LightCraft would not take them."""
    model = to_onnx(layers, m["tile"])
    wrong = problems(model, m)
    if wrong:
        raise ValueError(" ".join(wrong))
    onnx.checker.check_model(model, full_check=True)
    data = model.SerializeToString()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / MODEL_FILE).write_bytes(data)
    m = m | {"sha256": hashlib.sha256(data).hexdigest(), "sizeBytes": len(data)}
    (folder / MANIFEST_FILE).write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
    return folder / MODEL_FILE
