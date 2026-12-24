"""The layer list of `network.py` as a PyTorch module."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .network import SLOPE, Layer


class Net(nn.Module):
    def __init__(self, layers: list[Layer]):
        super().__init__()
        self.plan = [(n.op, n.src, n.leaky) for n in layers]
        self.last_use = {s: i for i, (_, src, _) in enumerate(self.plan) for s in src}
        self.w = nn.ParameterDict()
        for i, n in enumerate(layers):
            if n.weight is not None:
                self.w[f"w{i}"] = nn.Parameter(torch.from_numpy(n.weight.copy()).to(memory_format=torch.channels_last))
                self.w[f"b{i}"] = nn.Parameter(torch.from_numpy(n.bias.copy()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t: dict[int, torch.Tensor] = {0: x}
        for i, (op, src, leaky) in enumerate(self.plan):
            a = t[src[0]] if len(src) == 1 else torch.cat([t[s] for s in src], 1)
            if op == "conv":
                w = self.w[f"w{i}"]
                a = F.conv2d(a, w, self.w[f"b{i}"], padding=w.shape[2] // 2)
            elif op == "up":
                a = F.conv_transpose2d(a, self.w[f"w{i}"], self.w[f"b{i}"], stride=2)
            elif op == "pool":
                a = F.max_pool2d(a, 2)
            else:
                a = F.pixel_shuffle(a.float(), 2)
            t[i + 1] = F.leaky_relu(a, SLOPE) if leaky else a
            for s in src:
                if self.last_use[s] == i:
                    t.pop(s, None)
        return t[len(self.plan)]

    def layers(self, weights: dict[str, torch.Tensor] | None = None) -> list[Layer]:
        """Back to a layer list, for export. `weights` replaces the module's own (the averaged ones)."""
        w = weights or {k: v for k, v in self.state_dict().items()}
        get = lambda name: w["w." + name].detach().float().cpu().contiguous().numpy() if "w." + name in w else None
        return [Layer(op, src, get(f"w{i}"), get(f"b{i}"), leaky) for i, (op, src, leaky) in enumerate(self.plan)]
