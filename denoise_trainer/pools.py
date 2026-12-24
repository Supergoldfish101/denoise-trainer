"""Keeps the graphics card fed: background threads read squares from the cache into pools that live on the card.

Every step draws its squares from the pools, while a few of them are swapped for fresh ones, so training never waits
for the disk and still gets to see everything.
"""

from __future__ import annotations

import queue
import threading
from pathlib import Path

import numpy as np
import torch


class _Pool:
    """`[slots, side, side]` on the card, filled from files of squares by one thread."""

    def __init__(self, files: list[Path], tags: list[float], slots: int, chunk: int, device, seed: int, fair: bool):
        """`tags`: an ISO for each file. `fair`: an ISO with fewer files gets the same share as the others."""
        self.maps = [np.load(f, mmap_mode="r") for f in files]
        self.tags_of = tags
        total = sum(len(m) for m in self.maps)
        self.slots = max(1, min(slots, total))
        self.chunk = min(chunk, self.slots)
        self.side = self.maps[0].shape[-1]
        self.device = device
        self.rng = np.random.default_rng(seed)
        by_tag: dict[float, list[int]] = {}
        for i, t in enumerate(tags):
            by_tag.setdefault(t if fair else 0, []).append(i)
        self.groups = list(by_tag.values())
        # raw values stay below 17,221, so signed numbers hold them; PyTorch cannot index unsigned ones on the card
        self.data = torch.empty((self.slots, self.side, self.side), dtype=torch.int16, device=device)
        self.tags = torch.zeros(self.slots, dtype=torch.float32, device=device)
        self.ready: queue.Queue = queue.Queue(maxsize=8)
        self.stop = threading.Event()
        self.error: Exception | None = None
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()
        self.at = 0
        for _ in range(0, self.slots, self.chunk):
            self._swap_in(wait=True)

    def _pick(self) -> tuple[np.ndarray, int]:
        group = self.groups[self.rng.integers(len(self.groups))]
        i = group[self.rng.integers(len(group))]
        return self.maps[i][self.rng.integers(len(self.maps[i]))], self.tags_of[i]

    def _read(self):
        try:
            while not self.stop.is_set():
                buf = torch.empty((self.chunk, self.side, self.side), dtype=self.data.dtype, pin_memory=self.device.type == "cuda")
                view, tags = buf.numpy(), []
                for k in range(self.chunk):
                    view[k], tag = self._pick()
                    tags.append(tag)
                item = (buf, torch.tensor(tags, dtype=torch.float32))
                while not self.stop.is_set():
                    try:
                        self.ready.put(item, timeout=0.2)
                        break
                    except queue.Full:
                        pass
        except Exception as e:  # noqa: BLE001 - handed to the training thread
            self.error = e

    def _swap_in(self, wait: bool) -> None:
        """Put the next squares that were read over the oldest ones in the pool."""
        while True:
            if self.error:
                raise RuntimeError(f"The training cache could not be read ({self.error}). Run Prepare again.") from self.error
            try:
                buf, tags = self.ready.get(timeout=0.5) if wait else self.ready.get_nowait()
                break
            except queue.Empty:
                if not wait:
                    return
        n = min(self.chunk, self.slots - self.at)
        self.data[self.at:self.at + n].copy_(buf[:n])
        self.tags[self.at:self.at + n].copy_(tags[:n])
        self.at = (self.at + n) % self.slots

    def draw(self, n: int, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        self._swap_in(wait=False)
        i = torch.randint(self.slots, (n,), device=self.device, generator=g)
        return self.data[i], self.tags[i]

    def close(self):
        self.stop.set()
        self.thread.join(timeout=5)


class Pools:
    def __init__(self, cache: Path, index: dict, device, seed: int, clean_slots: int = 1536, dark_slots: int = 1536):
        clean, dark = index["clean"], index["dark"]
        self.clean = _Pool([cache / r["file"] for r in clean], [r.get("own_iso", r["iso"]) for r in clean], clean_slots, 8, device, seed, False)
        self.dark = _Pool([cache / r["file"] for r in dark], [r["iso"] for r in dark], dark_slots, 8, device, seed + 1, True) if dark else None

    def draw(self, n: int, g: torch.Generator):
        squares, own = self.clean.draw(n, g)
        dark, iso = self.dark.draw(n, g) if self.dark else (None, None)
        return squares, dark, iso, own

    def close(self):
        self.clean.close()
        if self.dark:
            self.dark.close()
