"""Step 3: training. Can be stopped at any moment and carries on from its last save."""

from __future__ import annotations

import math
import os
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from . import network
from .model import Net
from .noise import NoiseModel
from .pools import Pools
from .presets import PRESETS, Preset
from .store import read_json, write_json
from .synth import SIDE, Batch, Maker, bilinear, mosaic, pack

RUN_VERSION = 1
SAVE_EVERY = 300.0  # seconds
LOOK_EVERY = 45.0  # seconds between checks on the held-back photos
WARM_UP, TEXTURE_FROM = 0.02, 0.85  # parts of the run
TEXTURE = 0.4
FALLEN, FALLEN_LOOKS = 0.7, 3  # dB below the run's best, and for how many looks in a row: the training is sliding, not learning
_SHADOW = 0.002
LOOK_ISOS = (1600, 6400, 25600)


class NoRoom(Exception):
    """The graphics card has no memory free, even for the smallest step."""


def eye(x: torch.Tensor) -> torch.Tensor:
    """Brightness roughly as it is seen: a square root, straight near and below black."""
    return torch.where(x > 0, (x.clamp(min=0) + _SHADOW).sqrt() - _SHADOW ** 0.5, x / (2 * _SHADOW ** 0.5))


def loss_of(out: torch.Tensor, b: Batch, texture: float) -> torch.Tensor:
    a, c = eye(out), eye(b.clean)
    with torch.no_grad():  # very noisy pictures have much larger errors; without this they would drown out the rest
        level = (eye(b.noisy) - eye(pack(mosaic(b.clean)))).pow(2).mean((1, 2, 3)).sqrt()
        weight = (level + 0.01) ** -0.5
        weight = (weight / weight.mean())[:, None, None, None]
    d = ((a - c) ** 2 + 1e-6).sqrt()
    main = (d * b.sure * weight).sum() / b.sure.sum()
    # no colour shift over larger areas
    small = lambda x: F.avg_pool2d(x, 32)
    colour = ((small(out) - small(b.clean)).abs() / (small(b.clean) + 0.01) * weight).mean()
    total = main + 0.05 * colour
    if texture > 0:
        # a denoiser trained only on averages paints fine texture smooth; ask for as much of it as the clean one has,
        # less the clean photo's own grain: with that counted in, the model learned to leave grain on smooth walls
        fine = lambda x: F.avg_pool2d((x - F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), 3, 1)) ** 2, 8)
        with torch.no_grad():
            own = 0 if b.grain is None else F.avg_pool2d(b.grain / (4 * (b.clean.clamp(min=0) + _SHADOW)), 8)  # as `eye` shows it
            want = ((fine(c) - own).clamp(min=0) + 1e-7).sqrt()
        total = total + texture * (((fine(a) + 1e-7).sqrt() - want).abs() * weight).mean()
    return total


@dataclass
class Status:
    state: str = "starting"  # starting, training, waiting, saved, done
    samples: int = 0
    total: int = 1
    speed: float = 0.0  # squares a second
    left: float = 0.0  # seconds
    spent: float = 0.0
    loss: float = 0.0
    before: float = 0.0  # likeness to the clean picture, dB
    after: float = 0.0
    micro: int = 0
    note: str = ""

    def as_dict(self) -> dict:
        return asdict(self) | {"event": "status"}


class Trainer:
    def __init__(self, run: Path, cache: Path, index: dict, preset: Preset, report: Callable[[dict], None] = lambda _: None,
                 stop: Callable[[], bool] = lambda: False, polite: Callable[[], bool] = lambda: False, device: str = "cuda", seed: int = 1):
        self.run, self.cache, self.index, self.preset = run, cache, index, preset
        self.report, self.stop, self.polite = report, stop, polite
        self.device = torch.device(device)
        self.seed = seed
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        self.noise = NoiseModel.from_dict(index["noise"])
        self.maker = Maker(self.noise, self.device, seed)
        self.net = Net(network.bayer_unet(preset.width, seed)).to(self.device)
        self.average = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
        decay = [p for p in self.net.parameters() if p.ndim > 1]
        rest = [p for p in self.net.parameters() if p.ndim <= 1]
        self.opt = torch.optim.AdamW([{"params": decay, "weight_decay": 1e-4}, {"params": rest, "weight_decay": 0.0}], lr=preset.rate,
                                     betas=(0.9, 0.99), fused=self.device.type == "cuda")
        self.samples, self.spent, self.history = 0, 0.0, []
        self.micro = preset.batch
        self.bad_steps = 0
        self.slow_down = 1.0
        self.pools: Pools | None = None
        self.look_set: list[Batch] | None = None
        self.status = Status(total=preset.samples)

    # --- saving -------------------------------------------------------------------------------------------------------

    def save(self) -> None:
        """Write a new save beside the old one, then swap them, so a crash or power cut can never lose both."""
        self.run.mkdir(parents=True, exist_ok=True)
        last, before, tmp = self.run / "last.pt", self.run / "before.pt", self.run / "new.tmp"
        state = {"version": RUN_VERSION, "preset": self.preset.key, "samples": self.samples, "spent": self.spent, "history": self.history,
                 "net": self.net.state_dict(), "average": self.average, "opt": self.opt.state_dict(), "random": self.maker.g.get_state(),
                 "slow_down": self.slow_down}
        with open(tmp, "wb") as f:
            torch.save(state, f)
            f.flush()
            os.fsync(f.fileno())
        if self.history and self.history[-1]["after"] >= max(h["after"] for h in self.history) - 0.05:  # to go back to, should it slide
            shutil.copyfile(tmp, self.run / "best.tmp")
            os.replace(self.run / "best.tmp", self.run / "best.pt")
        if last.exists():
            os.replace(last, before)
        os.replace(tmp, last)
        write_json(self.run / "run.json", {"version": RUN_VERSION, "preset": self.preset.key, "samples": self.samples, "total": self.preset.samples,
                                           "spent": self.spent, "done": self.samples >= self.preset.samples, "history": self.history[-400:],
                                           "photos": len(self.index["clean"]), "dark": len(self.index["dark"])})

    def load(self, names: tuple[str, ...] = ("last.pt", "before.pt")) -> bool:
        """Carry on from the newest save that can be read."""
        for name in names:
            path = self.run / name
            if not path.exists():
                continue
            try:
                s = torch.load(path, map_location=self.device, weights_only=True)
                if s["version"] != RUN_VERSION or s["preset"] != self.preset.key:
                    continue
                self.net.load_state_dict(s["net"])
                self.average = s["average"]
                self.opt.load_state_dict(s["opt"])
                self.maker.g.set_state(s["random"].cpu())
                self.samples, self.spent, self.history, self.slow_down = s["samples"], s["spent"], s["history"], s["slow_down"]
                if name == "before.pt":
                    self.status.note = "The newest save was damaged, so training went back to the one before it."
                return True
            except Exception:  # noqa: BLE001 - a damaged file can fail in many ways; the older save is next
                continue
        return False

    # --- one step -----------------------------------------------------------------------------------------------------

    def _rate(self) -> float:
        p = self.samples / self.preset.samples
        if p < WARM_UP:
            return self.preset.rate * (p / WARM_UP * 0.95 + 0.05)
        return self.preset.rate * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (p - WARM_UP) / (1 - WARM_UP))))

    def step(self) -> float:
        for group in self.opt.param_groups:
            group["lr"] = self._rate() * self.slow_down
        texture = TEXTURE if self.samples / self.preset.samples >= TEXTURE_FROM else 0.0
        self.opt.zero_grad(set_to_none=True)
        done, total = 0, torch.zeros((), device=self.device)
        while done < self.preset.batch:
            n = min(self.micro, self.preset.batch - done)
            b = self.maker.batch(*self.pools.draw(n, self.maker.g))
            with torch.autocast(self.device.type, torch.bfloat16):
                out = self.net(b.noisy.contiguous(memory_format=torch.channels_last))
            loss = loss_of(out.float(), b, texture) * (n / self.preset.batch)
            loss.backward()
            total += loss.detach()
            done += n
        size = torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0, foreach=True)
        value = float(total)
        if not (math.isfinite(value) and math.isfinite(float(size))):
            self.bad_steps += 1
            if self.bad_steps > 20:
                raise FloatingPointError
            return value
        self.bad_steps = 0
        self.opt.step()
        self.samples += self.preset.batch
        steps = self.samples / self.preset.batch
        keep = min(0.999, (1 + steps) / (10 + steps))
        with torch.no_grad():
            torch._foreach_lerp_(list(self.average.values()), [v.detach() for v in self.net.state_dict().values()], 1 - keep)
        return value

    def roomy_step(self) -> float:
        """A step that copes with other programs taking the card's memory: smaller pieces first, then waiting."""
        waited = 0
        while True:
            try:
                return self.step()
            except torch.cuda.OutOfMemoryError:
                self.opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()  # outside `except`, so the failed step's memory is really free
            if self.micro > 1:
                self.micro //= 2
                continue
            waited += 1
            self.status.state, self.status.note = "waiting", "Another program is using the graphics card's memory. Waiting for room…"
            self.report(self.status.as_dict())
            for _ in range(30):
                if self.stop():
                    raise NoRoom
                time.sleep(0.5)

    # --- checking on photos it never trains on --------------------------------------------------------------------------

    def _make_look_set(self) -> None:
        rows = self.index["holdout"] or self.index["clean"][:1]
        g = np.random.default_rng(5)
        maker = Maker(self.noise, self.device, 99)
        dark = self.index["dark"]
        self.look_set = []
        for i, iso in enumerate(LOOK_ISOS):
            squares, darks, isos = [], [], []
            near = sorted({r["iso"] for r in dark}, key=lambda v: abs(math.log(v / iso)))[:1]
            for k in range(8):
                a = np.load(self.cache / rows[(k + i) % len(rows)]["file"], mmap_mode="r")
                squares.append(np.array(a[g.integers(min(len(a), 24))]))
                if near:
                    d = np.load(self.cache / g.choice([r["file"] for r in dark if r["iso"] == near[0]]), mmap_mode="r")
                    darks.append(np.array(d[g.integers(len(d))]))
                isos.append(iso)
            rgb, sure = maker.clean(torch.from_numpy(np.stack(squares)).to(self.device).float(), half=True)
            t = torch.tensor(isos, dtype=torch.float32, device=self.device)
            fine = eye(rgb) - F.avg_pool2d(F.pad(eye(rgb), (4, 4, 4, 4), mode="reflect"), 9, 1)
            burnt = (rgb > 0.9).float().mean((1, 2, 3))
            rgb = rgb[(fine.pow(2).mean((1, 2, 3)) * (burnt < 0.05)).argsort(descending=True)]  # the first two are shown
            rgb = (rgb * 0.5).clamp(max=1.0)
            if near:  # a frame from another ISO is stretched to the strength measured for this one
                j = self.noise.read_sigma(iso) / self.noise.read_sigma(near[0])
                n = maker._crops(torch.from_numpy(np.stack(darks)).to(self.device)[:, None].float(), SIDE, True)[:, 0] * j / 15871
            else:
                n = maker.made_up_dark(t, SIDE)
            self.look_set.append(Batch(maker.record(rgb, t, n, maker.fringes(len(rgb))), rgb, sure, t))

    @torch.no_grad()
    def look(self, pictures: bool = True) -> dict:
        """Likeness to the clean picture before and after, on held-back photos, and the pictures to show."""
        if self.look_set is None:
            self._make_look_set()
        before, after, shots = [], [], []
        db = lambda x, y: float(-10 * torch.log10((eye(x) - eye(y)).pow(2).mean((1, 2, 3)) + 1e-12).mean())
        for b in self.look_set:
            out = torch.func.functional_call(self.net, self.average, (b.noisy,)).float()
            plain = bilinear(b.noisy)
            before.append(db(plain, b.clean))
            after.append(db(out, b.clean))
            shots.append((plain[:2], out[:2], b.clean[:2]))
        r = {"before": float(np.mean(before)), "after": float(np.mean(after)), "by_iso": {str(i): [x, y] for i, x, y in zip(LOOK_ISOS, before, after)}}
        if pictures:
            self._write_pictures(shots)
        return r

    def _write_pictures(self, shots) -> None:
        from PIL import Image

        folder = self.run / "pictures"
        folder.mkdir(parents=True, exist_ok=True)
        for iso, (plain, out, clean) in zip(LOOK_ISOS, shots):
            for k in range(len(clean)):
                mean = clean[k].mean((1, 2)).clamp(min=1e-4)
                gain = (mean[1] / mean)[:, None, None]  # neutral on average, for looking at only
                bright = (clean[k] * gain).flatten()[::7]
                top = max(float(torch.quantile(bright, 0.99)), 3.5 * float(bright.mean()))  # so that an even patch is grey, not white
                for name, x in (("before", plain[k]), ("after", out[k]), ("clean", clean[k])):
                    v = ((x * gain / max(top, 1e-3)).clamp(0, 1) ** (1 / 2.2) * 255).byte().permute(1, 2, 0).cpu().numpy()
                    tmp = folder / f"{iso}_{k}_{name}.tmp"
                    Image.fromarray(v).save(tmp, "PNG", compress_level=1)
                    os.replace(tmp, tmp.with_suffix(".png"))
        self.report({"event": "pictures", "folder": str(folder)})

    # --- the run ------------------------------------------------------------------------------------------------------

    def start(self) -> None:
        """Fill the pools. Uses less of the card when it is already busy."""
        slots = 1536
        if self.device.type == "cuda":
            free, _ = torch.cuda.mem_get_info(self.device)
            slots = int(min(1536, max(64, (free - (4 << 30)) / 4 / (640 * 640 * 2))))
        self.pools = Pools(self.cache, self.index, self.device, self.seed + self.samples, slots, slots)

    def train(self) -> bool:
        """Train until done or told to stop. Always leaves a save. Returns whether the run is finished."""
        s = self.status
        try:
            self.report(s.as_dict())
            self.load()
            self.start()
            s.samples, s.spent = self.samples, self.spent
            if self.history:
                s.before, s.after = self.history[-1]["before"], self.history[-1]["after"]
            else:
                self._note_look()
            last_save = last_look = last_word = time.monotonic()
            mark, mark_samples = time.monotonic(), self.samples
            losses: list[float] = []
            while self.samples < self.preset.samples and not self.stop():
                began = time.monotonic()
                try:
                    losses.append(self.roomy_step())
                except FloatingPointError:
                    if not self._go_back():
                        raise RuntimeError("Training became unstable and there is no save to go back to.") from None
                    continue
                now = time.monotonic()
                self.spent += now - began
                if len(losses) == 5:  # the first steps are slow while the card gets going, and would spoil the estimate
                    mark, mark_samples, last_word = now, self.samples, now
                if self.polite():
                    time.sleep(min(0.5, (now - began) * 0.7))
                if now - last_word >= 1.0 and len(losses) > 5:
                    speed = (self.samples - mark_samples) / (now - mark)
                    s.speed = speed if s.speed == 0 else 0.7 * s.speed + 0.3 * speed
                    s.state, s.samples, s.spent, s.micro = "training", self.samples, self.spent, self.micro
                    s.left = (self.preset.samples - self.samples) / max(s.speed, 1e-6)
                    s.loss = float(np.mean(losses[-200:]))
                    self.report(s.as_dict())
                    s.note = ""
                    mark, mark_samples, last_word = time.monotonic(), self.samples, now
                if now - last_look >= LOOK_EVERY:
                    self._note_look()
                    if self._sliding() and not self._go_back(("best.pt", "last.pt", "before.pt")):
                        raise RuntimeError("Training keeps getting worse instead of better, so it was stopped.")
                    last_look = mark = time.monotonic()
                    mark_samples = self.samples
                if now - last_save >= SAVE_EVERY:
                    self.save()
                    last_save = mark = time.monotonic()
                    mark_samples = self.samples
            self._note_look()
            self.save()
            done = self.samples >= self.preset.samples
            s.state, s.samples, s.spent, s.left = "done" if done else "saved", self.samples, self.spent, 0 if done else s.left
            self.report(s.as_dict())
            return done
        except NoRoom:
            self.save()
            s.state = "saved"
            self.report(s.as_dict())
            return False
        finally:
            if self.pools:
                self.pools.close()

    def _note_look(self) -> None:
        r = self.look()
        self.status.before, self.status.after = r["before"], r["after"]
        self.history.append({"samples": self.samples, "before": r["before"], "after": r["after"], "by_iso": r["by_iso"]})
        self.report({"event": "look", "samples": self.samples} | r)

    def _sliding(self) -> bool:
        """Whether the score on the held-back photos has fallen well below its best and stays there. The texture step at
        the end gives up a little of it on purpose, and its steps are small, so that part is not judged."""
        if len(self.history) <= FALLEN_LOOKS or self.samples / self.preset.samples >= TEXTURE_FROM:
            return False
        best = max(h["after"] for h in self.history)
        return all(h["after"] < best - FALLEN for h in self.history[-FALLEN_LOOKS:])

    def _go_back(self, names: tuple[str, ...] = ("last.pt", "before.pt")) -> bool:
        """After broken numbers or a slide: return to a good save and take smaller steps from there on."""
        slower = self.slow_down / 2
        if slower < 0.05 or not self.load(names):
            return False
        self.slow_down, self.bad_steps = slower, 0
        self.status.note = "Training became unstable, so it went back to an earlier save and is taking smaller steps."
        return True

    def export_layers(self) -> list[network.Layer]:
        return self.net.layers({f"{k}": v for k, v in self.average.items()})


def measure_speed(cache: Path, index: dict, preset: Preset, seconds: float = 6.0, device: str = "cuda") -> dict:
    """Real training speed on this PC, now, for one preset."""
    t = Trainer(cache / "speed-test", cache, index, preset, device=device)
    try:
        t.start()
        for _ in range(6):
            t.roomy_step()
        torch.cuda.synchronize()
        began, first = time.monotonic(), t.samples
        while time.monotonic() - began < seconds:
            t.roomy_step()
        torch.cuda.synchronize()
        speed = (t.samples - first) / (time.monotonic() - began)
        return {"speed": speed, "seconds": preset.samples / speed, "memory": torch.cuda.max_memory_allocated(), "micro": t.micro}
    finally:
        if t.pools:
            t.pools.close()


def load_layers(run: Path) -> tuple[list[network.Layer], dict]:
    """The averaged weights of a run's newest readable save, on the processor, for export."""
    info = read_json(run / "run.json") or {}
    for name in ("last.pt", "before.pt"):
        try:
            s = torch.load(run / name, map_location="cpu", weights_only=True)
        except Exception:  # noqa: BLE001 - damaged or missing: try the older one
            continue
        net = Net(network.bayer_unet(PRESETS[s["preset"]].width))
        return net.layers(s["average"]), info | {"samples": s["samples"], "preset": s["preset"]}
    raise FileNotFoundError("There is no saved training to export yet.")
