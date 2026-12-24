"""Runs stock LightCraft's command line in a settings folder of its own.

Every call sets LIGHTCRAFT_CONFIG_DIR, LIGHTCRAFT_DENOISE_MODELS and a separate library, so the user's own LightCraft
settings, library and installed models are never touched.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from .store import Settings, data_dir, read_json

CLI = "lightcraft-cli.exe"
PLACES = (r"%ProgramFiles%\ArtCraft\LightCraft", r"%ProgramFiles%\LightCraft", r"%LOCALAPPDATA%\Programs\ArtCraft\LightCraft",
          r"%LOCALAPPDATA%\Programs\LightCraft")
DOWNLOAD = "https://github.com/storytold/lightcraft/releases/latest"
BUILTIN = "builtin"


class LightCraftError(Exception):
    pass


def find_cli() -> Path | None:
    """LightCraft's command-line program: where the user said, where its installer puts it, or on the PATH. `LIGHTCRAFT_CLI`
    comes before all of these, for people who build LightCraft themselves."""
    for place in (os.environ.get("LIGHTCRAFT_CLI"), Settings().get("lightcraft_cli"), *(f"{p}\\{CLI}" for p in PLACES), shutil.which("lightcraft-cli")):
        if place and (p := Path(os.path.expandvars(place))).is_file():
            return p
    return None


def cli_in(folder: Path) -> Path | None:
    """LightCraft's command-line program in a folder that the user picked (or one level below, as in the unpacked portable ZIP)."""
    return next((p for p in (folder / CLI, *sorted(folder.glob(f"*/{CLI}"))) if p.is_file()), None)


@dataclass
class Check:
    """What stock LightCraft said about a model."""

    ok: bool
    on_card: bool
    card: str = ""
    card_ms: float = 0.0
    cpu_ms: float = 0.0
    lines: list[tuple[str, bool]] = field(default_factory=list)
    why: str = ""

    def seconds_for_a_photo(self, tiles: int = 70) -> float:
        return tiles * (self.card_ms if self.on_card else self.cpu_ms) / 1000


class LightCraft:
    def __init__(self, home: Path | None = None, cli: Path | None = None):
        self.cli = cli or find_cli()
        if self.cli is None:
            raise LightCraftError(f"LightCraft was not found on this PC. Get it from {DOWNLOAD} and try again.")
        self.home = home or data_dir() / "lightcraft-check"
        self.said = ""  # what LightCraft's last run wrote beside its answers
        # An older LightCraft refuses a library that a newer one has written, so another LightCraft starts with empty folders.
        s, note = self.cli.stat(), self.home / "made-by.txt"
        made_by = f"{self.cli} {s.st_size} {s.st_mtime_ns}"
        fresh = not note.is_file() or note.read_text(encoding="utf-8") != made_by
        for d in ("config", "models", "library"):
            if fresh:
                shutil.rmtree(self.home / d, ignore_errors=True)
            (self.home / d).mkdir(parents=True, exist_ok=True)
        if fresh:
            note.write_text(made_by, encoding="utf-8")

    def _env(self) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith("LIGHTCRAFT_")}
        return env | {"LIGHTCRAFT_CONFIG_DIR": str(self.home / "config"), "LIGHTCRAFT_DENOISE_MODELS": str(self.home / "models")}

    def run(self, *commands: tuple[str, dict], library: Path | None = None, imports: tuple[Path, ...] = (), timeout: float = 300) -> list[dict]:
        """Run commands in one go and return their results. The first failure raises."""
        args = [str(self.cli), "run", "--library", str(library or self.home / "library")]
        for p in imports:
            args += ["--import", str(p)]
        for name, params in commands:
            args.append(name)
            args += [f"{k}={v if isinstance(v, str) else json.dumps(v)}" for k, v in params.items()]
        try:
            r = subprocess.run(args, env=self._env(), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except subprocess.TimeoutExpired as e:
            raise LightCraftError("LightCraft took too long to answer.") from e
        out = []
        for line in r.stdout.splitlines():
            if line.startswith("{"):
                reply = json.loads(line)
                if not reply.get("ok", True):
                    raise LightCraftError(str(reply.get("error", "unknown error")))
                out.append(reply.get("result"))
        self.said = r.stderr.strip()[-600:]
        if r.returncode and not out:
            raise LightCraftError(self.said or r.stdout.strip()[-600:] or f"LightCraft stopped with code {r.returncode}.")
        return out

    def clear(self) -> None:
        """Forget the models put in the separate folder before. LightCraft refuses to install the same one twice."""
        shutil.rmtree(self.home / "models", ignore_errors=True)
        (self.home / "models").mkdir(parents=True, exist_ok=True)

    def check(self, model: Path) -> Check:
        """Install the model in the separate folder and run LightCraft's own self-test on it."""
        self.clear()
        model_id = json.loads((model.parent / "denoise-model.json").read_text(encoding="utf-8"))["id"]
        try:
            *_, test = self.run(("denoise.models.install", {"path": str(model), "acknowledged": True}), ("denoise.models.test", {"id": model_id}))
        except LightCraftError as e:
            return Check(False, False, why=str(e))
        t = test["result"]
        d = t.get("device") or {}
        return Check(ok=bool(test["ok"] and t["ok"]), on_card=d.get("kind") == "gpu" and not d.get("fellBack"), card=d.get("adapter", ""),
                     card_ms=d.get("cardMs") or 0.0, cpu_ms=d.get("cpuMs") or t.get("tileMs", 0.0), lines=[(a, b) for a, b in t["checks"]],
                     why=d.get("reason", "") or "")

    def install_file(self, model: Path) -> str:
        """Put a model in the separate folder; returns its id."""
        return self.run(("denoise.models.install", {"path": str(model), "acknowledged": True}))[-1]["installed"]["id"]

    def install(self, folder: Path) -> str:
        return self.install_file(folder / "model.onnx")

    def render(self, photo: Path, out: Path, method: str | None, timeout: float = 300, exposure: float = 0) -> Path:
        """Develop a photo with LightCraft to a full-size 16-bit TIFF. `method` is a model id, `builtin`, or None for no
        denoising; `exposure` brightens by that many stops. LightCraft gets a copy in a library that is thrown away, so nothing is ever put beside the original."""
        work = Path(tempfile.mkdtemp(prefix="photo-", dir=self.home))
        try:
            copy = work / Path(photo).name
            shutil.copyfile(photo, copy)
            steps: list[tuple[str, dict]] = []
            if method is not None:
                steps = [("denoise.photo.model", {"model": method}), ("develop.set", {"control": "enhance.denoise", "value": 100})]
            if abs(exposure) >= 0.005:
                steps.append(("develop.set", {"control": "light.exposure", "value": round(exposure, 2)}))
            steps.append(("app.export", {"path": str(out), "format": "tiff", "bitDepth": 16, "longEdge": 0, "colorSpace": "srgb", "metadata": "none",
                                         "tiffCompression": "none"}))  # packing 300 MB takes longer than writing it
            self.run(*steps, library=work / "library", imports=(copy,), timeout=timeout)
            if not out.exists():
                raise LightCraftError(f"LightCraft did not write the picture. {self.said}".strip())
            return out
        finally:
            shutil.rmtree(work, ignore_errors=True)


def installed_rawnind() -> Path | None:
    """The RawNIND model in the user's own LightCraft, if they have installed it. It is only read."""
    root = Path(os.path.expandvars(r"%APPDATA%\LightCraft\denoise-models"))
    for name in ("rawnind-bayer-rawmakase", "rawnind-bayer"):
        found = sorted((root / name).glob("*.onnx")) if (root / name).is_dir() else []
        if found and read_json(root / name / "denoise-model.json"):
            return found[0]
    return None
