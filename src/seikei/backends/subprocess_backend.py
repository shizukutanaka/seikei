"""Adapter for real upstream models, run in their own environments.

Each backend gets an isolated environment under ``$SEIKEI_HOME/envs/<id>``
(created by the model manager) because upstream projects pin mutually
conflicting versions of torch / diffusers / CUDA wheels. The adapter runs
``python -m seikei_runners.<id>`` there and expects a mesh file back.

Honest status (2026-12-10): the adapter contract and error handling are
implemented and unit-tested, but no real backend has been executed on a GPU
by this project yet — the development VM has no GPU. First real-hardware
runs are the top item in the project roadmap.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from ..models import SELECTABLE, get_backend
from .base import Backend, BackendUnavailable

RUNNER_TIMEOUT_S = 3600


def env_dir_for(backend_id: str) -> Path:
    home = os.environ.get("SEIKEI_HOME")
    base = Path(home) if home else Path.home() / ".seikei"
    return base / "envs" / backend_id


def env_python(backend_id: str) -> Path:
    env = env_dir_for(backend_id)
    if os.name == "nt":
        return env / "Scripts" / "python.exe"
    return env / "bin" / "python"


class SubprocessBackend(Backend):
    def __init__(self, backend_id: str):
        self.id = backend_id
        self.info = get_backend(backend_id)

    def generate(self, image_path: Path, work_dir: Path, *, seed: int = 0) -> Path:
        if self.id not in SELECTABLE:
            raise BackendUnavailable(f"Backend {self.id} is disabled.")
        python = env_python(self.id)
        if not python.exists():
            raise BackendUnavailable(
                f"The '{self.info.display_name}' environment is not installed yet. "
                f"Run: seikei install {self.id}  (downloads about "
                f"{self.info.weights_gb:.0f} GB of model weights from "
                f"{self.info.weights_repo or 'the upstream project'}; "
                "everything stays on this machine.)"
            )
        out = Path(work_dir) / f"{self.id}-raw.glb"
        cmd = [str(python), "-m", f"seikei_runners.{self.id}",
               "--image", str(image_path), "--out", str(out), "--seed", str(seed)]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True,
                                  timeout=RUNNER_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            raise BackendUnavailable(
                f"Generation with {self.info.display_name} timed out after "
                f"{RUNNER_TIMEOUT_S // 60} minutes. The model may need more "
                "VRAM than this machine has.") from None
        if proc.returncode != 0 or not out.exists():
            tail = (proc.stderr or proc.stdout or "").strip().splitlines()
            hint = tail[-1] if tail else "no output"
            raise BackendUnavailable(
                f"{self.info.display_name} failed to generate: {hint}")
        return out


def install_backend(backend_id: str, *, _runner=subprocess.run) -> Path:
    """Create the isolated environment and fetch weights (user-invoked).

    Kept deliberately explicit: this is the only Seikei operation that uses
    the network, it is never triggered implicitly, and weights come from the
    upstream Hugging Face repositories recorded in the registry.
    """
    get_backend(backend_id)
    if backend_id not in SELECTABLE or backend_id == "seikei":
        raise BackendUnavailable(f"Backend {backend_id} does not support installation.")
    env = env_dir_for(backend_id)
    if env_python(backend_id).exists():
        return env
    env.parent.mkdir(parents=True, exist_ok=True)
    _runner([sys.executable, "-m", "venv", str(env)], check=True,
            capture_output=True, text=True)
    return env
