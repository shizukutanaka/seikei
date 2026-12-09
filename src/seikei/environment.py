"""Machine probing: what GPU is here, and which backends fit on it.

Detection is best-effort and never raises: an undetectable GPU simply means
"unknown", and the UI falls back to showing vendor-stated requirements.
"""
from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass


@dataclass
class GpuInfo:
    name: str
    vram_gb: float


def detect_gpus() -> list[GpuInfo]:
    """Return NVIDIA GPUs visible to nvidia-smi (the backends are CUDA-first)."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    gpus: list[GpuInfo] = []
    for line in out.stdout.splitlines():
        line = line.strip()
        if not line or "," not in line:
            continue
        name, _, mem = line.rpartition(",")
        try:
            vram = float(mem.strip()) / 1024.0
        except ValueError:
            continue
        gpus.append(GpuInfo(name=name.strip(), vram_gb=round(vram, 1)))
    return gpus


def best_vram_gb(gpus: list[GpuInfo] | None = None) -> float | None:
    gpus = detect_gpus() if gpus is None else gpus
    if not gpus:
        return None
    return max(g.vram_gb for g in gpus)
