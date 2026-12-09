"""Deterministic mock backend for tests and offline demonstration.

It derives a blobby mesh from the input image's hash so the entire Seikei
pipeline (validate -> repair -> profile -> export -> provenance) can be
exercised on any machine, including CI. It is not a 3D generator and is
never presented as one: its outputs are labelled as mock in the provenance.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import trimesh

from .base import Backend


class MockBackend(Backend):
    id = "mock"

    def generate(self, image_path: Path, work_dir: Path, *, seed: int = 0) -> Path:
        digest = hashlib.sha256(Path(image_path).read_bytes()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little") ^ seed)
        mesh = trimesh.creation.icosphere(subdivisions=3, radius=0.5)
        # Deterministic low-frequency deformation: same image -> same mesh.
        dirs = mesh.vertices / np.linalg.norm(mesh.vertices, axis=1, keepdims=True)
        amps = rng.uniform(0.02, 0.10, size=6)
        phases = rng.uniform(0, 2 * np.pi, size=6)
        disp = np.zeros(len(mesh.vertices))
        for k in range(6):
            disp += amps[k] * np.sin(3 * dirs[:, k % 3] * (k + 1) + phases[k])
        mesh.vertices = mesh.vertices * (1.0 + disp[:, None])
        out = Path(work_dir) / "mock-raw.glb"
        mesh.export(out)
        return out
