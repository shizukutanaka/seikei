"""Registry of generation backends Seikei knows how to drive.

The registry is data, not code paths: each entry records what the upstream
project itself states (license, VRAM, weights location, output kind) so the
UI can warn *before* a download starts. License facts were verified against
the upstream repositories on 2026-12-10.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class BackendInfo:
    id: str
    display_name: str
    provider: str
    license: str                 # license of code + weights as published upstream
    license_ok_commercial: bool  # usable commercially without extra permission in JP/US
    license_warning: str         # "" when there is nothing to warn about
    kind: str                    # "shape" (geometry only) or "textured" (geometry + texture)
    input_modes: tuple[str, ...] # ("image",) / ("image", "text")
    vram_gb: float               # vendor-stated requirement for the default mode
    weights_gb: float            # approximate download size
    weights_repo: str            # Hugging Face repo id ("" if none)
    repo_url: str
    explicit_opt_in: bool = False  # True when the user must actively accept conditions
    notes: str = field(default="")


BACKENDS: dict[str, BackendInfo] = {
    "seikei": BackendInfo(
        id="seikei",
        display_name="Seikei (local CPU, vertex colors)",
        provider="Seikei",
        license="MIT",
        license_ok_commercial=True,
        license_warning="",
        kind="textured",
        input_modes=("image",),
        vram_gb=0,
        weights_gb=0,
        weights_repo="",
        repo_url="",
        notes="Deterministic silhouette reconstruction with optional right view "
              "or brightness relief. No weights or network.",
    ),
    "triposg": BackendInfo(
        id="triposg",
        display_name="TripoSG 1.5B (shape)",
        provider="VAST-AI-Research (Tripo)",
        license="MIT",
        license_ok_commercial=True,
        license_warning="",
        kind="shape",
        input_modes=("image",),
        vram_gb=8.0,
        weights_gb=6.0,
        weights_repo="VAST-AI/TripoSG",
        repo_url="https://github.com/VAST-AI-Research/TripoSG",
        notes="Rectified-flow shape model; watertight geometry, no texture. "
              "Background removal must not use RMBG-1.4 (non-commercial); "
              "Seikei uses the image alpha channel or U2-Net (Apache-2.0).",
    ),
    "triposr": BackendInfo(
        id="triposr",
        display_name="TripoSR (fast, textured)",
        provider="Stability AI + Tripo",
        license="MIT",
        license_ok_commercial=True,
        license_warning="",
        kind="textured",
        input_modes=("image",),
        vram_gb=6.0,
        weights_gb=1.6,
        weights_repo="stabilityai/TripoSR",
        repo_url="https://github.com/VAST-AI-Research/TripoSR",
        notes="Feed-forward reconstruction, sub-second on a datacenter GPU. "
              "Lower fidelity than current hosted models; good for drafts.",
    ),
    "trellis": BackendInfo(
        id="trellis",
        display_name="TRELLIS (textured)",
        provider="Microsoft",
        license="MIT",
        license_ok_commercial=True,
        license_warning="",
        kind="textured",
        input_modes=("image",),
        vram_gb=16.0,
        weights_gb=5.0,
        weights_repo="microsoft/TRELLIS-image-large",
        repo_url="https://github.com/microsoft/TRELLIS",
        notes="Sparse-structure diffusion; textured GLB output.",
    ),
    "trellis2": BackendInfo(
        id="trellis2",
        display_name="TRELLIS.2 4B (PBR, high quality)",
        provider="Microsoft",
        license="MIT",
        license_ok_commercial=True,
        license_warning="Some dependencies (e.g. nvdiffrast) carry their own licenses; "
                        "check them before commercial redistribution of the toolchain.",
        kind="textured",
        input_modes=("image",),
        vram_gb=24.0,
        weights_gb=16.0,
        weights_repo="microsoft/TRELLIS.2-4B",
        repo_url="https://github.com/microsoft/TRELLIS.2",
        notes="Highest-quality open model as of 2026-12. Vendor-verified on "
              "A100/H100, Linux only upstream.",
    ),
    "hunyuan3d21": BackendInfo(
        id="hunyuan3d21",
        display_name="Hunyuan3D 2.1 (shape + PBR paint)",
        provider="Tencent",
        license="Tencent Hunyuan 3D 2.1 Community License",
        license_ok_commercial=False,
        license_warning="NOT an OSI license. The grant does not apply in the EU, "
                        "the United Kingdom or South Korea, and organisations with "
                        "more than 1,000,000 monthly active users need a separate "
                        "license from Tencent. Tencent claims no rights in outputs.",
        kind="textured",
        input_modes=("image",),
        vram_gb=29.0,
        weights_gb=14.0,
        weights_repo="tencent/Hunyuan3D-2.1",
        repo_url="https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1",
        explicit_opt_in=True,
        notes="Two stages: shape (10 GB) and paint (21 GB) can run separately.",
    ),
    "mock": BackendInfo(
        id="mock",
        display_name="Mock backend (test / demo, no GPU)",
        provider="Seikei",
        license="MIT",
        license_ok_commercial=True,
        license_warning="",
        kind="shape",
        input_modes=("image",),
        vram_gb=0.0,
        weights_gb=0.0,
        weights_repo="",
        repo_url="",
        notes="Deterministic procedural mesh derived from the input image hash. "
              "Exists so the full validate-repair-export-provenance pipeline can "
              "be exercised and tested on any machine. Not a real generator.",
    ),
}


# The catalog also describes historical records from disabled backends.
SELECTABLE = {key: info for key, info in BACKENDS.items() if key != "triposr"}


def get_backend(backend_id: str) -> BackendInfo:
    try:
        return BACKENDS[backend_id]
    except KeyError:
        raise ValueError(f"unknown backend: {backend_id!r} "
                         f"(known: {', '.join(sorted(BACKENDS))})") from None


def recommend(vram_gb: float | None, want_texture: bool) -> list[BackendInfo]:
    """Backends that fit the given VRAM, best first.

    Commercially clean licenses come first; the mock backend is never
    recommended (it is a test double, not a generator).
    """
    fits = []
    for info in BACKENDS.values():
        if info.id == "mock":
            continue
        if vram_gb is not None and info.vram_gb > vram_gb:
            continue
        fits.append(info)
    def score(info: BackendInfo) -> tuple:
        textured_rank = 0 if (info.kind == "textured") == want_texture else 1
        license_rank = 0 if info.license_ok_commercial else 1
        return (info.id != "seikei", license_rank, textured_rank, -info.vram_gb)
    return sorted(fits, key=score)
