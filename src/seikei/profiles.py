"""Export profiles: what "ready to use" means at each destination.

A profile fixes the unit scale applied at export and the budgets the mesh
must satisfy. glTF itself is unitless-but-conventionally-meters and Y-up;
the profile records the convention the file was produced for, and scales
geometry so the destination sees the size the user expects.
"""
from __future__ import annotations

from dataclasses import dataclass

import trimesh


@dataclass(frozen=True)
class ExportProfile:
    id: str
    display_name: str
    unit: str                # unit the destination interprets 1.0 as
    scale_from_meters: float # multiply meter-space geometry by this
    max_faces: int           # budget; exceeding it is a failed check
    require_watertight: bool
    notes: str


PROFILES: dict[str, ExportProfile] = {
    "blender": ExportProfile(
        id="blender", display_name="Blender (meters, glTF native)",
        unit="meter", scale_from_meters=1.0, max_faces=2_000_000,
        require_watertight=False,
        notes="glTF imports into Blender at meter scale with no conversion.",
    ),
    "unity": ExportProfile(
        id="unity", display_name="Unity (meters)",
        unit="meter", scale_from_meters=1.0, max_faces=500_000,
        require_watertight=False,
        notes="Unity reads 1 glTF unit as 1 meter. 500k faces is a pragmatic "
              "per-asset budget for real-time use, not an engine limit.",
    ),
    "unreal": ExportProfile(
        id="unreal", display_name="Unreal Engine (centimeters)",
        unit="centimeter", scale_from_meters=100.0, max_faces=2_000_000,
        require_watertight=False,
        notes="Unreal's native unit is the centimeter; geometry is scaled x100.",
    ),
    "print": ExportProfile(
        id="print", display_name="3D printing (millimeters, watertight required)",
        unit="millimeter", scale_from_meters=1000.0, max_faces=5_000_000,
        require_watertight=True,
        notes="Slicers interpret units as millimeters and need a watertight, "
              "valid-volume mesh; this profile fails the export otherwise.",
    ),
    "raw": ExportProfile(
        id="raw", display_name="Raw (no scaling, no budgets)",
        unit="meter", scale_from_meters=1.0, max_faces=2**31 - 1,
        require_watertight=False,
        notes="For pipelines that do their own conversion.",
    ),
}


def get_profile(profile_id: str) -> ExportProfile:
    try:
        return PROFILES[profile_id]
    except KeyError:
        raise ValueError(f"unknown profile: {profile_id!r} "
                         f"(known: {', '.join(sorted(PROFILES))})") from None


def apply_profile(mesh: trimesh.Trimesh, profile: ExportProfile) -> trimesh.Trimesh:
    """Return a copy of the mesh scaled into the profile's unit space."""
    m = mesh.copy()
    if profile.scale_from_meters != 1.0:
        m.apply_scale(profile.scale_from_meters)
    return m
