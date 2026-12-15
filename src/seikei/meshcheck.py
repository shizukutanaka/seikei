"""Mesh health validation.

A generated mesh is not a deliverable until it passes these checks. Each
check is measured, not assumed, and the report is data: the same report is
shown to the user, embedded in the GLB provenance, and asserted in tests.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import trimesh


@dataclass
class CheckResult:
    name: str
    ok: bool
    detail: str


@dataclass
class ValidationReport:
    vertex_count: int
    face_count: int
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.checks)

    @property
    def failures(self) -> list[str]:
        return [c.name for c in self.checks if not c.ok]

    def to_dict(self) -> dict:
        return {
            "vertex_count": self.vertex_count,
            "face_count": self.face_count,
            "ok": self.ok,
            "checks": [
                {"name": c.name, "ok": c.ok, "detail": c.detail} for c in self.checks
            ],
        }


def _degenerate_count(mesh: trimesh.Trimesh) -> int:
    if len(mesh.faces) == 0:
        return 0
    areas = mesh.area_faces
    repeated = (mesh.faces[:, 0] == mesh.faces[:, 1]) | \
               (mesh.faces[:, 1] == mesh.faces[:, 2]) | \
               (mesh.faces[:, 0] == mesh.faces[:, 2])
    return int(np.count_nonzero((areas <= 0) | repeated))


def _nonmanifold_edge_count(mesh: trimesh.Trimesh) -> int:
    """Edges shared by != 2 faces (in a closed solid every edge has exactly 2)."""
    if len(mesh.faces) == 0:
        return 0
    edges = mesh.edges_sorted
    if len(edges) == 0:
        return 0
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return int(np.count_nonzero(counts != 2))


def validate_mesh(mesh: trimesh.Trimesh, *, require_watertight: bool = False) -> ValidationReport:
    """Run the full health check suite on a mesh.

    ``require_watertight`` turns watertightness from a reported fact into a
    failing check (the 3D-print profile sets it: a non-watertight mesh
    cannot be sliced reliably).
    """
    report = ValidationReport(vertex_count=int(len(mesh.vertices)),
                              face_count=int(len(mesh.faces)))
    # glTF indexes position and UV together. Test the topology of the
    # surface across texture seams, joining only bit-identical positions.
    if mesh.visual.kind == "texture":
        vertices, indices = np.unique(mesh.vertices, axis=0, return_inverse=True)
        mesh = trimesh.Trimesh(vertices, indices.reshape(-1)[mesh.faces], process=False)
    add = report.checks.append

    add(CheckResult("nonempty", report.vertex_count > 0 and report.face_count > 0,
                    f"{report.vertex_count} vertices, {report.face_count} faces"))

    finite = bool(np.isfinite(mesh.vertices).all()) if len(mesh.vertices) else False
    add(CheckResult("finite_vertices", finite,
                    "all vertex coordinates are finite" if finite
                    else "NaN or infinite vertex coordinates present"))

    deg = _degenerate_count(mesh)
    add(CheckResult("no_degenerate_faces", deg == 0,
                    "no zero-area or repeated-index faces" if deg == 0
                    else f"{deg} degenerate faces"))

    dup_faces = 0
    if len(mesh.faces):
        dup_faces = int(len(mesh.faces) - len(np.unique(np.sort(mesh.faces, axis=1), axis=0)))
    add(CheckResult("no_duplicate_faces", dup_faces == 0,
                    "no duplicate faces" if dup_faces == 0
                    else f"{dup_faces} duplicate faces"))

    nm = _nonmanifold_edge_count(mesh)
    add(CheckResult("manifold_edges", nm == 0,
                    "every edge is shared by exactly 2 faces" if nm == 0
                    else f"{nm} edges shared by != 2 faces"))

    wt = bool(mesh.is_watertight)
    add(CheckResult("watertight", wt or not require_watertight,
                    "mesh is watertight" if wt
                    else ("mesh is not watertight (required by this profile)"
                          if require_watertight else
                          "mesh is not watertight (allowed by this profile)")))

    winding = bool(mesh.is_winding_consistent)
    add(CheckResult("winding_consistent", winding,
                    "face winding is consistent" if winding
                    else "face winding is inconsistent (some normals point inward)"))

    if wt and winding:
        vol_ok = bool(mesh.is_volume)
        add(CheckResult("valid_volume", vol_ok,
                        "mesh encloses a valid volume" if vol_ok
                        else "mesh does not enclose a valid volume"))
    return report
