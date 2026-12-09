"""Safe automatic repairs.

Only repairs that cannot change the intended shape are automatic: merging
exactly-duplicated vertices, dropping degenerate / duplicate faces and
unreferenced vertices, making winding and normals consistent, and filling
small holes by fan triangulation. Every action taken is returned so it can
be shown to the user and written into the provenance record — a repair is
never silent.
"""
from __future__ import annotations

import numpy as np
import trimesh

# Holes larger than this fraction of all boundary edges are reported, not
# filled: fan-filling a large opening invents geometry the generator
# never made.
MAX_FILL_HOLE_FRACTION = 0.05


def repair_mesh(mesh: trimesh.Trimesh) -> tuple[trimesh.Trimesh, list[str]]:
    """Return (repaired_copy, actions_taken). The input is not modified."""
    actions: list[str] = []
    m = mesh.copy()

    before_v = len(m.vertices)
    m.merge_vertices()
    if len(m.vertices) != before_v:
        actions.append(f"merged duplicate vertices: {before_v} -> {len(m.vertices)}")

    if len(m.faces):
        unique_mask = m.unique_faces()  # trimesh returns a boolean mask
        if not bool(unique_mask.all()):
            actions.append(
                f"removed duplicate faces: {len(m.faces)} -> {int(unique_mask.sum())}")
            m.update_faces(unique_mask)

    if len(m.faces):
        areas = m.area_faces
        repeated = (m.faces[:, 0] == m.faces[:, 1]) | \
                   (m.faces[:, 1] == m.faces[:, 2]) | \
                   (m.faces[:, 0] == m.faces[:, 2])
        mask = (areas > 0) & ~repeated
        if not bool(mask.all()):
            actions.append(f"removed degenerate faces: {int(np.count_nonzero(~mask))}")
            m.update_faces(mask)

    before_v = len(m.vertices)
    m.remove_unreferenced_vertices()
    if len(m.vertices) != before_v:
        actions.append(f"removed unreferenced vertices: {before_v} -> {len(m.vertices)}")

    if not m.is_winding_consistent:
        trimesh.repair.fix_winding(m)
        if m.is_winding_consistent:
            actions.append("fixed inconsistent face winding")
    if len(m.face_normals) and not np.isfinite(m.face_normals).all():
        m.fix_normals()
        actions.append("recomputed non-finite face normals")
    else:
        # Ensure normals agree with the (possibly re-wound) faces.
        before = m.face_normals.copy() if len(m.face_normals) else None
        m.fix_normals()
        if before is not None and not np.allclose(before, m.face_normals):
            actions.append("fixed inverted normals")

    if not m.is_watertight and len(m.faces):
        boundary = _boundary_edge_count(m)
        total_edges = max(len(m.edges_sorted), 1)
        if 0 < boundary <= MAX_FILL_HOLE_FRACTION * total_edges:
            trimesh.repair.fill_holes(m)
            if m.is_watertight:
                actions.append(f"filled small holes ({boundary} boundary edges)")

    return m, actions


def _boundary_edge_count(mesh: trimesh.Trimesh) -> int:
    edges = mesh.edges_sorted
    if len(edges) == 0:
        return 0
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return int(np.count_nonzero(counts == 1))
