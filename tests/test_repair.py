import numpy as np
import trimesh

from seikei.meshcheck import validate_mesh
from seikei.repair import repair_mesh


def test_input_mesh_is_not_modified():
    mesh = trimesh.creation.icosphere(subdivisions=2)
    keep = np.ones(len(mesh.faces), dtype=bool)
    keep[0] = False
    mesh.update_faces(keep)
    before = len(mesh.faces)
    repair_mesh(mesh)
    assert len(mesh.faces) == before


def test_small_hole_is_filled():
    mesh = trimesh.creation.icosphere(subdivisions=2)
    keep = np.ones(len(mesh.faces), dtype=bool)
    keep[0] = False
    mesh.update_faces(keep)
    assert not mesh.is_watertight
    repaired, actions = repair_mesh(mesh)
    assert repaired.is_watertight
    assert any("filled small holes" in a for a in actions)
    assert validate_mesh(repaired, require_watertight=True).ok


def test_duplicate_vertices_are_merged():
    box = trimesh.creation.box()
    verts = np.vstack([box.vertices, box.vertices[:1]])  # one exact duplicate
    faces = box.faces.copy()
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    repaired, actions = repair_mesh(mesh)
    assert len(repaired.vertices) < len(mesh.vertices)
    assert any("merged duplicate vertices" in a for a in actions)


def test_degenerate_and_duplicate_faces_removed():
    box = trimesh.creation.box()
    faces = np.vstack([box.faces, box.faces[0], [0, 0, 1]])
    mesh = trimesh.Trimesh(vertices=box.vertices.copy(), faces=faces, process=False)
    repaired, actions = repair_mesh(mesh)
    assert validate_mesh(repaired).ok
    assert any("degenerate" in a for a in actions)
    assert any("duplicate faces" in a for a in actions)


def test_healthy_mesh_needs_no_actions():
    mesh = trimesh.creation.box()
    repaired, actions = repair_mesh(mesh)
    assert actions == []
    assert validate_mesh(repaired, require_watertight=True).ok


def test_large_opening_is_not_invented():
    # Half an icosphere is a bowl: filling it would invent geometry.
    mesh = trimesh.creation.icosphere(subdivisions=2)
    keep = mesh.vertices[mesh.faces[:, 0], 2] > -0.2
    mesh.update_faces(keep)
    repaired, actions = repair_mesh(mesh)
    assert not any("filled small holes" in a for a in actions)
