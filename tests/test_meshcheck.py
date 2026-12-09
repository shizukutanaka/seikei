import numpy as np
import trimesh

from seikei.meshcheck import validate_mesh


def _box():
    return trimesh.creation.box(extents=[1.0, 1.0, 1.0])


def test_healthy_box_passes():
    report = validate_mesh(_box(), require_watertight=True)
    assert report.ok, report.failures
    assert report.vertex_count > 0 and report.face_count == 12


def test_missing_face_is_not_watertight():
    mesh = _box()
    keep = np.ones(len(mesh.faces), dtype=bool)
    keep[0] = False
    mesh.update_faces(keep)
    report = validate_mesh(mesh, require_watertight=True)
    assert not report.ok
    assert "watertight" in report.failures
    # Without the requirement the same fact is reported, not failed.
    relaxed = validate_mesh(mesh)
    check = [c for c in relaxed.checks if c.name == "watertight"][0]
    assert "not watertight" in check.detail


def test_nan_vertex_fails():
    mesh = _box()
    mesh.vertices[0, 0] = np.nan
    report = validate_mesh(mesh)
    assert "finite_vertices" in report.failures


def test_degenerate_face_detected():
    mesh = _box()
    faces = np.vstack([mesh.faces, [0, 0, 1]])
    bad = trimesh.Trimesh(vertices=mesh.vertices.copy(), faces=faces, process=False)
    report = validate_mesh(bad)
    assert "no_degenerate_faces" in report.failures


def test_duplicate_face_detected():
    mesh = _box()
    faces = np.vstack([mesh.faces, mesh.faces[0]])
    bad = trimesh.Trimesh(vertices=mesh.vertices.copy(), faces=faces, process=False)
    report = validate_mesh(bad)
    assert "no_duplicate_faces" in report.failures


def test_flipped_face_breaks_winding():
    mesh = _box()
    faces = mesh.faces.copy()
    faces[0] = faces[0][::-1]
    bad = trimesh.Trimesh(vertices=mesh.vertices.copy(), faces=faces, process=False)
    report = validate_mesh(bad)
    assert "winding_consistent" in report.failures


def test_report_is_serialisable():
    d = validate_mesh(_box()).to_dict()
    assert d["ok"] and isinstance(d["checks"], list)
