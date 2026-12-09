import numpy as np
import trimesh

from seikei import glbio, provenance
from seikei.models import get_backend
from seikei.profiles import apply_profile, get_profile


def test_profile_scales():
    mesh = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
    assert np.allclose(apply_profile(mesh, get_profile("blender")).extents, 1.0)
    assert np.allclose(apply_profile(mesh, get_profile("unreal")).extents, 100.0)
    assert np.allclose(apply_profile(mesh, get_profile("print")).extents, 1000.0)


def test_print_profile_requires_watertight():
    assert get_profile("print").require_watertight
    assert not get_profile("unity").require_watertight


def _record(tmp_path):
    img = tmp_path / "in.png"
    img.write_bytes(b"\x89PNG fake")
    return provenance.build_record(
        input_path=img, backend=get_backend("mock"), parameters={"seed": 7},
        validation={"ok": True}, repairs=["merged duplicate vertices: 9 -> 8"],
        profile_id="unity", output_sha256="ab" * 32)


def test_provenance_roundtrip_through_glb(tmp_path):
    mesh = trimesh.creation.icosphere(subdivisions=1)
    glb = glbio.mesh_to_glb_bytes(mesh)
    assert glbio.extract_provenance(glb) is None
    record = _record(tmp_path)
    stamped = glbio.inject_provenance(glb, record)
    assert glbio.extract_provenance(stamped) == record
    # The stamped file is still a valid, loadable GLB with the same geometry.
    reloaded = trimesh.load(_write(tmp_path, stamped), force="mesh")
    assert len(reloaded.faces) == len(mesh.faces)


def _write(tmp_path, data):
    p = tmp_path / "x.glb"
    p.write_bytes(data)
    return p


def test_ledger_appends_jsonl(tmp_path, monkeypatch):
    monkeypatch.setenv("SEIKEI_HOME", str(tmp_path))
    rec = _record(tmp_path)
    path = provenance.append_ledger(rec)
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    provenance.append_ledger(rec)
    assert len(path.read_text(encoding="utf-8").strip().splitlines()) == 2
