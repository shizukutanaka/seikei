from pathlib import Path

import pytest
import trimesh

from seikei import glbio
from seikei.pipeline import PipelineError, run_pipeline


def _image(tmp_path: Path) -> Path:
    img = tmp_path / "photo.png"
    # Content is arbitrary for the mock backend; bytes are hashed, not decoded.
    img.write_bytes(b"\x89PNG\r\n\x1a\n" + bytes(range(256)))
    return img


def test_end_to_end_mock(tmp_path, monkeypatch):
    monkeypatch.setenv("SEIKEI_HOME", str(tmp_path / "home"))
    out = tmp_path / "model.glb"
    result = run_pipeline(image_path=_image(tmp_path), backend_id="mock",
                          profile_id="blender", output_path=out, seed=3)
    assert out.exists()
    assert result.report_after.ok
    record = glbio.extract_provenance(out.read_bytes())
    assert record is not None
    assert record["backend"]["id"] == "mock"
    assert record["profile"] == "blender"
    assert record["parameters"]["seed"] == 3
    assert record["validation"]["ok"]
    # Ledger got the same record.
    ledger = (tmp_path / "home" / "ledger.jsonl").read_text(encoding="utf-8")
    assert '"mock"' in ledger


def test_mock_is_deterministic(tmp_path):
    img = _image(tmp_path)
    a = run_pipeline(image_path=img, backend_id="mock", profile_id="raw",
                     output_path=tmp_path / "a.glb", write_ledger=False)
    b = run_pipeline(image_path=img, backend_id="mock", profile_id="raw",
                     output_path=tmp_path / "b.glb", write_ledger=False)
    ma = trimesh.load(a.output_path, force="mesh")
    mb = trimesh.load(b.output_path, force="mesh")
    assert ma.vertices.shape == mb.vertices.shape
    assert (abs(ma.vertices - mb.vertices) < 1e-9).all()


def test_print_profile_end_to_end(tmp_path):
    # The mock mesh is a deformed icosphere: watertight, so print passes.
    out = tmp_path / "print.glb"
    result = run_pipeline(image_path=_image(tmp_path), backend_id="mock",
                          profile_id="print", output_path=out, write_ledger=False)
    assert result.report_after.ok
    mesh = trimesh.load(out, force="mesh")
    assert mesh.is_watertight
    assert mesh.extents.max() > 100  # scaled to millimeters


def test_missing_image_is_a_plain_error(tmp_path):
    with pytest.raises(PipelineError):
        run_pipeline(image_path=tmp_path / "nope.png", backend_id="mock",
                     profile_id="blender", output_path=tmp_path / "x.glb")


def test_uninstalled_backend_is_a_plain_error(tmp_path):
    with pytest.raises(PipelineError) as excinfo:
        run_pipeline(image_path=_image(tmp_path), backend_id="triposg",
                     profile_id="blender", output_path=tmp_path / "x.glb")
    assert "not installed" in str(excinfo.value)
