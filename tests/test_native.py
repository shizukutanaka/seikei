import base64
import json
import re

import numpy as np
import pytest
import trimesh
from PIL import Image, ImageDraw

from seikei import glbio, provenance
from seikei.backends import BackendUnavailable, get_runnable_backend
from seikei.backends.native import ShapeOptions, cutout, reconstruct
from seikei.backends.surface import triangulate
from seikei.cli import main
from seikei.pipeline import PipelineError, prepare_model


def test_subpixel_circle_and_triangle_quality():
    image = Image.new("RGBA", (640, 640))
    ImageDraw.Draw(image).ellipse((0, 0, 639, 639), fill="red")
    mesh = reconstruct(image, ShapeOptions())
    radii = np.linalg.norm(mesh.vertices, axis=1)
    assert np.mean(abs(radii - 0.5)) < 0.0008
    assert np.mean(mesh.face_angles.min(axis=1) < np.radians(10)) < 0.01
    assert mesh.is_volume and mesh.euler_number == 2


def test_ambiguous_cell_does_not_pinch_two_shells():
    field = np.full((4, 4, 4), -1.0)
    field[1, 1, 2] = field[2, 2, 1] = 1.0
    mesh = trimesh.Trimesh(*triangulate(field), process=False)
    assert mesh.is_volume and mesh.body_count == 2
    assert mesh.euler_number == 4


def test_right_view_color_orientation_and_provenance(tmp_path, monkeypatch):
    monkeypatch.setenv("SEIKEI_HOME", str(tmp_path))
    front, side = tmp_path / "front.png", tmp_path / "right.png"
    out, preview = tmp_path / "model.glb", tmp_path / "model.html"
    face = Image.new("RGBA", (120, 120), "red")
    profile = Image.new("RGBA", (60, 120), "blue")
    ImageDraw.Draw(profile).rectangle((0, 0, 29, 119), fill="lime")
    # Explicit transparent borders distinguish flat colors from empty photos.
    for path, image in [(front, face), (side, profile)]:
        framed = Image.new("RGBA", (image.width + 10, image.height + 10))
        framed.paste(image, (5, 5))
        framed.save(path)
    assert main(["generate", "--image", str(front), "--side", str(side),
                 "--out", str(out), "--profile", "print", "--resolution", "48",
                 "--preview", str(preview)]) == 0
    mesh = glbio.load_mesh(out)
    assert mesh.is_volume
    assert np.allclose(mesh.extents, (1000, 1000, 500), atol=10)
    colors = mesh.visual.vertex_colors[:, :3]
    right = mesh.vertex_normals[:, 0] > 0.98
    assert colors[mesh.vertex_normals[:, 2] > 0.98, 0].mean() > 240
    assert colors[right & (mesh.vertices[:, 2] > 80), 1].mean() > 240
    assert colors[right & (mesh.vertices[:, 2] < -80), 2].mean() > 240
    record = glbio.extract_provenance(out.read_bytes())
    assert record["backend"]["id"] == "seikei"
    assert record["parameters"]["side"]["sha256"] == provenance.sha256_file(side)
    html = preview.read_text(encoding="utf-8")
    assert "base64" in html and "<script src=" not in html


def test_ground_shadow_and_highlight(tmp_path):
    photo = Image.new("RGB", (200, 200), "white")
    draw = ImageDraw.Draw(photo)
    draw.ellipse((4, 162, 196, 194), fill="#dddddd")
    draw.ellipse((20, 20, 180, 180), fill="#ed4020")
    draw.ellipse((60, 60, 82, 82), fill="#f6f6f6")
    path = tmp_path / "object.png"
    photo.save(path)
    cropped = cutout(path)
    assert cropped.size == (161, 161)
    assert cropped.getpixel((50, 50))[3] == 255


def test_relief_uses_brightness_and_preserves_opening():
    image = Image.new("RGBA", (128, 128), "#202020")
    draw = ImageDraw.Draw(image)
    draw.rectangle((64, 0, 127, 127), fill="#eeeeee")
    draw.ellipse((48, 48, 79, 79), fill=(0, 0, 0, 0))
    mesh = reconstruct(image, ShapeOptions(mode="relief", resolution=64))
    x, _, z = mesh.vertices.T
    assert mesh.is_volume and mesh.euler_number == 0
    assert z[x > 0.3].max() - z[x < -0.3].max() > 0.08
    assert z[x > 0.3].min() == pytest.approx(z[x < -0.3].min(), abs=0.001)


def test_invalid_inputs_leave_sources_untouched(tmp_path):
    photo = tmp_path / "blank.png"
    Image.new("RGB", (100, 100), "white").save(photo)
    original = photo.read_bytes()
    out = tmp_path / "out.glb"
    args = ["generate", "--image", str(photo), "--out", str(out)]
    assert main(args) == 1
    assert main(args + ["--side", str(photo), "--mode", "relief"]) == 1
    assert main(args + ["--preview", str(photo)]) == 1
    assert not out.exists() and photo.read_bytes() == original
    with pytest.raises(BackendUnavailable, match="disabled"):
        get_runnable_backend("triposr").generate(photo, tmp_path)


def test_preview_until_save_is_private_and_uses_the_same_mesh(tmp_path, monkeypatch):
    monkeypatch.setenv("SEIKEI_HOME", str(tmp_path))
    photo = tmp_path / "front.png"
    image = Image.new("RGBA", (140, 180))
    ImageDraw.Draw(image).ellipse((12, 4, 128, 176), fill="orange")
    image.save(photo)
    draft = prepare_model(image_path=photo, backend_id="seikei", profile_id="blender",
                          options=ShapeOptions(resolution=48))
    preview = tmp_path / "draft.html"
    glbio.write_preview(draft.data, preview)
    assert not provenance.ledger_path().exists()
    assert not list(tmp_path.glob("*.glb"))

    # Extract the GLB actually embedded in the standalone viewer.
    encoded = re.search(r"Z2xURgI[A-Za-z0-9+/=]+", preview.read_text(encoding="utf-8"))
    assert encoded is not None
    shown = glbio.load_mesh(base64.b64decode(encoded.group()))
    # Saving must never re-read an input modified after generation.
    original_hash = provenance.sha256_file(photo)
    Image.new("RGB", image.size, "white").save(photo)
    result = draft.save(tmp_path / "chosen.glb")
    assert result.output_path.read_bytes() == draft.data
    saved = glbio.load_mesh(result.output_path)
    np.testing.assert_array_equal(saved.vertices, shown.vertices)
    np.testing.assert_array_equal(saved.faces, shown.faces)
    np.testing.assert_array_equal(saved.visual.vertex_colors, shown.visual.vertex_colors)
    assert result.record["input"]["sha256"] == original_hash
    assert json.loads(provenance.ledger_path().read_text(encoding="utf-8")) == result.record


def test_failed_draft_save_protects_both_inputs_and_can_retry(tmp_path, monkeypatch):
    monkeypatch.setenv("SEIKEI_HOME", str(tmp_path))
    front, side = tmp_path / "front.png", tmp_path / "side.png"
    for path, width in [(front, 100), (side, 64)]:
        image = Image.new("RGBA", (width, 100))
        ImageDraw.Draw(image).rectangle((5, 5, width - 5, 95), fill="teal")
        image.save(path)
    draft = prepare_model(image_path=front, backend_id="seikei", profile_id="print",
                          options=ShapeOptions(resolution=48, side=side))
    for source in [front, side]:
        original = source.read_bytes()
        with pytest.raises(PipelineError, match="input images"):
            draft.save(source)
        assert source.read_bytes() == original
    with pytest.raises(PipelineError, match="ledger"):
        draft.save(provenance.ledger_path())
    with pytest.raises(OSError):
        draft.save(tmp_path)
    assert not provenance.ledger_path().exists()
    assert not list(tmp_path.glob(".seikei-*"))
    out = tmp_path / "retry.glb"
    draft.save(out)
    assert out.read_bytes() == draft.data
    assert len(provenance.ledger_path().read_text(encoding="utf-8").splitlines()) == 1
