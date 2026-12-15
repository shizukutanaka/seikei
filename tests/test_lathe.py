import numpy as np
import pytest
from PIL import Image, ImageDraw

from seikei import glbio, provenance
from seikei.backends.native import ShapeOptions, reconstruct
from seikei.cli import main
from seikei.errors import LatheInputError
from seikei.meshcheck import validate_mesh
from seikei.pipeline import prepare_model


@pytest.mark.parametrize("depth", [0.5, 1.0])
def test_cylinder_is_closed_and_uses_few_rings(depth):
    front = Image.new("RGBA", (384, 768), "teal")
    mesh = reconstruct(front, ShapeOptions(mode="lathe", depth=depth, ultra=True))
    assert validate_mesh(mesh, require_watertight=True).ok
    assert len(mesh.faces) < 2500
    np.testing.assert_allclose(mesh.extents, [0.5, 1, 0.5 * depth])
    assert mesh.volume == pytest.approx(np.pi * 0.25**2 * depth, rel=0.001)
    x, y, z = mesh.triangles_center.T
    waist = np.abs(y) < 0.45
    assert waist.sum() >= 192
    np.testing.assert_allclose(np.hypot(x[waist], z[waist] / depth), 0.25, atol=0.00004)


def test_two_pixel_collar_survives_between_low_resolution_samples():
    # Sampling every eighth row used to skip the entire collar at rows 190–191.
    image = Image.new("RGBA", (128, 1500))
    draw = ImageDraw.Draw(image)
    draw.rectangle((32, 0, 95, 1499), fill="teal")
    draw.rectangle((0, 190, 127, 191), fill="blue")
    for resolution in (48, 72, 96, 120, 144):
        mesh = reconstruct(image, ShapeOptions(mode="lathe", resolution=resolution, ultra=True))
        np.testing.assert_allclose(mesh.extents * 1500, [128, 1500, 128])
        x, y, _ = mesh.vertices.T * 1500
        collar = np.abs(x) > 32
        assert collar.any()
        assert np.all((y[collar] >= 558.5) & (y[collar] <= 559.5))


@pytest.mark.parametrize("ultra", [False, True])
def test_lathe_print_glb_keeps_label_only_on_front(tmp_path, monkeypatch, ultra):
    monkeypatch.setenv("SEIKEI_HOME", str(tmp_path))
    source, output = tmp_path / "label.png", tmp_path / "model.glb"
    image = Image.new("RGBA", (136, 264))
    draw = ImageDraw.Draw(image)
    draw.rectangle((4, 4, 131, 259), fill="white")
    draw.rectangle((48, 72, 88, 192), fill="black")
    image.save(source)
    args = ["generate", "--mode", "lathe", "--image", str(source), "--out", str(output),
            "--resolution", "48", "--profile", "print"]
    assert main(args + (["--ultra"] if ultra else [])) == 0
    mesh = glbio.load_mesh(output)
    assert validate_mesh(mesh, require_watertight=True).ok
    np.testing.assert_allclose(mesh.extents, [500, 1000, 500])
    params = glbio.extract_provenance(output.read_bytes())["parameters"]
    assert params["mode"] == "lathe" and params["back_fill"] == "edge_colors"
    assert "back" not in params
    if ultra:
        atlas = np.asarray(mesh.visual.material.baseColorTexture)
        assert (atlas[136, 72, :3] == 0).all()
        assert (atlas[:, 144:, :3] == 255).all()
    else:
        x, y, z = mesh.vertices.T
        middle = (np.abs(y) < 100) & (np.abs(x) < 30)
        colors = mesh.visual.vertex_colors[:, :3]
        assert colors[middle & (z > 0)].max() == 0
        assert colors[middle & (z < 0)].min() == 255


@pytest.mark.parametrize("ultra", [False, True])
def test_handle_recovery_protects_existing_save_until_new_shape_is_accepted(tmp_path, monkeypatch, ultra):
    monkeypatch.setenv("SEIKEI_HOME", str(tmp_path))
    source, output = tmp_path / "mug.png", tmp_path / "previous.glb"
    image = Image.new("RGBA", (160, 128))
    draw = ImageDraw.Draw(image)
    draw.rectangle((4, 4, 105, 123), fill="tomato")
    draw.rectangle((106, 24, 155, 99), fill="tomato")
    draw.rectangle((106, 34, 143, 89), fill=(0, 0, 0, 0))
    image.save(source)
    output.write_bytes(b"previous save")
    args = ["generate", "--mode", "lathe", "--image", str(source), "--out", str(output)]
    assert main(args + (["--ultra"] if ultra else [])) == 1
    with pytest.raises(LatheInputError) as error:
        prepare_model(image_path=source, backend_id="seikei", profile_id="print",
                      options=ShapeOptions(mode="lathe", ultra=ultra))
    assert error.value.percent == 25
    assert "--mode rounded" in str(error.value)
    draft = prepare_model(image_path=source, backend_id="seikei", profile_id="print",
                          options=ShapeOptions(mode="rounded", ultra=ultra))
    assert output.read_bytes() == b"previous save"
    assert not provenance.ledger_path().exists()
    draft.save(output)
    assert output.read_bytes() == draft.data
    mesh = glbio.load_mesh(output)
    assert validate_mesh(mesh, require_watertight=True).ok
    # The handle remains open after saving, including across split UVs.
    vertices = np.unique(mesh.vertices, axis=0)
    assert len(vertices) - len(mesh.faces) // 2 == 0
    assert len(provenance.ledger_path().read_text().splitlines()) == 1


def test_lathe_rejects_disconnected_sections_and_extra_views(tmp_path):
    image = Image.new("RGBA", (80, 128), "blue")
    ImageDraw.Draw(image).line((0, 64, 79, 64), fill=(0, 0, 0, 0))
    with pytest.raises(LatheInputError, match="50%"):
        reconstruct(image, ShapeOptions(mode="lathe"))
    with pytest.raises(ValueError, match="rounded"):
        ShapeOptions(mode="lathe", back=tmp_path / "back.png").validate()
