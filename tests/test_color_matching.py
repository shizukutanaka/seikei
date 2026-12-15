import numpy as np
import pytest
from PIL import Image, ImageDraw

from seikei import glbio
from seikei.backends.native import ShapeOptions, build_surface
from seikei.cli import main
from seikei.meshcheck import validate_mesh
from seikei.photo import color_gains


def _gradient(exposure):
    # A cylindrical label with an identical vertical ramp from every camera.
    light = np.linspace(0.06, 0.43, 256)[:, None, None] * np.array(exposure)
    srgb = np.rint(255 * (1.055 * light ** (1 / 2.4) - 0.055))
    return Image.fromarray(np.repeat(srgb.astype(np.uint8), 160, axis=1)).convert("RGBA")


def _lid():
    lid = Image.new("RGBA", (256, 256))
    ImageDraw.Draw(lid).ellipse((0, 0, 255, 255), fill="red")
    return lid


def test_cli_corrects_side_and_indirect_back_without_blurring(tmp_path, monkeypatch):
    monkeypatch.setenv("SEIKEI_HOME", str(tmp_path))
    front = _gradient([1, 1, 1])
    side = _gradient([0.5, 0.6, 0.7])
    ImageDraw.Draw(side).line((80, 0, 80, 255), fill="white")
    back = _gradient([1.2, 1.3, 1.4])
    args = ["generate", "--resolution", "48", "--profile", "print"]
    for name, image in [("image", front), ("side", side), ("back", back), ("top", _lid())]:
        source = tmp_path / f"{name}.png"
        image.crop((-4, -4, image.width + 4, image.height + 4)).save(source)
        args.extend(["--" + name, str(source)])
    raw, matched = tmp_path / "raw.glb", tmp_path / "matched.glb"
    assert main(args + ["--ultra", "--out", str(raw)]) == 0
    assert main(args + ["--match-colors", "--out", str(matched)]) == 0
    assert "color_gains" not in glbio.extract_provenance(raw.read_bytes())["parameters"]
    params = glbio.extract_provenance(matched.read_bytes())["parameters"]
    assert params["quality"] == "ultra"
    gains = params["color_gains"]
    assert set(gains) == {"side", "back"}
    np.testing.assert_allclose(gains["side"], np.reciprocal([0.5, 0.6, 0.7]), rtol=0.02)
    np.testing.assert_allclose(gains["back"], np.reciprocal([1.2, 1.3, 1.4]), rtol=0.02)

    before, after = glbio.load_mesh(raw), glbio.load_mesh(matched)
    assert validate_mesh(after, require_watertight=True).ok
    np.testing.assert_array_equal(after.vertices, before.vertices)
    np.testing.assert_array_equal(after.faces, before.faces)
    np.testing.assert_array_equal(after.visual.uv, before.visual.uv)
    atlas = np.asarray(after.visual.material.baseColorTexture)
    original = np.asarray(before.visual.material.baseColorTexture)
    stride = front.width + 16
    np.testing.assert_array_equal(atlas[:, :stride], original[:, :stride])
    np.testing.assert_array_equal(atlas[front.height + 16:], original[front.height + 16:])
    ramp = np.asarray(front)[:, 0, :3]
    for offset in (stride, 2 * stride):
        np.testing.assert_allclose(atlas[8:264, offset + 50, :3], ramp, atol=2)
    # The right photo is flipped in the atlas. Its one-pixel stripe survives.
    stripe = stride + 8 + side.width - 1 - 80
    assert (atlas[8:264, stripe, :3] == 255).all()
    for x in (stripe - 1, stripe + 1):
        np.testing.assert_allclose(atlas[8:264, x, :3], ramp, atol=2)


def test_horizontal_cylinder_matches_top_and_bottom():
    views = {"side": _lid()}
    for name, exposure in [("front", 1), ("top", 0.5), ("bottom", 1.5)]:
        views[name] = _gradient([exposure] * 3).transpose(Image.Transpose.TRANSPOSE)
    mesh = build_surface(views, ShapeOptions(ultra=True, resolution=48))
    gains = color_gains(mesh, views)
    assert set(gains) == {"top", "bottom"}
    np.testing.assert_allclose(gains["top"], 2, rtol=0.02)
    np.testing.assert_allclose(gains["bottom"], 2 / 3, rtol=0.02)


@pytest.mark.parametrize("side", [
    Image.new("RGBA", (160, 256), (100, 95, 90)),
    _gradient([0.5, 1, 1.8]),
    _gradient([1, 1, 1]).transpose(Image.Transpose.FLIP_TOP_BOTTOM),
])
def test_ambiguous_or_unrelated_photos_keep_their_own_colors(side):
    views = {"front": _gradient([1, 1, 1]), "side": side, "top": _lid()}
    mesh = build_surface(views, ShapeOptions(ultra=True, resolution=48))
    assert color_gains(mesh, views) == {}


def test_disconnected_photos_are_not_balanced_against_each_other():
    views = {"front": Image.new("RGBA", (160, 256), "white"), "top": _lid(),
             "back": _gradient([1, 1, 1]), "side": _gradient([0.6, 0.6, 0.6])}
    mesh = build_surface(views, ShapeOptions(ultra=True, resolution=48))
    assert color_gains(mesh, views) == {}
