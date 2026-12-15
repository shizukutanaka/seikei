import numpy as np
import pytest
from PIL import Image, ImageDraw

from seikei import glbio, provenance
from seikei.backends.native import ShapeOptions, cutout, reconstruct
from seikei.cli import main
from seikei.meshcheck import validate_mesh


# Viewed from outside, these directions point toward the image right and up.
X, Y, Z = np.eye(3)
VIEWS = {
    "front": (X, Y), "side": (-Z, Y), "back": (-X, Y),
    "left": (Z, Y), "top": (X, -Z), "bottom": (X, Z),
}


def _photos(root):
    paths = {}
    for i, name in enumerate(VIEWS):
        image = Image.new("RGBA", (136, 136))
        draw = ImageDraw.Draw(image)
        for x in (0, 1):
            for y in (0, 1):
                corner = 4 + 64*x, 4 + 64*y
                draw.rectangle([corner, (corner[0]+63, corner[1]+63)],
                               fill=(50*i, 255*x, 255*y))
        paths[name] = root / f"{name}.png"
        image.save(paths[name])
    return paths


@pytest.mark.parametrize("ultra", [False, True])
def test_all_cameras_keep_quadrants_after_glb_round_trip(tmp_path, monkeypatch, ultra):
    monkeypatch.setenv("SEIKEI_HOME", str(tmp_path))
    paths = _photos(tmp_path)
    out = tmp_path / "six.glb"
    args = ["generate", "--out", str(out), "--profile", "print", "--resolution", "48"]
    for name, path in paths.items():
        args.extend(["--image" if name == "front" else "--" + name, str(path)])
    assert main(args + (["--ultra"] if ultra else [])) == 0
    mesh = glbio.load_mesh(out)
    assert validate_mesh(mesh, require_watertight=True).ok
    record = glbio.extract_provenance(out.read_bytes())
    if ultra:
        atlas = mesh.visual.material.baseColorTexture
        uv = mesh.visual.uv
        colors = np.asarray(atlas)[((1-uv[:, 1])*atlas.height).astype(int),
                                   (uv[:, 0]*atlas.width).astype(int), :3]
        _, first, inverse = np.unique(mesh.vertices, axis=0, return_index=True, return_inverse=True)
        np.testing.assert_allclose(mesh.vertex_normals, mesh.vertex_normals[first[inverse.ravel()]])
    else:
        colors = mesh.visual.vertex_colors[:, :3]
    for i, (name, (right, up)) in enumerate(VIEWS.items()):
        if name != "front":
            assert record["parameters"][name]["sha256"] == provenance.sha256_file(paths[name])
        face = mesh.vertex_normals @ np.cross(right, up) > 0.999
        for x in (0, 1):
            for y in (0, 1):
                quadrant = face & ((mesh.vertices @ right) * (2*x-1) > 130)
                quadrant &= (mesh.vertices @ up) * (1-2*y) > 130
                assert quadrant.sum() > 30
                red = 50*i / 255
                if not ultra:
                    red = ((red + 0.055)/1.055)**2.4 if red else 0
                np.testing.assert_allclose(colors[quadrant].mean(axis=0),
                                           [255*red, 255*x, 255*y], atol=2)


@pytest.mark.parametrize("name", ["top", "bottom"])
def test_overhead_silhouette_sets_depth_and_cuts_away_corners(tmp_path, name):
    front = Image.new("RGBA", (120, 180), "red")
    image = Image.new("RGBA", (260, 140))
    ImageDraw.Draw(image).ellipse((10, 10, 249, 129), fill="blue")
    path = tmp_path / "ellipse.png"
    image.save(path)
    mesh = reconstruct(front, ShapeOptions(**{name: path}))
    assert mesh.is_volume
    np.testing.assert_allclose(mesh.extents, [2/3, 1, 1/3], atol=.01)
    assert mesh.volume == pytest.approx(np.pi/18, rel=.025)


def test_cylinder_keeps_curvature_between_grid_samples(tmp_path):
    top = Image.new("RGBA", (1044, 1044))
    ImageDraw.Draw(top).ellipse((10, 10, 1033, 1033), fill="blue")
    path = tmp_path / "lid.png"
    top.save(path)
    front = Image.new("RGBA", (1024, 1536), "red")
    mesh = reconstruct(front, ShapeOptions(top=path, resolution=96, ultra=True))
    wall = np.abs(mesh.vertices[:, 1]) < 0.4
    radial = mesh.vertices[wall][:, [0, 2]]
    radius = np.linalg.norm(radial, axis=1)
    assert np.mean(abs(radius - 1/3)) < 0.0005
    normals = mesh.vertex_normals[wall][:, [0, 2]]
    cosine = np.sum(normals * radial, axis=1) / radius
    assert np.degrees(np.arccos(cosine.clip(-1, 1))).mean() < 1.0


def test_extra_views_cannot_be_overwritten_or_used_in_relief(tmp_path, monkeypatch):
    monkeypatch.setenv("SEIKEI_HOME", str(tmp_path))
    paths = _photos(tmp_path)
    args = ["generate", "--image", str(paths.pop("front")), "--resolution", "48"]
    out = tmp_path / "out.glb"
    for name, path in paths.items():
        before = path.read_bytes()
        view_args = args + ["--" + name, str(path)]
        assert main(view_args + ["--out", str(path)]) == 1
        assert main(view_args + ["--mode", "relief", "--out", str(out)]) == 1
        assert path.read_bytes() == before
    assert not out.exists()
    assert not provenance.ledger_path().exists()


def test_disjoint_front_and_rear_report_invalid_alignment(tmp_path):
    image = Image.new("RGBA", (128, 128))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 31, 31), fill="red")
    draw.rectangle((96, 96, 127, 127), fill="red")
    path = tmp_path / "diagonal.png"
    image.save(path)
    with pytest.raises(ValueError, match="overlapping"):
        reconstruct(cutout(path), ShapeOptions(back=path))
