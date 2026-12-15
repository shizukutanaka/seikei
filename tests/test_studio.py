import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from seikei import glbio, provenance
from seikei.cli import main
from seikei.meshcheck import validate_mesh


def test_ultra_detail_and_seams_survive_print_scaling(tmp_path, monkeypatch):
    monkeypatch.setenv("SEIKEI_HOME", str(tmp_path))
    front, side = tmp_path / "front.png", tmp_path / "side.png"
    image = Image.new("RGBA", (522, 522))
    draw = ImageDraw.Draw(image)
    draw.rectangle((5, 5, 516, 516), fill="red")
    draw.line((261, 5, 261, 516), fill="white")
    image.save(front)
    draw.rectangle((5, 5, 516, 516), fill="blue")
    image.save(side)
    out = tmp_path / "print.glb"
    assert main(["generate", "--image", str(front), "--side", str(side), "--ultra",
                 "--resolution", "48", "--profile", "print", "--out", str(out)]) == 0
    mesh = glbio.load_mesh(out)
    assert validate_mesh(mesh, require_watertight=True).ok
    _, first, inverse = np.unique(mesh.vertices, axis=0, return_index=True, return_inverse=True)
    assert len(first) < len(mesh.vertices)
    np.testing.assert_allclose(mesh.vertex_normals, mesh.vertex_normals[first[inverse.ravel()]])
    atlas = np.asarray(mesh.visual.material.baseColorTexture)
    assert (atlas[100, 263:266, :3] == [[255, 0, 0], [255, 255, 255], [255, 0, 0]]).all()
    assert (atlas[100, -100, :3] == [0, 0, 255]).all()
    assert glbio.extract_provenance(out.read_bytes())["parameters"]["quality"] == "ultra"


def test_tiktoksys_pack_orientation_and_retry(tmp_path, monkeypatch):
    monkeypatch.setenv("SEIKEI_HOME", str(tmp_path))
    source, folder, out = tmp_path / "input.png", tmp_path / "素材", tmp_path / "model.glb"
    image = Image.new("RGBA", (256, 256))
    draw = ImageDraw.Draw(image)
    draw.rectangle((5, 5, 250, 127), fill="red")
    draw.rectangle((5, 128, 250, 250), fill="blue")
    image.save(source)
    args = ["generate", "--image", str(source), "--resolution", "48", "--out", str(out),
            "--tiktoksys", str(folder)]
    assert main(args) == 0
    entry = json.loads((folder / "characters.json").read_text(encoding="utf-8"))["characters"][0]
    paths = [Path(entry[key]) for key in ("face_image", "views_image", "background_image")]
    assert set(paths) == set(folder.glob("*.png"))
    assert len({path.read_bytes() for path in paths}) == 3
    for path in paths:
        with Image.open(path) as view:
            assert view.size == (1080, 1920)
            assert view.getpixel((540, 810))[0] > 180
            assert view.getpixel((540, 1130))[2] > 180
    original = out.read_bytes()
    assert main(args) == 1
    assert out.read_bytes() == original
    assert len(provenance.ledger_path().read_text().splitlines()) == 1
