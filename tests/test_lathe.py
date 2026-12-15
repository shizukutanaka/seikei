import numpy as np
import pytest
from PIL import Image, ImageDraw

from seikei import glbio, provenance
from seikei.backends.lathe import lathe_views
from seikei.backends.native import ShapeOptions, reconstruct
from seikei.cli import main
from seikei.errors import LatheInputError, PipelineError
from seikei.meshcheck import validate_mesh
from seikei.pipeline import prepare_model


def test_only_bands_visible_on_both_edges_wrap_around_the_rear():
    image = Image.new("RGBA", (400, 800), "#eee2bf")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 220, 50, 225), fill="#8b1010")
    draw.rectangle((345, 480, 399, 485), fill="#003377")
    draw.line((0, 320, 399, 320), fill="#183052")
    views = lathe_views(image)
    rear = np.asarray(views["back"])
    for y in (223, 483):
        assert (rear[y, :, :3] == [238, 226, 191]).all()
    assert (rear[320, :, :3] == [24, 48, 82]).all()
    front = np.asarray(views["front"])
    np.testing.assert_array_equal(front[:, 30:370], np.asarray(image)[:, 30:370])


def test_hidden_rgb_in_a_small_alpha_gap_cannot_tint_the_rear():
    image = Image.new("RGBA", (80, 160), "navy")
    ImageDraw.Draw(image).rectangle((4, 0, 5, 159), fill=(255, 0, 0, 0))
    views = lathe_views(image)
    assert (np.asarray(views["back"])[:, :, :3] == [0, 0, 128]).all()
    np.testing.assert_array_equal(np.asarray(views["front"])[:, :, 3], np.asarray(image)[:, :, 3])


def test_rear_gradient_spans_the_neck_and_body_independently():
    image = Image.new("RGBA", (400, 800))
    draw = ImageDraw.Draw(image)
    left, right = (30, 40, 85), (155, 90, 20)
    for top, bottom, radius in [(0, 259, 60), (260, 799, 200)]:
        draw.rectangle((200 - radius, top, 199, bottom), fill=left)
        draw.rectangle((200, top, 199 + radius, bottom), fill=right)
    views = lathe_views(image)
    rear = np.asarray(views["back"])
    for row, fraction in [(80, 0.3), (500, 1.0)]:
        for side, expected in [(-1, left), (1, right)]:
            x = round((1 + side * fraction) * (rear.shape[1] - 1) / 2)
            np.testing.assert_allclose(rear[row, x, :3], expected, atol=1)
    np.testing.assert_array_equal(np.asarray(views["front"]), np.asarray(image))


@pytest.mark.parametrize("ultra", [False, True])
def test_pale_fringe_does_not_wrap_around_the_side_of_a_bottle(tmp_path, ultra):
    photo = Image.new("RGB", (420, 820), "white")
    draw = ImageDraw.Draw(photo)
    for top, bottom, radius in [(10, 269, 60), (270, 809, 200)]:
        draw.rectangle((210 - radius, top, 209 + radius, bottom), fill="#e4e4e4")
        draw.rectangle((213 - radius, top, 206 + radius, bottom), fill="#203050")
    # A single-pixel gold line on the front must survive the edge treatment.
    draw.line((260, 320, 260, 730), fill="gold")
    source = tmp_path / "bottle.png"
    photo.save(source)
    model = prepare_model(image_path=source, backend_id="seikei", profile_id="blender",
                          options=ShapeOptions(mode="lathe", ultra=ultra))
    mesh = glbio.load_mesh(model.data)
    np.testing.assert_allclose(mesh.extents, [0.5, 1, 0.5])
    if ultra:
        atlas = np.asarray(mesh.visual.material.baseColorTexture)
        front = atlas[8:808, 8:408, :3]
        np.testing.assert_array_equal(front[500, 250], [255, 215, 0])
        np.testing.assert_array_equal(front[500, 251], [32, 48, 80])
        assert atlas[:, 416:, :3].max() <= 80
        for row, start in [(80, 140), (500, 0)]:
            assert front[row, start:start + 3].max() <= 80
            assert front[row, 397 - start:400 - start].max() <= 80
    else:
        x, _, z = mesh.vertices.T
        sides = (np.abs(z) < 0.001) & (np.abs(x) > 0.05)
        assert sides.any() and mesh.visual.vertex_colors[sides, :3].max() <= 80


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


def test_ultra_lathe_back_keeps_orientation_and_geometry(tmp_path, monkeypatch):
    monkeypatch.setenv("SEIKEI_HOME", str(tmp_path))
    front, back = tmp_path / "front.png", tmp_path / "back.png"
    output = tmp_path / "model.glb"
    photo = Image.new("RGBA", (168, 328))
    draw = ImageDraw.Draw(photo)
    draw.rectangle((4, 4, 163, 323), fill="navy")
    photo.save(front)
    draw.rectangle((4, 4, 163, 323), fill="white")
    draw.line((44, 80, 44, 220), fill="red")
    draw.rectangle((104, 80, 130, 220), fill="green")
    photo.save(back)

    args = ["generate", "--image", str(front), "--mode", "lathe", "--ultra",
            "--out", str(output)]
    assert main(args) == 0
    original = glbio.load_mesh(output)
    assert main(args + ["--back", str(back)]) == 0
    mesh = glbio.load_mesh(output)
    np.testing.assert_array_equal(mesh.vertices, original.vertices)
    np.testing.assert_array_equal(mesh.faces, original.faces)
    assert validate_mesh(mesh, require_watertight=True).ok
    atlas = np.asarray(mesh.visual.material.baseColorTexture)
    previous = np.asarray(original.visual.material.baseColorTexture)
    np.testing.assert_array_equal(atlas[:, :176], previous[:, :176])
    # When viewed from behind, the left of the label is at positive world X.
    rear = atlas[8:328, 184:344, :3]
    np.testing.assert_array_equal(rear[140, 119], [255, 0, 0])
    np.testing.assert_array_equal(rear[140, 120], [255, 255, 255])
    np.testing.assert_array_equal(rear[140, 49], [0, 128, 0])
    assert (rear[:, [0, -1]] == [0, 0, 128]).all()
    params = glbio.extract_provenance(output.read_bytes())["parameters"]
    assert params["back_fill"] == "photo"
    assert params["back"]["sha256"] == provenance.sha256_file(back)


def test_ultra_lathe_fits_offset_neck_to_front_at_rear_resolution(tmp_path):
    front = Image.new("RGBA", (100, 200))
    draw = ImageDraw.Draw(front)
    draw.rectangle((30, 0, 69, 59), fill="navy")
    draw.rectangle((0, 60, 99, 199), fill="olive")
    back = Image.new("RGBA", (200, 400))
    draw = ImageDraw.Draw(back)
    draw.rectangle((70, 0, 169, 119), fill="orange")
    draw.rectangle((115, 0, 124, 119), fill="red")
    draw.rectangle((0, 120, 199, 399), fill="white")
    path = tmp_path / "back.png"
    back.save(path)
    views = ShapeOptions(mode="lathe", ultra=True, back=path).views(front)
    rear = np.asarray(views["back"])
    assert rear.shape == (400, 200, 4)
    np.testing.assert_array_equal(np.flatnonzero(rear[60, :, 3]), np.arange(60, 140))
    np.testing.assert_array_equal(rear[60, 100, :3], [255, 0, 0])
    assert (rear[60, [60, 139], :3] == [0, 0, 128]).all()
    assert (rear[200, [0, 199], :3] == [128, 128, 0]).all()


def test_ultra_lathe_invalid_rear_and_input_overwrite_preserve_files(tmp_path):
    front, back = tmp_path / "front.png", tmp_path / "back.png"
    image = Image.new("RGBA", (136, 264))
    draw = ImageDraw.Draw(image)
    draw.rectangle((4, 4, 131, 259), fill="navy")
    image.save(front)
    image.save(back)
    options = ShapeOptions(mode="lathe", ultra=True, back=back)
    draft = prepare_model(image_path=front, backend_id="seikei", profile_id="blender",
                          options=options)
    with pytest.raises(PipelineError, match="input images"):
        draft.save(back)
    assert back.read_bytes() == front.read_bytes()
    draw.rectangle((44, 60, 69, 99), fill=(0, 0, 0, 0))
    image.save(back)
    with pytest.raises(PipelineError, match="back"):
        prepare_model(image_path=front, backend_id="seikei", profile_id="blender",
                      options=options)
    with pytest.raises(ValueError, match="rounded"):
        ShapeOptions(mode="lathe", ultra=True, back=back, side=front).validate()


def test_lathe_rejects_disconnected_sections_and_extra_views(tmp_path):
    image = Image.new("RGBA", (80, 128), "blue")
    ImageDraw.Draw(image).line((0, 64, 79, 64), fill=(0, 0, 0, 0))
    with pytest.raises(LatheInputError, match="50%"):
        reconstruct(image, ShapeOptions(mode="lathe"))
    with pytest.raises(ValueError, match="rounded"):
        ShapeOptions(mode="lathe", back=tmp_path / "back.png").validate()


@pytest.mark.parametrize("ultra,paired", [(False, False), (True, False), (True, True)])
def test_photo_keeps_white_print_and_cap_reflection(tmp_path, ultra, paired):
    photo = Image.new("RGB", (200, 360), "white")
    draw = ImageDraw.Draw(photo)
    draw.rectangle((40, 20, 159, 339), fill="navy")
    draw.rectangle((58, 25, 141, 26), fill="white")
    # Off-white paper and white ink both fall inside the background threshold.
    draw.rectangle((46, 140, 153, 219), fill="#f5f5f5")
    draw.rectangle((72, 144, 119, 215), fill="white")
    draw.rectangle((94, 160, 105, 199), fill="red")
    source = tmp_path / "label.png"
    photo.save(source)
    back = None
    if paired:
        back = tmp_path / "rear.png"
        draw.rectangle((94, 160, 105, 199), fill="blue")
        photo.save(back)
    model = prepare_model(image_path=source, backend_id="seikei", profile_id="blender",
                          options=ShapeOptions(mode="lathe", resolution=48, ultra=ultra, back=back))
    mesh = glbio.load_mesh(model.data)
    assert validate_mesh(mesh, require_watertight=True).ok
    if ultra:
        atlas = np.asarray(mesh.visual.material.baseColorTexture)
        front = atlas[8:328, 8:128, :3]  # Exclude the texture's 8-pixel gutter.
        np.testing.assert_array_equal(front[160, 60], [255, 0, 0])
        np.testing.assert_array_equal(front[160, 20], [245, 245, 245])
        if paired:
            rear = atlas[8:328, 144:264, :3]
            np.testing.assert_array_equal(rear[160, 60], [0, 0, 255])
            np.testing.assert_array_equal(rear[160, 20], [245, 245, 245])
    else:
        x, y, z = mesh.vertices.T
        center = (np.abs(x) < 0.01) & (np.abs(y) < 0.03) & (z > 0)
        assert center.any() and mesh.visual.vertex_colors[center, 1].max() == 0


@pytest.mark.parametrize("ultra", [False, True])
def test_shaded_handle_is_rejected_and_open_on_retry(tmp_path, ultra):
    photo = Image.new("RGB", (220, 300), "white")
    draw = ImageDraw.Draw(photo)
    draw.rectangle((70, 20, 189, 279), fill="navy")
    draw.rectangle((20, 60, 69, 159), fill="navy")
    draw.rectangle((32, 72, 69, 147), fill="#ebebeb")
    source = tmp_path / "handle.png"
    photo.save(source)
    with pytest.raises(LatheInputError, match="20%"):
        prepare_model(image_path=source, backend_id="seikei", profile_id="blender",
                      options=ShapeOptions(mode="lathe", ultra=ultra))
    retry = prepare_model(image_path=source, backend_id="seikei", profile_id="blender",
                          options=ShapeOptions(mode="rounded", ultra=ultra))
    mesh = glbio.load_mesh(retry.data)
    assert validate_mesh(mesh, require_watertight=True).ok
    assert len(np.unique(mesh.vertices, axis=0)) - len(mesh.faces) // 2 == 0


def test_shaded_handle_backdrop_does_not_become_a_cap(tmp_path):
    photo = Image.new("RGB", (220, 300), "white")
    draw = ImageDraw.Draw(photo)
    draw.rectangle((100, 0, 149, 19), fill="#ebebeb")
    draw.rectangle((70, 20, 189, 279), fill="navy")
    draw.rectangle((20, 60, 69, 159), fill="navy")
    draw.rectangle((32, 72, 69, 147), fill="#ebebeb")
    draw.rectangle((90, 190, 169, 240), fill="#ebebeb")
    source = tmp_path / "gray.png"
    photo.save(source)
    cut = ShapeOptions(mode="rounded").front(source)
    assert cut.size == (170, 260)
    assert cut.getpixel((30, 90))[3] == 0
    assert cut.getpixel((110, 190)) == (235, 235, 235, 255)


def test_rounded_retry_preserves_a_two_cell_handle_at_low_resolution():
    image = Image.new("RGBA", (200, 480))
    draw = ImageDraw.Draw(image)
    draw.rectangle((60, 0, 199, 479), fill="navy")
    draw.rectangle((0, 60, 59, 229), fill="navy")
    draw.rectangle((20, 90, 59, 199), fill=(0, 0, 0, 0))
    with pytest.raises(LatheInputError):
        reconstruct(image, ShapeOptions(mode="lathe", resolution=48))
    for resolution in (48, 72, 96):
        mesh = reconstruct(image, ShapeOptions(mode="rounded", resolution=resolution))
        # A severed handle still passes volume checks but loses its tunnel.
        assert mesh.is_volume and mesh.body_count == 1
        assert mesh.euler_number == 0


@pytest.mark.parametrize("explicit_alpha", [False, True])
def test_centered_opening_is_not_a_label(tmp_path, explicit_alpha):
    background = (255, 255, 255, 0 if explicit_alpha else 255)
    photo = Image.new("RGBA", (120, 180), background)
    draw = ImageDraw.Draw(photo)
    draw.rectangle((10, 10, 109, 169), fill="navy")
    draw.rectangle((30, 50, 89, 110), fill=background)
    source = tmp_path / "hole.png"
    photo.save(source)
    with pytest.raises(LatheInputError, match="25%"):
        prepare_model(image_path=source, backend_id="seikei", profile_id="blender",
                      options=ShapeOptions(mode="lathe"))


@pytest.mark.parametrize("base, width, height", [("#ded2c4", 100, 300), ("navy", 140, 310)])
def test_pale_ground_shadow_and_solid_flared_base(tmp_path, base, width, height):
    photo = Image.new("RGB", (180, 360), "white")
    draw = ImageDraw.Draw(photo)
    draw.ellipse((20, 305, 159, 329), fill=base)
    draw.rectangle((40, 20, 139, 319), fill="navy")
    source = tmp_path / "base.png"
    photo.save(source)
    model = prepare_model(image_path=source, backend_id="seikei", profile_id="blender",
                          options=ShapeOptions(mode="lathe", ultra=True))
    mesh = glbio.load_mesh(model.data)
    np.testing.assert_allclose(mesh.extents, [width / height, 1, width / height])
