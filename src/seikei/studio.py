"""CPU rendering of Seikei photo meshes for vertical video stills."""
from __future__ import annotations

import io
import json
import tempfile
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage

from . import glbio

WIDTH, HEIGHT = 1080, 1920


def _rasterize(vertices: np.ndarray, faces: np.ndarray, attributes: np.ndarray) -> np.ndarray:
    """Interpolate surface normals and UVs at visible orthographic samples."""
    depth = np.full(WIDTH * HEIGHT, -np.inf)
    result = np.zeros((WIDTH * HEIGHT, attributes.shape[1]), dtype=np.float32)
    triangles = vertices[faces]
    low = np.ceil(triangles[:, :, :2].min(axis=1)).astype(int).clip(min=0)
    high = np.floor(triangles[:, :, :2].max(axis=1)).astype(int)
    high = np.minimum(high, [WIDTH - 1, HEIGHT - 1])
    width, height = (high - low + 1).clip(min=0).T
    areas = width * height
    # Work in batches bounded by projected area, including for thin
    # objects and extreme zooms where one triangle can span many pixels.
    ends = np.cumsum(areas)
    for start in range(0, int(ends[-1]), 200_000):
        samples = np.arange(start, min(ends[-1], start + 200_000))
        ids = np.searchsorted(ends, samples, side="right")
        local = samples - ends[ids] + areas[ids]
        x = low[ids, 0] + local % width[ids]
        y = low[ids, 1] + local // width[ids]
        a, b, c = triangles[ids].transpose(1, 2, 0)
        ab, ac = b - a, c - a
        det = ab[0] * ac[1] - ab[1] * ac[0]
        # The screen Y axis points down. Front faces have negative area.
        det[det >= -1e-10] = np.nan
        u = ((x - a[0]) * ac[1] - (y - a[1]) * ac[0]) / det
        v = ((y - a[1]) * ab[0] - (x - a[0]) * ab[1]) / det
        z = a[2] + u * ab[2] + v * ac[2]
        pixels = y * WIDTH + x
        inside = (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1.0000001)
        np.maximum.at(depth, pixels[inside], z[inside])
        visible = inside & (z == depth[pixels])
        weights = np.column_stack((1 - u[visible] - v[visible], u[visible], v[visible]))
        result[pixels[visible]] = np.einsum("ij,ijk->ik", weights, attributes[faces[ids[visible]]])
    return result.reshape(HEIGHT, WIDTH, -1)


def _shade(samples: np.ndarray, texture: Image.Image, roughness: float) -> np.ndarray:
    normals = samples[:, :3]
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    uv = samples[:, 3:]
    coords = [(1 - uv[:, 1]) * texture.height - 0.5, uv[:, 0] * texture.width - 0.5]
    color = np.column_stack([
        ndimage.map_coordinates(channel, coords, order=1, mode="nearest", output=np.float32)
        for channel in np.asarray(texture.convert("RGB")).transpose(2, 0, 1)
    ]) / 255
    linear = np.where(color <= 0.04045, color / 12.92, ((color + 0.055) / 1.055)**2.4)
    # Keep some of the lighting already in the photo. Add a diffuse key,
    # broad dielectric highlight and soft edge light in camera space.
    light = np.array([-0.52, 0.62, 0.59], dtype=np.float32)
    light /= np.linalg.norm(light)
    halfway = light + [0, 0, 1]
    halfway /= np.linalg.norm(halfway)
    diffuse = np.maximum(normals @ light, 0)
    nh = np.clip(normals @ halfway, 0, 1)
    alpha2 = max(roughness, 0.2)**4
    specular = alpha2 / (np.pi * (1 + nh**2 * (alpha2 - 1))**2)
    rim = (1 - np.clip(normals[:, 2], 0, 1))**3
    lit = linear * (0.66 + 0.45 * diffuse[:, None])
    lit += (0.012 * specular * diffuse + 0.04 * rim)[:, None]
    srgb = np.where(lit <= 0.0031308, 12.92 * lit, 1.055 * lit**(1 / 2.4) - 0.055)
    return np.clip(srgb * 255 + 0.5, 0, 255).astype(np.uint8)


def render(mesh: trimesh.Trimesh, yaw: float, fill: float) -> Image.Image:
    """Frame a product below the title area on a soft studio backdrop."""
    rotation = trimesh.transformations.euler_matrix(-0.095, np.radians(yaw), 0)[:3, :3]
    vertices = mesh.vertices @ rotation
    vertices -= (vertices.max(axis=0) + vertices.min(axis=0)) / 2
    span = np.ptp(vertices, axis=0)
    scale = min(WIDTH * fill / span[0], HEIGHT * 0.55 / span[1])
    vertices *= (scale, -scale, scale)
    vertices += (WIDTH * 0.5, HEIGHT * 0.51, 0)
    attributes = np.column_stack((mesh.vertex_normals @ rotation, mesh.visual.uv))
    values = _rasterize(vertices, mesh.faces, attributes)
    visible = np.any(values[:, :, :3], axis=2)
    if not visible.any():
        raise ValueError("No visible surface to render.")

    x = np.linspace(-1, 1, WIDTH, dtype=np.float32)
    y = np.arange(HEIGHT, dtype=np.float32)[:, None]
    floor = vertices[:, 1].max()
    glow = np.exp(-0.52 * x**2 - ((y - floor) / 750)**2)
    backdrop = [21, 30, 46] + glow[:, :, None] * [159, 166, 163]
    radius = max(0.12, span[0] * scale / WIDTH)
    shadow = np.exp(-((x - 0.04) / (radius * 0.7))**2 - ((y - floor) / 38)**2)
    contact = np.exp(-(x / (radius * 0.38))**2 - ((y - floor) / 9)**2)
    frame = (backdrop * (1 - 0.31 * shadow - 0.34 * contact)[:, :, None]).astype(np.uint8)
    material = mesh.visual.material
    frame[visible] = _shade(values[visible], material.baseColorTexture, material.roughnessFactor)
    return Image.fromarray(frame)


_VIEWS = [
    ("front.png", "face_image", 0, 0.92),
    ("right.png", "views_image", 26, 0.80),
    ("wide.png", "background_image", -22, 0.66),
]


def render_views(data: bytes) -> dict[str, bytes]:
    """Render the validated GLB in memory before publishing any files."""
    mesh = glbio.load_mesh(data)
    if mesh.visual.kind != "texture":
        raise ValueError("TiktokSys export requires Ultra photo textures.")
    views = {}
    for filename, _, angle, fill in _VIEWS:
        buffer = io.BytesIO()
        render(mesh, angle, fill).save(buffer, format="PNG")
        views[filename] = buffer.getvalue()
    return views


def save_views(views: dict[str, bytes], directory: Path) -> None:
    """Publish the complete pack together, leaving prior packs untouched."""
    directory = directory.absolute()
    if directory.exists():
        raise ValueError(f"Choose a new folder for TiktokSys assets: {directory}")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent, prefix=".seikei-") as td:
        pack = Path(td) / "pack"
        pack.mkdir()
        # TiktokSys main consumes --bg-dir. Its character adapter uses
        # explicit paths independent of the directory it is launched from.
        entry = {"id": "seikei", "name": directory.name}
        for filename, key, _, _ in _VIEWS:
            (pack / filename).write_bytes(views[filename])
            entry[key] = str(directory / filename)
        (pack / "characters.json").write_text(
            json.dumps({"characters": [entry]}, indent=2, ensure_ascii=False), encoding="utf-8")
        pack.rename(directory)
