"""Photographic, non-metallic materials for Seikei's orthographic views."""
from __future__ import annotations

from itertools import combinations

import networkx as nx
import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage


# Grid axes are row (down), column (right), depth (toward front).
# Each camera sees either the high (+1) or low (-1) end of its axis.
CAMERAS = {"front": (2, 1), "side": (1, 1), "back": (2, -1),
           "left": (1, -1), "top": (0, -1), "bottom": (0, 1)}


def align_view(name: str, image: Image.Image) -> Image.Image:
    """Orient image rows and columns along increasing grid coordinates."""
    if name in ("side", "back"):
        return image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if name == "bottom":
        return image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    return image


def _project(xyz: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """Coordinates in the aligned image, with the origin at top left."""
    u = xyz[:, 2 if axis == 1 else 0]
    row = xyz[:, 2] if axis == 0 else 1 - xyz[:, 1]
    return u, row


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    """Convert normalized sRGB samples to linear light."""
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055)**2.4)


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """Encode nonnegative linear-light samples before clipping and quantization."""
    return np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear**(1 / 2.4) - 0.055)


def _observations(mesh: trimesh.Trimesh, xyz: np.ndarray, name: str,
                  image: Image.Image) -> np.ndarray:
    """Sample shared surface points, avoiding the silhouette and hidden layers."""
    axis, sign = CAMERAS[name]
    u, row = _project(xyz, axis)
    # Camera coordinates use the reconstruction grid's down-facing Y axis.
    component = (1, 0, 2)[axis]
    direction = -sign if axis == 0 else sign
    depth = direction * xyz[:, component]
    x = np.rint(u * 127).astype(int)
    y = np.rint(row * 127).astype(int)
    nearest = np.full((128, 128), -np.inf)
    np.maximum.at(nearest, (y, x), depth)
    visible = depth >= ndimage.maximum_filter(nearest, size=3)[y, x] - 0.03
    visible &= direction * mesh.vertex_normals[:, component] > 0.4
    # Exclude a margin around holes and outside edges, where a small
    # registration error could compare two entirely different materials.
    mask = image.getchannel("A").resize((128, 128), Image.Resampling.BOX)
    visible &= ndimage.binary_erosion(np.asarray(mask) >= 250, iterations=3)[y, x]
    samples = np.zeros((len(x), 3), dtype=np.float32)
    coords = [row[visible] * (image.height - 1), u[visible] * (image.width - 1)]
    for channel in range(3):
        samples[visible, channel] = ndimage.map_coordinates(
            np.asarray(image.getchannel(channel)), coords, order=1, output=np.float32)
    return samples


def _relative_gain(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, int] | None:
    # Estimate exposure and white balance in linear light. Discard clipped
    # pixels, then require consistent ratios across a range of brightnesses.
    usable = ((a >= 8) & (b >= 8) & (a <= 247) & (b <= 247)).all(axis=1)
    if usable.sum() < 32:
        return None
    a, b = a[usable], b[usable]
    ratios = np.log(srgb_to_linear(a / 255)) - np.log(srgb_to_linear(b / 255))
    median = np.median(ratios, axis=0)
    if np.ptp(median) > np.log(1.8):
        return None
    inliers = (np.abs(ratios - median) < 0.22).all(axis=1)
    if inliers.sum() < max(32, len(a) * 0.6):
        return None
    for colors in (a, b):
        brightness = colors[inliers].mean(axis=1)
        if np.ptp(np.percentile(brightness, [5, 95])) < 10:
            return None
    return np.median(ratios[inliers], axis=0), int(inliers.sum())


def color_gains(mesh: trimesh.Trimesh, views: dict[str, Image.Image]) -> dict[str, list[float]]:
    """Fit one RGB gain per connected camera, with the front fixed at unity."""
    xyz = (mesh.vertices - mesh.bounds[0]) / mesh.extents
    samples = {name: _observations(mesh, xyz, name, image) for name, image in views.items()}
    # Keep the orientation of the measured ratio on each edge.
    graph = nx.DiGraph()
    graph.add_nodes_from(views)
    for a, b in combinations(views, 2):
        if CAMERAS[a][0] == CAMERAS[b][0]:
            continue
        result = _relative_gain(samples[a], samples[b])
        if result is not None:
            delta, count = result
            graph.add_edge(a, b, delta=delta, weight=np.sqrt(count))
    connected = nx.node_connected_component(graph.to_undirected(as_view=True), "front")
    names = [name for name in views if name != "front" and name in connected]
    if not names:
        return {}
    # log(gain_b) - log(gain_a) = log(color_a) - log(color_b).
    # Fit all overlaps jointly, including the two paths to the back.
    rows, targets = [], []
    for a, b, edge in graph.edges(data=True):
        if a in connected:
            row = np.array([int(name == b) - int(name == a) for name in names])
            rows.append(row * edge["weight"])
            targets.append(edge["delta"] * edge["weight"])
    solution = np.linalg.lstsq(rows, targets, rcond=None)[0]
    gains = np.exp(np.clip(solution, -np.log(3), np.log(3)))
    return {name: gain.tolist() for name, gain in zip(names, gains)}


def _balance(image: Image.Image, gain: list[float]) -> Image.Image:
    # Apply a pointwise LUT at native resolution so fine lines stay sharp.
    linear = np.array(gain)[:, None] * srgb_to_linear(np.arange(256) / 255)
    lut = np.rint(linear_to_srgb(linear) * 255).clip(0, 255).astype(int)
    return image.point(lut.ravel().tolist() + list(range(256)))


def _extend(image: Image.Image) -> np.ndarray:
    # Extend foreground into the masked area so filtering at the silhouette
    # never pulls background color into the surface.
    pixels = np.asarray(image)
    outside = pixels[:, :, 3] < 128
    nearest = ndimage.distance_transform_edt(outside, return_distances=False,
                                             return_indices=True)
    return pixels[tuple(nearest)][:, :, :3]


def _face_views(mesh: trimesh.Trimesh, views: dict[str, Image.Image]) -> np.ndarray:
    # Use the opposite photo as a fallback only when the camera facing
    # that surface is absent. Prefer a direct observation at equal angles.
    normals = mesh.face_normals[:, [1, 0, 2]] * [-1, 1, 1]
    cameras = {CAMERAS[name] for name in views}
    scores = []
    for name in views:
        axis, sign = CAMERAS[name]
        facing = normals[:, axis] * sign
        if (axis, -sign) not in cameras:
            facing = np.maximum(facing, -facing * 0.999)
        scores.append(facing)
    return np.argmax(scores, axis=0)


def photo_mesh(mesh: trimesh.Trimesh, views: dict[str, Image.Image],
               gains: dict[str, list[float]] | None = None) -> trimesh.Trimesh:
    """Project aligned source pixels independently of the geometry resolution."""
    gutter = 8
    images = list(views.values())
    # Limit atlas width to three sources, keeping native image resolution.
    rows = [images[i:i+3] for i in range(0, len(images), 3)]
    width = max(sum(i.width + 2 * gutter for i in row) for row in rows)
    heights = [max(i.height for i in row) + 2 * gutter for row in rows]
    atlas = Image.new("RGB", (width, sum(heights)))
    # UV seams need distinct indices, but retain identical positions and
    # smooth normals across them. Never interpolate across atlas islands.
    count = len(mesh.vertices)
    faces = mesh.faces + count * _face_views(mesh, views)[:, None]
    indices, inverse = np.unique(faces.ravel(), return_inverse=True)
    source = indices % count
    xyz = (mesh.vertices[source] - mesh.bounds[0]) / mesh.extents
    uv = np.empty((len(indices), 2))
    for view, (name, image) in enumerate(views.items()):
        if view % 3 == 0:
            offset = 0
        row_start = sum(heights[:view // 3])
        if gains and name in gains:
            image = _balance(image, gains[name])
        pixels = np.pad(_extend(image), ((gutter, gutter), (gutter, gutter), (0, 0)), mode="edge")
        atlas.paste(Image.fromarray(pixels), (offset, row_start))
        select = indices // count == view
        axis, _ = CAMERAS[name]
        u, row = _project(xyz[select], axis)
        uv[select, 0] = (offset + gutter + 0.5 + u * (image.width - 1)) / atlas.width
        uv[select, 1] = 1 - (row_start + gutter + 0.5 + row * (image.height - 1)) / atlas.height
        offset += pixels.shape[1]

    material = trimesh.visual.material.PBRMaterial(
        name="Seikei Photo", baseColorTexture=atlas, metallicFactor=0.0,
        roughnessFactor=0.52, alphaMode="OPAQUE")
    visual = trimesh.visual.texture.TextureVisuals(uv=uv, material=material)
    return trimesh.Trimesh(vertices=mesh.vertices[source], faces=inverse.reshape(-1, 3),
                           vertex_normals=mesh.vertex_normals[source],
                           visual=visual, process=False)
