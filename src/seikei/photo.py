"""Photographic, non-metallic materials for Seikei's orthographic views."""
from __future__ import annotations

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


def photo_mesh(mesh: trimesh.Trimesh, views: dict[str, Image.Image]) -> trimesh.Trimesh:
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
        pixels = np.pad(_extend(image), ((gutter, gutter), (gutter, gutter), (0, 0)), mode="edge")
        atlas.paste(Image.fromarray(pixels), (offset, row_start))
        select = indices // count == view
        axis, _ = CAMERAS[name]
        u = xyz[select, 2 if axis == 1 else 0]
        row = xyz[select, 2] if axis == 0 else 1 - xyz[select, 1]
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
