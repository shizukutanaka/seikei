"""Photographic, non-metallic materials for Seikei's orthographic views."""
from __future__ import annotations

import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage


def _extend(image: Image.Image) -> np.ndarray:
    # Extend foreground into the masked area so filtering at the silhouette
    # never pulls background color into the surface.
    pixels = np.asarray(image)
    outside = pixels[:, :, 3] < 128
    nearest = ndimage.distance_transform_edt(outside, return_distances=False,
                                             return_indices=True)
    return pixels[tuple(nearest)][:, :, :3]


def photo_mesh(mesh: trimesh.Trimesh, front: Image.Image,
               side: Image.Image | None) -> trimesh.Trimesh:
    """Project source pixels independently of the geometry grid resolution."""
    images = [front] if side is None else [front, side]
    gutter = 8
    atlas = Image.new("RGB", (sum(i.width + 2 * gutter for i in images),
                              max(i.height for i in images) + 2 * gutter))
    # UV seams need distinct indices, but retain identical positions and
    # smooth normals across them. Never interpolate across atlas islands.
    count = len(mesh.vertices)
    faces = np.array(mesh.faces)
    if side is not None:
        normals = mesh.face_normals
        use_side = np.abs(normals[:, 0]) > np.abs(normals[:, 2])
        faces[use_side] += count
    indices, inverse = np.unique(faces.ravel(), return_inverse=True)
    source = indices % count
    xyz = (mesh.vertices[source] - mesh.bounds[0]) / mesh.extents
    uv = np.empty((len(indices), 2))
    offset = 0
    for view, image in enumerate(images):
        pixels = np.pad(_extend(image), ((gutter, gutter), (gutter, gutter), (0, 0)), mode="edge")
        atlas.paste(Image.fromarray(pixels), (offset, 0))
        select = indices // count == view
        u = xyz[select, 0] if view == 0 else 1 - xyz[select, 2]
        v = xyz[select, 1]
        uv[select, 0] = (offset + gutter + 0.5 + u * (image.width - 1)) / atlas.width
        uv[select, 1] = 1 - (gutter + 0.5 + (1 - v) * (image.height - 1)) / atlas.height
        offset += pixels.shape[1]

    material = trimesh.visual.material.PBRMaterial(
        name="Seikei Photo", baseColorTexture=atlas, metallicFactor=0.0,
        roughnessFactor=0.52, alphaMode="OPAQUE")
    visual = trimesh.visual.texture.TextureVisuals(uv=uv, material=material)
    return trimesh.Trimesh(vertices=mesh.vertices[source], faces=inverse.reshape(-1, 3),
                           vertex_normals=mesh.vertex_normals[source],
                           visual=visual, process=False)
