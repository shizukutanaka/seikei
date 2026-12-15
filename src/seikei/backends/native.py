"""Seikei's local silhouette, cross-section and color reconstruction."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageOps
from scipy import ndimage

from ..photo import photo_mesh
from .base import Backend, BackendUnavailable
from .surface import triangulate


@dataclass(frozen=True)
class ShapeOptions:
    mode: str = "rounded"
    depth: float = 1.0
    resolution: int = 96
    side: Path | None = None
    ultra: bool = False

    def validate(self) -> None:
        if self.mode not in ("rounded", "relief"):
            raise ValueError("Use rounded or relief mode.")
        if self.side is not None and self.mode != "rounded":
            raise ValueError("A side view requires rounded mode.")
        if not 0.1 <= self.depth <= 2.0:
            raise ValueError("Depth must be between 0.1 and 2.")
        if not 48 <= self.resolution <= 144:
            raise ValueError("Resolution must be between 48 and 144.")


def _trim_shadow(mask: np.ndarray, rgb: np.ndarray, background: np.ndarray) -> None:
    """Trim low-chroma ground shadows under strongly colored subjects."""
    if background.min() < 180 or np.ptp(background) > 20 or not mask.any():
        return
    rows = np.flatnonzero(mask.any(axis=1))
    floor = rows[0] + (rows[-1] - rows[0]) * 3 // 4
    # Limit this heuristic to subjects with a clear chromatic separation
    # from the backdrop. Desaturated products and explicit alpha bypass it.
    chroma = np.ptp(rgb, axis=2)
    body = mask[:floor]
    if np.count_nonzero(body & (chroma[:floor] > 60)) <= 0.9 * body.sum():
        return
    bottom = mask[floor:]
    brightness = rgb[floor:].max(axis=2)
    neutral = chroma[floor:] < np.clip((255 - brightness) * 0.55, 18, 70)
    # Look for a wide penumbra extending beyond the colored silhouette.
    # Keep enclosed highlights and dark details inside the object.
    span = mask.sum(axis=1).max()
    if (bottom & neutral & (brightness > 140)).sum(axis=1).max() < span * 0.2:
        return
    exterior = ndimage.binary_propagation(~bottom, mask=neutral | ~bottom)
    bottom[exterior] = False
    # Reflected color can leave detached fragments below the contact line.
    seed = np.zeros_like(bottom)
    seed[0] = bottom[0]
    bottom[:] = ndimage.binary_propagation(seed, mask=bottom)


def cutout(path: Path) -> Image.Image:
    """Prefer explicit transparency. Otherwise estimate a plain backdrop."""
    with Image.open(path) as source:
        source.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
        image = ImageOps.exif_transpose(source).convert("RGBA")
    if min(image.size) < 4:
        raise ValueError("Image is too small.")
    alpha = np.asarray(image.getchannel("A"))
    if alpha.min() < 128:
        mask = alpha >= 128
    else:
        rgb = np.asarray(image, dtype=np.int16)[:, :, :3]
        border = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
        background = np.median(border, axis=0).astype(np.int16)
        spread = np.max(np.abs(border - background), axis=1)
        if np.median(spread) > 32:
            raise ValueError("Use a plain background or a transparent PNG.")
        threshold = np.clip(3 * np.median(spread) + 12, 16, 60)
        difference = np.max(np.abs(rgb - background), axis=2)
        mask = difference > threshold
        # Bright reflections can resemble the backdrop. Keep an enclosed
        # opening only if its core closely matches the actual background.
        holes, _ = ndimage.label(ndimage.binary_fill_holes(mask) & ~mask)
        matches = np.bincount(holes.ravel(), weights=(difference <= threshold / 4).ravel())
        reflections = matches < 0.15 * np.bincount(holes.ravel())
        reflections[0] = False
        mask |= reflections[holes]
        _trim_shadow(mask, rgb, background)
        # Suppress isolated compression noise without filling intentional holes.
        labels, _ = ndimage.label(mask)
        counts = np.bincount(labels.ravel())
        mask &= counts[labels] >= max(3, mask.size // 5000)
    image.putalpha(Image.fromarray(mask.astype(np.uint8) * 255))
    bounds = image.getchannel("A").getbbox()
    if not bounds:
        raise ValueError("No visible subject. Check transparency and background contrast.")
    return image.crop(bounds)


def _distance(mask: np.ndarray) -> np.ndarray:
    return (ndimage.distance_transform_edt(mask) -
            ndimage.distance_transform_edt(~mask)).astype(np.float32)


def _rounded(mask: np.ndarray, coverage: np.ndarray) -> np.ndarray:
    # Each contiguous span has its own circular cross-section. A handle
    # or space between legs stays open instead of bridging across the row.
    x = np.arange(mask.shape[1], dtype=np.float32)
    # Adjacent pixels share the fractional coverage of a span endpoint.
    # Integrating both pixels avoids snapping the radius to half a grid unit.
    starts = mask & ~np.roll(mask, 1, axis=1)
    ends = mask & ~np.roll(mask, -1, axis=1)
    left = x + 0.5 - coverage - np.roll(coverage, 1, axis=1)
    right = x - 0.5 + coverage + np.roll(coverage, -1, axis=1)
    left = np.maximum.accumulate(np.where(starts, left, -1), axis=1)
    right = np.minimum.accumulate(np.where(ends, right, len(x))[:, ::-1], axis=1)[:, ::-1]
    # Extend the same circle one sample past the span for interpolation.
    left = np.where(np.roll(starts, -1, axis=1), np.roll(left, -1, axis=1), left)
    right = np.where(np.roll(ends, 1, axis=1), np.roll(right, 1, axis=1), right)
    center = (left + right) / 2
    radius = (right - left) / 2
    z = x - (len(x) - 1) / 2
    radial = np.hypot((x - center)[:, :, None], z)
    near = ndimage.binary_dilation(mask, structure=np.ones((1, 3)))
    return np.where(near[:, :, None], radius[:, :, None] - radial, -2)


def _relief(front: np.ndarray, mask: np.ndarray) -> np.ndarray:
    # A planar back and continuous base support the luminance detail.
    light = front[:, :, :3] @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    scale = max(mask.shape)
    height = scale * (0.035 + 0.12 * light / 255)
    z = np.arange(int(scale * 0.16) + 6, dtype=np.float32) - 2.5
    slab = np.minimum(z, height[:, :, None] - z)
    return np.minimum(_distance(mask)[:, :, None], slab)


def _project_colors(front: np.ndarray, mask: np.ndarray, points: np.ndarray) -> np.ndarray:
    # Extend the nearest foreground color over the antialiased outline.
    nearest = ndimage.distance_transform_edt(~mask, return_distances=False, return_indices=True)
    colors = front[tuple(nearest)][:, :, :3].astype(np.float32) / 255
    rgb = np.column_stack([
        ndimage.map_coordinates(channel, points[:, :2].T, order=1, mode="nearest")
        for channel in colors.transpose(2, 0, 1)
    ])
    # glTF COLOR_0 is linear RGB.
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def _confidence(field: np.ndarray, points: np.ndarray, axis: int) -> np.ndarray:
    """Weight a view by facing direction and visibility along its rays."""
    # The negative field gradient points out. Suppress grazing angles and
    # reject surfaces hidden behind a nearer layer (arXiv:2610.36098).
    slope = ndimage.map_coordinates(np.gradient(field, axis=axis), points.T, order=1)
    rays = np.moveaxis(field, axis, -1)
    inside = rays[:, :, ::-1] > 0
    nearest = rays.shape[-1] - 1 - np.argmax(inside, axis=2)
    nearest[~inside.any(axis=2)] = -1
    pixels = np.delete(points, axis, axis=1).round().astype(int)
    gap = nearest[tuple(pixels.T)] - points[:, axis]
    return np.maximum(-slope, 0)**2 * np.clip(2 - gap, 0, 1)


def reconstruct(image: Image.Image, options: ShapeOptions) -> trimesh.Trimesh:
    options.validate()
    side = cutout(options.side) if options.side else None
    mesh = build_surface(image, side, options)
    return photo_mesh(mesh, image, side) if options.ultra else mesh


def build_surface(image: Image.Image, side: Image.Image | None,
                  options: ShapeOptions) -> trimesh.Trimesh:
    """Keep geometry welded until repairs and profile scaling are complete."""
    # Orthographic views share a vertical scale. Fit the longest axis to
    # the budget and reserve an exterior layer around the whole solid.
    aspect = image.width / image.height
    side_aspect = side.width / side.height if side else aspect
    height = options.resolution / max(1.0, aspect, side_aspect)
    width, depth = round(aspect * height), round(side_aspect * height)
    height = round(height)
    if min(width, depth, height) < 3:
        raise ValueError("Subject too narrow for this resolution.")
    resized = image.resize((width, height), Image.Resampling.LANCZOS)
    front = np.pad(np.asarray(resized), ((2, 2), (2, 2), (0, 0)))
    mask = front[:, :, 3] >= 128
    if side:
        profile = side.resize((depth, height), Image.Resampling.LANCZOS)
        # Right view: its left edge faces the front (+Z).
        right = np.pad(np.asarray(profile)[:, ::-1], ((2, 2), (2, 2), (0, 0)))
        side_mask = right[:, :, 3] >= 128
        field = np.minimum(_distance(mask)[:, :, None], _distance(side_mask)[:, None, :])
    elif options.mode == "relief":
        field = _relief(front, mask)
    else:
        field = _rounded(mask, front[:, :, 3].astype(np.float32) / 255)
    # Limit the influence of distant samples where adjacent spans split
    # or merge. Keep the enclosing layer strictly outside.
    np.clip(field, -2, 2, out=field)
    ndimage.gaussian_filter(field, sigma=0.7, output=field)
    for axis in range(3):
        np.swapaxes(field, 0, axis)[[0, -1]] = -1
    points, faces = triangulate(field)
    # Grid (row, column, depth) to glTF (right, up, front).
    vertices = points[:, [1, 0, 2]] * [1, -1, options.depth]
    vertices -= (vertices.min(axis=0) + vertices.max(axis=0)) / 2
    vertices /= options.resolution
    if options.ultra:
        return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

    colors = _project_colors(front, mask, points)
    if side:
        side_colors = _project_colors(right, side_mask, points[:, [0, 2]])
        front_weight = _confidence(field, points, 2)
        side_weight = _confidence(field, points, 1)
        # Use the front projection as a fallback on unobserved surfaces.
        blend = side_weight / np.maximum(front_weight + side_weight, 0.02)
        colors += (side_colors - colors) * blend[:, None]
    return trimesh.Trimesh(vertices=vertices, faces=faces, vertex_colors=colors, process=False)


class NativeBackend(Backend):
    id = "seikei"

    def __init__(self, options: ShapeOptions = ShapeOptions()):
        self.options = options

    def generate(self, image_path: Path, work_dir: Path, *, seed: int = 0) -> Path:
        try:
            mesh = reconstruct(cutout(image_path), self.options)
        except (ValueError, OSError, Image.DecompressionBombError) as exc:
            raise BackendUnavailable(str(exc)) from None
        output = work_dir / "seikei-raw.glb"
        mesh.export(output)
        return output
