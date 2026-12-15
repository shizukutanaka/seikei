"""Seikei's local silhouette, cross-section and color reconstruction."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageOps
from scipy import ndimage

from ..photo import CAMERAS, align_view, color_gains, photo_mesh, srgb_to_linear
from .base import Backend, BackendUnavailable
from .lathe import lathe_views, revolve
from .surface import triangulate


@dataclass(frozen=True)
class ShapeOptions:
    mode: str = "rounded"
    depth: float = 1.0
    resolution: int = 96
    side: Path | None = None
    ultra: bool = False
    back: Path | None = None
    left: Path | None = None
    top: Path | None = None
    bottom: Path | None = None
    match_colors: bool = False

    def extra_paths(self) -> dict[str, Path]:
        paths = {}
        for name in ("side", "back", "left", "top", "bottom"):
            path = getattr(self, name)
            if path is not None:
                paths[name] = Path(path)
        return paths

    def views(self, front: Image.Image) -> dict[str, Image.Image]:
        self.validate()
        if self.mode == "lathe":
            back = None
            if self.back is not None:
                back = align_view("back", cutout(self.back, mode="lathe"))
            return lathe_views(front, back)
        images = {"front": front}
        for name, path in self.extra_paths().items():
            images[name] = align_view(name, cutout(path))
        return images

    def front(self, path: Path) -> Image.Image:
        """Lathe photos share the same segmentation cues on both sides."""
        mode = None if self.mode == "rounded" and self.extra_paths() else self.mode
        return cutout(path, mode=mode)

    def validate(self) -> None:
        if self.mode not in ("rounded", "lathe", "relief"):
            raise ValueError("Use rounded, lathe or relief mode.")
        extra = self.extra_paths()
        if self.mode == "lathe" and extra.keys() == {"back"}:
            if not self.ultra:
                raise ValueError("A back photo in lathe mode requires --ultra. Or use --mode rounded.")
        elif extra and self.mode != "rounded":
            raise ValueError("Additional views require rounded mode.")
        if self.match_colors and not self.ultra:
            raise ValueError("Color matching requires Ultra photo textures.")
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


def _trim_bottle_shadow(mask: np.ndarray, difference: np.ndarray, rows: np.ndarray,
                        widths: np.ndarray) -> None:
    """Remove a pale flare below a straight, high-contrast body."""
    bottom = rows[-1] + 1
    start = rows[len(rows) * 9 // 10]
    body = widths[rows[len(rows) * 7 // 10:len(rows) * 9 // 10]]
    if not body.size or widths[start:bottom].max() <= body.max() * 1.04:
        return
    foot = mask[start:bottom]
    solid = foot & (difference[start:bottom] > 125)
    left = solid.argmax(axis=1)
    right = mask.shape[1] - solid[:, ::-1].argmax(axis=1)
    spans = np.where(solid.any(axis=1), right - left, 0)
    # A solid pedestal also flares, but its edges have strong contrast.
    if spans[0] < body.max() * 0.9 or spans.max() > body.max() * 1.02:
        return
    x = np.arange(mask.shape[1])
    foot &= (x >= left[:, None]) & (x < (left + spans)[:, None])


def _restore_label(mask: np.ndarray, difference: np.ndarray, threshold: float,
                   aligned: np.ndarray, width: int) -> None:
    """Recover textured paper and narrow glare, keeping broad uniform holes."""
    holes, _ = ndimage.label(ndimage.binary_fill_holes(mask) & ~mask)
    counts = np.bincount(holes.ravel())
    matches = np.bincount(holes.ravel(), weights=(difference <= threshold / 4).ravel())
    thin = np.ones(len(counts), dtype=bool)
    core = ndimage.distance_transform_cdt(holes != 0) > max(1, width * 0.015)
    thin[holes[core]] = False
    surface = thin | (matches < counts * 0.8)
    surface[0] = False
    mask |= surface[holes] & aligned[:, None]
    # JPEG ringing at the cap can split a row into a few tiny runs.
    kernel = np.ones((1, 1 + max(2, int(width * 0.02))))
    closed = ndimage.binary_closing(mask, structure=kernel)
    mask |= closed & aligned[:, None]


def _photo_openings(mask: np.ndarray, difference: np.ndarray, threshold: float,
                    mode: str) -> None:
    """Use a straight bottle's axis to distinguish paper and glare from a handle."""
    rows = mask.any(axis=1)
    if not rows.any():
        return
    left = mask.argmax(axis=1)
    right = mask.shape[1] - mask[:, ::-1].argmax(axis=1)
    widths = np.where(rows, right - left, 0)
    width = widths.max()
    center = (left + right) / 2
    axis = np.median(center[rows])
    shift = center - axis
    if mode == "lathe":
        _trim_bottle_shadow(mask, difference, np.flatnonzero(rows), widths)
        _restore_label(mask, difference, threshold, np.abs(shift) <= width * 0.035, width)

    # A shaded opening can be darker than the background. Require a
    # sustained axis shift and an enclosed patch on the protruding side.
    displaced = rows & (np.abs(shift) > width * 0.06)
    if displaced.sum() < max(3, rows.sum() * 0.03):
        return
    dark = mask & (difference > max(45, threshold))
    outline = ndimage.binary_fill_holes(dark)
    patches, count = ndimage.label(outline & ~dark)
    outside = (np.arange(mask.shape[1]) - axis) * np.sign(shift[displaced, None]) > width * 0.15
    candidates = np.bincount(patches[displaced][outside], minlength=count + 1)
    counts = np.bincount(patches.ravel())
    openings = (candidates > counts * 0.7) & (counts > width * rows.sum() * 0.003)
    openings[0] = False
    if openings.any():
        # The same shaded background can also touch the outside of the cap.
        mask &= outline & ~openings[patches]


def cutout(path: Path, *, mode: str | None = None) -> Image.Image:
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
        if mode in ("lathe", "rounded") and background.min() >= 220 and np.ptp(background) <= 20:
            _photo_openings(mask, difference, threshold, mode)
    image.putalpha(Image.fromarray(mask.astype(np.uint8) * 255))
    bounds = image.getchannel("A").getbbox()
    if not bounds:
        raise ValueError("No visible subject. Check transparency and background contrast.")
    return image.crop(bounds)


def _distance(mask: np.ndarray) -> np.ndarray:
    return (ndimage.distance_transform_edt(mask) -
            ndimage.distance_transform_edt(~mask)).astype(np.float32)


def _silhouette(image: Image.Image, size: tuple[int, int]) -> np.ndarray:
    """Average subcell distances before intersecting the camera projections."""
    width, height = size
    scale = 6
    alpha = image.getchannel("A").resize((width * scale, height * scale), Image.Resampling.LANCZOS)
    samples = _distance(np.pad(np.asarray(alpha) >= 128, 2 * scale))
    cells = samples.reshape(height + 4, scale, width + 4, scale)
    return cells.mean(axis=(1, 3)) / scale


def _visual_hull(views: dict[str, Image.Image], sizes: list[tuple[int, int]]) -> np.ndarray:
    """Intersect orthographic silhouettes in a shared (row, x, z) grid."""
    field = _silhouette(views["front"], sizes[2])[:, :, None]
    for name, view in views.items():
        if name == "front":
            continue
        axis, _ = CAMERAS[name]
        plane = _silhouette(view, sizes[axis])
        if axis == 0:
            plane = plane.T
        field = np.minimum(field, np.expand_dims(plane, axis))
    return field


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


def _smooth_rounded(field: np.ndarray) -> np.ndarray:
    """Reduce smoothing if it severs a handle through the central plane."""
    def openings(volume: np.ndarray) -> np.ndarray:
        solid = volume[:, :, volume.shape[2] // 2] > 0
        return ndimage.binary_fill_holes(solid) & ~solid

    labels, count = ndimage.label(openings(field))
    smooth = ndimage.gaussian_filter(field, sigma=0.7)
    if count:
        # An isolated sample can be glare. Let normal smoothing remove it.
        area = np.bincount(labels.ravel())
        surviving = np.bincount(labels[openings(smooth)], minlength=count + 1)
        if ((area[1:] > 1) & (surviving[1:] == 0)).any():
            return ndimage.gaussian_filter(field, sigma=0.45)
    return smooth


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
    return srgb_to_linear(rgb)


def _confidence(field: np.ndarray, points: np.ndarray, axis: int, sign: int) -> np.ndarray:
    """Weight a view by facing direction and visibility along its rays."""
    # The negative field gradient points out. Suppress grazing angles and
    # reject surfaces hidden behind a nearer layer (arXiv:2610.36098).
    slope = ndimage.map_coordinates(np.gradient(field, axis=axis), points.T, order=1)
    rays = np.moveaxis(field, axis, -1)
    inside = (rays[:, :, ::-1] if sign == 1 else rays) > 0
    nearest = np.argmax(inside, axis=2)
    nearest[~inside.any(axis=2)] = rays.shape[-1]
    pixels = np.delete(points, axis, axis=1).round().astype(int)
    distance = rays.shape[-1] - 1 - points[:, axis] if sign == 1 else points[:, axis]
    gap = distance - nearest[tuple(pixels.T)]
    return np.maximum(-sign * slope, 0)**2 * np.clip(2 - gap, 0, 1)


def reconstruct(image: Image.Image, options: ShapeOptions) -> trimesh.Trimesh:
    views = options.views(image)
    mesh = build_surface(views, options)
    if not options.ultra:
        return mesh
    gains = color_gains(mesh, views) if options.match_colors else None
    return photo_mesh(mesh, views, gains)


def _vertex_colors(photos: dict[str, np.ndarray], field: np.ndarray,
                   points: np.ndarray) -> np.ndarray:
    front = photos["front"]
    colors = _project_colors(front, front[:, :, 3] >= 128, points)
    if len(photos) == 1:
        return colors
    weights = _confidence(field, points, *CAMERAS["front"])
    mixed = colors * weights[:, None]
    for name, photo in photos.items():
        if name == "front":
            continue
        axis, sign = CAMERAS[name]
        axes = ((2, 1), (0, 2), (0, 1))[axis]
        rgb = _project_colors(photo, photo[:, :, 3] >= 128, points[:, axes])
        weight = _confidence(field, points, axis, sign)
        weights += weight
        mixed += rgb * weight[:, None]
    # Smoothly revert to the front where no camera saw the surface.
    fallback = np.maximum(0.02 - weights, 0)
    return (mixed + colors * fallback[:, None]) / np.maximum(weights[:, None], 0.02)


def build_surface(views: dict[str, Image.Image], options: ShapeOptions) -> trimesh.Trimesh:
    """Keep geometry welded until repairs and profile scaling are complete."""
    if options.mode == "lathe":
        mesh = revolve(views["front"], options.resolution, options.depth, options.ultra)
        if not options.ultra:
            xyz = (mesh.vertices - mesh.bounds[0]) / mesh.extents
            colors = np.empty((len(xyz), 3))
            for name, image in views.items():
                select = mesh.vertices[:, 2] >= 0 if name == "front" else mesh.vertices[:, 2] < 0
                points = np.column_stack(((1 - xyz[select, 1]) * (image.height - 1),
                                          xyz[select, 0] * (image.width - 1)))
                photo = np.asarray(image)
                colors[select] = _project_colors(photo, photo[:, :, 3] >= 128, points)
            mesh.visual.vertex_colors = colors
        return mesh
    # Orthographic views share a vertical scale. Fit the longest axis to
    # the budget and reserve an exterior layer around the whole solid.
    image = views["front"]
    aspect = image.width / image.height
    side = views.get("side") or views.get("left")
    overhead = views.get("top") or views.get("bottom")
    side_aspect = aspect
    if side:
        side_aspect = side.width / side.height
    elif overhead:
        side_aspect = aspect * overhead.height / overhead.width
    scale = options.resolution / max(1.0, aspect, side_aspect)
    width, height, depth = round(aspect * scale), round(scale), round(side_aspect * scale)
    if min(width, depth, height) < 3:
        raise ValueError("Subject too narrow for this resolution.")
    sizes = [(width, depth), (depth, height), (width, height)]
    photos = {}
    if not options.ultra or not (side or overhead):
        for name, view in views.items():
            axis, _ = CAMERAS[name]
            resized = view.resize(sizes[axis], Image.Resampling.LANCZOS)
            photos[name] = np.pad(np.asarray(resized), ((2, 2), (2, 2), (0, 0)))
    if side or overhead:
        field = _visual_hull(views, sizes)
    else:
        front = photos["front"]
        if "back" in photos:
            front[:, :, 3] = np.minimum(front[:, :, 3], photos["back"][:, :, 3])
        mask = front[:, :, 3] >= 128
        if options.mode == "relief":
            field = _relief(front, mask)
        else:
            field = _rounded(mask, front[:, :, 3].astype(np.float32) / 255)
    if not (field > 0).any():
        raise ValueError("No overlapping solid. Check the silhouettes and resolution.")
    # Limit the influence of distant samples where adjacent spans split
    # or merge. Keep the enclosing layer strictly outside.
    np.clip(field, -2, 2, out=field)
    if options.mode == "rounded" and not (side or overhead):
        field = _smooth_rounded(field)
    else:
        ndimage.gaussian_filter(field, sigma=0.7, output=field)
    for axis in range(3):
        np.swapaxes(field, 0, axis)[[0, -1]] = -1
    points, faces = triangulate(field)
    # Grid (row, column, depth) to glTF (right, up, front).
    vertices = points[:, [1, 0, 2]] * [1, -1, options.depth]
    if side or overhead:
        # Undo independent rounding of the three grid dimensions.
        vertices *= scale * np.array([aspect, 1, side_aspect]) / [width, height, depth]
    vertices -= (vertices.min(axis=0) + vertices.max(axis=0)) / 2
    vertices /= options.resolution
    if options.ultra:
        return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

    colors = _vertex_colors(photos, field, points)
    return trimesh.Trimesh(vertices=vertices, faces=faces, vertex_colors=colors, process=False)


class NativeBackend(Backend):
    id = "seikei"

    def __init__(self, options: ShapeOptions = ShapeOptions()):
        self.options = options

    def generate(self, image_path: Path, work_dir: Path, *, seed: int = 0) -> Path:
        try:
            mesh = reconstruct(self.options.front(image_path), self.options)
        except (ValueError, OSError, Image.DecompressionBombError) as exc:
            raise BackendUnavailable(str(exc)) from None
        output = work_dir / "seikei-raw.glb"
        mesh.export(output)
        return output
