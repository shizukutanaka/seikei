"""Revolve an upright, single-span silhouette around its vertical axis."""
from __future__ import annotations

import heapq

import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage

from ..errors import LatheInputError


def _margin_colors(pixels: np.ndarray, left: np.ndarray, right: np.ndarray,
                   strips: np.ndarray) -> np.ndarray:
    """Skip the background fringe and suppress one-sided print on the rear."""
    rows = np.arange(len(left))[:, None, None]
    # Sample just inside each rim, in the outer 3.5% of a typical row.
    inset = np.minimum(strips // 2, np.maximum(3, strips // 4))
    offsets = np.rint(np.linspace(inset, strips, 11, axis=1)).astype(int)
    endpoints = np.stack((left, right), axis=1)[:, :, None]
    columns = endpoints + np.stack((offsets, -offsets), axis=1)
    # A few transparent samples can remain inside an accepted silhouette.
    # Fall back to the visible endpoint on the same side of the ring.
    columns = np.where(pixels[rows, columns, 3] >= 128, columns, endpoints)
    colors = np.median(pixels[rows, columns, :3], axis=2)

    # A letter touching one edge can otherwise become a stripe all the way
    # around the bottle. Restore narrow bands where both edges change alike.
    radius = max(1, len(left) // 50)
    base = ndimage.median_filter(colors, size=(2 * radius + 1, 1, 1), mode="nearest")
    a, b = (colors - base).transpose(1, 0, 2)
    shared = np.where(a * b > 0, np.sign(a) * np.minimum(abs(a), abs(b)), 0)
    return base + shared[:, None, :]


def _scanlines(image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """Locate the single visible span required for each ring."""
    mask = np.asarray(image.getchannel("A")) >= 128
    left = mask.argmax(axis=1)
    right = image.width - 1 - mask[:, ::-1].argmax(axis=1)
    widths = right - left + 1
    if image.height < 4 or widths.max() < 4:
        raise ValueError("Lathe requires one continuous upright silhouette.")
    gaps = ~mask.any(axis=1) | (widths - mask.sum(axis=1) > np.maximum(2, widths * 0.03))
    if gaps.any():
        raise LatheInputError(int(gaps.argmax()), image.height)
    return left, widths


def _strip_widths(widths: np.ndarray) -> np.ndarray:
    return np.minimum(widths // 8, np.maximum(6, widths // 28))


def _blend_edges(line: np.ndarray, colors: np.ndarray, strip: int) -> None:
    """Limit the color correction to the grazing angles at each side."""
    if strip:
        weight = np.clip(2 * np.arange(strip) / strip - 1, 0, 1)[:, None]
        for side, color in zip((line, line[::-1]), colors):
            margin = side[:strip, :3]
            margin[:] = np.rint(color + weight * (margin - color))


def _rear_photo(back: Image.Image, widths: np.ndarray, edges: np.ndarray) -> Image.Image:
    """Fit rear scanlines to the front silhouette at the rear photo's resolution."""
    try:
        left, spans = _scanlines(back)
    except LatheInputError as exc:
        raise ValueError(f"Gap in the back photo at {exc.percent}%. "
                         "Check the cutout or remove the back photo.") from exc
    width = int(spans.max())
    rear = np.zeros((back.height, width, 4), dtype=np.uint8)
    rows = np.rint(np.linspace(0, len(widths) - 1, back.height)).astype(int)
    targets = np.maximum(1, np.rint(widths[rows] * width / widths.max()).astype(int))
    strips = _strip_widths(targets)
    for y, span in enumerate(targets):
        start = (width - span) // 2
        line = rear[y, start:start + span]
        source = back.crop((left[y], y, left[y] + spans[y], y + 1))
        if spans[y] != span:
            source = source.resize((span, 1), Image.Resampling.LANCZOS)
        line[:] = np.asarray(source)[0]
        _blend_edges(line, edges[rows[y]], strips[y])
    return Image.fromarray(rear)


def lathe_views(image: Image.Image, back: Image.Image | None = None) -> dict[str, Image.Image]:
    """Center each scanline and anchor both sides to the front rim colors."""
    image = image.convert("RGBA")
    pixels = np.asarray(image)
    left, widths = _scanlines(image)
    right = left + widths - 1

    width = int(widths.max())
    front = np.zeros((image.height, width, 4), dtype=np.uint8)
    strips = _strip_widths(widths)
    edges = _margin_colors(pixels, left, right, strips)
    for y, span in enumerate(widths):
        start = (width - span) // 2
        line = front[y, start:start + span]
        line[:] = pixels[y, left[y]:right[y] + 1]
        _blend_edges(line, edges[y], strips[y])

    if back is not None:
        return {"front": Image.fromarray(front), "back": _rear_photo(back, widths, edges)}

    # Projection spans the whole bottle width. Rescale the rear gradient
    # to each ring so even a narrow neck reaches both measured edge colors.
    rear = np.empty((image.height, 64, 4), dtype=np.uint8)
    x = np.linspace(-0.5, 0.5, rear.shape[1]) * width
    t = np.clip(0.5 + x / widths[:, None], 0, 1)
    blend = (t * t * (3 - 2 * t))[:, :, None]
    rear[:, :, :3] = np.rint(edges[:, :1] + blend * (edges[:, 1:] - edges[:, :1]))
    rear[:, :, 3] = 255
    return {"front": Image.fromarray(front), "back": Image.fromarray(rear)}


def _profile(image: Image.Image, resolution: int, ultra: bool) -> tuple[np.ndarray, np.ndarray]:
    """Keep changes in radius while collapsing straight sections into bands."""
    mask = np.asarray(image.getchannel("A")) >= 128
    radii = (image.width - mask.argmax(axis=1) - mask[:, ::-1].argmax(axis=1)) / 2
    # Inspect every scanline so narrow lips survive even at low resolutions.
    # A priority queue reserves the ring budget for the largest deviations.
    tolerance = max(0.55, max(image.size) / (8 * resolution))
    keep = np.zeros(image.height, dtype=bool)
    keep[[0, 1, -2, -1, np.argmax(radii)]] = True
    # Vertex colors need regular samples even where the geometry is flat.
    if not ultra:
        keep[::max(1, image.height // resolution)] = True
    pending = []

    def measure(a: int, b: int) -> None:
        if b <= a + 1:
            return
        line = np.linspace(radii[a], radii[b], b - a + 1)
        error = np.abs(radii[a:b+1] - line)
        peak = int(error.argmax())
        if error[peak] > tolerance:
            heapq.heappush(pending, (-error[peak], a, a + peak, b))

    anchors = np.flatnonzero(keep)
    for a, b in zip(anchors, anchors[1:]):
        measure(a, b)
    for _ in range(4 * resolution - len(anchors)):
        if not pending:
            break
        _, a, mid, b = heapq.heappop(pending)
        keep[mid] = True
        measure(a, mid)
        measure(mid, b)
    # Inset flat cap rings keep the side normals off the cap centers.
    radius = np.r_[0.98 * radii[0], radii[keep], 0.98 * radii[-1]]
    y = np.r_[0, np.flatnonzero(keep) + 0.5, image.height]
    return radius, image.height / 2 - y


def revolve(image: Image.Image, resolution: int, depth: float, ultra: bool) -> trimesh.Trimesh:
    """Stitch adjacent elliptical rings and close each end with a triangle fan."""
    radius, height = _profile(image, resolution, ultra)
    segments = 4 * ((resolution + 1) // 2)
    angle = np.arange(segments) * (2 * np.pi / segments)
    x = radius[:, None] * np.sin(angle)
    z = radius[:, None] * np.cos(angle) * depth
    y = np.broadcast_to(height[:, None], x.shape)
    rings = np.arange(x.size).reshape(x.shape)
    vertices = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    vertices = np.vstack((vertices, [0, height[0], 0], [0, height[-1], 0]))
    vertices /= max(image.size)

    following = np.roll(rings, -1, axis=1)
    upper, lower = rings[:-1].ravel(), rings[1:].ravel()
    next_upper, next_lower = following[:-1].ravel(), following[1:].ravel()
    top = np.full(segments, x.size)
    faces = np.vstack((
        np.column_stack((upper, lower, next_upper)),
        np.column_stack((next_upper, lower, next_lower)),
        np.column_stack((top, rings[0], following[0])),
        np.column_stack((top + 1, following[-1], rings[-1])),
    ))
    return trimesh.Trimesh(vertices, faces, process=False)
