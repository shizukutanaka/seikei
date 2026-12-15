"""Indexed zero surface of a sampled solid. Positive values are inside."""
from __future__ import annotations

from itertools import permutations

import numpy as np
from scipy import ndimage


def _single_patch(code: int) -> bool:
    """Both signs must be edge-connected to share one dual vertex."""
    corners = (code >> np.arange(8) & 1).reshape(2, 2, 2).astype(bool)
    return ndimage.label(corners)[1] == 1 and ndimage.label(~corners)[1] == 1


_SINGLE_PATCH = np.array([_single_patch(code) for code in range(256)])


def _dual_surface(samples, cell_ids, steps):
    # Initialize each cell at the centroid of its edge crossings (cf.
    # Dual Contouring of Signed Distance Data, arXiv:2604.00157, eq. 3).
    # A cut edge contributes to four cells and defines their common quad.
    lookup = np.full(samples.size, -1, dtype=np.int32)
    lookup[cell_ids] = np.arange(len(cell_ids))
    inside = samples > 0
    crossings, quads = [], []
    for axis in range(3):
        low = np.moveaxis(inside, axis, 0)
        cuts = np.moveaxis(low[:-1] != low[1:], 0, axis)
        start = np.nonzero(cuts)
        origins = np.ravel_multi_index(start, samples.shape)
        a = samples.ravel()[origins]
        b = samples.ravel()[origins + steps[axis]]
        points = np.column_stack(start).astype(float)
        points[:, axis] += np.clip(a / (a - b), 0.01, 0.99)
        crossings.append(points)

        u, v = steps[(axis + 1) % 3], steps[(axis + 2) % 3]
        ring = lookup[origins[:, None] - [u + v, v, 0, u]]
        ring[a <= 0] = ring[a <= 0, ::-1]
        quads.append(ring)

    rings = np.concatenate(quads)
    owners = rings.ravel()
    counts = np.bincount(owners)
    vertices = np.column_stack([
        np.bincount(owners, weights=np.repeat(coord, 4)) / counts
        for coord in np.concatenate(crossings).T
    ])
    # Prefer the shorter diagonal to avoid long, thin triangles.
    a, b, c, d = vertices[rings].transpose(1, 0, 2)
    rotate = np.sum((a - c)**2, axis=1) > np.sum((b - d)**2, axis=1)
    rings[rotate] = rings[rotate][:, [1, 2, 3, 0]]
    return vertices, np.concatenate((rings[:, :3], rings[:, [0, 2, 3]]))


def _crossings(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find every cut edge once, including face and body diagonals.

    All cells use the same low-to-high diagonal. Thus even a saddle on
    a shared face has exactly the same triangulation from either side.
    """
    inside = samples > 0
    ids = np.arange(samples.size, dtype=np.int32).reshape(samples.shape)
    steps = np.array(ids.strides) // ids.itemsize
    vertices = []
    indices = np.full((8, samples.size), -1, dtype=np.int32)
    count = 0
    for code in range(1, 8):
        delta = np.array([code & 1, (code >> 1) & 1, code >> 2])
        low = tuple(slice(0, n - d) for n, d in zip(samples.shape, delta))
        high = tuple(slice(d, None) for d in delta)
        start = ids[low][inside[low] != inside[high]]
        end = start + delta @ steps
        a = samples.ravel()[start]
        b = samples.ravel()[end]
        # Keep distinct intersections apart even when a sample is exactly zero.
        t = np.clip(a / (a - b), 0.01, 0.99)
        origin = np.stack(np.unravel_index(start, samples.shape), axis=1)
        vertices.append(origin + t[:, None] * delta)
        indices[code, start] = np.arange(count, count + len(start))
        count += len(start)
    return np.concatenate(vertices), indices


def triangulate(samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Contour an enclosed field, using one vertex per simple boundary cell."""
    samples = np.ascontiguousarray(samples, dtype=np.float32)
    steps = np.array(samples.strides) // samples.itemsize
    coords = np.arange(8)[:, None] >> np.arange(3) & 1
    offsets = coords @ steps
    # Classify the cells once, then work only on boundary cells.
    inside = samples > 0
    if any(np.swapaxes(inside, 0, axis)[[0, -1]].any() for axis in range(3)):
        raise ValueError("The solid must be surrounded by exterior samples.")
    codes = np.zeros(np.array(samples.shape) - 1, dtype=np.uint8)
    for corner, delta in enumerate(coords):
        region = tuple(slice(d, d + n) for d, n in zip(delta, codes.shape))
        codes |= inside[region].astype(np.uint8) << corner
    active = np.nonzero((codes != 0) & (codes != 255))
    if not len(active[0]):
        raise ValueError("No surface found. Use a larger subject or a higher resolution.")
    if len(active[0]) > 250_000:
        raise ValueError("Too many fine edges. Lower the resolution or simplify the background.")
    cell_ids = np.ravel_multi_index(active, samples.shape)
    masks = codes[active]
    if _SINGLE_PATCH[masks].all():
        return _dual_surface(samples, cell_ids, steps)

    # Multiple surface sheets could pinch at a shared dual vertex. Switch
    # the entire grid to tetrahedra to avoid cracks at method boundaries.
    vertices, indices = _crossings(samples)
    faces = []
    for first, second, _ in permutations((1, 2, 4)):
        corners = np.array([0, first, first + second, 7])
        signs = (masks[:, None] >> corners) & 1
        cases = signs @ np.array([1, 2, 4, 8])
        for case in range(1, 15):
            origins = cell_ids[cases == case]
            if not len(origins):
                continue
            solid = (case >> np.arange(4) & 1).astype(bool)
            inner, outer = corners[solid], corners[~solid]
            # One isolated corner gives a triangle. Two against two give
            # a quadrilateral, ordered around the four crossing edges.
            edges = [(i, j) for i in inner for j in outer]
            if len(edges) == 4:
                edges[2], edges[3] = edges[3], edges[2]
            mid = np.array([coords[i] + coords[j] for i, j in edges])
            normal = np.cross(mid[1] - mid[0], mid[2] - mid[0])
            if normal @ (coords[outer[0]] - coords[inner[0]]) < 0:
                edges.reverse()
            polygon = np.stack([
                indices[abs(i - j), origins + offsets[min(i, j)]] for i, j in edges
            ], axis=1)
            faces.append(polygon[:, :3])
            if len(edges) == 4:
                faces.append(polygon[:, [0, 2, 3]])
    return vertices, np.concatenate(faces)
