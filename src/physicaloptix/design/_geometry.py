"""Boundary lengths and separations of pupil outlines in meters."""

import math
from functools import lru_cache

import numpy as np
from optixstuff import Outline

# The maximum sagitta of a chord is r * (1 - cos(pi / 4096)).
_CHORDS_PER_TURN = 4096
_BLOCK = 256  # Bound both the edge-pair table and segment-pair temporaries.


def _edges(outline):
    """Keep the true length and a polyline for each directed boundary edge.

    Args:
        outline: Closed loops in meters.

    Yields:
        Edge length and ordered points in meters, including both endpoints.
    """
    vertices_m = outline.vertices.values
    first = 0
    for size in outline.loop_sizes:
        for index in range(first, first + size):
            start_m = vertices_m[index]
            end_m = vertices_m[first + (index - first + 1) % size]
            direction = outline.kinds[index]
            if direction:
                center_m = outline.centers.values[index]
                x0_m, y0_m = start_m - center_m
                x1_m, y1_m = end_m - center_m
                start_rad = math.atan2(y0_m, x0_m)
                sweep_rad = math.tau
                if size > 1:
                    end_rad = math.atan2(y1_m, x1_m)
                    sweep_rad = (direction * (end_rad - start_rad)) % math.tau
                radius_m = math.hypot(x0_m, y0_m)
                length_m = radius_m * sweep_rad
                count = max(1, math.ceil(_CHORDS_PER_TURN * sweep_rad / math.tau))
                angles_rad = start_rad + direction * np.linspace(
                    0.0, sweep_rad, count + 1
                )
                unit = np.column_stack((np.cos(angles_rad), np.sin(angles_rad)))
                points_m = center_m + radius_m * unit
                points_m[0], points_m[-1] = start_m, end_m
            else:
                length_m = math.dist(start_m, end_m)
                points_m = np.array([start_m, end_m], dtype=np.float64)
            yield length_m, points_m
        first += size


def _endpoint_distances_m(a_m, b_m, c_m, d_m):
    """Project both ends of CD onto the closed segment AB.

    Args:
        a_m: First endpoints of AB in meters, shape (n, 2).
        b_m: Last endpoints of AB in meters.
        c_m: First endpoints of CD in meters.
        d_m: Last endpoints of CD in meters.

    Returns:
        Smaller endpoint distance in meters and whether CD crosses the
        supporting line of AB, one value per pair.
    """
    dx_m, dy_m = (b_m - a_m).T
    length_m2 = dx_m * dx_m + dy_m * dy_m
    sides = []
    distances_m = []
    for point_m in (c_m, d_m):
        x_m, y_m = (point_m - a_m).T
        dot_m2 = x_m * dx_m + y_m * dy_m
        t = np.clip(dot_m2 / length_m2, 0.0, 1.0)
        distances_m.append(np.hypot(x_m - t * dx_m, y_m - t * dy_m))
        sides.append(x_m * dy_m - y_m * dx_m)
    crosses = (sides[0] < 0) != (sides[1] < 0)
    return np.minimum(*distances_m), crosses


def _segment_blocks(paths_m):
    """Split long arcs into work blocks without changing their edge identities.

    Args:
        paths_m: One polyline per edge in the current group.

    Yields:
        Local edge indices, endpoints and bounding boxes of each segment block.
    """
    owner = np.repeat(np.arange(len(paths_m)), [len(p) - 1 for p in paths_m])
    starts = np.concatenate([p[:-1] for p in paths_m])
    ends = np.concatenate([p[1:] for p in paths_m])
    for start in range(0, owner.size, _BLOCK):
        part = slice(start, start + _BLOCK)
        a, b = starts[part], ends[part]
        yield owner[part], a, b, np.minimum(a, b).T, np.maximum(a, b).T


def _separation_m(left, right, limit_m, tolerance_m):
    """Minimize over whole edge pairs before excluding pairs that touch.

    Args:
        left: Segment blocks for the first group of edges.
        right: Segment blocks for the second group of edges.
        limit_m: Smallest known feature in meters.
        tolerance_m: Rounding distance for contact in meters.

    Returns:
        Smallest positive edge separation below the limit, or the limit.
    """
    distances = np.full((_BLOCK, _BLOCK), limit_m, dtype=np.float64)
    for first, a, b, lo, hi in left:
        for second, c, d, low, high in right:
            if left is right and first[0] >= second[-1]:
                continue
            # A previously tested chord can only reduce the search radius.
            radius = distances[first[:, None], second]
            near = (
                (lo[0, :, None] - high[0] < radius)
                & (lo[1, :, None] - high[1] < radius)
                & (low[0] - hi[0, :, None] < radius)
                & (low[1] - hi[1, :, None] < radius)
            )
            if left is right:
                near &= first[:, None] < second
            i, j = np.nonzero(near)
            if not i.size:
                continue
            # Disjoint segments attain their minimum at an endpoint.
            # Interior crossings have zero distance even for long segments.
            ab, crosses_ab = _endpoint_distances_m(a[i], b[i], c[j], d[j])
            cd, crosses_cd = _endpoint_distances_m(c[j], d[j], a[i], b[i])
            gap = np.where(crosses_ab & crosses_cd, 0.0, np.minimum(ab, cd))
            np.minimum.at(distances, (first[i], second[j]), gap)
    return float(np.min(distances, where=distances > tolerance_m, initial=limit_m))


@lru_cache(maxsize=32)
def outline_scales_m(outline: Outline) -> tuple[float, float]:
    """Measure the shortest edge and smallest feature of an immutable outline.

    A feature can be an edge or the gap between two disjoint edges on any
    loops. Shared vertices, abutting sides and crossings count as contact.
    Cache only the two scales across the sampling plans of a prescription.

    Args:
        outline: Directed pupil boundary loops in meters.

    Returns:
        Shortest true edge length and minimum feature width in meters.
    """
    lengths, paths = zip(*_edges(outline), strict=True)
    shortest_m = min(lengths)
    scale_m = shortest_m
    # Independent constructions of shared vertices and projections can
    # differ by a few roundings at the scale of the pupil coordinates.
    extent_m = max(float(np.max(abs(path))) for path in paths)
    tolerance_m = 32 * math.ulp(extent_m)
    for start in range(0, len(paths), _BLOCK):
        left = tuple(_segment_blocks(paths[start : start + _BLOCK]))
        for other in range(start, len(paths), _BLOCK):
            right = (
                left
                if other == start
                else tuple(_segment_blocks(paths[other : other + _BLOCK]))
            )
            scale_m = _separation_m(left, right, scale_m, tolerance_m)
    return shortest_m, scale_m
