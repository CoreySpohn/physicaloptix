"""The open part of each pixel of an outline: its area and its centroid.

This draws a design that nothing moves, on the host and in 64 bits, also inside a
transformation. An outline that a fit moves is drawn by ``Outline.shares``.
"""

import math

import numpy as np
from optixstuff.placement import units_per_grid_unit

_EPS = np.finfo(np.float64).eps
# (t - sin(t)) / t**3 in powers of t**2. Splitting at the extrema keeps
# |t| <= pi/2, so the first omitted term is at most (pi/2)**20 / 23!.
_SEGMENT_COEFFICIENTS = tuple((-1) ** k / math.factorial(2 * k + 3) for k in range(10))


def _grid_lines(low_px, high_px, size):
    """Return the raster lines strictly between two coordinates.

    Args:
        low_px: Smaller coordinate in pixels.
        high_px: Larger coordinate in pixels.
        size: Number of pixels on this axis.

    Returns:
        Half-integer coordinates, including the raster limits if crossed.
    """
    first = max(0, math.floor(low_px + 0.5) + 1)
    stop = min(size + 1, math.ceil(high_px + 0.5))
    return np.arange(first, stop, dtype=np.float64) - 0.5


def _segment_points(start_px, end_px, shape):
    """Split a segment at grid lines, keeping the crossed coordinate exact.

    Args:
        start_px: Initial (x, y) vertex in pixels.
        end_px: Final vertex in pixels.
        shape: Raster shape (ny, nx).

    Returns:
        Vertices and crossings in travel order, with shared corners counted once.
    """
    delta = end_px - start_px
    fractions = [np.array([0.0, 1.0])]
    points = [np.stack((start_px, end_px))]
    for axis, size in enumerate(shape[::-1]):
        if delta[axis] == 0:
            continue
        low, high = sorted((start_px[axis], end_px[axis]))
        lines = _grid_lines(low, high, size)
        t = (lines - start_px[axis]) / delta[axis]
        hits = start_px + t[:, None] * delta
        hits[:, axis] = lines
        fractions.append(t)
        points.append(hits)
    _, order = np.unique(np.concatenate(fractions), return_index=True)
    return np.concatenate(points)[order]


def _arc_pieces(start_px, end_px, center_px, radius_px, direction, shape):
    """Split an arc and integrate the signed regions between arc and chord.

    Args:
        start_px: Initial (x, y) vertex in pixels.
        end_px: Final vertex in pixels, equal to the start for a full circle.
        center_px: Circle center in pixels.
        radius_px: Circle radius in pixels.
        direction: +1 counterclockwise, -1 clockwise.
        shape: Raster shape (ny, nx).

    Returns:
        Ordered endpoints, pixel indices (x, y) at angular midpoints, signed
        circular segment areas and their first moments about the pixel centers.
    """
    ny, nx = shape
    cx, cy = center_px
    r = radius_px
    x = _grid_lines(cx - r, cx + r, nx)
    y = _grid_lines(cy - r, cy + r, ny)
    dx = np.clip(x - cx, -r, r)
    dy = np.clip(y - cy, -r, r)
    tx = np.arccos(dx / r)
    ty = np.arcsin(dy / r)

    # Compute coordinates directly from the circle equation. At a corner
    # the horizontal root takes precedence in a tie, keeping row heights
    # exact. The four extrema also split the arc at every tangency.
    half_width = np.sqrt((r - dy) * (r + dy))
    half_height = np.sqrt((r - dx) * (r + dx))
    angles = np.concatenate((ty, np.pi - ty, tx, -tx, np.arange(4) * (np.pi / 2)))
    points = np.vstack(
        (
            np.column_stack((cx + half_width, y)),
            np.column_stack((cx - half_width, y)),
            np.column_stack((x, cy + half_height)),
            np.column_stack((x, cy - half_height)),
            center_px + r * np.array([(1, 0), (0, 1), (-1, 0), (0, -1)]),
        )
    )

    start = np.arctan2(*(start_px - center_px)[::-1])
    end = np.arctan2(*(end_px - center_px)[::-1])
    sweep = (direction * (end - start)) % math.tau
    if np.array_equal(start_px, end_px):
        sweep = math.tau
    travel = (direction * (angles - start)) % math.tau
    cuts, order = np.unique(travel, return_index=True)
    interior = (cuts > 0) & (cuts < sweep)
    points = np.vstack((start_px, points[order[interior]], end_px))
    travel = np.r_[0.0, cuts[interior], sweep]
    angle = direction * np.diff(travel)
    middle = start + direction * travel[:-1] + angle / 2
    normal = np.column_stack((np.cos(middle), np.sin(middle)))
    pixels = np.floor(center_px + r * normal + 0.5)

    # Sector minus triangle gives r**2 * (angle - sin(angle)) / 2.
    # Evaluate the difference as a series to retain short arcs. About the
    # circle center the remaining radial moment is 2/3 of the cubed half-chord.
    factor = np.polynomial.polynomial.polyval(angle**2, _SEGMENT_COEFFICIENTS)
    area = 0.5 * (r * angle) ** 2 * angle * factor
    radial = (2 / 3) * (r * np.sin(angle / 2)) ** 3
    moment = (center_px - pixels) * area[:, None] + normal * radial[:, None]
    return points, pixels, area, moment.T


def _boundary_integrals(outline, grid, outline_units_per_grid_unit, clip):
    """Integrate each boundary piece in coordinates local to its pixel.

    Args:
        outline: Directed outline.
        grid: Host grid.
        outline_units_per_grid_unit: Scale from grid to outline coordinates.
        clip: Allow the boundary to leave the raster.

    Returns:
        Columns, rows, strip start columns, integrals of dy, and the
        three contributions to area and first moments in the boundary pixel.

    Raises:
        ValueError: The basis is not a similarity or the boundary extends
            outside the raster with clipping disabled.
    """
    basis = np.asarray(grid.basis, dtype=np.float64)
    step = np.hypot(*basis[:, 0])
    rotation = basis / step
    if not np.allclose(rotation.T @ rotation, np.eye(2), rtol=0, atol=8 * _EPS):
        raise ValueError("the grid basis must be a similarity for circular arcs")
    reflected = np.linalg.det(rotation) < 0
    pitch = step * outline_units_per_grid_unit
    origin = np.array((grid.center_x, grid.center_y))
    vertices = outline.vertices.values @ rotation / pitch + origin
    centers = outline.centers.values @ rotation / pitch + origin
    upper = np.array(grid.shape[::-1]) - 0.5
    slack = 8 * _EPS * np.asarray(grid.shape[::-1])
    # Each edge runs from its own vertex to the next one in its loop.
    firsts = np.cumsum((0, *outline.loop_sizes[:-1]))
    following = np.concatenate(
        [
            first + (np.arange(size) + 1) % size
            for first, size in zip(firsts, outline.loop_sizes, strict=True)
        ]
    )
    pieces = []
    for edge, after in enumerate(following):
        # Reversing a reflected edge restores both its original handedness
        # and the convention that the transmitting side is on the left.
        a, b = vertices[edge], vertices[after]
        if reflected:
            a, b = b, a
        kind = outline.kinds[edge]
        if kind:
            radius_px = np.hypot(*(vertices[edge] - centers[edge]))
            points, pixels, cap, (cap_x, cap_y) = _arc_pieces(
                a, b, centers[edge], radius_px, kind, grid.shape
            )
        else:
            points = _segment_points(a, b, grid.shape)
            pixels = np.floor((points[:-1] + points[1:]) / 2 + 0.5)
            cap = cap_x = cap_y = 0.0

        # Endpoints and the in-sweep cardinal points give the true bounds.
        if not clip and (
            np.any(points < -0.5 - slack) or np.any(points > upper + slack)
        ):
            raise ValueError("outline boundary extends outside the raster")

        # A shared endpoint lies exactly on every grid line separating its
        # two pixels. At a corner both coordinates are constrained, even if
        # the two roots round to slightly different parameters. Collapse
        # off-raster indices to a single exterior cell on each side.
        cells = np.clip(pixels, -1, grid.shape[::-1])
        crossing = cells[:-1] != cells[1:]
        lines = np.maximum(cells[:-1], cells[1:]) - 0.5
        np.copyto(points[1:-1], lines, where=crossing)

        # Integrate the chord with x and y measured from the pixel center.
        dx, dy = np.diff(points, axis=0).T
        x, y = (((points[:-1] - pixels) + (points[1:] - pixels)) / 2).T

        # Close the chord against the nearer vertical side. Using the left
        # side starts the full strip one pixel earlier and avoids subtracting
        # two nearly equal areas for a sliver at the left corners.
        right = x >= 0
        first = pixels[:, 0] + right
        width = np.where(right, x - 0.5, x + 0.5)
        area = width * dy + cap

        # Green's theorem gives the moments as (x**2 - 1/4) dy / 2 and
        # -(y**2 - 1/4) dx / 2. Both vanish along all four pixel edges,
        # eliminating strip cancellation. The chord variance is delta**2 / 12.
        mx = ((x - 0.5) * (x + 0.5) + dx * dx / 12) * dy / 2 + cap_x
        my = -((y - 0.5) * (y + 0.5) + dy * dy / 12) * dx / 2 + cap_y
        # Coincident roots at a corner can enclose a zero-length chord.
        nonempty = (dx != 0) | (dy != 0)
        pieces.append(np.column_stack((pixels, first, dy, area, mx, my))[nonempty])
    return np.concatenate(pieces).T


def outline_moments(outline, grid, pupil_diameter_m=None, *, clip=False):
    """Exact area fraction and covered-part centroid of every pixel of an outline.

    Args:
        outline: An ``Outline``, transmitting to the left of each edge.
        grid: A grid with square pixels, possibly rotated or reflected: a pupil grid
            for an outline in meters, one in lambda/D or arcsec for one in mas.
        pupil_diameter_m: Pupil diameter in meters for a pupil-diameter grid.
        clip: Integrate only the part on the raster. By default the entire
            boundary must fit within the outer pixel edges.

    Returns:
        Host float64 arrays ``(coverage, centroid_x_px, centroid_y_px)`` of shape
        ``(ny, nx)``. Coverage is the fraction inside the outline in [0, 1].
        Centroids are offsets from pixel centers in column and row pixels,
        respectively, zero where coverage is zero to roundoff.

    Raises:
        ValueError: Incompatible units, a non-similarity basis, a boundary
            outside the raster without clipping, or coverage outside [0, 1]
            beyond roundoff.
    """
    scale = units_per_grid_unit(outline.unit, grid, pupil_diameter_m)
    col, row, first, dy, area, mx, my = _boundary_integrals(outline, grid, scale, clip)
    ny, nx = grid.shape
    coverage = np.zeros(grid.shape, dtype=np.float64)

    # Each crossing contributes a strip from the chosen side to the right,
    # starting in column zero for edges left of the raster.
    in_row = (row >= 0) & (row < ny)
    strip = in_row & (first < nx)
    start = row[strip].astype(int), np.maximum(0, first[strip]).astype(int)
    np.add.at(coverage, start, -dy[strip])
    np.cumsum(coverage, axis=1, out=coverage)

    local = in_row & (col >= 0) & (col < nx)
    index = row[local].astype(int), col[local].astype(int)
    np.add.at(coverage, index, area[local])
    # Vertices are rounded at the scale of their pixel coordinates, so two loops
    # that share an edge can overlap or part by that much across the raster.
    roundoff = 64 * _EPS * max(grid.shape)
    if not (coverage.min() >= -roundoff and coverage.max() <= 1 + roundoff):
        raise ValueError("outline coverage outside [0, 1] beyond roundoff")
    np.clip(coverage, 0, 1, out=coverage)

    # Only boundary pixels have nonzero moments. Normalize once per pixel,
    # after adding all of its pieces, without a raster-sized division mask.
    boundary = np.unique(np.ravel_multi_index(index, grid.shape))
    weights = coverage.ravel()[boundary]
    centroid_x = np.zeros_like(coverage)
    centroid_y = np.zeros_like(coverage)
    for moment, integral in ((centroid_x, mx), (centroid_y, my)):
        np.add.at(moment, index, integral[local])
        moment.flat[boundary] = np.divide(
            moment.flat[boundary],
            weights,
            out=np.zeros_like(weights),
            where=weights > roundoff,
        )
    return coverage, centroid_x, centroid_y
