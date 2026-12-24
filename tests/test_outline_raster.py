"""Closed-form areas and first moments of directed pupil outlines."""

from dataclasses import replace

import ineedvalidation as vv
import numpy as np
import pytest
from optixstuff import Outline
from optixstuff.grids import PixelGrid
from optixstuff.placement import Arc, Segment
from test_support_outline import FRAME, PENTAGON, D, demo_outline

from physicaloptix._moments import outline_moments

CENTER_M = np.array([0.43, -0.52])
OFFSETS_PX = ((0, 0), (0.27, -0.34), (-0.41, 0.18))


def _polygon(vertices_m):
    """Close a polygon in the given winding direction.

    Args:
        vertices_m: Ordered vertices in meters, without the closing vertex.

    Returns:
        One loop of straight edges.
    """
    return [Segment(vertices_m[i - 1], point) for i, point in enumerate(vertices_m)]


def _circle(center_m, radius_m, *, ccw=True):
    """Make a full circle with a single vertex.

    Args:
        center_m: Circle center in meters.
        radius_m: Radius in meters.
        ccw: False for a hole.

    Returns:
        One loop of a single arc.
    """
    start = (center_m[0] + radius_m, center_m[1])
    return [Arc(start, start, center_m, ccw=ccw)]


def _strutted_circle():
    """Cut two perpendicular diagonal strips out of a concentric annulus.

    Returns:
        Four transmitting loops and their total area in square meters.
    """
    outer, inner, half_width = 2.12, 0.61, 0.065
    loops = []
    for axis in np.arange(4) * np.pi / 2:
        ends = []
        for radius in (outer, inner):
            half_angle = np.pi / 4 - np.arcsin(half_width / radius)
            angles = axis + np.array([-half_angle, half_angle])
            ends.extend(
                CENTER_M + radius * np.column_stack((np.cos(angles), np.sin(angles)))
            )
        a, b, c, d = ends
        loops.append(
            [
                Arc(a, b, CENTER_M),
                Segment(b, d),
                Arc(d, c, CENTER_M, ccw=False),
                Segment(c, a),
            ]
        )

    # The intersection of the two strips lies wholly in the central hole.
    # Integrate a strip as the integral of 2 sqrt(r**2 - x**2) across its width.
    radii = np.array([outer, inner])
    strip = 2 * (
        half_width * np.sqrt(radii**2 - half_width**2)
        + radii**2 * np.arcsin(half_width / radii)
    )
    area = np.pi * (outer**2 - inner**2) - 2 * (strip[0] - strip[1])
    return loops, area


def _shape(name):
    """Build a centrally symmetric outline away from the optical axis.

    Args:
        name: Shape family.

    Returns:
        Outline and analytic area in square meters.
    """
    if name == "struts":
        loops, area = _strutted_circle()
    elif name == "square":
        side = 3.14
        corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        loops = [_polygon(CENTER_M + side / 2 * corners)]
        area = side**2
    else:
        side = 1.91
        h = np.sqrt(3) / 2
        corners = np.array(
            [(1, 0), (0.5, h), (-0.5, h), (-1, 0), (-0.5, -h), (0.5, -h)]
        )
        loops = [_polygon(CENTER_M + side * corners)]
        area = 3 * h * side**2
    return Outline.from_loops(loops, unit="m", frame=FRAME), area


@vv.case("outline-raster", "code-verification", basis="floating-point")
@pytest.mark.parametrize("name", ["struts", "square", "hexagon"])
@pytest.mark.parametrize("n", [24, 37])
def test_area_and_first_moments(name, n):
    """Fails if a strut, arc or horizontal edge loses area or shifts a moment.

    Central symmetry fixes both first moments at area times center. Allow 32
    host ULPs for the coordinate map, intersections and reductions, including
    cancellation on either side of the origin, at each subpixel phase.

    Args:
        name: Shape family.
        n: Number of samples across a pupil diameter.
    """
    outline, area = _shape(name)
    expected = area * np.r_[1, CENTER_M]
    grid = PixelGrid.pupil(n)
    rows, cols = np.indices(grid.shape)
    pitch = D / n
    totals = []
    for dx, dy in OFFSETS_PX:
        shifted = replace(
            grid, center_x=grid.center_x + dx, center_y=grid.center_y + dy
        )
        a, x, y = outline_moments(outline, shifted, D)
        for field in (a, x, y):
            assert isinstance(field, np.ndarray) and field.dtype == np.float64
        assert np.all((0 <= a) & (a <= 1))
        assert np.all(x[a == 0] == 0) and np.all(y[a == 0] == 0)
        mx = (a * (cols - shifted.center_x + x)).sum() * pitch
        my = (a * (rows - shifted.center_y + y)).sum() * pitch
        measured = pitch**2 * np.array([a.sum(), mx, my])
        np.testing.assert_array_max_ulp(measured, expected, maxulp=32)
        totals.append(measured[0])
    np.testing.assert_array_max_ulp(totals, np.full(len(totals), totals[0]), maxulp=8)


@vv.case("outline-raster", "code-verification", basis="floating-point")
@pytest.mark.parametrize("shape", ["triangle", "disk", "quadrant"])
def test_local_area_and_centroid(shape):
    """Fails if the local first moments have the wrong origin or arc correction.

    A triangle's centroid is its vertex mean. A quarter disk of unit radius has
    first moment 1/3 on both axes. Allow 32 host ULPs for mapping, integrating
    and dividing by the area.

    Args:
        shape: Oblique cut, subpixel circle or circle tangent to all four borders.
    """
    if shape == "triangle":
        # Inside x + 2 y <= -3/4, the central pixel has legs 3/4 and 3/8.
        loop = _polygon([(-1.75, -1.75), (2.75, -1.75), (-1.75, 0.5)])
        n = 7
        expected = (9 / 64, -1 / 4, -3 / 8)
    elif shape == "disk":
        loop = _circle((0.15, -0.21), 0.18)
        n = 5
        expected = (np.pi * 0.18**2, 0.15, -0.21)
    else:
        loop = _circle((0, 0), 1)
        n = 2
        offset = 4 / (3 * np.pi) - 0.5
        expected = (np.pi / 4, offset, offset)
    outline = Outline.from_loops([loop], unit="m", frame=FRAME)
    result = outline_moments(outline, PixelGrid.regular((n, n), 1, "meter"))
    np.testing.assert_array_max_ulp(
        [field[n // 2, n // 2] for field in result], expected, maxulp=32
    )


@vv.case("outline-raster", "code-verification", basis="floating-point")
def test_transpose_exchanges_centroids_on_a_reflected_grid():
    """Fails if reflection reverses transmission or the centroid axes stay fixed.

    Swap the two basis columns of a rotated grid. Compare at unit pixel scale
    (shifted by one to include zeros), allowing 64 ULPs for the two sweeps
    and division by partial coverage.
    """
    grid = PixelGrid((8, 9), 4, 3.5, ((0.8, -0.6), (0.6, 0.8)), "meter")
    swapped = PixelGrid((9, 8), 3.5, 4, ((-0.6, 0.8), (0.8, 0.6)), "meter")
    outline = demo_outline()
    a, x, y = outline_moments(outline, grid)
    transposed = outline_moments(outline, swapped)
    for actual, expected in zip(transposed, (a.T, y.T, x.T), strict=True):
        np.testing.assert_array_max_ulp(1 + actual, 1 + expected, maxulp=64)


@vv.case("outline-raster", "code-verification", basis="exact-algebra")
def test_shared_diagonal_through_pixel_corners():
    """Fails if a corner or a shared edge contributes twice to the union.

    The cuts and areas are binary fractions, so addition is exact.
    """
    a, b, c, d = (-2.5, -2.5), (2.5, -2.5), (2.5, 2.5), (-2.5, 2.5)
    grid = PixelGrid.regular((5, 5), 1, "meter")
    lower, upper = _polygon([a, b, c]), _polygon([a, c, d])
    parts = [
        outline_moments(Outline.from_loops([loop], unit="m", frame=FRAME), grid)[0]
        for loop in (lower, upper, _polygon([a, b, c, d]))
    ]
    np.testing.assert_array_equal(parts[0] + parts[1], parts[2])
    joined = Outline.from_loops([lower, upper], unit="m", frame=FRAME)
    np.testing.assert_array_equal(outline_moments(joined, grid)[0], np.ones(grid.shape))


@vv.case("outline-raster", "code-verification", basis="floating-point")
def test_circle_crossing_grid_corners():
    """Fails if the two roots at a corner leave a residual across a row.

    A radius of 100 crosses corners at (60, 80) and (28, 96). Its extrema
    touch the raster even though the declared support extends beyond it.
    Allow eight ULPs for summing the area and computing pi times radius squared.
    """
    outline = Outline.from_loops(
        [_circle((0, 0), 100)], unit="m", frame=FRAME, support=((-150, 150),) * 2
    )
    grid = PixelGrid.regular((200, 200), 1, "meter")
    a = outline_moments(outline, grid)[0]
    np.testing.assert_array_max_ulp(a.sum(), np.pi * 100**2, maxulp=8)
    np.testing.assert_array_equal(a[180:, 160:], 0)


@vv.case("outline-raster", "code-verification", basis="floating-point")
def test_abutting_loops_with_rounded_shared_edges():
    """Fails if vertex rounding on a shared edge is refused as doubled coverage.

    Eighteen hexagons tile two rings around a missing center. Each vertex is
    computed from its own segment center, so shared edges differ by the rounding
    of a coordinate of a few meters, which is about 1e-13 pixel at 1024 samples
    across 6 m. Interior pixels are whole to that rounding times a unit edge
    length, and the total area is the closed form. Allow the rounding of one
    pixel coordinate per pixel, 4096 ULPs at unit scale.
    """
    side = 0.68
    angles = np.arange(6) * np.pi / 3
    corners = side * np.column_stack((np.cos(angles), np.sin(angles)))
    loops = []
    for q in range(-2, 3):
        for r in range(-2, 3):
            if abs(q + r) <= 2 and (q, r) != (0, 0):
                center = side * np.array([1.5 * q, np.sqrt(3) * (r + q / 2)])
                loops.append(_polygon(center + corners))
    outline = Outline.from_loops(loops, unit="m", frame=FRAME)
    n = 1024
    a = outline_moments(outline, PixelGrid.pupil(n), 6.0)[0]
    # A segment in the first ring is surrounded: sample a pixel on a shared edge
    # between the two rings and require it whole.
    shared = a[n // 2 + int(1.5 * np.sqrt(3) * side / 6.0 * n), n // 2]
    assert 0 < 1.5 * np.sqrt(3) * side / 6.0 * n % 1 < 1
    np.testing.assert_array_max_ulp(shared, 1.0, maxulp=4096)
    area = 18 * 1.5 * np.sqrt(3) * side**2
    np.testing.assert_allclose(a.sum() * (6.0 / n) ** 2, area, rtol=1e-12, atol=0)


@vv.case("outline-raster", "code-verification", basis="floating-point")
def test_subpixel_strut_and_hole():
    """Fails if a 0.015-pixel strut or a radius-0.02 hole disappears.

    Both lie between eightfold lattice sites. Allow eight ULPs on the remaining
    coverage for subtraction at the scale of a whole pixel.
    """
    square = _polygon([(-2.5, -2.5), (2.5, -2.5), (2.5, 2.5), (-2.5, 2.5)])
    left, right = -1 - 0.0075, -1 + 0.0075
    strut = _polygon([(left, -2.5), (left, 2.5), (right, 2.5), (right, -2.5)])
    hole = _circle((1, 0), 0.02, ccw=False)
    outline = Outline.from_loops([square, strut, hole], unit="m", frame=FRAME)
    grid = PixelGrid.regular((5, 5), 1, "meter")
    expected = np.ones(grid.shape)
    expected[:, 1] -= 0.015
    expected[2, 3] -= np.pi * 0.02**2
    np.testing.assert_array_max_ulp(
        outline_moments(outline, grid)[0], expected, maxulp=8
    )


@vv.case("outline-raster", "code-verification", basis="floating-point")
def test_clip_at_the_left_edge():
    """Fails if an arc extremum escapes unnoticed or left-hand strips are lost.

    The only vertex is inside. A semicircle has x moment 2 r**3 / 3 about
    its diameter. Allow 16 ULPs for the circular segments and their sum.
    """
    grid = PixelGrid.regular((6, 6), 1, "meter")
    outline = Outline.from_loops([_circle((-3, 0.25), 2)], unit="m", frame=FRAME)
    with pytest.raises(ValueError, match="outside the raster"):
        outline_moments(outline, grid)[0]
    a, x, y = outline_moments(outline, grid, clip=True)
    rows, cols = np.indices(grid.shape)
    mx = (a * (cols + 0.5 + x)).sum()
    my = (a * (rows - grid.center_y + y)).sum()
    np.testing.assert_array_max_ulp(
        [a.sum(), mx, my], [2 * np.pi, 16 / 3, np.pi / 2], maxulp=16
    )
    np.testing.assert_array_equal(outline_moments(outline, grid, clip=True)[0], a)


@vv.case("outline-raster", "code-verification", basis="exact-algebra")
@pytest.mark.parametrize("defect", ["shear", "unequal", "unit", "winding"])
def test_refuses_invalid_geometry(defect):
    """Fails if an ellipse, angular outline or doubled coverage passes silently.

    Args:
        defect: Invalid grid metric, unit or loop multiplicity.
    """
    grid = PixelGrid.regular((5, 5), 1, "meter")
    loops = [_circle((0, 0), 2)]
    match = "similarity"
    unit = "m"
    if defect == "shear":
        grid = replace(grid, basis=((1, 0.25), (0, 1)))
    elif defect == "unequal":
        grid = replace(grid, basis=((1, 0), (0, 2)))
    elif defect == "unit":
        unit, match = "mas", "no place on a grid"
    else:
        loops *= 2
        match = "coverage"
    outline = Outline.from_loops(loops, unit=unit, frame=FRAME)
    with pytest.raises(ValueError, match=match):
        outline_moments(outline, grid, clip=True)


@vv.case("outline-raster", "code-verification", basis="equivalence")
def test_oblique_polygon_against_a_point_count():
    """Fails if the signed integral disagrees with a count of points inside.

    Each row of the convex polygon cuts one interval per pixel, so midpoint
    counting errs by at most one subpixel width. The clipped width rises and
    falls by at most one each, so midpoint integration in y costs at most
    another subpixel width.
    """
    n, sub = 6, 128
    axis = (np.arange(n * sub) + 0.5) / sub - n / 2
    x, y = np.meshgrid(axis, axis)
    ends = zip(PENTAGON, PENTAGON[1:] + PENTAGON[:1], strict=True)
    left = [(c - a) * (y - b) >= (d - b) * (x - a) for (a, b), (c, d) in ends]
    mask = np.all(left, axis=0)
    reference = mask.reshape(n, sub, n, sub).mean(axis=(1, 3))
    grid = PixelGrid.regular((n, n), 1, "meter")
    outline = Outline.from_loops([_polygon(PENTAGON)], unit="m", frame=FRAME)
    np.testing.assert_allclose(
        outline_moments(outline, grid)[0], reference, atol=2 / sub, rtol=0
    )
