"""Stop renderers: the interface, the signed-distance adapter and the test renderer.

Truth sources. The reference render is independent of every renderer: a binary inside
test of a convex pentagon with a circular hole (half-planes and a radius, written out
here), evaluated on a 4x supersampled grid at the inverse-placed sample coordinates and
averaged per cell. Its own error is measured against a 16x render in the same test and
held under a tenth of the threshold it checks (spike). Derivatives are checked with
``jax.test_util.check_grads`` (finite differences, tolerance by lane). The adjoint
identity ``<A x, y> = <x, A^T y>`` is exact-algebra up to the rounding of the two sums
(``ulps`` per term plus ``sum_roundoff`` over the cells). Each acceptance test also
records the failing mutants: the same comparison on a deliberately broken input must
miss by more than ten times the tolerance. A placement in all six coordinates is checked
against a rectangle, whose placed edges, area, centroid and second moments have a closed
form, and so have their derivatives.
"""

import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.numerics import sum_roundoff
from hwoutils.testing import ulps
from jax.test_util import check_grads
from optixstuff import Outline, Placement
from optixstuff.grids import PixelGrid
from optixstuff.placement import Segment
from test_support_stop_renderers import (
    FRAME,
    HOLE,
    PENTAGON,
    D,
    N,
    SoftEdgeStopRenderer,
    demo_outline,
)

from physicaloptix.core import Field, PlaneKind
from physicaloptix.elements import (
    GeometricStop,
    GeometricStopRenderer,
    PlacedStop,
    SampledOptic,
)
from physicaloptix.elements.geometric_stop import contour_loops
from physicaloptix.elements.stop_renderer import _inside as host_inside
from physicaloptix.path import OpticalPath, Stage

X64 = jax.config.jax_enable_x64
PITCH = D / N
# Off-nominal: a fractional shift of 2.45 columns and -1.55 rows, the worst phase for a
# nearest-sample mutant (0.45 sample from either neighbour).
SHIFT_PX = np.array([2.45, -1.55])
SHIFT_M = SHIFT_PX * PITCH
REF_SUB = (
    32  # sub-samples per axis of the binary reference (4x gives 0.01 px, too coarse)
)
# tol: spike, the three-sample edge of the adapter against the sharp reference: measured
# 0.012 px in centroid and 2e-4 in area in both lanes; the first moments are what a
# placement fit reads. The reference at 32x differs from a 48x render by 2e-4 px and
# 3e-5.
CENTROID_TOL_PX = 0.03
AREA_RTOL = 2e-3
# tol: spike, central differences of the renderer losses: x64 at eps 1e-6 agrees to 1e-6
# relative; float32 at eps 1e-3 agrees to about 1e-3 (eps 1e-2 is off by 5 percent from
# the curvature of the one-sample edge).
GRAD_EPS = 1e-6 if X64 else 1e-3
GRAD_TOL = 1e-6 if X64 else 1e-2


def _inside(x, y):
    """Binary transmission of the part, written without the library."""
    ok = np.ones(x.shape, bool)
    for i in range(5):
        (ax, ay), (bx, by) = PENTAGON[i], PENTAGON[(i + 1) % 5]
        ok &= ((bx - ax) * (y - ay) - (by - ay) * (x - ax)) >= 0.0
    return ok & (np.hypot(x - HOLE[0], y - HOLE[1]) >= HOLE[2])


def _reference(shift_m=(0.0, 0.0), clock=0.0, log_mag=0.0, sub=REF_SUB):
    """Binary render of the part placed by shift, clock, magnification: area per
    cell."""
    offsets = (np.arange(sub) + 0.5) / sub - 0.5
    axis = (np.arange(N)[:, None] + offsets[None, :]).ravel()
    gx, gy = np.meshgrid(axis, axis)
    x = (gx - (N - 1) / 2) * PITCH - shift_m[0]
    y = (gy - (N - 1) / 2) * PITCH - shift_m[1]
    cos, sin = np.cos(clock), np.sin(clock)
    u = np.exp(-log_mag) * (cos * x + sin * y)  # inverse of x = t + e^s R u
    v = np.exp(-log_mag) * (-sin * x + cos * y)
    return _inside(u, v).reshape(N, sub, N, sub).mean(axis=(1, 3))


def _moments(t):
    t = np.asarray(t, dtype=np.float64)
    rows, cols = np.mgrid[:N, :N]
    area = t.sum()
    return area, (cols * t).sum() / area, (rows * t).sum() / area


def _gap(t, reference):
    """Relative area gap and the larger centroid gap in samples."""
    a0, cx0, cy0 = _moments(reference)
    a1, cx1, cy1 = _moments(t)
    return float(abs(a1 - a0) / a0), float(max(abs(cx1 - cx0), abs(cy1 - cy0)))


@pytest.fixture(scope="module")
def grid():
    return PixelGrid.pupil(N)


@pytest.fixture(scope="module")
def outline():
    return demo_outline()


@pytest.fixture(scope="module")
def raster(outline, grid):
    return GeometricStopRenderer.from_outline(outline, grid, pupil_diameter_m=D)


@pytest.fixture(scope="module")
def soft():
    return SoftEdgeStopRenderer(width_m=PITCH, pupil_diameter_m=D)


def _placement(shift_m=(0.0, 0.0), **coordinates):
    return Placement(shift_m=shift_m, frame=FRAME, **coordinates)


@pytest.fixture(scope="module", params=["raster", "soft"])
def renderer(request, raster, soft):
    return {"raster": raster, "soft": soft}[request.param]


def _field(grid, seed=0):
    rng = np.random.default_rng(seed)
    data = rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))
    return Field(jnp.asarray(data), grid, PlaneKind.PUPIL)


@vv.case("stop-renderer-reference", "code-verification", basis="spike")
def test_the_reference_is_refined_below_a_tenth_of_each_threshold(record_property):
    """Fails if the 32x supersampled binary reference is too coarse to hold the
    centroid and area thresholds: its moments differ from a 48x render by under a
    tenth of them."""
    area, centroid = _gap(_reference(SHIFT_M), _reference(SHIFT_M, sub=48))
    record_property("reference_area_rtol", area)
    record_property("reference_centroid_px", centroid)
    assert area < AREA_RTOL / 10
    assert centroid < CENTROID_TOL_PX / 10


@vv.case("stop-renderer-reference", "code-verification", basis="spike")
def test_the_adapter_matches_the_binary_render_at_an_off_nominal_shift(
    raster, outline, grid, record_property
):
    """Fails if the translation adapter, at a fractional off-nominal shift of its
    raster, disagrees with the supersampled binary render of the shifted outline in
    summed transmission (``AREA_RTOL``) or in centroid (``CENTROID_TOL_PX``), where
    the edge profile is three samples wide and the reference is sharp. Equality at
    the nominal placement is not the gate. The failing mutants (a shift rounded to
    whole samples, the x sign reversed, the axes swapped) each miss the centroid by
    over ten times the tolerance."""
    reference = _reference(SHIFT_M)
    t = raster.transmission(grid, outline, _placement(SHIFT_M))
    area, centroid = _gap(t, reference)
    record_property("area_rtol", area)
    record_property("centroid_px", centroid)
    assert area < AREA_RTOL
    assert centroid < CENTROID_TOL_PX
    mutants = {
        "rounded": np.round(SHIFT_PX),
        "sign": SHIFT_PX * np.array([-1.0, 1.0]),
        "swapped": SHIFT_PX[::-1],
    }
    for name, shift_px in mutants.items():
        broken = raster.stop.rendered(jnp.asarray(shift_px))
        _, miss = _gap(broken, reference)
        record_property(f"mutant_{name}_centroid_px", miss)
        assert miss > 10 * CENTROID_TOL_PX, name


@vv.case("stop-renderer-reference", "code-verification", basis="spike")
def test_the_soft_edge_renderer_places_a_shift_clock_and_magnification(
    soft, outline, grid, record_property
):
    """Fails if the test renderer does not place the outline by the documented order
    ``x = t + exp(s) R(clock) u`` about the pivot: its summed transmission and
    centroid match the binary render of the placed part (``AREA_RTOL``,
    ``CENTROID_TOL_PX``), and the reversed order (shift applied before the clock)
    misses the centroid by over ten times the tolerance."""
    clock, log_mag = 0.3, 0.03
    shift = np.array([3.45, -2.55]) * PITCH
    reference = _reference(shift, clock, log_mag)
    placement = _placement(shift, clock_rad=clock, log_magnification=log_mag)
    t = soft.transmission(grid, outline, placement)
    area, centroid = _gap(t, reference)
    record_property("area_rtol", area)
    record_property("centroid_px", centroid)
    assert area < AREA_RTOL
    assert centroid < CENTROID_TOL_PX
    rotated = np.exp(log_mag) * np.array(
        [
            np.cos(clock) * shift[0] - np.sin(clock) * shift[1],
            np.sin(clock) * shift[0] + np.cos(clock) * shift[1],
        ]
    )
    _, miss = _gap(_reference(rotated, clock, log_mag), reference)
    record_property("mutant_order_centroid_px", miss)
    assert miss > 10 * CENTROID_TOL_PX


def _loss(renderer, outline, grid):
    weights = jnp.asarray(np.random.default_rng(1).standard_normal((N, N)))

    def loss(shift, clock, log_mag, edge):
        placement = _placement(shift, clock_rad=clock, log_magnification=log_mag)
        return jnp.sum(weights * renderer.transmission(grid, outline, placement, edge))

    return loss


def test_the_adapter_is_differentiable_in_its_placement(raster, outline, grid):
    """Fails if ``check_grads`` finds the derivative of the adapter transmission in its
    shift, clock or magnification inconsistent with finite differences at an off-nominal
    placement, to order two (the B-spline weights and the edge profile are C2)."""
    loss = _loss(raster, outline, grid)

    def f(shift, clock, log_mag):
        return loss(shift, clock, log_mag, 0.0)

    args = jnp.asarray(SHIFT_M), 0.08, 0.02
    check_grads(
        f,
        args,
        order=2,
        modes=("rev",),
        eps=GRAD_EPS,
        atol=GRAD_TOL,
        rtol=GRAD_TOL,
    )
    grads = jax.grad(f, argnums=(0, 1, 2))(*args)
    assert all(float(jnp.max(jnp.abs(g))) > 0.0 for g in grads)


@pytest.mark.medium
def test_the_soft_edge_renderer_is_differentiable_in_every_coordinate(
    soft, outline, grid
):
    """Fails if ``check_grads`` finds the derivative of the test renderer in shift,
    clock, log magnification or edge offset inconsistent with finite differences, or
    if the clock derivative (the one the adapter refuses) is zero at the off-nominal
    state; a loss with the clock detached from the trace fails the same check."""
    loss = _loss(soft, outline, grid)
    args = (jnp.asarray(SHIFT_M), 0.08, 0.02, 0.05)
    check_grads(
        loss,
        args,
        order=1,
        modes=("fwd", "rev"),
        eps=GRAD_EPS,
        atol=GRAD_TOL,
        rtol=GRAD_TOL,
    )
    grads = jax.grad(loss, argnums=(0, 1, 2, 3))(*args)
    assert all(float(jnp.max(jnp.abs(g))) > 0.0 for g in grads)

    def detached(shift, clock, log_mag, edge):
        return loss(shift, jax.lax.stop_gradient(clock), log_mag, edge)

    with pytest.raises(AssertionError):  # mutant: the clock cut from the trace
        check_grads(
            detached,
            args,
            order=1,
            modes=("rev",),
            eps=GRAD_EPS,
            atol=GRAD_TOL,
            rtol=GRAD_TOL,
        )


@vv.case("stop-renderer-adjoint", "code-verification", basis="exact-algebra")
def test_the_adjoint_identity_holds_for_every_renderer(
    renderer, outline, grid, record_property
):
    """Fails if ``<A x, y>`` and ``<x, A^T y>`` differ by more than the rounding of the
    two weighted sums, for complex random ``x`` and ``y`` at the off-nominal placement:
    ``ulps(4, l1)`` for the products of a cell plus ``sum_roundoff`` over the ``N * N``
    cells, with ``l1`` the weighted sum of the term magnitudes. The mutant, an adjoint
    taken at a placement one sample away, misses by over ten times that."""
    x, y = _field(grid, 0), _field(grid, 1)
    placement = _placement(SHIFT_M)
    stop = PlacedStop(renderer, outline, placement, grid)
    ax = stop(x)
    aty = stop.adjoint(y)
    area = grid.pixel_area

    def pair(u, v):
        return area * jnp.sum(jnp.conj(u.data) * v.data)

    lhs, rhs = pair(y, ax), pair(aty, x)
    l1 = area * jnp.sum(jnp.abs(y.data) * jnp.abs(ax.data))
    tol = ulps(4, l1) + sum_roundoff(l1, N * N)
    record_property("defect", float(jnp.abs(lhs - rhs)))
    record_property("tolerance", float(tol))
    assert float(jnp.abs(lhs)) > 0.0
    assert float(jnp.abs(lhs - rhs)) <= float(tol)
    moved = _placement((SHIFT_M[0] + PITCH, SHIFT_M[1]))
    broken = pair(PlacedStop(renderer, outline, moved, grid).adjoint(y), x)
    record_property("mutant_defect", float(jnp.abs(lhs - broken)))
    assert float(jnp.abs(lhs - broken)) > 10 * float(tol)


# A rectangle beside the pivot, by its center and sides in samples, and a placement of
# it in shift, clock, log magnification and both shears. The profile rounds each corner
# off by a third of a square sample, so this grid is finer than the others.
FINE = 4 * N
CENTER_PX, SIDES_PX = np.array([16.0, -12.0]), np.array([88.0, 52.0])
MOVE = np.array([*SHIFT_M, 0.21, 0.03, 0.02, -0.035])


def _rectangle_moments(move):
    """Area, centroid and second central moments of the placed rectangle, in samples."""
    a, b = move[4:]
    values, turn = np.linalg.eigh([[a, b], [b, -a]])
    stretch = turn @ np.diag(np.exp(values + move[3])) @ turn.T
    cos, sin = np.cos(move[2]), np.sin(move[2])
    matrix = np.array([[cos, -sin], [sin, cos]]) @ stretch
    x, y = move[:2] / D * FINE + matrix @ CENTER_PX
    spread = matrix @ np.diag(SIDES_PX**2 / 12) @ matrix.T
    area = np.prod(SIDES_PX) * np.linalg.det(matrix)
    return np.array([area, x, y, spread[0, 0], spread[0, 1], spread[1, 1]])


@pytest.fixture(scope="module")
def rectangle():
    """The moments of the drawn rectangle as a function of its placement."""
    corners = CENTER_PX + SIDES_PX / 2 * np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)])
    corners = [tuple(corner) for corner in (corners * D / FINE).tolist()]
    edges = [
        Segment(*pair) for pair in zip(corners, corners[1:] + corners[:1], strict=True)
    ]
    outline = Outline.from_loops([edges], unit="m", frame=FRAME)
    grid = PixelGrid.pupil(FINE)
    raster = GeometricStopRenderer.from_outline(outline, grid, pupil_diameter_m=D)
    y, x = jnp.indices((FINE, FINE)) - (FINE - 1) / 2

    @jax.jit
    def moments(move):
        place = Placement(
            shift_m=move[:2],
            clock_rad=move[2],
            log_magnification=move[3],
            shear=move[4:],
            frame=FRAME,
        )
        t = raster.transmission(grid, outline, place)
        area = t.sum()
        cx, cy = (t * x).sum() / area, (t * y).sum() / area
        dx, dy = x - cx, y - cy
        xx, xy, yy = (jnp.sum(t * each) / area for each in (dx * dx, dx * dy, dy * dy))
        # The edge is three samples wide, and its profile has a variance of 1/4.
        return jnp.stack([area, cx, cy, xx - 0.25, xy, yy - 0.25])

    return moments


# tol: spike, in square samples, samples and square samples: measured 0.93 of 4,859 (the
# corners), 4e-5, and 0.25 of 670. A slope was off by 6e-4 of the largest of its row.
MOMENT_TOL = np.array([2.0, 5e-3, 5e-3, 0.5, 0.5, 0.5])
SLOPE_TOL = 2e-3


@vv.case("stop-renderer-reference", "code-verification", basis="exact-algebra")
def test_a_placed_rectangle_has_its_area_place_and_axes_in_closed_form(
    rectangle, record_property
):
    """Fails if the adapter turns, stretches or shears a stop by another amount, in the
    other sense or in another order than ``Placement`` says, against the moments of a
    parallelogram. The failing mutants turn a clock or one of the shears over."""
    found, want = np.asarray(rectangle(jnp.asarray(MOVE))), _rectangle_moments(MOVE)
    for name, miss in zip("area x y xx xy yy".split(), found - want, strict=True):
        record_property(f"miss_{name}", float(miss))
    assert np.all(np.abs(found - want) < MOMENT_TOL)
    for i in (2, 3, 4, 5):
        other = MOVE * np.where(np.arange(6) == i, -1.0, 1.0)
        miss = np.abs(np.asarray(rectangle(jnp.asarray(other))) - want) / MOMENT_TOL
        record_property(f"mutant_{i}", float(miss.max()))
        assert miss.max() > 10


def test_the_derivatives_of_a_placed_rectangle_have_a_closed_form(
    rectangle, record_property
):
    """Fails if the slope of an area, a place or an axis of the drawn stop in any
    coordinate of its placement is not that of the parallelogram: shift, clock,
    magnification and both shears."""
    found = np.asarray(jax.jacfwd(rectangle)(jnp.asarray(MOVE)))
    step = 1e-5 * np.eye(6)
    ends = [_rectangle_moments(MOVE + h) - _rectangle_moments(MOVE - h) for h in step]
    want = np.stack(ends, axis=1) / 2e-5
    size = np.abs(want).max(axis=1, keepdims=True)
    record_property("largest_relative_miss", float(np.max(np.abs(found - want) / size)))
    np.testing.assert_allclose(found / size, want / size, atol=SLOPE_TOL)


def test_the_adapter_refuses_an_edge_offset(raster, outline, grid):
    """Fails if the adapter accepts a nonzero edge offset, concrete or traced."""
    with pytest.raises(ValueError, match="edge_offset_m is zero"):
        raster.transmission(grid, outline, _placement(SHIFT_M), 0.01)

    @jax.jit
    def traced(offset):
        return raster.transmission(grid, outline, _placement(SHIFT_M), offset).sum()

    with pytest.raises(Exception, match="edge_offset_m is zero"):
        traced(0.01).block_until_ready()
    assert np.isfinite(float(traced(0.0)))


def test_the_adapter_refuses_another_outline_and_a_foreign_frame(raster, outline, grid):
    """Fails if the raster is rendered for an outline other than the one it was built
    from, or for a placement in another frame."""
    other = Outline.from_loops(
        [
            [
                Segment((0.0, 0.0), (1.0, 0.0)),
                Segment((1.0, 0.0), (0.0, 1.0)),
                Segment((0.0, 1.0), (0.0, 0.0)),
            ]
        ],
        unit="m",
        frame=FRAME,
    )
    with pytest.raises(ValueError, match="differs from the one"):
        raster.transmission(grid, other, _placement())
    with pytest.raises(ValueError, match="frame"):
        raster.transmission(grid, outline, Placement(frame="elsewhere"))


class TestWiring:
    def test_a_placed_raster_stop_is_the_adapter_render(self, raster, outline, grid):
        """Fails if ``PlacedStop`` renders a placement by a path of its own: its
        prepared stage equals the adapter transmission bit for bit and the raw
        ``shift_px`` render to rounding."""
        placed = PlacedStop(raster, outline, _placement(SHIFT_M), grid)
        np.testing.assert_array_equal(
            np.asarray(placed.prepare().transmission),
            np.asarray(raster.transmission(grid, outline, _placement(SHIFT_M))),
        )
        np.testing.assert_allclose(
            np.asarray(placed.prepare().transmission),
            np.asarray(raster.stop.rendered(jnp.asarray(SHIFT_PX))),
            rtol=0,
            atol=float(ulps(64, 1.0)),
        )

    def test_a_geometric_stop_holds_no_placement(self, raster, grid):
        """Fails if a second owner of a placement returns on the geometry element."""
        with pytest.raises(TypeError):
            GeometricStop(
                raster.stop.signed_distance_px,
                grid,
                PlaneKind.PUPIL,
                placement=_placement(),
            )

    def test_a_placed_stop_in_a_path_applies_and_prepares_the_renderer(
        self, soft, outline, grid
    ):
        """Fails if a ``PlacedStop`` stage differs from its renderer's ``apply``, if its
        prepared stage differs from the stage, or if the placement gradient does not
        flow through the path."""
        placement = _placement(SHIFT_M, clock_rad=0.05)

        def stage(p):
            return PlacedStop(soft, outline, p, grid)

        field = _field(grid)
        out = OpticalPath((Stage("stop", stage(placement)),)).propagate(field)[0]
        direct = Field(
            field.data * soft.transmission(grid, outline, placement),
            grid,
            PlaneKind.PUPIL,
        )
        np.testing.assert_array_equal(np.asarray(out.data), np.asarray(direct.data))
        prepared = stage(placement).prepare()
        assert isinstance(prepared, SampledOptic)
        np.testing.assert_array_equal(
            np.asarray(prepared(field).data), np.asarray(direct.data)
        )

        def energy(clock):
            moved = _placement(SHIFT_M, clock_rad=clock)
            path = OpticalPath((Stage("stop", stage(moved)),))
            return jnp.sum(jnp.abs(path.propagate(field)[0].data) ** 2)

        assert abs(float(jax.grad(energy)(0.05))) > 0.0


def _area(loop):
    x, y = loop[:, 0], loop[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def test_contour_loops_run_with_the_transmitting_side_on_the_left():
    """Fails if a loop of an annulus raster is not directed with the transmitting side
    on its left in the (column, row) plane: the outer loop then has positive signed area
    and the hole negative, and the two areas sum to the annulus area to the sampling
    error of the contour (a tenth of a sample times the perimeter). The mutant, the
    reversed loops, has the opposite signs. A raster that touches the array edge is
    refused."""
    n, c = 40, 19.5
    rows, cols = np.mgrid[:n, :n]
    radius = np.hypot(cols - c, rows - c)
    ring = ((radius < 14.0) & (radius > 6.0)).astype(float)
    loops = contour_loops(ring)
    areas = sorted(_area(loop) for loop in loops)
    assert len(loops) == 2
    assert areas[0] < 0.0 < areas[1]
    exact = np.pi * (14.0**2 - 6.0**2)
    perimeter = 2 * np.pi * (14.0 + 6.0)
    assert abs(sum(areas) - exact) < 0.1 * perimeter
    assert all(_area(loop[::-1]) * _area(loop) < 0.0 for loop in loops)
    with pytest.raises(ValueError, match="open"):
        contour_loops(np.ones((n, n)) * (radius < 25.0))


def test_the_host_inside_test_matches_a_per_point_even_odd_count():
    """Fails if the scanline host inside test differs from the even-odd rule counted
    edge by edge for each point: a point on a vertex row, a point left of an edge, or a
    rotated grid whose rows are not level (every point its own row) then disagrees. The
    two spell one comparison with the same arithmetic (exact-algebra), so the masks
    are equal, not close. The mutant, crossings left unsorted before the
    search, miscounts rows with more than one crossing."""
    pentagon = np.array(PENTAGON, dtype=np.float64)
    angle = np.linspace(0.0, 2.0 * np.pi, 33)[:-1]
    hole = np.stack(
        [HOLE[0] + HOLE[2] * np.cos(angle), HOLE[1] + HOLE[2] * np.sin(angle)], 1
    )
    loops = [pentagon, hole[::-1]]
    axis = np.linspace(-3.0, 3.0, 61)
    gx, gy = np.meshgrid(axis, axis)
    points = np.stack([gx.ravel(), gy.ravel()], axis=1)
    points = np.concatenate(
        [points, pentagon + np.array([0.1, 0.0]), pentagon - np.array([0.1, 0.0])]
    )
    cos, sin = np.cos(0.3), np.sin(0.3)
    rotated = points @ np.array([[cos, sin], [-sin, cos]])
    expected_rows = []
    for pts in (points, rotated):
        parity = np.zeros(len(pts), dtype=bool)
        for loop in loops:
            for k in range(len(loop)):
                (ax, ay), (bx, by) = loop[k], loop[(k + 1) % len(loop)]
                for i, (x, y) in enumerate(pts):
                    if (ay > y) != (by > y) and x < ax + (y - ay) * (bx - ax) / (
                        by - ay
                    ):
                        parity[i] ^= True
        expected_rows.append(parity)
        assert np.array_equal(host_inside(pts, loops), parity)
    assert expected_rows[0].sum() > 0.2 * len(points)
