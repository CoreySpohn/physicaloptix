"""Stop renderers: the interface, the order-3 translation adapter and the test renderer.

Truth sources. The reference render is independent of every renderer: a binary inside
test of a convex pentagon with a circular hole (half-planes and a radius, written out
here), evaluated on a 4x supersampled grid at the inverse-placed sample coordinates and
averaged per cell. Its own error is measured against a 16x render in the same test and
held under a tenth of the threshold it checks (spike). Derivatives are checked with
``jax.test_util.check_grads`` (finite differences, tolerance by lane). The adjoint
identity ``<A x, y> = <x, A^T y>`` is exact-algebra up to the rounding of the two sums
(``ulps`` per term plus ``sum_roundoff`` over the cells). Each acceptance test also
records the failing mutants: the same comparison on a deliberately broken input must
miss by more than ten times the tolerance.
"""

import equinox as eqx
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
from optixstuff.placement import FittedPlacement, Segment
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
    PlacedStop,
    RasterStopRenderer,
    SampledOptic,
)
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
    return RasterStopRenderer.from_outline(outline, grid, pupil_diameter_m=D)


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


def test_the_adapter_is_differentiable_in_its_shift(raster, outline, grid):
    """Fails if ``check_grads`` finds the shift derivative of the adapter transmission
    inconsistent with finite differences at the off-nominal fractional shift, to order
    two (the B-spline weights and the edge profile are C2 in the shift)."""
    loss = _loss(raster, outline, grid)

    def f(shift):
        return loss(shift, 0.0, 0.0, 0.0)

    check_grads(
        f,
        (jnp.asarray(SHIFT_M),),
        order=2,
        modes=("rev",),
        eps=GRAD_EPS,
        atol=GRAD_TOL,
        rtol=GRAD_TOL,
    )
    assert float(jnp.max(jnp.abs(jax.grad(f)(jnp.asarray(SHIFT_M))))) > 0.0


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
    ax = renderer.apply(x, outline, placement)
    aty = renderer.adjoint(y, outline, placement)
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
    broken = pair(renderer.adjoint(y, outline, moved), x)
    record_property("mutant_defect", float(jnp.abs(lhs - broken)))
    assert float(jnp.abs(lhs - broken)) > 10 * float(tol)


@pytest.mark.parametrize(
    "refused",
    [
        {"clock_rad": 0.01},
        {"log_magnification": 0.01},
        {"shear": (0.01, 0.0)},
    ],
    ids=["clock", "log_magnification", "shear"],
)
def test_the_adapter_refuses_every_coordinate_but_the_shift(
    raster, outline, grid, refused
):
    """Fails if the adapter silently ignores a clock, magnification, shear or edge
    offset, concrete or traced."""
    with pytest.raises(ValueError, match="translates only"):
        raster.transmission(grid, outline, _placement(SHIFT_M, **refused))


def test_the_adapter_refuses_an_edge_offset_and_a_traced_clock(raster, outline, grid):
    """Fails if a nonzero edge offset, or a traced nonzero clock inside ``jit``, is
    accepted by the adapter."""
    with pytest.raises(ValueError, match="translates only"):
        raster.transmission(grid, outline, _placement(SHIFT_M), 0.01)

    @jax.jit
    def traced(clock):
        return raster.transmission(
            grid, outline, _placement(SHIFT_M, clock_rad=clock)
        ).sum()

    with pytest.raises(Exception, match="translates only"):
        traced(0.01).block_until_ready()
    assert np.isfinite(float(traced(0.0)))


def test_only_qualified_coordinates_can_be_freed(raster, soft):
    """Fails if a coordinate the adapter has not qualified can enter a fitted placement,
    or if the shift cannot."""
    nominal = _placement()
    scale = [0.01]
    FittedPlacement.from_nominal(
        nominal, ["shift_x"], scale, qualified=raster.qualified
    )
    with pytest.raises(ValueError, match="not qualified"):
        FittedPlacement.from_nominal(
            nominal, ["clock"], scale, qualified=raster.qualified
        )
    FittedPlacement.from_nominal(nominal, ["clock"], scale, qualified=soft.qualified)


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

    @pytest.mark.medium
    def test_a_freed_clock_at_nominal_has_its_true_gradient_through_the_stop(
        self, soft, outline, grid
    ):
        """Fails if a clock freed in a ``FittedPlacement`` at the nominal (clock zero)
        reaches the transmission with a zero gradient: through ``PlacedStop`` the
        derivative in ``z`` is nonzero and equals the prior width times the
        derivative of the renderer in the clock at exactly zero (chain rule, ``ulps``
        of the sum), ``check_grads`` agrees off nominal, and the mutant, a stop with
        the clock detached from the trace, has gradient zero."""
        fitted = FittedPlacement.from_nominal(
            _placement(SHIFT_M), ["clock"], [0.5], qualified=soft.qualified
        )
        rows, cols = np.mgrid[:N, :N]
        weights = jnp.asarray((cols + 0.7 * rows) / N)  # a first moment, edge-blind

        def loss(z, detach=False):
            moved = eqx.tree_at(lambda f: f.z, fitted, z)
            stop = PlacedStop(soft, outline, moved, grid)
            if detach:
                stop = jax.lax.stop_gradient(stop)
            return jnp.sum(weights * stop.prepare().transmission)

        z0 = jnp.zeros(1)
        slope = float(jax.grad(loss)(z0)[0])

        def direct(clock):
            t = soft.transmission(grid, outline, _placement(SHIFT_M, clock_rad=clock))
            return jnp.sum(weights * t)

        check_grads(  # off nominal, where finite differences are well conditioned
            loss,
            (jnp.asarray([0.16]),),
            order=1,
            modes=("rev",),
            eps=GRAD_EPS,
            atol=GRAD_TOL,
            rtol=GRAD_TOL,
        )
        expected = float(jax.grad(direct)(0.0)) * 0.5  # d clock / d z: the prior width
        assert abs(expected) > 1.0  # the derivative the fit needs is not zero here
        np.testing.assert_allclose(
            slope, expected, rtol=0, atol=float(ulps(256, abs(expected)))
        )
        assert float(jax.grad(lambda z: loss(z, detach=True))(z0)[0]) == 0.0

    def test_a_placed_raster_refuses_a_freed_clock(self, raster, outline, grid):
        """Fails if a coordinate the renderer does not qualify can be freed on a stop:
        the translation adapter refuses a fitted clock at construction instead of
        giving it a silent zero gradient."""
        free = FittedPlacement.from_nominal(
            _placement(), ["clock"], [0.05], qualified=("clock",)
        )
        with pytest.raises(ValueError, match="not qualified by RasterStopRenderer"):
            PlacedStop(raster, outline, free, grid)
        ok = FittedPlacement.from_nominal(
            _placement(), ["shift_x"], [0.05], qualified=raster.qualified
        )
        PlacedStop(raster, outline, ok, grid)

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
        direct = soft.apply(field, outline, placement)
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

    def test_the_old_shift_path_of_the_geometric_stop_is_unchanged(self, raster, grid):
        """Fails if the ``shift_px`` route of ``GeometricStop`` changed: it equals the
        explicit render at the same shift."""
        stop = GeometricStop(
            raster.stop.signed_distance_px, grid, PlaneKind.PUPIL, jnp.asarray(SHIFT_PX)
        )
        np.testing.assert_array_equal(
            np.asarray(stop.shifted_transmission()),
            np.asarray(raster.stop.rendered(jnp.asarray(SHIFT_PX))),
        )
