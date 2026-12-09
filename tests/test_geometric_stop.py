"""``GeometricStop``: a stop rendered from its signed distance, C2 in the shift.

Truth sources: an integer shift applies the zero-shift weights to rolled taps, so it is
an exact roll (exact-algebra); away from the edge the C2 profile is clamped to exactly
0 or 1 (exact-algebra); the distance to a straight graded edge is the analytic offset
(floating-point); the summed transmission over a sub-sample shift sweep is bounded by a
spike measurement that a one-sample quintic edge fails (spike, mutation); the shift
gradient against central differences (floating-point and truncation); the slope jump
across an integer shift is first order in the step (no kink), where the bilinear
``SampledOptic`` keeps a fixed jump (mutation).

The synthetic stop is a 64-sample disk plate with a central obscuration, a tilted strut
and a rounded-square pad, graded by 8x8 supersampling (no instrument file).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import TEST_FRAME
from optixstuff.grids import PixelGrid

import physicaloptix.elements.geometric_stop as geometric_stop
from physicaloptix import GeometricStop
from physicaloptix.core import Field, PlaneKind
from physicaloptix.core.stage import adjoint_defect
from physicaloptix.elements import SampledOptic
from physicaloptix.path import OpticalPath, Stage
from physicaloptix.plan import PlanDomain, plan
from physicaloptix.transforms import Fraunhofer

X64 = jax.config.jax_enable_x64
NPIX = 64
OVERSAMPLE = 8
# tol: algorithm, measured 4.7e-5 (x), 7.4e-5 (y), 1.13e-4 (diagonal) relative peak to
# peak over 21 phases in both lanes; a one-sample quintic edge gives 3.6e-4 to 7.1e-4.
RIPPLE_BOUND = 2e-4
# tol: algorithm, central difference truncation and round-off: x64 at h = 1e-4 agrees
# to ~1e-8 relative; float32 at h = 1e-2 agrees to ~1.3e-3 (measured).
GRAD_STEP = 1e-4 if X64 else 1e-2
GRAD_RTOL = 1e-6 if X64 else 5e-3
ROUNDOFF = 1e-12 if X64 else 1e-5  # tol: algorithm, planned vs unplanned round-off


def _synthetic_stop(n=NPIX, over=OVERSAMPLE):
    """A graded stop: disk plate, central obscuration, tilted strut, rounded pad."""
    s = (np.arange(n * over) + 0.5) / over - 0.5
    yy, xx = np.meshgrid(s, s, indexing="ij")
    x = xx - (n - 1) / 2
    y = yy - (n - 1) / 2
    r = np.hypot(x, y)
    clear = (r < 0.40 * n) & (r > 0.12 * n) & (np.abs(y - 0.3 * x) > 1.3)
    half, corner = 3.6, 1.7
    dx = np.maximum(np.abs(x - 9.3) - (half - corner), 0.0)
    dy = np.maximum(np.abs(y + 8.7) - (half - corner), 0.0)
    clear &= np.hypot(dx, dy) >= corner
    return clear.reshape(n, over, n, over).mean(axis=(1, 3))


@pytest.fixture(scope="module")
def sampled():
    return _synthetic_stop()


@pytest.fixture(scope="module")
def stop(sampled):
    return GeometricStop.from_sampled(
        sampled, PixelGrid.pupil(NPIX), PlaneKind.PUPIL, shift_px=jnp.zeros(2)
    )


def _render_at(stop):
    """A jitted render of ``stop`` at a traced shift."""

    @jax.jit
    def render(shift):
        moved = eqx.tree_at(lambda m: m.shift_px, stop, shift)
        return moved.shifted_transmission()

    return render


def _weights():
    return jnp.asarray(np.random.default_rng(0).random((NPIX, NPIX)))


def _loss(op):
    """A weighted sum of the transmission of ``op`` at a shift, and its jitted grad."""
    weights = _weights()

    def loss(shift):
        moved = eqx.tree_at(lambda m: m.shift_px, op, shift)
        return jnp.sum(weights * moved.shifted_transmission())

    return jax.jit(loss), jax.jit(jax.grad(loss))


def _field(grid, data=None):
    if data is None:
        data = jnp.ones(grid.shape, dtype=complex)
    return Field(data=data, grid=grid, plane=PlaneKind.PUPIL)


class TestRender:
    def test_zero_shift_matches_the_sampled_stop_away_from_edges(self, stop, sampled):
        """Exact-algebra: a sample at least 3 samples from the edge has every B-spline
        tap at least 3 - sqrt(2) > 1.5 samples from it on the same side, so the profile
        is clamped to exactly 0 or 1 there; the synthetic stop is exactly 0 or 1 at
        those samples too.
        """
        render = np.asarray(stop.shifted_transmission())
        far = np.abs(np.asarray(stop.signed_distance_px)) >= 3.0
        assert far.sum() > 0.5 * NPIX**2
        np.testing.assert_array_equal(render[far], sampled[far])
        assert render.min() >= 0.0
        assert render.max() <= 1.0

    def test_unshifted_stop_equals_the_zero_shift(self, stop):
        bare = eqx.tree_at(
            lambda m: m.shift_px, stop, None, is_leaf=lambda x: x is None
        )
        np.testing.assert_array_equal(
            np.asarray(bare.shifted_transmission()),
            np.asarray(stop.shifted_transmission()),
        )

    @pytest.mark.parametrize("shift", [(3.0, -2.0), (-1.0, 0.0), (0.0, 4.0)])
    def test_an_integer_shift_is_an_exact_roll(self, stop, shift):
        """Exact-algebra: the same B-spline weights on rolled taps; the opaque border
        (over 7 samples) is wider than the shift, so the fill does not enter."""
        render = _render_at(stop)
        zero = render(jnp.zeros(2))
        moved = render(jnp.asarray(shift))
        rolled = jnp.roll(zero, (int(shift[1]), int(shift[0])), axis=(0, 1))
        np.testing.assert_array_equal(np.asarray(moved), np.asarray(rolled))

    def test_a_positive_shift_moves_the_stop_to_larger_indices(self, stop):
        """Sign anchor: +x is a larger column and +y a larger row, as for
        ``SampledOptic``; the centroid moves by the shift."""
        render = _render_at(stop)
        rows, cols = np.mgrid[:NPIX, :NPIX]

        def centroid(t):
            t = np.asarray(t)
            return np.array([(cols * t).sum(), (rows * t).sum()]) / t.sum()

        shift = np.array([0.4, -0.3])
        moved = centroid(render(jnp.asarray(shift))) - centroid(render(jnp.zeros(2)))
        np.testing.assert_allclose(moved, shift, rtol=0, atol=0.02)

    def test_area_ripple_over_a_sub_sample_sweep_is_bounded(self, stop):
        """Spike: the peak-to-peak summed transmission over 21 phases in [0, 1] along
        x, y and a diagonal stays under ``RIPPLE_BOUND`` relative."""
        render = _render_at(stop)
        for direction in ((1.0, 0.0), (0.0, 1.0), (0.6, 0.8)):
            sums = np.array(
                [
                    float(jnp.sum(render(jnp.asarray(f * np.array(direction)))))
                    for f in np.linspace(0.0, 1.0, 21)
                ]
            )
            assert (sums.max() - sums.min()) / sums.mean() < RIPPLE_BOUND

    def test_the_ripple_bound_fails_a_one_sample_quintic_edge(self, stop, monkeypatch):
        """Mutation: the C2 quintic smoothstep over one sample, which the width-3
        profile replaced, ripples beyond ``RIPPLE_BOUND`` on the same sweep."""

        def quintic(distance):
            x = jnp.clip(distance + 0.5, 0.0, 1.0)
            return x**3 * (x * (6 * x - 15) + 10)

        monkeypatch.setattr(geometric_stop, "_edge_profile", quintic)
        render = _render_at(stop)
        sums = np.array(
            [
                float(jnp.sum(render(jnp.asarray([f, 0.0]))))
                for f in np.linspace(0.0, 1.0, 21)
            ]
        )
        assert (sums.max() - sums.min()) / sums.mean() > RIPPLE_BOUND


class TestSignedDistance:
    def test_a_straight_graded_edge_gives_the_exact_offset(self):
        """Floating-point: a ramp of slope 1/8 per sample crossing 0.5 at column 20.3
        has its contour on that line, so the distance is ``col - 20.3`` within the
        band and the clamp beyond."""
        cols = np.arange(NPIX)[None, :] * np.ones((NPIX, 1))
        ramp = np.clip(0.5 + (cols - 20.3) / 8.0, 0.0, 1.0)
        stop = GeometricStop.from_sampled(ramp, PixelGrid.pupil(NPIX), PlaneKind.PUPIL)
        want = np.clip(cols - 20.3, -stop.band_px, stop.band_px)
        np.testing.assert_allclose(
            np.asarray(stop.signed_distance_px), want, rtol=0, atol=ROUNDOFF * 10
        )

    def test_a_binary_stop_puts_its_edge_half_way_between_samples(self):
        """Exact-algebra: a binary edge crosses 0.5 midway between unlike samples, so
        the first clear column is +0.5 and the last opaque one -0.5 (the edge is known
        only to a sample, as the class documents)."""
        cols = np.arange(NPIX)[None, :] * np.ones((NPIX, 1))
        binary = (cols >= 30).astype(float)
        stop = GeometricStop.from_sampled(
            binary, PixelGrid.pupil(NPIX), PlaneKind.PUPIL
        )
        distance = np.asarray(stop.signed_distance_px)
        np.testing.assert_array_equal(distance[:, 30], 0.5)
        np.testing.assert_array_equal(distance[:, 29], -0.5)


class TestGradients:
    @pytest.mark.parametrize("shift", [(0.3, -0.2), (1.0, 0.0), (0.0, -2.0)])
    def test_the_shift_gradient_matches_central_differences(self, stop, shift):
        """Floating-point: autodiff under jit against a central difference at step
        ``GRAD_STEP``, also at integer shifts, where the loss is C2. The absolute
        floor is the round-off of the difference quotient: a few ulps of the loss
        divided by ``2 GRAD_STEP``."""
        loss, grad = _loss(stop)
        shift = np.asarray(shift)
        got = np.asarray(grad(jnp.asarray(shift)))
        assert np.all(np.isfinite(got))
        want = []
        for axis in range(2):
            step = np.zeros(2)
            step[axis] = GRAD_STEP
            plus = float(loss(jnp.asarray(shift + step)))
            minus = float(loss(jnp.asarray(shift - step)))
            want.append((plus - minus) / (2 * GRAD_STEP))
        value = float(loss(jnp.asarray(shift)))
        floor = 8 * float(jnp.finfo(got.dtype).eps) * value / (2 * GRAD_STEP)
        np.testing.assert_allclose(got, want, rtol=GRAD_RTOL, atol=floor)

    @pytest.mark.parametrize(
        ("at", "direction"),
        [((1.0, 0.0), (1.0, 0.0)), ((0.0, -2.0), (0.0, 1.0)), ((1.0, 1.0), (1.0, 1.0))],
    )
    def test_the_slope_jump_across_an_integer_shift_scales_with_the_step(
        self, stop, sampled, at, direction
    ):
        """Mutation: the derivative of a C2 loss changes by ``2 h L''`` between
        ``k - h`` and ``k + h``, so the change at 10 h is ten times the change at h
        (measured 8.3 to 10.0 at h = 0.005); the bilinear ``SampledOptic`` has a kink,
        a fixed jump (ratio 0.92 to 1.0), and fails the band."""
        at, direction = np.asarray(at), np.asarray(direction)

        def jump(grad, h):
            return float(
                jnp.dot(
                    grad(jnp.asarray(at + h * direction))
                    - grad(jnp.asarray(at - h * direction)),
                    direction,
                )
            )

        _, grad = _loss(stop)
        ratio = jump(grad, 0.05) / jump(grad, 0.005)
        assert 7.0 < ratio < 13.0
        bilinear = SampledOptic(
            jnp.asarray(sampled),
            PixelGrid.pupil(NPIX),
            PlaneKind.PUPIL,
            shift_px=jnp.zeros(2),
        )
        _, grad = _loss(bilinear)
        control = jump(grad, 0.05) / jump(grad, 0.005)
        assert not 7.0 < control < 13.0

    @pytest.mark.float64_only(reason="one-sided differences at h = 0.005 need x64")
    def test_the_one_sided_slopes_at_an_integer_shift_meet(self, stop):
        """Mutation: one-sided difference slopes at an integer shift differ by
        ``h L''`` (first order in h, ratio 8.9 to 10 measured for h = 0.005 to 0.05),
        where a kink would leave a fixed difference."""
        loss, _ = _loss(stop)
        at = np.array([1.0, 0.0])
        step = np.array([1.0, 0.0])

        def jump(h):
            middle = float(loss(jnp.asarray(at)))
            right = (float(loss(jnp.asarray(at + h * step))) - middle) / h
            left = (middle - float(loss(jnp.asarray(at - h * step)))) / h
            return right - left

        assert 7.0 < jump(0.05) / jump(0.005) < 13.0

    def test_jit_equals_eager(self, stop):
        shift = jnp.asarray([0.37, -1.6])
        eager = eqx.tree_at(lambda m: m.shift_px, stop, shift).shifted_transmission()
        np.testing.assert_allclose(
            np.asarray(_render_at(stop)(shift)),
            np.asarray(eager),
            rtol=0,
            atol=ROUNDOFF,
        )


class TestStage:
    def test_call_multiplies_the_field_and_the_adjoint_pairs(self, stop):
        grid = PixelGrid.pupil(NPIX)
        rng = np.random.default_rng(0)
        u = _field(grid, jnp.asarray(rng.normal(size=(NPIX, NPIX)) + 0j))
        v = _field(grid, jnp.asarray(rng.normal(size=(NPIX, NPIX)) + 0j))
        out = stop(u)
        np.testing.assert_array_equal(
            np.asarray(out.data), np.asarray(u.data * stop.shifted_transmission())
        )
        assert float(adjoint_defect(stop, u, v)) <= ROUNDOFF

    def test_prepare_renders_once_into_an_unshifted_sampled_optic(self, stop):
        moved = eqx.tree_at(lambda m: m.shift_px, stop, jnp.asarray([0.25, 0.5]))
        prepared = moved.prepare("lyot")
        assert isinstance(prepared, SampledOptic)
        assert prepared.shift_px is None
        np.testing.assert_array_equal(
            np.asarray(prepared.transmission), np.asarray(moved.shifted_transmission())
        )

    def test_a_planned_path_matches_the_unplanned_one_in_value_and_shift_gradient(
        self, stop, sampled
    ):
        """The planner leaves the geometric stop out of the window (it rests on the
        pupil stop in front), so the planned path equals the unplanned one to
        round-off in value and in the gradient with respect to the stop shift."""
        grid = PixelGrid.pupil(NPIX)
        focal = PixelGrid.regular((12, 12), 0.03, "arcsec").to_lod(
            TEST_FRAME.reference_wavelength_nm, TEST_FRAME
        )
        pupil = (np.asarray(stop.signed_distance_px) > -3.0).astype(float)
        path = OpticalPath(
            (
                Stage("pupil", SampledOptic(jnp.asarray(pupil), grid, PlaneKind.PUPIL)),
                Stage("lyot", stop),
                Stage("mft", Fraunhofer(grid, focal, on_undersampled="record")),
            )
        )
        planned = plan(path, PlanDomain(shift_bound_px=2.0))
        assert planned.stage("mft").window != ((0, NPIX), (0, NPIX))
        wavelength_nm = TEST_FRAME.reference_wavelength_nm
        field = _field(grid)

        def loss(model, shift):
            model = eqx.tree_at(lambda p: p.stage("lyot").shift_px, model, shift)
            data = model.at_wavelength(wavelength_nm).propagate(field)[0].data
            return jnp.sum(jnp.abs(data) ** 2)

        shift = jnp.asarray([0.7, -1.1])
        want = loss(path, shift)
        got = jax.jit(loss)(planned, shift)
        assert abs(float(got - want)) <= ROUNDOFF * float(want)
        grad_want = jax.grad(loss, argnums=1)(path, shift)
        grad_got = jax.jit(jax.grad(loss, argnums=1))(planned, shift)
        assert np.all(np.isfinite(np.asarray(grad_got)))
        np.testing.assert_allclose(
            np.asarray(grad_got), np.asarray(grad_want), rtol=GRAD_RTOL, atol=0
        )
        free = plan(path, PlanDomain(shift_bound_px=2.0, free=("lyot",)))
        assert abs(float(jax.jit(loss)(free, shift) - want)) <= ROUNDOFF * float(want)


class TestErrors:
    def _grid(self):
        return PixelGrid.pupil(NPIX)

    @pytest.mark.parametrize(
        ("transmission", "match"),
        [
            (np.zeros((NPIX, NPIX)), "no 0.5 crossing"),
            (np.ones((NPIX, NPIX)), "no 0.5 crossing"),
            (np.ones((NPIX, NPIX)) * (1 + 0j), "real transmission"),
            (np.ones((2, NPIX, NPIX)), "two-dimensional"),
            (np.ones((NPIX, NPIX - 1)), "does not match grid"),
            (np.full((NPIX, NPIX), np.nan), "finite"),
            (np.full((NPIX, NPIX), 2.0), r"\[0, 1\]"),
        ],
    )
    def test_bad_transmissions_are_refused(self, transmission, match):
        with pytest.raises(ValueError, match=match):
            GeometricStop.from_sampled(transmission, self._grid(), PlaneKind.PUPIL)

    def test_a_traced_transmission_is_refused(self, sampled):
        def build(t):
            return GeometricStop.from_sampled(t, self._grid(), PlaneKind.PUPIL)

        with pytest.raises(ValueError, match="concrete"):
            jax.jit(build)(jnp.asarray(sampled))

    def test_a_bad_shift_shape_or_band_is_refused(self, sampled, stop):
        with pytest.raises(ValueError, match="shift_px"):
            GeometricStop.from_sampled(
                sampled, self._grid(), PlaneKind.PUPIL, shift_px=jnp.zeros(3)
            )
        with pytest.raises(ValueError, match="band_px"):
            GeometricStop.from_sampled(
                sampled, self._grid(), PlaneKind.PUPIL, band_px=2.0
            )
        with pytest.raises(ValueError, match="does not match grid"):
            GeometricStop(stop.signed_distance_px, PixelGrid.pupil(32), PlaneKind.PUPIL)

    def test_a_field_in_the_wrong_plane_is_refused(self, stop):
        focal = Field(
            jnp.ones((NPIX, NPIX), dtype=complex),
            PixelGrid.pupil(NPIX),
            PlaneKind.FOCAL,
        )
        with pytest.raises(ValueError):
            stop(focal)
