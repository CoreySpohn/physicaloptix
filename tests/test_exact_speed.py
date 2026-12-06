"""Exact speedups: row-pruned focal mask, cached and windowed MFT, separable phasors.

The fast forms are the behavior, not options. Each is compared with the operator it
replaces (the Babinet form of a mask built under ``jit``, where its transmission is
traced and cannot be classified; the uncached ``cmft_fwd``) on generic inputs (an
asymmetric aperture, a mask built from a half-plane, a strip, boxes and a varying
core), by forward value, real-pairing adjoint and autodiff.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import TEST_FRAME
from hwoutils.testing import ulps
from hypothesis import given, settings
from hypothesis import strategies as st
from jax.test_util import check_grads
from optixstuff.grids import PixelGrid

from physicaloptix.core import Field, PlaneKind
from physicaloptix.core.grid import grid_axis
from physicaloptix.elements import (
    CoordinateInversion,
    FocalPlaneMask,
    SampledOptic,
    SampledPhaseScreen,
    mask_window,
    select_mask_transform,
)
from physicaloptix.operators import (
    LinearOperator,
    adjoint_defect,
    apply,
    default_adjoint,
)
from physicaloptix.sources import PointSource
from physicaloptix.transforms import (
    Fraunhofer,
    Fresnel,
    FullBandFraunhofer,
    WindowedFraunhofer,
    cmft_fwd,
    fullband,
)

ADJOINT_TOL = 1e-11 if jax.config.jax_enable_x64 else 1e-5
needs_x64 = pytest.mark.skipif(
    not jax.config.jax_enable_x64, reason="derivative checks run in the float64 lane"
)
NPUP = 16
OVERSAMPLE = 2


def _mask(n_full, seed=0):
    """Rows that vary along x: a core block and a ragged strip; the rest constant."""
    rng = np.random.default_rng(seed)
    t = np.ones((n_full, n_full))
    t[: n_full // 8, :] = 0.0  # opaque band along the top edge
    t[n_full - 5 : n_full - 3, :] = 0.4  # constant strip
    t[10:13, 8:20] = 0.1  # box that stops short of the edge
    t[17:20, 12:19] = rng.uniform(0.2, 1.0, size=(3, 7))  # irregular core
    return t


def _window_and_transform(kind="fft"):
    pupil = PixelGrid.pupil(NPUP)
    window = mask_window(pupil, OVERSAMPLE, frame=TEST_FRAME)
    return pupil, window, select_mask_transform(pupil, window, OVERSAMPLE, kind)


def _babinet(transform, pupil):
    """The Babinet form: the mask is built under ``jit`` from a traced transmission."""

    @jax.jit
    def apply(data, transmission):
        mask = FocalPlaneMask(transform, transmission)
        assert mask.row_plan is None
        return mask(Field(data, pupil, PlaneKind.PUPIL)).data

    return apply


def _stage(seed=0):
    """The pruned mask (concrete transmission) and the Babinet reference."""
    pupil, window, transform = _window_and_transform()
    transmission = jnp.asarray(_mask(window.shape[0], seed))
    stage = FocalPlaneMask(transform=transform, transmission=transmission)
    return pupil, stage, _babinet(transform, pupil)


def _field(pupil, seed=1):
    rng = np.random.default_rng(seed)
    data = rng.normal(size=(NPUP, NPUP)) + 1j * rng.normal(size=(NPUP, NPUP))
    return Field(jnp.asarray(data), pupil, PlaneKind.PUPIL)


class TestRowPrunedMask:
    """Fails if the pruned full-band form differs from the Babinet form beyond
    round-off, if its adjoint or derivatives break, if the classification miscounts
    the rows that vary along x, or if a plan outlives the transmission it was made
    for without an error.
    """

    def test_row_classification_is_exact(self):
        """Only rows whose samples differ along x are marked as varying."""
        _, pruned, _ = _stage()
        values = _mask(NPUP * OVERSAMPLE)
        expected = np.flatnonzero(np.any(values != values[:, :1], axis=1))
        np.testing.assert_array_equal(np.asarray(pruned.row_plan), expected)
        assert pruned.varying_rows() == len(expected) == 6

    def test_forward_equals_babinet(self):
        """The pruned form reproduces ``E + B[(M - 1) F E]`` to round-off."""
        pupil, pruned, babinet = _stage()
        field = _field(pupil)
        old = babinet(field.data, pruned.transmission)
        new = pruned(field).data
        n_ops = 8 * NPUP * OVERSAMPLE
        np.testing.assert_allclose(
            new, old, rtol=0, atol=float(ulps(n_ops, np.abs(old).max()))
        )
        assert new.shape == old.shape

    def test_traced_transmission_keeps_the_babinet_form(self):
        """A mask built under ``jit`` has no row plan, and the MFT has none ever."""
        _, window, transform = _window_and_transform("mft")
        stage = FocalPlaneMask(transform, jnp.asarray(_mask(window.shape[0])))
        assert not isinstance(transform, FullBandFraunhofer)
        assert stage.row_plan is None
        assert stage.varying_rows() is None

    def test_mask_plane_is_unchanged(self):
        """``mask_plane`` is the full operator on a pruned mask."""
        pupil, pruned, _ = _stage()
        transform = pruned.transform

        @jax.jit
        def reference(data, transmission):
            mask = FocalPlaneMask(transform, transmission)
            return mask.mask_plane(Field(data, pupil, PlaneKind.PUPIL)).data

        field = _field(pupil)
        want = reference(field.data, pruned.transmission)
        np.testing.assert_allclose(
            pruned.mask_plane(field).data,
            want,
            rtol=0,
            atol=float(ulps(8 * NPUP * OVERSAMPLE, np.abs(want).max())),
        )

    def test_real_pairing_adjoint(self):
        """``Re<v, T u> = Re<T^H v, u>`` for the linear pruned stage."""
        pupil, pruned, _ = _stage()
        rng = np.random.default_rng(3)
        u = jnp.asarray(
            rng.normal(size=(NPUP, NPUP)) + 1j * rng.normal(size=(NPUP, NPUP))
        )
        v = jnp.asarray(
            rng.normal(size=(NPUP, NPUP)) + 1j * rng.normal(size=(NPUP, NPUP))
        )

        def apply(data):
            return pruned(Field(data, pupil, PlaneKind.PUPIL)).data

        transpose = jax.linear_transpose(apply, u)
        tv = jnp.conj(
            transpose(jnp.conj(v))[0]
        )  # Hermitian adjoint from the real pairing
        lhs = jnp.real(jnp.vdot(v, apply(u)))
        rhs = jnp.real(jnp.vdot(tv, u))
        assert abs(lhs - rhs) / (jnp.linalg.norm(u) * jnp.linalg.norm(v)) < ADJOINT_TOL

    @needs_x64
    def test_autodiff_through_all_modes(self):
        """grad, jvp, linearize and linear_transpose agree with finite differences."""
        pupil, pruned, _ = _stage()
        base = _field(pupil).data
        weight = jnp.asarray(np.random.default_rng(5).uniform(0.5, 1.5, base.shape))

        def loss(phase):
            field = Field(base * jnp.exp(1j * phase), pupil, PlaneKind.PUPIL)
            return jnp.sum(weight * jnp.abs(pruned(field).data) ** 2)

        phase = jnp.asarray(np.random.default_rng(6).normal(size=base.shape)) * 0.1
        check_grads(loss, (phase,), order=1, modes=("fwd", "rev"), atol=1e-6, rtol=1e-6)
        _, lin = jax.linearize(loss, phase)
        (back,) = jax.linear_transpose(lin, phase)(jnp.asarray(1.0))
        np.testing.assert_allclose(
            back, jax.grad(loss)(phase), rtol=1e-10, atol=1e-12 * np.abs(back).max()
        )
        tangent = jnp.asarray(np.random.default_rng(7).normal(size=base.shape))
        np.testing.assert_allclose(
            lin(tangent), jnp.vdot(back, tangent), rtol=1e-10, atol=0
        )

    @needs_x64
    def test_transmission_gradient_equals_babinet(self):
        """``grad`` with respect to every transmission entry, constant rows included,
        matches the Babinet form to round-off.
        """
        pupil, pruned, babinet = _stage()
        base = _field(pupil).data
        weight = jnp.asarray(np.random.default_rng(8).uniform(0.5, 1.5, base.shape))
        transform = pruned.transform

        def loss_pruned(transmission):
            mask = eqx.tree_at(lambda m: m.transmission, pruned, transmission)
            out = mask(Field(base, pupil, PlaneKind.PUPIL)).data
            return jnp.sum(weight * jnp.abs(out) ** 2)

        def loss_babinet(transmission):
            return jnp.sum(weight * jnp.abs(babinet(base, transmission)) ** 2)

        t0 = pruned.transmission
        got = jax.grad(loss_pruned)(t0)
        want = jax.grad(loss_babinet)(t0)
        assert transform is pruned.transform
        np.testing.assert_allclose(
            got, want, rtol=0, atol=1e-11 * float(np.abs(want).max())
        )
        # the constant rows are where the shortcut used to lose the gradient
        constant = np.setdiff1d(np.arange(t0.shape[0]), np.asarray(pruned.row_plan))
        assert np.abs(np.asarray(want)[constant, 1:]).max() > 0

    def test_stale_plan_raises(self):
        """A new varying row set by ``tree_at`` makes the call raise."""
        pupil, pruned, _ = _stage()
        other = jnp.asarray(_mask(NPUP * OVERSAMPLE)).at[20, 3].set(0.5)
        stale = eqx.tree_at(lambda m: m.transmission, pruned, other)
        with pytest.raises(ValueError, match="row plan"):
            stale(_field(pupil))

    def test_with_transmission_classifies_again(self):
        """``with_transmission`` re-classifies, and the result equals Babinet."""
        pupil, pruned, babinet = _stage()
        other = jnp.asarray(_mask(NPUP * OVERSAMPLE)).at[20, 3].set(0.5)
        fresh = pruned.with_transmission(other)
        assert fresh.varying_rows() == pruned.varying_rows() + 1
        field = _field(pupil)
        want = babinet(field.data, other)
        np.testing.assert_allclose(
            fresh(field).data,
            want,
            rtol=0,
            atol=float(ulps(8 * NPUP * OVERSAMPLE, np.abs(want).max())),
        )

    def test_plan_listing_extra_rows_is_still_valid(self):
        """A transmission that lost a varying row (for example after a precision
        cast) keeps working with the older, larger plan.
        """
        pupil, pruned, babinet = _stage()
        flat = np.asarray(pruned.transmission).copy()
        flat[17:20, :] = flat[17:20, :1]
        fewer = eqx.tree_at(lambda m: m.transmission, pruned, jnp.asarray(flat))
        field = _field(pupil)
        want = babinet(field.data, jnp.asarray(flat))
        np.testing.assert_allclose(
            fewer(field).data,
            want,
            rtol=0,
            atol=float(ulps(8 * NPUP * OVERSAMPLE, np.abs(want).max())),
        )


def _science_setup():
    pupil = PixelGrid.pupil(64)
    focal = PixelGrid.regular((20, 20), 0.03, "arcsec").to_lod(
        TEST_FRAME.reference_wavelength_nm, TEST_FRAME
    )
    base = Fraunhofer(pupil, focal, on_undersampled="record")
    rng = np.random.default_rng(1)
    data = np.zeros((64, 64), complex)
    data[10:50, 6:40] = rng.normal(size=(40, 34)) + 1j * rng.normal(size=(40, 34))
    return pupil, base, Field(jnp.asarray(data), pupil, PlaneKind.PUPIL)


class TestCachedMft:
    """Fails if the kernel built at construction changes the forward MFT, loses the
    adjoint, or is built for a chromatic transform.
    """

    def test_forward_equals_uncached_cmft(self):
        """The cached kernel forward equals ``cmft_fwd`` on the same coordinates."""
        pupil, base, field = _science_setup()
        plain = cmft_fwd(
            field.data, grid_axis(pupil), jnp.asarray(grid_axis(base.grid_out))
        )
        np.testing.assert_allclose(
            base.forward(field).data,
            plain,
            rtol=0,
            atol=float(ulps(4 * 64, np.abs(plain).max())),
        )

    def test_backward_is_the_adjoint_pair(self):
        """The cached forward and the backward keep the fixed-grid adjoint pairing."""
        pupil, base, field = _science_setup()
        rng = np.random.default_rng(4)
        v = Field(
            jnp.asarray(rng.normal(size=(20, 20)) + 1j * rng.normal(size=(20, 20))),
            base.grid_out,
            PlaneKind.FOCAL,
        )
        lhs = base.grid_out.pixel_area * jnp.vdot(base.forward(field).data, v.data)
        rhs = pupil.pixel_area * jnp.vdot(field.data, base.backward(v).data)
        np.testing.assert_allclose(lhs, rhs, rtol=100 * float(ulps(1, 1.0)), atol=0)

    def test_matmul_precision_option_runs_and_defaults_to_none(self):
        """The recorded option is accepted and leaves float64 results unchanged."""
        pupil, base, field = _science_setup()
        assert base.matmul_precision is None
        high = Fraunhofer(
            pupil,
            base.grid_out,
            on_undersampled="record",
            matmul_precision=jax.lax.Precision.HIGHEST,
        )
        want = base.forward(field).data
        np.testing.assert_allclose(
            high.forward(field).data,
            want,
            rtol=0,
            atol=float(ulps(4 * 64, np.abs(want).max())),
        )

    def test_kernel_follows_the_requested_precision(self):
        """A builder's ``dtype`` sets the kernel precision, not the process."""
        pupil, base, _ = _science_setup()
        single = Fraunhofer(
            pupil, base.grid_out, on_undersampled="record", dtype=np.float32
        )
        assert single.kernel.dtype == np.complex64
        assert WindowedFraunhofer(single, ((0, 64), (0, 64))).kernel_y.dtype == (
            np.complex64
        )

    def test_chromatic_reference_has_no_cached_kernel(self):
        """A reference wavelength makes the kernel depend on the wavelength."""
        pupil, base, _ = _science_setup()
        chromatic = Fraunhofer(
            pupil,
            base.grid_out,
            on_undersampled="record",
            reference_wavelength_nm=500.0,
        )
        assert chromatic.kernel is None
        assert base.kernel is not None


class TestWindowedMft:
    """Fails if a pupil window changes the forward MFT of a field that is zero
    outside it, if the type grows a backward, or if its adjoint or gradient break.
    """

    @pytest.mark.parametrize("window", [((10, 50), (6, 40)), ((8, 52), (4, 44))])
    def test_forward_equals_full_sum(self, window):
        """The windowed forward equals the full forward when the field is zero
        outside the window.

        Args:
            window: Pupil window ``((row0, row1), (col0, col1))``.
        """
        _, base, field = _science_setup()
        plain = base.forward(field).data
        fast = WindowedFraunhofer(base, window).forward(field).data
        np.testing.assert_allclose(
            fast, plain, rtol=0, atol=float(ulps(4 * 64, np.abs(plain).max()))
        )

    def test_content_outside_the_window_is_dropped(self):
        """A field with content outside the window loses exactly that content."""
        pupil, base, field = _science_setup()
        window = ((10, 40), (6, 30))
        cropped = np.zeros((64, 64), complex)
        cropped[10:40, 6:30] = np.asarray(field.data)[10:40, 6:30]
        want = base.forward(Field(jnp.asarray(cropped), pupil, PlaneKind.PUPIL)).data
        got = WindowedFraunhofer(base, window).forward(field).data
        np.testing.assert_allclose(
            got, want, rtol=0, atol=float(ulps(4 * 64, np.abs(want).max()))
        )

    def test_is_forward_only(self):
        """There is no ``backward`` to mistake for the restricted forward's adjoint."""
        _, base, _ = _science_setup()
        assert not hasattr(WindowedFraunhofer(base, ((10, 50), (6, 40))), "backward")

    def test_adjoint_and_gradient(self):
        """The windowed forward has the real-pairing adjoint and exact derivatives."""
        pupil, base, field = _science_setup()
        fast = WindowedFraunhofer(base, ((10, 50), (6, 40)))
        rng = np.random.default_rng(2)
        v = jnp.asarray(rng.normal(size=(20, 20)) + 1j * rng.normal(size=(20, 20)))

        def apply(data):
            return fast.forward(Field(data, pupil, PlaneKind.PUPIL)).data

        transpose = jax.linear_transpose(apply, field.data)
        lhs = jnp.real(jnp.vdot(v, apply(field.data)))
        rhs = jnp.real(jnp.vdot(jnp.conj(transpose(jnp.conj(v))[0]), field.data))
        assert (
            abs(lhs - rhs) / (jnp.linalg.norm(field.data) * jnp.linalg.norm(v))
            < ADJOINT_TOL
        )
        if jax.config.jax_enable_x64:
            check_grads(
                lambda d: jnp.sum(jnp.abs(apply(d)) ** 2),
                (field.data,),
                order=1,
                modes=("fwd", "rev"),
                atol=1e-6,
                rtol=1e-6,
            )

    def test_refuses_a_chromatic_transform_and_a_bad_window(self):
        """The window is for the achromatic transform and must lie in the grid."""
        pupil, base, _ = _science_setup()
        chromatic = Fraunhofer(
            pupil,
            base.grid_out,
            on_undersampled="record",
            reference_wavelength_nm=500.0,
        )
        with pytest.raises(ValueError, match="achromatic"):
            WindowedFraunhofer(chromatic, ((0, 64), (0, 64)))
        with pytest.raises(ValueError, match="outside"):
            WindowedFraunhofer(base, ((10, 70), (0, 64)))


class TestPhasorChain:
    """Fails if the separable tilt, the cosine-sine phasor or the bound Lyot shift
    differs from the expression it replaces.
    """

    def test_separable_tilt_equals_the_two_dimensional_exponential(self):
        """The outer product of two phasors equals ``exp(2 pi i (px x + py y))``."""
        pupil = PixelGrid.pupil(NPUP)
        entrance = _field(pupil, 7)
        source = PointSource(jnp.asarray([0.31, -0.22]), jnp.asarray(1.0), None)
        got = source.entrance_field(entrance, 4400.0, 6.5, (1, -1)).data
        x = (np.arange(NPUP) - (NPUP - 1) / 2) / NPUP
        lod = np.asarray(source.position_arcsec) / 206264.80624709636 * 6.5 / 4.4e-6
        px, py = np.array([1, -1]) * lod
        want = entrance.data * np.exp(2j * np.pi * (px * x[None, :] + py * x[:, None]))
        np.testing.assert_allclose(
            got, want, rtol=0, atol=float(ulps(16, np.abs(want).max()))
        )

    def test_phase_screen_matches_exp(self):
        """``cos + i sin`` of the phase equals ``exp(i phase)``."""
        pupil = PixelGrid.pupil(NPUP)
        opd = jnp.asarray(np.random.default_rng(8).normal(size=(NPUP, NPUP)) * 30.0)
        screen = SampledPhaseScreen(opd, pupil).at_wavelength(4400.0)
        field = _field(pupil, 9)
        got = screen(field).data
        want = field.data * jnp.exp(1j * (opd / 4400.0) * 2.0 * jnp.pi)
        np.testing.assert_allclose(got, want, rtol=0, atol=float(ulps(16, 4.0)))

    def test_bound_shift_applies_the_same_transmission(self):
        """``bind_shift`` computes the shifted stop once; the product is unchanged."""
        pupil = PixelGrid.pupil(NPUP)
        stop = jnp.asarray(
            (np.hypot(*np.indices((NPUP, NPUP)) - 7.5) < 6).astype(float)
        )
        optic = SampledOptic(
            transmission=stop,
            grid=pupil,
            plane=PlaneKind.PUPIL,
            shift_px=jnp.asarray([0.7, -1.3]),
        )
        field = _field(pupil, 10)
        bound = optic.bind_shift()
        assert bound.shift_px is None
        np.testing.assert_array_equal(bound(field).data, optic(field).data)


@pytest.mark.parametrize(("n", "n_full"), [(16, 32), (255, 1020), (1024, 2048)])
def test_ramps_cancel_to_roundoff(n, n_full):
    """The forward and backward ramps cancel to a constant at every index.

    ``post[k] bwd_in[k]`` and ``pre[j] bwd_out[j]`` are the exact constants
    ``exp(-+2j pi c_n c_full / N)``; the direct full-band form relies on that. Phase
    arguments reduced in integer arithmetic keep the residual at a few ulp however
    large the index product ``(k - c_full)(j - c_n)`` grows.
    """
    pre, post, bwd_in, bwd_out = fullband.ramps(n, n_full)
    c_n, c_full = (n - 1) / 2, (n_full - 1) / 2
    for ramp in (pre, post, bwd_in, bwd_out):
        np.testing.assert_allclose(np.abs(ramp), 1.0, rtol=0, atol=4e-16)
    const_post = np.exp(-2j * np.pi * ((c_n * c_full) % n_full) / n_full)
    const_pre = np.exp(2j * np.pi * ((c_n * c_full) % n_full) / n_full)
    np.testing.assert_allclose(post * bwd_in, const_post, rtol=0, atol=2e-15)
    np.testing.assert_allclose(pre * bwd_out, const_pre, rtol=0, atol=2e-15)


DOT_TOL = 1e-13 if jax.config.jax_enable_x64 else 1e-5


def _random_field(grid, plane, seed):
    rng = np.random.default_rng(seed)
    shape = grid.shape
    data = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    return Field(jnp.asarray(data), grid, plane)


def _focal(m, pitch_arcsec):
    return PixelGrid.regular((m, m), pitch_arcsec, "arcsec").to_lod(
        TEST_FRAME.reference_wavelength_nm, TEST_FRAME
    )


def _contract_ops():
    """Every stage that declares an adjoint, on grids of unequal size and cell area.

    Returns:
        ``{name: (op, input_field, output_field)}``; the output field is a random
        field in the output plane, the argument of the adjoint.
    """
    rng = np.random.default_rng(5)
    pupil = PixelGrid.pupil(12)
    focal = _focal(9, 0.05)
    base = Fraunhofer(pupil, focal, on_undersampled="record")
    window = mask_window(pupil, OVERSAMPLE, frame=TEST_FRAME, extent_lod=6.0)
    complex_mask = jnp.asarray(
        rng.uniform(0.2, 1.0, (24, 24))
        * np.exp(2j * np.pi * rng.uniform(size=(24, 24)))
    )
    pruned = np.ones((24, 24), complex)
    pruned[:3] = 0.0
    pruned[10:13, 8:20] = 0.3 * np.exp(0.7j)
    pruned[17:20, 12:19] = complex_mask[17:20, 12:19]
    optic = SampledOptic(
        jnp.asarray(
            rng.uniform(0.0, 1.0, (12, 12)) * np.exp(1j * rng.uniform(size=(12, 12)))
        ),
        pupil,
        PlaneKind.PUPIL,
        shift_px=jnp.asarray([0.6, -1.4]),
    )
    fresnel = Fresnel(
        grid=pupil,
        distance_m=0.02,
        beam_diameter_m=0.01,
        wavelength_nm=500.0,
        plane_in=PlaneKind.PUPIL,
        plane_out=PlaneKind.INTERMEDIATE,
        on_undersampled="record",
    )
    stages = {
        "fraunhofer": (base, pupil, PlaneKind.PUPIL, base.grid_out, PlaneKind.FOCAL),
        "windowed": (
            WindowedFraunhofer(base, ((2, 11), (1, 8))),
            pupil,
            PlaneKind.PUPIL,
            focal,
            PlaneKind.FOCAL,
        ),
        "full_band": (
            FullBandFraunhofer(pupil, TEST_FRAME, OVERSAMPLE),
            pupil,
            PlaneKind.PUPIL,
            FullBandFraunhofer(pupil, TEST_FRAME, OVERSAMPLE).grid_out,
            PlaneKind.FOCAL,
        ),
        "fresnel": (fresnel, pupil, PlaneKind.PUPIL, pupil, PlaneKind.INTERMEDIATE),
        "sampled_optic": (optic, pupil, PlaneKind.PUPIL, pupil, PlaneKind.PUPIL),
        "inversion": (
            CoordinateInversion(grid=pupil, axis="y"),
            pupil,
            PlaneKind.PUPIL,
            pupil,
            PlaneKind.PUPIL,
        ),
        "mask_pruned_fft": (
            FocalPlaneMask(
                select_mask_transform(
                    pupil, mask_window(pupil, OVERSAMPLE, frame=TEST_FRAME), OVERSAMPLE
                ),
                jnp.asarray(pruned),
            ),
            pupil,
            PlaneKind.PUPIL,
            pupil,
            PlaneKind.PUPIL,
        ),
        "mask_dense_window": (
            FocalPlaneMask(
                Fraunhofer(pupil, window, on_undersampled="record"),
                complex_mask[:12, :12],
            ),
            pupil,
            PlaneKind.PUPIL,
            pupil,
            PlaneKind.PUPIL,
        ),
    }
    return {
        name: (op, _random_field(g_in, p_in, 1), _random_field(g_out, p_out, 2))
        for name, (op, g_in, p_in, g_out, p_out) in stages.items()
    }


class TestAdjointContract:
    """Fails if a stage's declared adjoint is not the weighted adjoint of its forward,
    or differs from the transpose JAX derives for the same stage.
    """

    @pytest.mark.parametrize("name", list(_contract_ops()))
    def test_dot_identity_and_agreement_with_the_derived_transpose(self, name):
        """``<v, T u> = <T* v, u>`` to the lane floor on grids of unequal size and cell
        area, and ``T* v`` equals ``default_adjoint`` (``jax.linear_transpose``).

        Args:
            name: Stage key of ``_contract_ops``.
        """
        op, u, v = _contract_ops()[name]
        assert isinstance(op, LinearOperator)
        assert adjoint_defect(op, u, v) < DOT_TOL
        explicit = op.adjoint(v).data
        derived = default_adjoint(op, u, v).data
        np.testing.assert_allclose(
            explicit,
            derived,
            rtol=0,
            atol=float(ulps(4 * 64, np.abs(derived).max())),
        )
        assert apply(op, u).grid is not None

    @settings(max_examples=15, deadline=None)
    @given(
        n_in=st.integers(8, 14),
        n_out=st.integers(5, 12),
        pitch=st.floats(0.02, 0.09),
        rows=st.tuples(st.integers(0, 3), st.integers(4, 8)),
        cols=st.tuples(st.integers(0, 3), st.integers(4, 8)),
    )
    def test_property_non_square_windowed_and_dense_transform(
        self, n_in, n_out, pitch, rows, cols
    ):
        """The weighted dot identity holds for any grid sizes, cell areas and a
        rectangular window of the Fourier transform.

        Args:
            n_in: Pupil samples per side.
            n_out: Focal samples per side.
            pitch: Focal pitch in arcsec.
            rows: Window row range.
            cols: Window column range.
        """
        pupil = PixelGrid.pupil(n_in)
        focal = _focal(n_out, pitch)
        base = Fraunhofer(pupil, focal, on_undersampled="record")
        u = _random_field(pupil, PlaneKind.PUPIL, 3)
        v = _random_field(focal, PlaneKind.FOCAL, 4)
        window = WindowedFraunhofer(base, (rows, cols))
        assert adjoint_defect(base, u, v) < DOT_TOL
        assert adjoint_defect(window, u, v) < DOT_TOL
