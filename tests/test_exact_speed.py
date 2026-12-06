"""Exact speedups: row-pruned focal mask, cached science MFT, separable phasors.

Each fast form is compared with the operator it replaces on generic inputs (an
asymmetric aperture, a mask built from a half-plane, a strip, boxes and a varying
core), by forward value, real-pairing adjoint and autodiff.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import TEST_FRAME
from hwoutils.testing import ulps
from jax.test_util import check_grads
from optixstuff.grids import PixelGrid

from physicaloptix.core import Field, PlaneKind
from physicaloptix.elements import (
    FocalPlaneMask,
    SampledOptic,
    SampledPhaseScreen,
    mask_window,
    select_mask_transform,
)
from physicaloptix.sources import PointSource
from physicaloptix.transforms import Fraunhofer, fullband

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


def _stage(row_pruning, direct=False, seed=0):
    pupil = PixelGrid.pupil(NPUP)
    window = mask_window(pupil, OVERSAMPLE, frame=TEST_FRAME)
    transform = select_mask_transform(pupil, window, OVERSAMPLE, "fft")
    stage = FocalPlaneMask(
        transform=transform,
        transmission=jnp.asarray(_mask(window.shape[0], seed)),
        direct=direct,
    )
    return pupil, (stage.with_row_pruning() if row_pruning else stage)


def _field(pupil, seed=1):
    rng = np.random.default_rng(seed)
    data = rng.normal(size=(NPUP, NPUP)) + 1j * rng.normal(size=(NPUP, NPUP))
    return Field(jnp.asarray(data), pupil, PlaneKind.PUPIL)


class TestRowPrunedMask:
    """Fails if the direct full-band form or the constant-row split differs from
    the Babinet form beyond round-off, if its adjoint or derivatives break, or if
    the classification miscounts the rows that vary along x.
    """

    def test_row_classification_is_exact(self):
        """Only rows whose samples differ along x are marked as varying."""
        _, pruned = _stage(True)
        values = _mask(NPUP * OVERSAMPLE)
        expected = np.flatnonzero(np.any(values != values[:, :1], axis=1))
        np.testing.assert_array_equal(np.asarray(pruned.row_plan), expected)
        assert pruned.varying_rows() == len(expected) == 6

    @pytest.mark.parametrize("variant", ["direct", "pruned"])
    def test_forward_equals_babinet(self, variant):
        """Both fast forms reproduce ``E + B[(M - 1) F E]`` to round-off.

        Args:
            variant: ``direct`` (no row split) or ``pruned``.
        """
        pupil, reference = _stage(False)
        _, fast = _stage(variant == "pruned", direct=variant == "direct")
        field = _field(pupil)
        old, new = reference(field).data, fast(field).data
        n_ops = 8 * NPUP * OVERSAMPLE
        np.testing.assert_allclose(
            new, old, rtol=0, atol=float(ulps(n_ops, np.abs(old).max()))
        )
        assert new.shape == old.shape

    def test_mask_plane_is_unchanged(self):
        """``mask_plane`` keeps the full operator after pruning."""
        pupil, reference = _stage(False)
        _, pruned = _stage(True)
        field = _field(pupil)
        np.testing.assert_array_equal(
            pruned.mask_plane(field).data, reference.mask_plane(field).data
        )

    def test_real_pairing_adjoint(self):
        """``Re<v, T u> = Re<T^H v, u>`` for the linear pruned stage."""
        pupil, pruned = _stage(True)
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
        pupil, pruned = _stage(True)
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

    def test_pruning_needs_the_full_band_fft(self):
        """The MFT transform has no row structure to exploit."""
        pupil = PixelGrid.pupil(NPUP)
        window = mask_window(pupil, OVERSAMPLE, frame=TEST_FRAME)
        stage = FocalPlaneMask(
            transform=select_mask_transform(pupil, window, OVERSAMPLE, "mft"),
            transmission=jnp.asarray(_mask(window.shape[0])),
        )
        with pytest.raises(ValueError, match="full-band"):
            stage.with_row_pruning()


class TestCachedScienceMft:
    """Fails if a precomputed kernel or a pupil box changes the forward MFT, or if
    a boxed transform pretends to be adjoint.
    """

    @staticmethod
    def _setup():
        pupil = PixelGrid.pupil(64)
        focal = PixelGrid.regular((20, 20), 0.03, "arcsec").to_lod(
            TEST_FRAME.reference_wavelength_nm, TEST_FRAME
        )
        base = Fraunhofer(pupil, focal, on_undersampled="record")
        rng = np.random.default_rng(1)
        data = np.zeros((64, 64), complex)
        data[10:50, 6:40] = rng.normal(size=(40, 34)) + 1j * rng.normal(size=(40, 34))
        return pupil, base, Field(jnp.asarray(data), pupil, PlaneKind.PUPIL)

    @pytest.mark.parametrize("support", [None, ((10, 50), (6, 40)), ((8, 52), (4, 44))])
    def test_forward_equals_plain(self, support):
        """The cached and boxed forward equals the plain forward when the field is
        zero outside the box.

        Args:
            support: Pupil box ``((row0, row1), (col0, col1))`` or ``None``.
        """
        _, base, field = self._setup()
        plain = base.forward(field).data
        fast = base.cached(support).forward(field).data
        np.testing.assert_allclose(
            fast, plain, rtol=0, atol=float(ulps(4 * 64, np.abs(plain).max()))
        )

    def test_boxed_backward_is_refused_and_plain_backward_kept(self):
        """A box makes the transform forward-only; a plain cache keeps the adjoint."""
        _, base, field = self._setup()
        focal = base.forward(field)
        np.testing.assert_array_equal(
            base.cached().backward(focal).data, base.backward(focal).data
        )
        with pytest.raises(ValueError, match="forward-only"):
            base.cached(((10, 50), (6, 40))).backward(focal)

    def test_adjoint_and_gradient(self):
        """The cached forward has the real-pairing adjoint and exact derivatives."""
        pupil, base, field = self._setup()
        fast = base.cached(((10, 50), (6, 40)))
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

    def test_matmul_precision_option_runs_and_defaults_to_none(self):
        """The recorded option is accepted and leaves float64 results unchanged."""
        pupil, base, field = self._setup()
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

    def test_chromatic_reference_refuses_the_cache(self):
        """Kernel caching is for the achromatic transform."""
        pupil, base, _ = self._setup()
        with pytest.raises(ValueError, match="achromatic"):
            Fraunhofer(
                pupil,
                base.grid_out,
                on_undersampled="record",
                reference_wavelength_nm=500.0,
            ).cached()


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
    pre, post, bwd_in, bwd_out = fullband._ramps(n, n_full)
    c_n, c_full = (n - 1) / 2, (n_full - 1) / 2
    for ramp in (pre, post, bwd_in, bwd_out):
        np.testing.assert_allclose(np.abs(ramp), 1.0, rtol=0, atol=4e-16)
    const_post = np.exp(-2j * np.pi * ((c_n * c_full) % n_full) / n_full)
    const_pre = np.exp(2j * np.pi * ((c_n * c_full) % n_full) / n_full)
    np.testing.assert_allclose(post * bwd_in, const_post, rtol=0, atol=2e-15)
    np.testing.assert_allclose(pre * bwd_out, const_pre, rtol=0, atol=2e-15)
