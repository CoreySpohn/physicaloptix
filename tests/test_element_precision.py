"""Elements stay in 32 bits when the light is propagated in 32 bits."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import TEST_FRAME, mask_window, select_mask_transform
from hwoutils.leaves import canonical
from hwoutils.testing import assert_precision_closed, precision_pair, ulps
from hwoutils.transforms import shift_image
from optixstuff.grids import PixelGrid
from optixstuff.spectral import Band, Quadrature

from physicaloptix.core import Field, PlaneKind
from physicaloptix.core.stage import stage_norm_bound
from physicaloptix.elements import (
    DispersiveScreen,
    DispersiveTilt,
    FocalPlaneMask,
    ModeBasis,
    MultiScaleVortex,
    PhaseScreen,
    SampledOptic,
    SampledPhaseScreen,
)
from physicaloptix.transforms import FullBandFraunhofer


def _check(fn, args, n_ops):
    assert_precision_closed(fn, *canonical(args, precision="float32"))
    precision_pair(fn, args, bound=float(ulps(n_ops, np.float32(1))))


@pytest.fixture
def pupil():
    grid = PixelGrid.pupil(8)
    data = np.random.default_rng(0).normal(size=(2, *grid.shape))
    return Field(jnp.asarray(data[0] + 1j * data[1]), grid, PlaneKind.PUPIL)


@pytest.mark.parametrize("order", [None, 0, 1, 3])
def test_sampled_optic(pupil, order):
    """A shift accumulates up to 16 separable stencil weights and products.

    Two coordinate subtractions, cubic polynomials on each axis, a product
    of the weights and a multiply-add per tap bound the interpolation error.
    """
    samples = pupil.data
    if order is not None:
        samples = shift_image(samples, -0.2, 0.35, order=order)
    optic = SampledOptic(samples, pupil.grid, pupil.plane)
    taps = {None: 0, 0: 1, 1: 4, 3: 16}[order]
    _check(lambda op, field: op(field).data, (optic, pupil), 4 + 4 * taps)


@pytest.mark.parametrize("chromatic", [False, True], ids=["mono", "chromatic"])
@pytest.mark.parametrize("kind", ["sampled", "modal", "integer-modal", "dispersive"])
def test_phase_screen(pupil, kind, chromatic):
    """Two modes need four multiply-add roundings, then scale and exponentiate.

    Linear dispersion interpolation adds two subtractions, a division,
    product and sum. Sixteen roundings cover these and the final product
    for the sub-radian phases and order-one fields.
    """
    grid = pupil.grid
    table = jnp.array([450.0, 550.0])
    basis = ModeBasis(
        jnp.stack((pupil.data.real, pupil.data.imag)), jnp.array([1.0, 2.0])
    )
    if kind == "sampled":
        screen = SampledPhaseScreen(pupil.data.real, grid, wavelength_nm=510.0)
    elif kind in ("modal", "integer-modal"):
        if kind == "integer-modal":
            basis = ModeBasis(basis.B.astype(jnp.int32), basis.coeffs.astype(jnp.int32))
        screen = PhaseScreen(basis, grid, wavelength_nm=510.0)
    else:
        kernel = jnp.array([[0.01j, 0.02j], [0.03, 0.02]])
        screen = DispersiveScreen(basis, kernel, table, grid, wavelength_nm=510.0)
    if chromatic:
        rule = Quadrature.build((Band(460.0, 540.0),), order=2)
        pupil = Field(jnp.stack((pupil.data, 2 * pupil.data)), grid, pupil.plane, rule)
    _check(lambda op, field: op(field).data, (screen, pupil), 16)


def test_screen_components(pupil):
    """A dot takes a multiply-add per mode and interpolation uses five operations."""
    basis = ModeBasis(pupil.data.real[None], jnp.array([2.0]))
    screen = PhaseScreen(basis, pupil.grid, wavelength_nm=510.0)
    _check(lambda b: b.opd(), (basis,), 2 * basis.n_modes)
    _check(lambda op: op.opd(), (screen,), 2 * basis.n_modes)
    dispersion = DispersiveScreen(
        basis,
        jnp.array([[0.01j, 0.03j]]),
        jnp.array([450.0, 550.0]),
        pupil.grid,
        wavelength_nm=510.0,
    )
    narrow = canonical(dispersion, precision="float32").at_wavelength(520.0)
    assert narrow.kernel.dtype == jnp.complex64
    assert narrow.table_wavelengths_nm.dtype == jnp.float32
    queries = jnp.array([440.0, 510.0, 560.0])
    _check(lambda op, w: op.kernel_at(w), (dispersion, queries), 5)


def test_dispersive_tilt(pupil):
    """Two steps of the polynomial, two scales, a sum over axes and an exponential.

    The phases stay below two radians.
    """
    shift_arcsec = [[0.01, -0.02], [0.3, 0.1], [2.0, -1.0]]
    tilt = DispersiveTilt(
        shift_arcsec, reference_nm=500, diameter_m=6.0, grid=pupil.grid
    )
    _check(
        lambda op, nm: op.at_wavelength(nm).transmission, (tilt, jnp.array(530.0)), 16
    )


@pytest.mark.parametrize("transform", ["fft", "mft"])
@pytest.mark.parametrize("plane", ["mask", "lyot"])
def test_focal_mask(pupil, transform, plane):
    """A round trip uses two pupil and two focal dots plus the Babinet sum.

    The dense-dot operation count also bounds the log-depth FFT pair.
    The integer aperture tests the unit subtraction on a binary mask.
    """
    window = mask_window(pupil.grid, 2, frame=TEST_FRAME)
    pair = select_mask_transform(pupil.grid, window, 2, transform)
    mask = jnp.indices(window.shape, dtype=jnp.int32)[0] % 2
    stage = FocalPlaneMask(pair, mask)
    fn = FocalPlaneMask.__call__ if plane == "lyot" else FocalPlaneMask.mask_plane
    _check(fn, (stage, pupil), 4 * (pupil.grid.shape[0] + window.shape[0]) + 2)


def test_pupil_to_pupil(pupil):
    """Each level uses two pupil and two focal dots, plus a mask product.

    Allow one multiply and addition per term and one addition per level.
    """
    n = pupil.grid.shape[0]
    op = MultiScaleVortex.build(2, n, q=4, scaling_factor=2, window_size=4)
    cost = sum(4 * (n + u.size) + 2 for u, _ in op.levels)
    _check(lambda stage, field: stage(field).data, (op, pupil), cost)


@pytest.mark.parametrize("query", ["host", "device", "weak-device", "incident"])
def test_dispersive_wavelength_midpoint(pupil, query, precision):
    """A binary midpoint has exactly half the kernel and its phasor rounds once."""
    lo = np.float32(500)
    hi = np.nextafter(lo, np.float32(np.inf))
    midpoint = (float(lo) + float(hi)) / 2
    table = jnp.array([lo, hi])
    mode = jnp.ones((1, *pupil.grid.shape), dtype=jnp.float32)
    screen = DispersiveScreen(
        ModeBasis(mode, jnp.ones(1, dtype=jnp.float32)),
        jnp.array([[0, 1j]], dtype=jnp.complex64),
        table,
        pupil.grid,
        wavelength_nm=midpoint,
    )
    if query == "incident":

        def forward(s, field):
            return s(field).data

        args = (screen, Field(jnp.ones_like(pupil.data), pupil.grid, pupil.plane))
        expected = np.exp(0.5j)
    elif query in ("device", "weak-device"):
        forward = DispersiveScreen.kernel_at
        args = (
            screen,
            jnp.asarray(midpoint, dtype=precision if query == "device" else None),
        )
        expected = 0.5j
    else:

        def forward(s):
            return s.kernel_at([float(lo) - 1, midpoint, float(hi) + 1])

        args = (screen,)
        expected = [[0, 0.5j, 1j]]
    width = np.float32 if query == "host" else precision
    for run in (forward, jax.jit(forward)):
        value = run(*args)
        assert value.real.dtype == width
        np.testing.assert_allclose(
            value, expected, atol=float(ulps(1, np.ones((), dtype=width))), rtol=0
        )
    if query == "host":
        assert_precision_closed(forward, *args)


@pytest.mark.parametrize("kind", ["sampled", "focal", "vortex"])
def test_integer_minimum_transmission_gain(kind):
    grid = PixelGrid.pupil(2)
    plane = PlaneKind.PUPIL
    mask = jnp.array([[-128, 0], [0, 0]], dtype=jnp.int8)
    axis = jnp.array([-0.25, 0.25])
    focal = jnp.array([-0.5, 0.5])
    if kind == "sampled":
        op = SampledOptic(mask, grid, plane)
        incident = np.array([[1, 0], [0, 0]])
    else:
        if kind == "focal":
            op = FocalPlaneMask(FullBandFraunhofer(grid, TEST_FRAME, 1), mask)
        else:
            op = MultiScaleVortex(axis, ((focal, mask),), grid, plane, plane)
        # The inverse Fourier wave of the sole active focal pixel attains the norm.
        incident = np.exp(-1j * np.pi * (np.asarray(axis)[:, None] + np.asarray(axis)))
    field = Field(jnp.asarray(incident), grid, plane)
    measured = jnp.sqrt(op(field).energy() / field.energy())
    np.testing.assert_allclose(measured, 128, rtol=1e-6)
    assert 128 <= stage_norm_bound(op) * (1 + 1e-6)
