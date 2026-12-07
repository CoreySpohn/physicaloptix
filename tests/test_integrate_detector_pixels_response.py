"""Charge collection, registration, and spatial frequencies of detector pixels."""

import dataclasses

import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import TEST_FRAME, as_image
from hwoutils import correlate_separable
from hwoutils.transforms import shift_image
from optixstuff.grids import (
    Image,
    Measure,
    PixelGrid,
    footprint_overlap,
    integrate_footprints,
)

from physicaloptix.sources import integrate_detector_pixels

SHIFT_PX = (0.3, -0.45)
CUTOFF = 0.38
PERIOD = 50
HALO = 2  # Detector pixels covering the support of the cubic and diffusion kernels.
ERROR_BUDGET = {"white_response_power": 1e-3}
assert sum(ERROR_BUDGET.values()) <= 1e-3


def _gaussian_kernel(sigma):
    offsets = np.arange(-3, 4)
    weights = np.exp(-0.5 * (offsets / sigma) ** 2)
    return weights / weights.sum()


@vv.case("detector-pixel-charge", "code-verification", basis="exact-algebra")
@pytest.mark.parametrize(
    ("diffuse", "shift"), [(True, None), (False, SHIFT_PX), (True, SHIFT_PX)]
)
def test_interior_charge_is_conserved(diffuse, shift, record_property):
    """The illuminated patch has room for both the kernel and the displacement."""
    data = np.zeros((24, 24))
    data[6:17, 6:18] = np.random.default_rng(0).uniform(size=(11, 12))
    source = as_image(data)
    kernel = (_gaussian_kernel(0.8), _gaussian_kernel(1.1)) if diffuse else None
    result = integrate_detector_pixels(source, 3, kernel=kernel, shift_px=shift)
    # Sum in host double precision to isolate rounding during charge collection.
    total = np.sum(np.asarray(source.data), dtype=float)
    error = abs(np.sum(np.asarray(result.data), dtype=float) - total)
    error_ulps = error / np.spacing(result.data.dtype.type(total))
    record_property("total_charge_error_ulps", float(error_ulps))
    assert error_ulps <= 8


@vv.case("detector-pixel-weights", "code-verification", basis="exact-algebra")
@pytest.mark.float64_only(reason="generalized footprint agreement at 1e-13 relative")
@pytest.mark.parametrize("shift", [(0, 0), (0.25, -0.375)])
def test_generalized_footprint_weights(shift, record_property):
    """Count equal-area pieces in each detector pixel and accumulate input weights."""
    size, q = 8, 2
    source = as_image(np.arange(1, size**2 + 1).reshape(size, size))
    ky, kx = np.array([0.1, 0.3, 0.6]), np.array([0.05, 0.15, 0.2, 0.35, 0.25])
    detector_size = size // q
    weights = np.zeros((detector_size**2, size**2))
    # Eighths of a detector pixel tile both displaced edges and input cells.
    sub = 8
    for y, x in np.ndindex((detector_size * sub,) * 2):
        cy = (y - round(sub * shift[0])) * q // sub
        cx = (x - round(sub * shift[1])) * q // sub
        if 0 <= cy < size and 0 <= cx < size:
            pixel = (y // sub) * detector_size + x // sub
            for j, wy in enumerate(ky):
                for i, wx in enumerate(kx):
                    sy, sx = cy + j - len(ky) // 2, cx + i - len(kx) // 2
                    if 0 <= sy < size and 0 <= sx < size:
                        weights[pixel, sy * size + sx] += wy * wx * (q / sub) ** 2
    expected = weights @ np.asarray(source.data).ravel()
    actual = integrate_detector_pixels(source, q, kernel=(ky, kx), shift_px=shift)
    relative = np.max(abs(np.asarray(actual.data).ravel() / expected - 1))
    record_property("max_relative_error", float(relative))
    assert relative <= 1e-13


def _mode_integrals(size, q, shift=(0.0, 0.0)):
    """Exact square-cell integrals of periodic Fourier modes, including a halo."""
    width = 1 / q
    coord = (np.arange((size + 2 * HALO) * q) + 0.5) * width - HALO
    y, x = coord[:, None] - shift[0], coord[None, :] - shift[1]
    density = np.ones((len(y), x.size))
    for my, mx, amplitude, phase in (
        (19, 0, 0.30, 0.2),
        (0, 17, 0.12, 0.7),
        (5, -9, 0.08, 1.1),
    ):
        fy, fx = my / PERIOD, mx / PERIOD
        wave = np.cos(2 * np.pi * (fy * y + fx * x) + phase)
        density += amplitude * np.sinc(fy * width) * np.sinc(fx * width) * wave
    return density * width**2


def _interior(data):
    return np.asarray(data)[HALO:-HALO, HALO:-HALO]


def _mode_image(size, q):
    """Keep the physical detector pitch fixed at one arcsecond on refinement."""
    data = _mode_integrals(size, q)
    grid = PixelGrid.regular(data.shape, 1 / q, "arcsec")
    return Image(data, grid, (), Measure.integral(), "stellar_flux_fraction")


@pytest.fixture(scope="module")
def registration_errors():
    expected = _interior(_mode_integrals(PERIOD, 1, SHIFT_PX))
    errors = []
    for q in (2, 4, 8, 16):
        source = _mode_image(PERIOD, q)
        result = integrate_detector_pixels(source, q, shift_px=SHIFT_PX)
        errors.append(np.max(abs(_interior(result.data) - expected)))
    return np.array(errors)


@vv.case(
    "detector-pixel-registration",
    "solution-verification",
    refined_parameter="oversample",
    basis="exact-algebra",
)
def test_shifted_footprint_convergence(registration_errors, record_property):
    """Fit the maximum-error order across all four subpixel edge phases."""
    order = -np.polyfit(np.log2([2, 4, 8, 16]), np.log2(registration_errors), 1)[0]
    record_property("max_errors", registration_errors.tolist())
    record_property("observed_order", float(order))
    assert np.all(np.diff(registration_errors) < 0)
    assert order >= 1.9


@vv.case("detector-pixel-cubic-shift", "code-verification", basis="mutation")
def test_cubic_shift_after_collection(registration_errors, record_property):
    """Compare both routes on the same full period with exact pixel integrals."""
    source = _mode_image(PERIOD, 16)
    plain = integrate_detector_pixels(source, 16)
    cubic = shift_image(plain.data, *SHIFT_PX, order=3)
    expected = _interior(_mode_integrals(PERIOD, 1, SHIFT_PX))
    error = np.max(abs(_interior(cubic) - expected))
    record_property("cubic_max_error", float(error))
    record_property("cubic_to_footprint", float(error / registration_errors[-1]))
    assert error > 10 * registration_errors[-1]
    # The mutant must still register in the right direction and by the right
    # amount: nearer the exact result than leaving the image unshifted.
    unshifted = np.max(abs(_interior(plain.data) - expected))
    reversed_shift = shift_image(plain.data, *(-np.array(SHIFT_PX)), order=3)
    reversed_error = np.max(abs(_interior(reversed_shift) - expected))
    assert error < unshifted / 2
    assert error < reversed_error / 2


@vv.case("detector-pixel-cutoff", "code-verification", basis="monte-carlo")
@pytest.mark.float64_only(reason="above-cutoff power fraction below 1e-20")
def test_above_cutoff_power(record_property):
    """Stationary filters preserve the band limit in a complete periodic window.

    White Gaussian gains add equal expected power to every Fourier bin. For
    the high-pass projector P and diagonal signal D, the noise quadratic form
    has matrix D P D with norm <= max(signal**2) and trace equal to the
    out-of-band fraction times sum(signal**2).
    """
    size, q = 10 * PERIOD, 2
    source = _mode_image(size, q)
    plain = integrate_detector_pixels(source, q)
    gaussian = _gaussian_kernel(0.9)
    diffuse = integrate_detector_pixels(source, q, kernel=(gaussian, gaussian))
    taps = np.array([0.02, 0.96, 0.02])
    coupled = correlate_separable(plain.data, taps, taps)
    frequency = np.fft.fftfreq(size)
    above = np.hypot(frequency[:, None], frequency[None, :]) > CUTOFF

    def share(image):
        power = abs(np.fft.fft2(image)) ** 2
        return power[above].sum() / power.sum()

    for name, image in (
        ("top_hat", plain.data),
        ("diffusion", diffuse.data),
        ("coupling", coupled),
    ):
        fraction = share(_interior(image))
        record_property(name, float(fraction))
        assert fraction < 1e-20

    signal = _interior(plain.data)
    sigma = 0.01
    expected = above.mean() * sigma**2 / (1 + sigma**2)
    # Gaussian quadratic-form tails for high-band and total noise power,
    # plus a Gaussian tail for the signal-noise cross term (six tails).
    t = np.log(6 / ERROR_BUDGET["white_response_power"])
    peak_fraction = np.max(signal**2) / np.sum(signal**2)

    def relative_bound(share_of_bins):
        a = peak_fraction * t / share_of_bins
        return 2 * (np.sqrt(a) + a)

    numerator = relative_bound(above.mean())
    denominator = (
        sigma**2 * relative_bound(1) + 2 * sigma * np.sqrt(2 * t * peak_fraction)
    ) / (1 + sigma**2)
    assert (numerator + denominator) / (1 - denominator) <= 0.05
    response = np.random.default_rng(0).normal(0, sigma, signal.shape)
    measured = share(signal * (1 + response))
    record_property("white_expected", float(expected))
    record_property("white_measured", float(measured))
    assert abs(measured / expected - 1) <= 0.05


@vv.regression
@pytest.mark.parametrize("shift", [None, SHIFT_PX])
@pytest.mark.parametrize(
    ("q", "reconstruction"), [(1, "band_limited"), (3, "band_limited"), (3, "cubic")]
)
def test_concrete_pixels_match_original_formula(q, reconstruction, shift):
    """Compare output bits and image metadata for a noncentral optical axis."""
    source = as_image(np.random.default_rng(0).uniform(size=(12, 12)))
    source = dataclasses.replace(
        source,
        grid=PixelGrid.regular(
            (12, 12), 0.17, "lod", center=(3.25, 6.75), frame=TEST_FRAME
        ),
        reconstruction=reconstruction,
    )
    grid = dataclasses.replace(
        source.grid,
        shape=(12 // q, 12 // q),
        center_x=(source.grid.center_x + 0.5) / q - 0.5,
        center_y=(source.grid.center_y + 0.5) / q - 0.5,
        basis=tuple(tuple(v * q for v in row) for row in source.grid.basis),
    )
    footprints = grid
    if shift is not None:
        dy, dx = map(float, shift)
        footprints = dataclasses.replace(
            grid, center_x=grid.center_x + dx, center_y=grid.center_y + dy
        )
    expected = integrate_footprints(source, footprint_overlap(source.grid, footprints))
    expected = dataclasses.replace(
        expected,
        grid=grid,
        reconstruction=(
            "linear" if q > 1 and reconstruction == "band_limited" else reconstruction
        ),
    )
    actual = integrate_detector_pixels(source, q, shift_px=shift)
    assert np.asarray(actual.data).dtype == np.asarray(expected.data).dtype
    assert np.asarray(actual.data).tobytes() == np.asarray(expected.data).tobytes()
    assert actual.tree_flatten()[1] == expected.tree_flatten()[1]


@vv.regression
def test_default_pixels_are_exact_block_sums():
    """Integer-valued samples make block sums exact in every summation order.

    The oracle is a NumPy reshape-and-sum, so the default route cannot drift
    with the footprint collector it calls.
    """
    q = 3
    data = np.arange(12 * 12, dtype=float).reshape(12, 12)
    expected = data.reshape(4, q, 4, q).sum(axis=(1, 3))
    actual = np.asarray(integrate_detector_pixels(as_image(data), q).data)
    assert actual.tobytes() == expected.astype(actual.dtype).tobytes()


@pytest.mark.float64_only(reason="a float32 kernel on a float64 image needs x64")
def test_kernel_is_checked_in_image_precision():
    """Float32 weights sum to 1 + 1e-8 once applied to a float64 image."""
    taps = np.array([0.1, 0.8, 0.1], dtype=np.float32)
    source = as_image(np.eye(5))
    single = dataclasses.replace(source, data=jnp.asarray(source.data, jnp.float32))
    integrate_detector_pixels(single, 1, kernel=(taps, np.ones(1, np.float32)))
    with pytest.raises(ValueError, match="image precision"):
        integrate_detector_pixels(source, 1, kernel=(taps, np.ones(1)))


@pytest.mark.parametrize(
    "kernel",
    [
        (np.ones(1),),
        (np.ones((1, 3)), np.ones(1)),
        (np.ones(1), np.ones(2) / 2),
        (np.ones(1, dtype=int), np.ones(1)),
        (np.ones(1), np.array([0.5])),
        (np.array([np.nan]), np.ones(1)),
    ],
)
def test_invalid_kernel(kernel):
    with pytest.raises(ValueError, match="kernel"):
        integrate_detector_pixels(as_image(np.ones((4, 4))), 2, kernel=kernel)


@pytest.mark.parametrize("shift", [(0.0,), (0, np.inf), (0, 1j)])
def test_invalid_shift(shift):
    with pytest.raises(ValueError, match="shift_px"):
        integrate_detector_pixels(as_image(np.ones((4, 4))), 2, shift_px=shift)


@pytest.mark.parametrize(
    "shift", [np.zeros((2, 1)), np.zeros(2, bool), np.zeros(2, complex)]
)
def test_invalid_traced_shift(shift):
    source = as_image(np.ones((4, 4)))
    with pytest.raises(ValueError, match="shift_px must be a pair"):
        jax.jit(lambda s: integrate_detector_pixels(source, 2, shift_px=s))(shift)


def test_traced_kernel_with_fixed_shift():
    """A unit impulse measures the center tap and its derivative exactly."""
    source = as_image(np.eye(5)[2, :, None] * np.eye(5)[2, None, :])

    @jax.jit
    @jax.value_and_grad
    def response(t):
        taps = jnp.stack((t, 1 - 2 * t, t))
        result = integrate_detector_pixels(
            source, 1, kernel=(taps, jnp.ones(1)), shift_px=(1.0, -1.0)
        )
        return result.data[3, 1]

    np.testing.assert_array_equal(response(0.125), [0.75, -2.0])


@vv.case("detector-pixel-registration-sign", "code-verification", basis="exact-algebra")
@pytest.mark.parametrize("q", [1, 3])
@pytest.mark.parametrize("shift", [(1, -2), (-2, 1)])
def test_whole_pixel_shift_matches_shift_image(q, shift):
    """Whole-pixel registration moves content as ``shift_image`` does.

    The two routes share no code, and the shifts differ in sign and magnitude
    by axis, so a flipped axis or a swapped pair fails.
    """
    data = np.zeros((10 * q, 10 * q))
    data[4 * q : 6 * q, 3 * q : 6 * q] = np.arange(1, 6 * q * q + 1).reshape(
        2 * q, 3 * q
    )
    plain = integrate_detector_pixels(as_image(data), q).data
    registered = integrate_detector_pixels(as_image(data), q, shift_px=shift).data
    expected = shift_image(plain, *shift, order=1)
    np.testing.assert_array_max_ulp(
        np.asarray(registered), np.asarray(expected), maxulp=4
    )


def test_bfloat16_shift_is_a_real_displacement():
    source = as_image(np.eye(4))
    shift = jnp.asarray([0.0, 1.0], dtype=jnp.bfloat16)
    result = integrate_detector_pixels(source, 1, shift_px=shift)
    expected = integrate_detector_pixels(source, 1, shift_px=(0.0, 1.0))
    np.testing.assert_array_equal(np.asarray(result.data), np.asarray(expected.data))
