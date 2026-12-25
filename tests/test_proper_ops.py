"""PROPER-convention array helpers."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.numerics import eps
from hwoutils.testing import ulps

from physicaloptix.proper import (
    beam,
    ellipse_mask,
    mft2,
    noll_z6,
    proper_trim,
    resample_map,
    shift_center,
    szoom_weights,
)
from physicaloptix.proper.ops import _cubic_rows


def test_shift_center_moves_center_to_corner_and_back():
    """Fails if an odd axis, whose two shifts differ, is rolled the same way in both."""
    with pytest.raises(ValueError, match="halves"):
        shift_center(jnp.zeros((4, 7)))
    a = jnp.zeros((8, 8)).at[4, 4].set(1.0)
    assert shift_center(a)[0, 0] == 1.0
    assert jnp.array_equal(shift_center(shift_center(a)), a)


def test_mft2_is_the_centered_dft_on_complete_grids():
    """The separable MFT sums n terms twice, against a 2D FFT of logarithmic depth."""
    n = 16
    rng = np.random.default_rng(1)
    a = jnp.asarray(rng.standard_normal((n, n)).astype(complex))
    # dout / d = 1 / n makes mft2 the centered DFT times 1 / n
    out = mft2(a, 1.0, float(n), n, -1)
    dft = jnp.fft.fftshift(jnp.fft.fft2(jnp.fft.ifftshift(a))) / n
    assert jnp.max(jnp.abs(out - dft)) < float(
        ulps(2 * n + 12 * int(np.log2(n)), jnp.max(jnp.abs(out)))
    )


def test_ellipse_area_and_symmetry():
    m = ellipse_mask(64, 1.0, 10.0)
    assert m.sum() == pytest.approx(np.pi * 100, rel=2e-3)
    assert m[32, 32] == 1.0
    assert m[32, 32 + 11] == 0.0
    assert np.array_equal(m[32, 27:32], m[32, 33:38][::-1])


def test_cubic_rows_follow_the_c_edge_rule():
    # PROPER's single-threaded cubic_conv_c on a col**2 ramp of 41 samples,
    # measured in the reference environment (printed to four decimals)
    n = 41
    x = np.array(
        [-10.0, -3.3, -0.5, 0.0, 0.4, 1.0, 1.5, 2.0, 38.6, 39.0, 39.5, 40.0, 40.6, 50.2]
    )
    low = [4.0, 2.89, 6.25, 4.0, 5.76, 4.0, 2.25, 4.0]
    high = [1489.96, 1521.0, 1482.25, 1521.0, 1489.96, 1563.536]
    expect = np.array([*low, *high])
    w = _cubic_rows(x, n)
    assert np.allclose(w @ (np.arange(n, dtype=float) ** 2), expect, atol=1e-3)


def test_resample_map_matches_dense_weights():
    """Fails if sparse application moves a tap or swaps axes at fractional shifts.

    The two separable products each sum at most five nonzero taps per axis.
    """
    rng = np.random.default_rng(3)
    m = rng.standard_normal((41, 41))
    out = resample_map(m, 1.0, 1.0, 64)
    assert np.abs(out[14:51, 14:51] - m[2:39, 2:39]).max() < 1e-15

    grid = (np.arange(64) - 32) * 0.75
    wx = _cubic_rows(grid + 20.25, 41).toarray()
    wy = _cubic_rows(grid + 17.5, 37).toarray()
    expected = wy @ m[:37] @ wx.T
    shifted = resample_map(m[:37], 1.0, 0.75, 64, xc=20.25, yc=17.5)
    np.testing.assert_allclose(shifted, expected, rtol=0, atol=ulps(20, np.max(abs(m))))


def test_resample_map_keeps_rows_as_y():
    img = np.zeros((41, 41))
    img[10, 30] = 1.0
    out = resample_map(img, 1.0, 1.0, 64)
    assert np.unravel_index(np.argmax(out), out.shape) == (22, 42)
    # A map that is moved lies farther along the axis.
    out = resample_map(img, 1.0, 1.0, 64, xshift_m=3.0, yshift_m=-2.0)
    assert np.unravel_index(np.argmax(out), out.shape) == (20, 45)


def test_szoom_is_identity_at_unit_magnification():
    w = szoom_weights(64, 21, 1.0)
    assert np.allclose(w[:, 22:43], np.eye(21), atol=1e-15)


def test_szoom_rejects_windows_off_the_grid():
    with pytest.raises(ValueError, match="window"):
        szoom_weights(32, 31, 1.0)


def test_noll_z6_normalization():
    """At a cardinal point the polynomial is unity; its normalization rounds the square
    root and product.
    """
    z = noll_z6(64, 1.0, 16.0)
    assert float(z[32, 48]) == pytest.approx(np.sqrt(6.0), rel=2 * eps(z.dtype), abs=0)
    assert float(z[48, 32]) == pytest.approx(-np.sqrt(6.0), rel=2 * eps(z.dtype), abs=0)


@pytest.mark.parametrize(
    "shape,n,expected_origin",
    [
        ((5, 5), 3, (1, 1)),
        ((6, 6), 3, (2, 2)),
        ((5, 5), 4, (0, 0)),
        ((4, 4), 7, (-1, -1)),
        ((3, 3), 6, (-2, -2)),
    ],
)
def test_proper_trim_is_integer_centered(shape, n, expected_origin):
    a = np.arange(np.prod(shape), dtype=float).reshape(shape)
    out = np.asarray(proper_trim(a, n))
    oy, ox = expected_origin
    for j in range(n):
        for i in range(n):
            src_j, src_i = j + oy, i + ox
            inside = 0 <= src_j < shape[0] and 0 <= src_i < shape[1]
            assert out[j, i] == (a[src_j, src_i] if inside else 0.0)


def test_public_names_import_from_the_package():
    """Every public operation is reachable from ``physicaloptix.proper``."""
    import physicaloptix.proper as proper

    assert all(callable(getattr(proper, name)) for name in proper.__all__)
    assert not hasattr(proper, "_ptp")


def test_the_instruments_package_is_gone():
    """The instrument models are a separate package; no shim remains here."""
    import importlib

    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("physicaloptix.instruments")


def test_forced_plane_lens():
    """A plane-to-plane lens carries just the lens power."""
    first = beam.PilotBeam.begin(0.02, 5e-7, 64, 0.5)
    focused, _ = beam.plan_lens(first, 2.0)
    plane, _, _ = beam.plan_propagate(focused, 1.0, to_plane=True)
    length = float(plane.z - plane.z_w0)
    assert beam.plan_lens(plane, length)[1].value == 1 / length


def test_even_subsample_symmetry():
    """Sampling a centered circle preserves reflection symmetry."""
    disk = np.asarray(ellipse_mask(32, 0.1, 0.73, nsub=4))
    np.testing.assert_array_equal(disk[1:, 1:], disk[:0:-1, :0:-1])


def test_rectangular_map_origin():
    """An on-axis peak stays on axis."""
    data = np.zeros((21, 41))
    data[10, 20] = 1.0
    assert resample_map(data, 1.0, 1.0, 16)[8, 8] == 1.0


def test_astigmatism_radius_derivative():
    """Z6 scales with inverse squared radius, including at the origin."""

    def power(r):
        return jnp.sum(noll_z6(8, 0.1, r) ** 2)

    np.testing.assert_allclose(jax.grad(power)(1.0), -4 * power(1.0), rtol=1e-6)
