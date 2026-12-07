"""Detector registration under JAX transformations."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import as_image

from physicaloptix.sources import integrate_detector_pixels


@pytest.fixture
def source():
    return as_image(np.random.default_rng(12).uniform(0.5, 2.0, (9, 9)))


@pytest.mark.parametrize("kernel", [None, ([0.125, 0.375, 0.5], [0.25, 0.5, 0.25])])
def test_jit_matches_concrete_registration(source, kernel):
    def shift_image(shift):
        return integrate_detector_pixels(source, 3, shift_px=shift, kernel=kernel)

    compiled = jax.jit(shift_image)
    for shift in [(0.0, 0.0), (0.25, -0.375), (-0.13, 0.27), (1, -1)]:
        expected = shift_image(shift)
        actual = compiled(jnp.asarray(shift))
        assert actual.grid == expected.grid
        np.testing.assert_array_max_ulp(
            np.asarray(actual.data), np.asarray(expected.data), maxulp=4
        )


def _overlaps_and_slopes(n, q, shift):
    """Lengths of intersections and their slopes as detector edges move left."""
    edges = (np.arange(n // q + 1) - shift) * q
    left, right = edges[:-1, None], edges[1:, None]
    lo = np.arange(n)
    hi = lo + 1
    lengths = np.maximum(0, np.minimum(right, hi) - np.maximum(left, lo))
    # Crossing the interior of a source cell at the left edge gains charge,
    # while crossing its interior at the right edge loses charge.
    gains = (lo < left) & (left < hi)
    losses = (lo < right) & (right < hi)
    return lengths, q * gains - q * losses


@pytest.mark.float64_only(reason="analytic slopes and central differences at 1e-10")
def test_jit_registration_gradient(source):
    q = 3
    shift = np.array([0.17, -0.24])
    weights = np.arange(1, 10).reshape(3, 3) / 9

    def flux(s):
        return jnp.sum(weights * integrate_detector_pixels(source, q, shift_px=s).data)

    value, gradient = jax.jit(jax.value_and_grad(flux))(shift)
    data = np.asarray(source.data)
    wy, dwy = _overlaps_and_slopes(data.shape[0], q, shift[0])
    wx, dwx = _overlaps_and_slopes(data.shape[1], q, shift[1])
    np.testing.assert_allclose(value, np.sum(weights * (wy @ data @ wx.T)), rtol=1e-13)
    analytic = [np.sum(weights * d) for d in (dwy @ data @ wx.T, wy @ data @ dwx.T)]
    np.testing.assert_allclose(gradient, analytic, rtol=1e-13)

    h = 1e-4
    central = [(flux(shift + e) - flux(shift - e)) / (2 * h) for e in h * np.eye(2)]
    np.testing.assert_allclose(gradient, central, rtol=1e-10)


def test_vmap_matches_concrete_loop(source):
    shifts = np.array([[-0.25, 0.125], [0.5, -0.375], [0.0, 0.25]])

    def shift_image(shift):
        return integrate_detector_pixels(source, 3, shift_px=shift).data

    batch = jax.vmap(shift_image)(shifts)
    expected = np.stack([shift_image(shift) for shift in shifts])
    np.testing.assert_array_max_ulp(np.asarray(batch), expected, maxulp=4)


def test_traced_shift_on_a_sheared_basis(source):
    """The detector basis is the source basis scaled, so the map stays diagonal.

    Scaling 0.7 by three rounds the detector basis, which leaves roundoff in the
    solved map. The traced build treats that as the identity scaling it is.
    """
    grid = dataclasses.replace(source.grid, basis=((1.0, 1.0), (0.0, 0.7)))
    sheared = dataclasses.replace(source, grid=grid)
    shift = (0.25, -0.375)
    expected = integrate_detector_pixels(sheared, 3, shift_px=shift)
    actual = jax.jit(lambda s: integrate_detector_pixels(sheared, 3, shift_px=s))(
        jnp.asarray(shift)
    )
    assert actual.grid == expected.grid
    np.testing.assert_array_max_ulp(
        np.asarray(actual.data), np.asarray(expected.data), maxulp=4
    )
