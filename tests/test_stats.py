"""The dark zone, the still and the speckled light, and the law of a pixel."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import TEST_FRAME, speckle_grid
from optixstuff import FocalResponse
from optixstuff.grids import PixelGrid
from priorities import Process
from scipy.stats import ncx2, norm

from physicaloptix.speckle import SpeckleProcess
from physicaloptix.stats import (
    coherent_intensity,
    dark_zone_mask,
    incoherent_intensity,
    pixel_light,
)


@pytest.mark.float64_only(reason="physicaloptix.stats requires float64")
class TestDarkZoneMask:
    def test_annulus_geometry(self):
        """Fails if the mask assumes a centered square or ignores the basis.

        Fails also if angles in mas pass for a zone, whose mean light is then NaN, or a
        grid in arcsec for one in lambda/D.
        """
        grid = PixelGrid((3, 5), 1, 0, ((1, 0.5), (0, 2)), "lod", TEST_FRAME)
        mask = np.asarray(
            dark_zone_mask(
                grid, inner_working_angle_lod=1.0, outer_working_angle_lod=2.0
            )
        )
        expected = [
            [True, False, True, True, False],
            [False, False, False, False, False],
            [False, False, False, False, False],
        ]
        np.testing.assert_array_equal(mask, expected)
        with pytest.raises(ValueError, match="no pixel"):
            dark_zone_mask(
                grid, inner_working_angle_lod=60.0, outer_working_angle_lod=200.0
            )
        sky = PixelGrid.regular((9, 9), 0.5, "arcsec")
        with pytest.raises(ValueError, match="lambda/D"):
            dark_zone_mask(
                sky, inner_working_angle_lod=1.0, outer_working_angle_lod=2.0
            )


@pytest.mark.float64_only(reason="physicaloptix.stats requires float64")
class TestIntensitySplit:
    def test_coherent_intensity_is_abs_squared(self):
        rng = np.random.default_rng(0)
        e = rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8))
        np.testing.assert_allclose(
            np.asarray(coherent_intensity(jnp.asarray(e))),
            np.abs(e) ** 2,
            rtol=1e-14,
        )

    def test_incoherent_intensity_sums_mode_variances(self):
        rng = np.random.default_rng(0)
        g = rng.standard_normal((3, 8, 8)) + 1j * rng.standard_normal((3, 8, 8))
        rms = np.array([1.0, 2.0, 0.5])
        expected = np.sum((rms**2)[:, None, None] * np.abs(g) ** 2, axis=0)
        np.testing.assert_allclose(
            np.asarray(incoherent_intensity(jnp.asarray(g), jnp.asarray(rms))),
            expected,
            rtol=1e-12,
        )


@pytest.mark.float64_only(reason="physicaloptix.stats requires float64")
class TestMonteCarloConsistency:
    def test_ensemble_mean_intensity_matches_ic_plus_is(self):
        """<|E_nom + G eps|^2> over draws == Ic + Is (the linear model)."""
        rng = np.random.default_rng(0)
        n = 16
        e_nom = jnp.asarray(
            rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        )
        g = jnp.asarray(
            rng.standard_normal((3, n, n)) + 1j * rng.standard_normal((3, n, n))
        )
        rms = 0.4
        response = FocalResponse(
            e_nom[None],
            g[None],
            speckle_grid((e_nom).shape[-2:], 0.25, 1000.0),
            jnp.asarray([0.25**2]),
            wavelengths_nm=jnp.asarray([1000.0]),
            wavelength_law="opd",
        )
        drift = Process.from_knee(response.names, rms, 1e-3)
        process = SpeckleProcess(response, drift)
        keys = jax.random.split(jax.random.PRNGKey(0), 400)
        times = jnp.array([0.0, 1.0])
        eps = jax.vmap(lambda key: process.draw(key, times).nm[0])(keys)
        mean = np.mean(np.abs(e_nom + np.tensordot(eps, g, axes=1)) ** 2, axis=0)
        ic = np.asarray(coherent_intensity(e_nom))
        is_ = np.asarray(incoherent_intensity(g, rms * jnp.ones(3)))
        # Dark-zone-scale statistics: agree to a few percent over 400 draws.
        ratio = mean.mean() / (ic + is_).mean()
        np.testing.assert_allclose(ratio, 1.0, rtol=0.05)


def _by_angle(light, i_c, gamma, p, phi_c, nodes=4096):
    """Return the density of a pixel's light, from the normal law of its field.

    It is the mean over the phase of the field at this light, of the density of the
    real and the imaginary part with their covariance.
    """
    covariance = np.array([[gamma + p.real, p.imag], [p.imag, gamma - p.real]]) / 2
    still = np.sqrt(i_c) * np.exp(1j * phi_c)
    angle = np.linspace(0, 2 * np.pi, nodes, endpoint=False)
    field = np.sqrt(light)[:, None] * np.exp(1j * angle) - still
    parts = np.stack((field.real, field.imag))
    square = np.einsum("i...,ij,j...->...", parts, np.linalg.inv(covariance), parts)
    return np.exp(-square / 2).mean(axis=1) / 2 / np.sqrt(np.linalg.det(covariance))


@pytest.mark.float64_only(reason="physicaloptix.stats requires float64")
def test_a_pixel_follows_the_field_behind_it():
    """Fails if a half of the field gets the wrong scatter or the wrong still light.

    A pixel at 2e-9 of the light, whose speckles prefer an axis that is neither along
    nor across the still field. An error of the sign of that phase, or of its half, is
    a factor of 2 in the tail. The chance is the integral of the density.
    """
    i_c, gamma, phi_c = 2.0e-9, 5.0e-10, 0.7
    p = 0.8 * gamma * np.exp(0.9j)
    law = pixel_light(i_c, gamma, p, phi_c)
    light = np.array([2e-11, 1e-9, 3e-9, 9e-9])
    known = _by_angle(light, i_c, gamma, p, phi_c)
    np.testing.assert_allclose(np.exp(law.log_prob(light)), known, rtol=1e-9)
    x, w = np.polynomial.legendre.leggauss(200)
    x = light[-1] + (x + 1) * 3e-8
    tail = 3e-8 * w @ _by_angle(x, i_c, gamma, p, phi_c)
    np.testing.assert_allclose(np.exp(law.log_chance_above(light[-1])), tail, rtol=1e-9)


@pytest.mark.float64_only(reason="physicaloptix.stats requires float64")
def test_pixels_of_a_map_and_their_limits():
    """Fails if a pixel of a map takes the law of another, or a limit is a NaN.

    Speckles without an axis give a noncentral chi square, from dark to bright pixels.
    One mode alone gives the square of a normal, whatever the rounding of its two
    moments, and no mode at all a step.
    """
    ratio = np.array([0.0, 1.0, 1e3, 1e6])
    g = np.append(1j, 1.3 * np.exp(1j * np.linspace(0.1, 3, 50)))
    light, none = g.real**2 + g.imag**2, np.zeros(1)
    # One map: four pixels without an axis, 51 behind one mode, and a still one.
    law = pixel_light(
        np.concatenate([ratio, light, 3.0 + none]),
        np.concatenate([np.ones(4), light, none]),
        np.concatenate([np.zeros(4), g**2, none]),
        np.concatenate([np.full(4, 0.8), np.angle(g), none]),
    )
    x = ratio + 1 + np.sqrt(2 * ratio + 1) * np.array([-0.5, 1.0, 4.0])[:, None]
    root = np.array([0.5, 2.0, 3.0])[:, None]
    above = np.concatenate(
        [x, root**2 * light, np.array([[2.0], [2.9], [3.1]])], axis=1
    )
    axis_free, one_mode, still = np.split(law.log_chance_above(above), [4, 55], axis=1)
    known = ncx2.sf(2 * x, 2, 2 * ratio)
    np.testing.assert_allclose(np.exp(axis_free), known, rtol=1e-9)
    known = np.broadcast_to(norm.sf(root - 1) + norm.sf(root + 1), one_mode.shape)
    np.testing.assert_allclose(np.exp(one_mode), known, rtol=1e-9)
    np.testing.assert_array_equal(still[:, 0], [0.0, 0.0, -np.inf])
