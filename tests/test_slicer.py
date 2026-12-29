"""Independent slit transforms and the sign of both axes of steering."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import arcsec2rad, nm2m, two_pi
from hwoutils.leaves import canonical
from hwoutils.precision import PrecisionError
from hwoutils.quadrature import gauss_legendre_rule
from hwoutils.short_read import ShortRead
from scipy.special import sici

from physicaloptix import SlicerRelay


@pytest.mark.float64_only(reason="coherent detection in deep diffraction wings")
def test_slits_and_edges():
    """Fails if a slit, a carrier or the sign of the mirror slope is wrong.

    At this wavelength one projected meter gives one cycle per arcsec.
    A rectangular pupil acting on a top hat integrates to a difference
    of sine integrals. The grating power follows by integrating sinc^2.
    """
    nm = arcsec2rad / nm2m
    zero = np.zeros((2, 2))
    relay = SlicerRelay(
        [[2, 2]] * 2,
        zero,
        zero,
        np.zeros((2, 2, 3)),
        [0, nm / 4],
    )
    u, w = gauss_legendre_rule(-0.5, 0.5, 24)
    axis, _ = gauss_legendre_rule(-3, 3, 64)
    x = jnp.asarray(axis[None])
    nodes = jnp.tile(u, (2, 1))
    root = jnp.sqrt(jnp.tile(np.outer(w, w), (2, 1, 1)))
    slits = nodes, nodes, root
    field = root[:, None] + 0j
    centers = jnp.array([[0.0, 0.0], [1.25, 0.0]])

    def slit(at):
        return (sici(two_pi * (at + 0.5))[0] - sici(two_pi * (at - 0.5))[0]) / np.pi

    sx = nodes[:, None] + centers[:, 0, None, None]
    sy = nodes[:, :, None] + centers[:, 1, None, None]

    # A quarter-wave piston puts the second aperture in quadrature.
    # Require its full complex amplitude through the last lag on each
    # axis, to one part per million for the finite interpolation stencil.
    def propagate(width):
        return relay.grating_field(
            field[:, 0],
            slits,
            (sx, sy, jnp.ones_like(root)),
            nm,
            jnp.array([width, width]),
            (48, 64),
            (0.24, 0.24),
            ShortRead(0.25, 40),
        )

    regular, power, finite = propagate(2.0)
    across = (np.arange(64) - 32) * 0.24
    along = (np.arange(48) - 24) * 0.24
    expected = np.outer(slit(along), slit(across) + 1j * slit(across - 1.25))
    np.testing.assert_allclose(regular, expected, rtol=0, atol=1e-6)
    through = (2 * sici(two_pi)[0] / np.pi) ** 2
    np.testing.assert_allclose(power, 2 * through, rtol=1e-6)
    assert finite < power
    # The derivative of a symmetric passband integral is its edge intensity.
    f = 1.6
    edge = np.sinc(f / 2) ** 2
    transmission = 2 * sici(np.pi * f)[0] / np.pi - f * edge
    slope = jax.grad(lambda width: propagate(width)[1])(f)
    np.testing.assert_allclose(slope, 4 * transmission * edge, rtol=1e-5)

    # A positive path gradient of a quarter wave per meter moves the
    # image right. The shifted mirror contributes a carrier of -1.5.
    ramp = replace(
        relay,
        slice_ramp_nm=nm * np.array([[[0.25, 0.25], [0, 0]]] * 2),
        mirror_center_m=[[1.5, 0], [0, 0]],
    )
    odd = ramp._mirror_kernel(0, x[None] + 0.25, nm)[0, 0]
    np.testing.assert_allclose(
        odd,
        2 * np.sinc(2 * axis) * np.exp(-1j * two_pi * 1.5 * (axis + 0.25)),
        rtol=0,
        atol=1e-10,
    )
    with pytest.raises(PrecisionError):
        canonical(ramp, precision="float32").reimage(field, slits, slits, nm)


@pytest.mark.float32_only(reason="phase-sensitive relay requires double precision")
def test_precision():
    """Fails if a narrow process can construct a phase-sensitive relay."""
    with pytest.raises(PrecisionError):
        SlicerRelay(
            [[1, 1]],
            [[0, 0]],
            [[0, 0]],
            np.zeros((1, 2, 2)),
            [0],
        )
