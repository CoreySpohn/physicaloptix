"""Independent slit transforms and the path of each slice mirror."""

import equinox as eqx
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
    """Fails if a slit, a carrier or the power of the grating is wrong.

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
        np.zeros((2, 1, 1)),
        [0, nm / 4],
    )
    u, w = gauss_legendre_rule(-0.5, 0.5, 24)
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


@pytest.mark.float64_only(reason="coherent phase of hundreds of nanometers")
def test_path_over_both_axes():
    """Fails for swapped axes, a wrong sign, a path off its mirror or lost light.

    One projected meter gives one cycle per arcsec. The entrance field is a
    Gaussian, so its transform is known and is small at the mirror's edge. The
    reference integrates that over the mirror with the path as plain powers of
    x and y. A clear second mirror must keep its bits.
    """
    nm = arcsec2rad / nm2m
    tilt, xy, xxy = 0.1 * nm, 0.3 * nm, -0.2 * nm
    path = np.zeros((2, 3, 2))
    path[0] = [[0, xxy / 3], [tilt, xy], [0, 2 * xxy / 3]]
    width, middle = np.array([4.0, 5.0]), np.array([0.3, -0.2])
    clear = SlicerRelay(
        [width] * 2, [middle] * 2, np.zeros((2, 2)), np.zeros((2, 1, 1)), [0, 0]
    )
    relay = eqx.tree_at(lambda r: r.slice_path_nm, clear, jnp.asarray(path))
    u, w = gauss_legendre_rule(-2.5, 2.5, 72)
    nodes, root = jnp.tile(u, (2, 1)), np.sqrt(np.outer(w, w))
    rule = nodes, nodes, jnp.tile(root, (2, 1, 1))
    s = 0.25
    gauss = np.exp(-(u**2 + u[:, None] ** 2) / (4 * s**2)) / (np.sqrt(two_pi) * s)
    light = jnp.tile(root * gauss + 0j, (2, 1, 1, 1))
    got = relay.reimage(light, rule, rule, nm)[:, 0]

    t, h = gauss_legendre_rule(-1, 1, 96)
    x, y = (c + d / 2 * t for c, d in zip(middle, width, strict=True))
    pupil = np.exp(-((two_pi * s) ** 2) * (x**2 + y[:, None] ** 2))
    pupil *= 2 * np.sqrt(two_pi) * s * np.outer(h * width[1] / 2, h * width[0] / 2)
    waves = (tilt * t + xy * t * t[:, None] + xxy * t**2 * t[:, None]) / nm
    far_x, far_y = (np.exp(-2j * np.pi * np.outer(u, a)) for a in (x, y))
    expected = root * (far_y @ (pupil * np.exp(2j * np.pi * waves)) @ far_x.T)
    np.testing.assert_allclose(got[0], expected, rtol=0, atol=1e-10)
    # A late path toward +x moves the light to +x, by its mean slope.
    power = abs(got) ** 2
    assert power[0].sum(0) @ u > 0.04
    # The mirror's edge passes all but exp(-2 (2 pi s 1.7)^2) of the Gaussian.
    np.testing.assert_allclose(power.sum((1, 2)), 1.0, rtol=0, atol=1e-6)
    plain = clear.reimage(light, rule, rule, nm)[:, 0]
    np.testing.assert_array_equal(got[1], plain[1])
    with pytest.raises(ValueError, match="quadrature"):
        steep = eqx.tree_at(lambda r: r.slice_path_nm, relay, 100 * path)
        steep.reimage(light, rule, rule, nm)
    with pytest.raises(ValueError, match="slice_piston_nm"):
        SlicerRelay([width], [middle], [[0, 0]], [[[1.0]]], [0])
    with pytest.raises(PrecisionError):
        canonical(relay, precision="float32").reimage(light, rule, rule, nm)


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
