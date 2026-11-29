"""Tests for RelayCoronagraph: a relay behind a telescope pupil and surface."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.numerics import eps
from hwoutils.provenance import StampMismatchError
from optixstuff import SimplePupil, Telescope
from optixstuff.grids import PixelGrid
from optixstuff.spectral import Band, Quadrature

from physicaloptix.core import Field, PlaneKind
from physicaloptix.core.grid import grid_axis
from physicaloptix.elements import PhaseScreen, SampledOptic
from physicaloptix.elements.modes import zernike_basis
from physicaloptix.interop import PathCoronagraph, RelayCoronagraph
from physicaloptix.path import OpticalPath, Stage

NPUP = 32
DIAMETER_M = 6.0
PUPIL = SimplePupil(
    circumscribed_diameter_m=DIAMETER_M, collecting_area_m2=np.pi * DIAMETER_M**2 / 4
)
NOMINAL_NM = (0.0, 3.0, -2.0, 4.0)
BAND = Band(540.0, 660.0)
OPTIONS = dict(
    reference_wavelength_nm=600.0,
    max_separation_lod=2.0,
    pixel_scale_lod=0.4,
    fov_margin_lod=1.0,
    n_sky_screens=2,
)


def _disk(grid, radius):
    x = np.asarray(grid_axis(grid))
    xx, yy = np.meshgrid(x, x)
    return ((xx**2 + yy**2) <= radius**2).astype(float)


def _surface(coeffs=NOMINAL_NM):
    grid = PixelGrid.pupil(NPUP)
    basis = zernike_basis(grid, len(coeffs))
    basis = eqx.tree_at(lambda b: b.coeffs, basis, jnp.asarray(coeffs))
    return PhaseScreen(basis, grid, wavelength_nm=600.0)


def _lyot():
    grid = PixelGrid.pupil(NPUP)
    return SampledOptic(
        transmission=jnp.asarray(_disk(grid, 0.45)), grid=grid, plane=PlaneKind.PUPIL
    )


def _spectrum():
    return Quadrature.build((BAND,), order=3)


@pytest.fixture(scope="module")
def telescope():
    return Telescope(PUPIL, surface=_surface())


@pytest.fixture(scope="module")
def relay(telescope):
    return RelayCoronagraph.from_relay(
        OpticalPath((Stage("lyot", _lyot()),)),
        telescope,
        pupil_grid=PixelGrid.pupil(NPUP),
        spectrum=_spectrum(),
        **OPTIONS,
    )


def _all_in_one(surface):
    """The surface and the stop in one path, with a pupil built without the library."""
    grid = PixelGrid.pupil(NPUP)
    field = Field(
        data=jnp.broadcast_to(jnp.asarray(_disk(grid, 0.5)), (3, NPUP, NPUP)),
        grid=grid,
        plane=PlaneKind.PUPIL,
        spectrum=_spectrum(),
    )
    path = OpticalPath((Stage("surface", surface), Stage("lyot", _lyot())))
    return PathCoronagraph.from_path(path, field, pupil=PUPIL, **OPTIONS)


def test_relay_matches_the_all_in_one_path(telescope, relay):
    """Fails if prepending the telescope pupil and surface changes the image.

    Truth: a PathCoronagraph built by hand with the same surface screen and a
    disk entrance field made without the library. Both run the same operations
    on the same samples, so the images agree to a few ulps of the peak; the
    stated tolerance is 16 eps of the dtype times the image maximum, covering
    reordered float additions in the transforms.
    """
    reference = _all_in_one(telescope.surface)
    bound = relay.for_telescope(telescope)
    assert isinstance(bound, PathCoronagraph)
    assert bound.for_telescope(telescope) is bound
    wavelength = 600.0
    for got, want in (
        (
            bound.stellar_map(wavelength, 0.0).data,
            reference.stellar_map(wavelength, 0.0).data,
        ),
        (
            bound.source_psfs(wavelength, jnp.asarray([0.0, 1.0]), 0.0).image.data,
            reference.source_psfs(wavelength, jnp.asarray([0.0, 1.0]), 0.0).image.data,
        ),
    ):
        tol = 16 * eps(want.dtype) * float(jnp.max(jnp.abs(want)))
        np.testing.assert_allclose(got, want, rtol=0, atol=tol)
        assert float(jnp.max(jnp.abs(want))) > 0


def test_a_different_surface_changes_the_image_and_stales_the_cached_calibration(
    telescope, relay
):
    """Fails if a new surface leaves the image or the freshness check unchanged.

    Exact for the staleness (a stamp comparison) and a strict inequality for the
    image: a nominal coefficient change of 1 nm moves the peak by far more than
    roundoff.
    """
    other = eqx.tree_at(
        lambda t: t.surface.basis.coeffs,
        telescope,
        telescope.surface.basis.coeffs + 1.0,
    )
    nominal = relay.for_telescope(telescope)
    moved = relay.for_telescope(other)
    nominal.require_fresh_calibration(reader="uniform_sky_map")
    with pytest.raises(StampMismatchError):
        moved.require_fresh_calibration(reader="uniform_sky_map")
    a = nominal.stellar_map(600.0, 0.0).data
    b = moved.stellar_map(600.0, 0.0).data
    assert float(jnp.max(jnp.abs(a - b))) > 1e3 * eps(a.dtype) * float(jnp.max(a))


def test_the_relay_reads_its_path_and_the_telescope_and_refuses_live_readers(
    telescope, relay
):
    """Fails if the calibration reads drop an owner or an unbound live read answers.

    Exact: the reads are the relay path and the telescope pupil and surface, and
    the live readers of the unbound relay raise.
    """
    assert relay.frozen_reads("uniform_sky_map") == (
        "coronagraph.relay_path",
        "telescope.pupil",
        "telescope.surface",
    )
    assert relay.frozen_reads("source_psfs") == ()
    with pytest.raises(TypeError, match="for_telescope"):
        relay.source_psfs(600.0, 0.0, 0.0)
    with pytest.raises(TypeError, match="for_telescope"):
        relay.stellar_map(600.0, 0.0)


def test_the_relay_binds_under_grad_of_the_surface(telescope, relay):
    """Fails if for_telescope blocks the gradient with respect to the surface.

    Truth: a central finite difference of the summed squared stellar map in
    float64, step 0.03 nm on coefficient 1. The step balances truncation (about
    h^2 times the third derivative) against roundoff (about eps over h); the
    measured relative error is near 1e-6 for steps from 0.01 to 0.1 nm, and the
    tolerance rtol 1e-5 leaves a factor of ten. Skipped in the float32 lane.
    """
    if not jax.config.jax_enable_x64:
        pytest.skip("finite difference needs float64")

    def loss(coeffs):
        tel = eqx.tree_at(lambda t: t.surface.basis.coeffs, telescope, coeffs)
        return jnp.sum(relay.for_telescope(tel).stellar_map(600.0, 0.0).data ** 2)

    c0 = telescope.surface.basis.coeffs
    grad = jax.grad(loss)(c0)
    step = 0.03
    e1 = jnp.zeros_like(c0).at[1].set(step)
    fd = (loss(c0 + e1) - loss(c0 - e1)) / (2 * step)
    np.testing.assert_allclose(grad[1], fd, rtol=1e-5)
