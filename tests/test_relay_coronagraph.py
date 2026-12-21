"""Tests for RelayCoronagraph: a relay behind a telescope pupil and surface."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.numerics import eps
from optixstuff import SimplePupil, Telescope
from optixstuff.grids import PixelGrid
from optixstuff.spectral import Band, Quadrature

from physicaloptix.core import Field, PlaneKind
from physicaloptix.core.grid import grid_axis
from physicaloptix.elements import FocalPlaneMask, PhaseScreen, SampledOptic
from physicaloptix.elements.focal_mask import mask_window, select_mask_transform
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
    assert bound.settings is relay.settings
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


def test_a_different_surface_changes_the_image_but_not_the_cached_calibration(
    telescope, relay
):
    """Fails if a new surface leaves the image unchanged or stales the sky map.

    Exact for the freshness (the stamps leave the surface out by design, so the
    comparison passes) and a strict inequality for the image: a nominal
    coefficient change of 1 nm moves the peak by far more than roundoff. The
    cached sky map is the build-surface one by construction, so it is the same
    object for both bound models.
    """
    other = eqx.tree_at(
        lambda t: t.surface.basis.coeffs,
        telescope,
        telescope.surface.basis.coeffs + 1.0,
    )
    nominal = relay.for_telescope(telescope)
    moved = relay.for_telescope(other)
    nominal.require_fresh_calibration(reader="uniform_sky_map")
    moved.require_fresh_calibration(reader="uniform_sky_map")
    assert moved.calibration.sky is nominal.calibration.sky
    a = nominal.stellar_map(600.0, 0.0).data
    b = moved.stellar_map(600.0, 0.0).data
    assert float(jnp.max(jnp.abs(a - b))) > 1e3 * eps(a.dtype) * float(jnp.max(a))


@pytest.mark.medium
def test_the_cached_sky_map_is_measured_at_the_build_surface(telescope, relay):
    """Fails if the sensitivity of the cached sky map to the surface changes size.

    Truth: a second relay calibrated from scratch on the surface shifted by +1 nm
    in every coefficient (an independent measurement of the map the cached one
    would have to follow). The change is max |sky_a - sky_b| / max |sky_a|,
    measured at 1.4 percent in float64 here (5.5 percent pointwise relative;
    the review's 1.65 percent used another normalization and is not
    reproduced). The test pins the band 0.5 to 3 percent: nonzero, so a live map
    is worth building when a fit moves the surface, and small enough that a
    cached map is a usable approximation for the toy surface.
    """
    shifted = eqx.tree_at(
        lambda t: t.surface.basis.coeffs,
        telescope,
        telescope.surface.basis.coeffs + 1.0,
    )
    other = RelayCoronagraph.from_relay(
        OpticalPath((Stage("lyot", _lyot()),)),
        shifted,
        pupil_grid=PixelGrid.pupil(NPUP),
        spectrum=_spectrum(),
        **OPTIONS,
    )
    a = relay.calibration.sky.data
    b = other.calibration.sky.data
    change = float(jnp.max(jnp.abs(a - b)) / jnp.max(jnp.abs(a)))
    assert 0.005 < change < 0.03
    assert relay.calibration.built_at == other.calibration.built_at


def test_the_relay_reads_its_path_and_the_telescope_and_refuses_live_readers(
    telescope, relay
):
    """Fails if the calibration reads drop an owner or an unbound live read answers.

    Exact: the reads are the relay path and the telescope pupil (not the surface,
    whose sky map is the build one), and the live readers of the unbound relay
    raise.
    """
    assert relay.frozen_reads("uniform_sky_map") == (
        "coronagraph.relay_path",
        "telescope.pupil",
    )
    assert relay.frozen_reads("source_psfs") == ()
    with pytest.raises(TypeError, match="for_telescope"):
        relay.source_psfs(600.0, 0.0, 0.0)
    with pytest.raises(TypeError, match="for_telescope"):
        relay.stellar_map(600.0, 0.0)


@pytest.mark.float64_only(reason="central finite difference needs float64")
def test_the_relay_binds_under_grad_of_the_surface(telescope, relay):
    """Fails if for_telescope blocks the gradient with respect to the surface.

    Truth: a central finite difference of the summed squared stellar map in
    float64, step 0.03 nm on coefficient 1. The step balances truncation (about
    h^2 times the third derivative) against roundoff (about eps over h); the
    measured relative error is near 1e-6 for steps from 0.01 to 0.1 nm, and the
    tolerance rtol 1e-5 leaves a factor of ten. Marked float64 only.
    """

    def loss(coeffs):
        tel = eqx.tree_at(lambda t: t.surface.basis.coeffs, telescope, coeffs)
        return jnp.sum(relay.for_telescope(tel).stellar_map(600.0, 0.0).data ** 2)

    c0 = telescope.surface.basis.coeffs
    grad = jax.grad(loss)(c0)
    step = 0.03
    e1 = jnp.zeros_like(c0).at[1].set(step)
    fd = (loss(c0 + e1) - loss(c0 - e1)) / (2 * step)
    np.testing.assert_allclose(grad[1], fd, rtol=1e-5)


def test_both_coronagraphs_refuse_a_wavelength_below_the_build_minimum(
    telescope, relay
):
    """Fails if either class serves a single-wavelength read below ``low_nm``.

    Exact: one mono (no spectrum) relay and the all-in-one path built from the
    same optics both raise ValueError from ``at_wavelength`` and
    ``uniform_sky_map`` at 1 nm below the build wavelength, and both serve the
    build wavelength itself.
    """
    grid = PixelGrid.pupil(NPUP)
    field = Field(jnp.asarray(_disk(grid, 0.5)), grid, PlaneKind.PUPIL)
    path = OpticalPath((Stage("lyot", _lyot()),))
    mono = RelayCoronagraph.from_relay(
        path, Telescope(PUPIL), pupil_grid=grid, **OPTIONS
    )
    whole = PathCoronagraph.from_path(path, field, pupil=PUPIL, **OPTIONS)
    for model in (mono, whole):
        assert not model.band_averaged
        low = model.settings.low_nm
        model.at_wavelength(low)
        model.uniform_sky_map(low, grid=model.calibration.sky.grid)
        with pytest.raises(ValueError, match="below the shortest"):
            model.at_wavelength(low - 1.0)
        with pytest.raises(ValueError, match="below the shortest"):
            model.uniform_sky_map(low - 1.0, grid=model.calibration.sky.grid)


FPM_PUPIL_PIXELS = 32
FPM_GRID_PIXELS = 64
FPM_RADIUS_LOD = 1.2


def _padded_grid():
    """A grid of two pupil diameters holding the pupil in its central half."""
    return PixelGrid.regular(
        (FPM_GRID_PIXELS, FPM_GRID_PIXELS), 1 / FPM_PUPIL_PIXELS, "pupil_diameter"
    )


def _fpm_stages(grid):
    window = mask_window(grid, 4.0, frame=PUPIL.frame(600.0), extent_lod=8.0)
    x = np.asarray(grid_axis(window))
    xx, yy = np.meshgrid(x, x)
    mask = jnp.asarray(((xx**2 + yy**2) > FPM_RADIUS_LOD**2).astype(float))
    fpm = FocalPlaneMask(
        transform=select_mask_transform(grid, window, 4.0, "mft"), transmission=mask
    )
    lyot = SampledOptic(
        transmission=jnp.asarray(_disk(grid, 0.45)), grid=grid, plane=PlaneKind.PUPIL
    )
    return Stage("fpm", fpm), Stage("lyot", lyot)


def _padded_surface(grid, coeffs=NOMINAL_NM):
    basis = zernike_basis(grid, len(coeffs))
    basis = eqx.tree_at(lambda b: b.coeffs, basis, jnp.asarray(coeffs))
    return PhaseScreen(basis, grid, wavelength_nm=600.0)


@pytest.mark.medium
def test_a_focal_plane_mask_relay_matches_the_all_in_one_path():
    """Fails if a relay with a focal-plane mask differs from the hand-built path.

    Truth: a PathCoronagraph built by hand with the same surface, mask and
    Lyot stop and a disk entrance field drawn without the library, on a pupil
    padded inside a grid of twice its diameter. The two models run the same
    operations on the same samples (mask transforms included), so the stated
    tolerance is 64 eps of the dtype times the image maximum, the mask adds two
    transform pairs of rounding to the 16 eps of the plain case (measured max
    difference 0.0 in float64; the stellar leakage peak is 0.5 percent, so the
    mask acts). Both lanes.
    """
    grid = _padded_grid()
    fpm, lyot = _fpm_stages(grid)
    surface = _padded_surface(grid)
    telescope = Telescope(PUPIL, surface=surface)
    options = dict(OPTIONS, pixel_scale_lod=0.25, max_separation_lod=2.0)
    relay = RelayCoronagraph.from_relay(
        OpticalPath((fpm, lyot)), telescope, pupil_grid=grid, **options
    )
    field = Field(jnp.asarray(_disk(grid, 0.5)), grid, PlaneKind.PUPIL)
    reference = PathCoronagraph.from_path(
        OpticalPath((Stage("surface", surface), fpm, lyot)),
        field,
        pupil=PUPIL,
        **options,
    )
    bound = relay.for_telescope(telescope)
    for got, want in (
        (
            bound.stellar_map(600.0, 0.0).data,
            reference.stellar_map(600.0, 0.0).data,
        ),
        (
            bound.source_psfs(600.0, jnp.asarray([0.0, 1.0]), 0.0).image.data,
            reference.source_psfs(600.0, jnp.asarray([0.0, 1.0]), 0.0).image.data,
        ),
    ):
        peak = float(jnp.max(jnp.abs(want)))
        assert peak > 0
        np.testing.assert_allclose(got, want, rtol=0, atol=64 * eps(want.dtype) * peak)


def test_relay_reads_honour_shift_xy_px(telescope, relay):
    """Fails if the relay or its bound model ignores or mis-signs ``shift_xy_px``.

    Truth: np.roll of the unshifted read by two columns and minus one row,
    compared away from the wrapped edge; a whole-pixel shift permutes the
    resampling weights exactly, so the tolerance is round-off, 1e-9 of the
    peak in float64 and 1e-4 in float32. The relay reads the cached sky map;
    the bound model reads the live star and source images.
    """
    shift = jnp.array([2.0, -1.0])
    inner = (slice(0, -1), slice(2, None))
    sky_grid = relay.calibration.sky.grid
    plain = np.asarray(relay.uniform_sky_map(600.0, grid=sky_grid).data)
    moved = np.asarray(
        relay.uniform_sky_map(600.0, grid=sky_grid, shift_xy_px=shift).data
    )
    bound = relay.for_telescope(telescope)
    star = np.asarray(bound.stellar_map(600.0, 0.0, grid=relay.grid).data)
    star_moved = np.asarray(
        bound.stellar_map(600.0, 0.0, grid=relay.grid, shift_xy_px=shift).data
    )
    for base, got in ((plain, moved), (star, star_moved)):
        tol = (1e-9 if base.dtype == np.float64 else 1e-4) * base.max()
        want = np.roll(base, (-1, 2), axis=(0, 1))
        np.testing.assert_allclose(got[inner], want[inner], rtol=0, atol=tol)
        assert not np.allclose(got, base)
