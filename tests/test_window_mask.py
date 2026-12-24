"""A drawn occulter over a band, and drawings made in a compiled function."""

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import mask_window
from hwoutils.leaves import canonical
from hwoutils.testing import ulps
from jax.test_util import check_grads
from optixstuff.grids import Frame, PixelGrid
from optixstuff.spectral import Band, Quadrature

from physicaloptix.core import Field, PlaneKind
from physicaloptix.design import (
    DiscOcculter,
    LatticeApodizer,
    Prescription,
    SamplingPlan,
    VortexMask,
    circular_outline,
)
from physicaloptix.elements import FocalPlaneMask, WindowMask
from physicaloptix.live import LiveOptics
from physicaloptix.path import OpticalPath, Stage
from physicaloptix.transforms import Fraunhofer, FullBandFraunhofer

pytestmark = pytest.mark.float64_only(reason="live optics require double precision")
D, NM = 6.0, 525.0
BAND = Band(500.0, 550.0)
LOD = float(Frame(NM, D, "circumscribed").lod_to_arcsec(NM))


def _design(mask, nm=NM):
    pupil = circular_outline(2.9, 0.4)
    free = LatticeApodizer.from_aperture(pupil, D, 6, "d4", 32)
    stages = (("free", free), ("mask", mask), ("stop", circular_outline(2.3, 0.7)))
    return Prescription(pupil, stages, nm, D)


@vv.case("focal-mask", "code-verification", basis="exact-algebra")
@pytest.mark.parametrize("nm", [500.0, 525.0, 550.0])
def test_an_occulter_has_one_size_on_the_sky(nm):
    """Fails if the mask keeps its size in lambda/D, or an edge moves over the pixels.

    A drawing for the other wavelength, with the same pixels on the sky, is the truth.
    """
    ratio = NM / nm
    other = _design(DiscOcculter(2.3 * ratio, 1.2 * ratio), nm)
    truth = other.draw(SamplingPlan(32, 6.0 / ratio))
    drawn = _design(DiscOcculter(2.3, 1.2)).draw(SamplingPlan(32, 6.0)).over_band()

    @jax.jit
    def exit_field(nm):
        return drawn.path.at_wavelength(nm).propagate(drawn.entrance)[0].data

    expected = truth.path.propagate(truth.entrance)[0].data
    got = exit_field(jnp.asarray(nm))
    np.testing.assert_allclose(got, expected, rtol=0, atol=ulps(64, 1.0))


@vv.case("focal-mask", "code-verification", basis="exact-algebra")
@pytest.mark.parametrize("mask", [DiscOcculter(2.3), VortexMask(4, 64)])
def test_a_design_drawn_in_a_compiled_function(mask):
    """Fails if a drawing cannot be traced, or its slope through a band is wrong."""
    design, plan = _design(mask), SamplingPlan(32, 4.0)
    grid = PixelGrid.regular((9, 9), 0.4 * LOD, "arcsec")
    nodes = jnp.array([505.0, 540.0])

    def optic(coeffs):
        drawn = design.with_coeffs("free", coeffs).draw(plan).over_band()
        return LiveOptics(drawn.entrance, drawn.path, BAND, D)

    def leakage(coeffs):
        star = optic(coeffs).columns(jnp.zeros(2), 0.1 * LOD, nodes, grid).data
        return jnp.log(jnp.sum(star))

    coeffs = 0.9 * design.stage("free").coeffs
    outside = eqx.filter_jit(
        lambda live: live.columns(jnp.zeros(2), 0.1 * LOD, nodes, grid).data
    )(optic(coeffs))
    np.testing.assert_allclose(
        jax.jit(leakage)(coeffs), jnp.log(jnp.sum(outside)), rtol=ulps(64, 1.0)
    )
    check_grads(jax.jit(leakage), (coeffs,), order=1, eps=1e-5, atol=1e-6, rtol=1e-6)


def test_a_window_needs_a_size_on_the_sky():
    """Fails if a mask on another grid is taken for a window."""
    pupil = PixelGrid.pupil(16)
    band = FullBandFraunhofer(pupil, Frame(NM, D, "circumscribed"), 2)
    mask = FocalPlaneMask(band, jnp.ones(band.grid_out.shape))
    with pytest.raises(ValueError, match="window"):
        WindowMask(mask)


@pytest.mark.parametrize(("width_lod", "samples"), [(6.0, 1.05), (30.0, 4.0)])
def test_a_band_beyond_the_sampling_is_refused(width_lod, samples):
    """Fails if a drawing that is good at one wavelength is used far to the blue.

    At 450 nm the first has less than one sample per lambda/D, and the window of the
    second is wider than the 32 lambda/D that 32 pupil samples hold.
    """
    pupil = PixelGrid.pupil(32)
    window = mask_window(
        pupil, samples, frame=Frame(500.0, D, "circumscribed"), extent_lod=width_lod
    )
    transform = Fraunhofer(pupil, window, on_undersampled="raise")
    mask = WindowMask(FocalPlaneMask(transform, jnp.zeros(window.shape)))
    entrance = Field(jnp.ones(pupil.shape), pupil, PlaneKind.PUPIL)
    path = OpticalPath((Stage("mask", mask),))
    LiveOptics(entrance, path, Band(495.0, 500.0), D)
    with pytest.raises(ValueError, match="450 nm"):
        LiveOptics(entrance, path, Band(450.0, 500.0), D)


def test_a_mask_at_one_wavelength_keeps_the_contract_of_a_mask():
    """Fails if it takes a spectrum for one wavelength, or widens a narrow field."""
    drawn = _design(DiscOcculter(2.3)).draw(SamplingPlan(16, 4.0)).over_band()
    drawn = canonical(drawn, precision="float32")
    mask = drawn.path.stages[1].op.at_wavelength(jnp.asarray(500.0))
    pupil = drawn.entrance.grid
    narrow = Field(jnp.ones(pupil.shape, jnp.complex64), pupil, PlaneKind.PUPIL)
    assert mask(narrow).data.dtype == jnp.complex64
    nodes = jnp.array([[505.0, 540.0]])
    band = Quadrature((BAND,), nodes, jnp.full((1, 2), 25.0))
    two = Field(jnp.ones((2, *pupil.shape), complex), pupil, PlaneKind.PUPIL, band)
    for run in (mask, mask.transform.forward):
        with pytest.raises(ValueError, match="one wavelength"):
            run(two)


@pytest.mark.parametrize("nm", [500.0, 550.0])
def test_a_narrow_field_keeps_its_accuracy_off_the_drawn_wavelength(nm):
    """Fails if the step of a pixel is the gap of two large rounded coordinates.

    The error was 5e-7 to 7e-7 of the open field with the gap in the middle of a window
    of 234 pixels, and 4e-6 to 7e-6 with the one at its edge.
    """
    wide = _design(DiscOcculter(2.3, 5.0)).draw(SamplingPlan(32, 16.0)).over_band()

    def exit_field(drawn):
        path = drawn.path.at_wavelength(jnp.asarray(nm))
        return path.propagate(drawn.entrance)[0].data

    narrow = exit_field(canonical(wide, precision="float32"))
    assert narrow.dtype == jnp.complex64
    np.testing.assert_allclose(narrow, exit_field(wide), rtol=0, atol=1.5e-6)
