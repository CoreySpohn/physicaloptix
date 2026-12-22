"""Complex fields and optical derivatives across one angular band."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.conversions import lambda_d_to_arcsec
from hwoutils.testing import ulps
from optixstuff.grids import Frame, PixelGrid
from optixstuff.spectral import Band

from physicaloptix.core import Field, PlaneKind
from physicaloptix.elements import (
    BandLimitedRoundMask,
    CoordinateInversion,
    FocalPlaneMask,
    MaskRegion,
    ModeBasis,
    MultiScaleVortex,
    PhaseScreen,
    SampledOptic,
    mask_window,
)
from physicaloptix.masked import MaskedPath
from physicaloptix.path import OpticalPath, Stage
from physicaloptix.sources import PointSource
from physicaloptix.transforms import Fraunhofer

pytestmark = pytest.mark.float64_only(reason="masked field propagation requires x64")
BAND = Band(480.0, 680.0)
DIAMETER_M = 2.4
NODES = (480.0, 517.5, 602.0, 680.0)


@pytest.fixture(scope="module", params=("lyot", "vortex"))
def relay(request):
    pupil = PixelGrid.pupil(10)
    x, y = pupil.coordinates()
    entrance = Field((x**2 + y**2 < 0.25) * (1 + x * y), pupil, PlaneKind.PUPIL)
    stop = SampledOptic((x**2 + y**2 < 0.18) * (0.8 - y / 4), pupil, PlaneKind.PUPIL)
    modes = ModeBasis(jnp.stack([x * y, x**2 - y**2]), jnp.array([60.0, -90.0]))
    grid = PixelGrid.regular((9, 9), 0.013, "arcsec")
    if request.param == "lyot":
        region = MaskRegion.box(10, 90, -80, -15, 0.37)
        mask = BandLimitedRoundMask(38.0, regions=(region,))
        oversample = 2
    else:
        mask = MultiScaleVortex.build(2, 10, q=8, window_size=4)
        oversample = None
    path = MaskedPath(
        entrance, mask, stop, grid, BAND, DIAMETER_M, mask_oversample=oversample
    )
    return path, modes, jnp.array([0.057, -0.032])


def test_mapped_fields_match_monochromatic_paths(relay):
    """Fails if wavelength freezes in the phase, mask, tilt or final Fourier sum.

    Build independent static paths. The Lyot reference uses the dense Babinet
    transform in place of the full-band FFT. Allow roundoff from both matrix
    products at each pass, measured against the peak complex amplitude.
    """
    path, modes, offset = relay
    pupil = path.entrance.grid
    source = PointSource(offset)
    expected = []
    for nm in NODES:
        frame = Frame(nm, DIAMETER_M, "circumscribed")
        entrance = source.entrance_field(path.entrance, nm, DIAMETER_M)
        mask = path.mask
        if isinstance(mask, BandLimitedRoundMask):
            window = mask_window(pupil, 2, frame=frame)
            x, y = window.to_arcsec(nm).coordinates()
            mask = FocalPlaneMask(Fraunhofer(pupil, window), mask.transmission(x, y))
        science = Fraunhofer(pupil, path.grid.to_lod(nm, frame))
        mono = OpticalPath(
            (
                Stage("wavefront", PhaseScreen(modes, pupil, wavelength_nm=nm)),
                Stage("mask", mask),
                Stage("lyot", path.lyot),
                Stage("science", science),
            )
        )
        out, _ = mono.propagate(entrance)
        expected.append(out.data / frame.lod_to_arcsec(nm))
    reference = np.stack(expected)
    tol = float(ulps(128, abs(reference).max()))

    def field(nm):
        return path(modes, offset, nm).data

    nodes = jnp.asarray(NODES)
    eager = jnp.stack([field(nm) for nm in NODES])
    mapped = jax.vmap(field)(nodes)
    compiled = eqx.filter_jit(lambda waves: jax.lax.map(field, waves))(nodes)
    for data in (eager, mapped, compiled):
        np.testing.assert_allclose(data, reference, atol=tol, rtol=0)


def test_field_products(relay):
    """Fails if any mode, stop, mask or offset tangent is lost or conjugated.

    Scale each direction to order one. A centered step of 1e-5 leaves
    second-order truncation and roundoff below 1e-8 of each column's norm.
    Split real and imaginary parts to test the real Euclidean transpose.
    """
    path, modes, offset = relay
    x, y = path.entrance.grid.coordinates()

    def images(z):
        wave = eqx.tree_at(lambda m: m.coeffs, modes, modes.coeffs + 100 * z[:2])
        moved = eqx.tree_at(
            lambda p: (p.entrance.data, p.lyot.transmission),
            path,
            (path.entrance.data + z[2] * x, path.lyot.transmission + z[3] * y),
        )
        if isinstance(path.mask, MultiScaleVortex):
            moved = eqx.tree_at(
                lambda p: p.mask.levels[-1][1],
                moved,
                replace_fn=lambda a: a * (1j * z[4] + 1),
            )
        else:
            moved = eqx.tree_at(
                lambda p: p.mask.regions[0].amplitude, moved, 0.37 + z[4]
            )
        data = jax.vmap(lambda nm: moved(wave, offset + z[5:] * 0.03, nm).data)(
            jnp.asarray(NODES)
        )
        return jnp.stack([data.real, data.imag])

    origin = jnp.zeros(7)
    directions = jnp.eye(7)
    evaluate = eqx.filter_jit(images)
    step = 1e-5
    differences = jnp.stack(
        [(evaluate(h) - evaluate(-h)) / (2 * step) for h in step * directions]
    )
    _, push = jax.linearize(images, origin)
    columns = jax.vmap(push)(directions)
    for actual, target in zip(columns, differences, strict=True):
        assert jnp.linalg.norm(actual - target) < 1e-8 * jnp.linalg.norm(target)

    _, pull = jax.vjp(evaluate, origin)
    weights = jax.random.normal(jax.random.key(0), columns.shape[1:])
    expected = columns.reshape((7, -1)) @ weights.ravel()
    np.testing.assert_allclose(
        pull(weights)[0], expected, rtol=0, atol=float(ulps(256, abs(expected).max()))
    )


def test_complex_peak_and_sampling_guards():
    """Fails if a reflection moves the peak or a bad node silently aliases.

    A uniform pupil, constant mask and quarter-wave piston give an imaginary
    peak at the source, with amplitude set by the two transmissions.
    """
    pupil = PixelGrid.pupil(8)
    flat = jnp.ones(pupil.shape)
    entrance = Field(flat, pupil, PlaneKind.PUPIL)
    mask = BandLimitedRoundMask(
        30.0, regions=(MaskRegion.box(-500, 500, -500, 500, 0.7),)
    )
    lyot = SampledOptic(0.6 * flat, pupil, PlaneKind.PUPIL)
    lod = lambda_d_to_arcsec(1.0, BAND.low_nm, DIAMETER_M)

    def build(step):
        grid = PixelGrid.regular((7, 11), step, "arcsec")
        return MaskedPath(
            entrance,
            mask,
            lyot,
            grid,
            BAND,
            DIAMETER_M,
            mask_oversample=2,
            inversion=CoordinateInversion(pupil),
        )

    path = build(lod / 3)
    offset = jnp.array([2, -1]) * lod / 3
    modes = ModeBasis(flat[None], jnp.array([BAND.low_nm / 4]))
    field = path(modes, offset, BAND.low_nm)
    assert field.grid == path.grid and field.plane == PlaneKind.FOCAL
    peak = 0.7 * 0.6j / lod
    np.testing.assert_allclose(
        field.data[2, 7], peak, rtol=0, atol=float(ulps(32, peak))
    )
    with pytest.raises(ValueError, match="undersamples"):
        build(0.55 * lod)
    with pytest.raises(ValueError, match="Nyquist"):
        build(lod)
    with pytest.raises(eqx.EquinoxRuntimeError, match="wavelength outside"):
        path(modes, offset, BAND.low_nm - 1)

    @eqx.filter_jit
    def batch(nodes, position):
        return jax.vmap(lambda nm: path(modes, position, nm).data)(nodes)

    for invalid in (BAND.low_nm - 1e-7, BAND.high_nm + 1e-7, jnp.nan):
        with pytest.raises(eqx.EquinoxRuntimeError, match="wavelength outside"):
            batch(jnp.array([BAND.low_nm, invalid]), offset).block_until_ready()
    with pytest.raises(eqx.EquinoxRuntimeError, match="source offset"):
        batch(jnp.asarray(NODES[:2]), offset * 10).block_until_ready()
