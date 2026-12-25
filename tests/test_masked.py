"""Complex fields and optical derivatives across one angular band."""

from functools import partial

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import mask_window
from hwoutils.conversions import lambda_d_to_arcsec
from hwoutils.testing import ulps
from optixstuff import Placement
from optixstuff.grids import Frame, PixelGrid
from optixstuff.spectral import Band
from test_support_outline import demo_outline

from physicaloptix.core import ChromaticTable, Field, PlaneKind
from physicaloptix.elements import (
    AngularMask,
    BandLimitedRoundMask,
    CoordinateInversion,
    FocalPlaneMask,
    MaskRegion,
    ModeBasis,
    MultiScaleVortex,
    PhaseScreen,
    PlacedStop,
    SampledOptic,
)
from physicaloptix.path import OpticalPath, Stage
from physicaloptix.sources import PointSource
from physicaloptix.transforms import Fraunhofer, Fresnel, FullBandFraunhofer

pytestmark = pytest.mark.float64_only(reason="masked field propagation requires x64")
BAND = Band(480.0, 680.0)
DIAMETER_M = 2.4
FRAME = Frame(BAND.low_nm, DIAMETER_M, "circumscribed")
NODES = (480.0, 517.5, 602.0, 680.0)


@pytest.fixture(scope="module", params=("lyot", "vortex"))
def relay(request):
    pupil = PixelGrid.pupil(10)
    x, y = pupil.coordinates()
    entrance = Field((x**2 + y**2 < 0.25) * (1 + x * y), pupil, PlaneKind.PUPIL)
    stop = SampledOptic((x**2 + y**2 < 0.18) * (0.8 - y / 4), pupil, PlaneKind.PUPIL)
    modes = ModeBasis(jnp.stack([x * y, x**2 - y**2]), jnp.array([60.0, -90.0]))
    grid = PixelGrid.regular((7, 11), 0.013, "arcsec")
    if request.param == "lyot":
        region = MaskRegion.box(10, 90, -80, -15, 0.37)
        mask = BandLimitedRoundMask(38.0, regions=(region,))
        mask = AngularMask(mask, FullBandFraunhofer(pupil, FRAME, 2))
    else:
        mask = MultiScaleVortex.build(2, 10, q=8, window_size=4)
    path = OpticalPath((Stage("mask", mask), Stage("lyot", stop)))
    return path, entrance, grid, modes, jnp.array([0.057, -0.032])


@vv.case("airy-fraunhofer", "code-verification", basis="floating-point")
def test_mapped_fields_match_monochromatic_paths(relay):
    """Fails if wavelength freezes in the phase, mask, tilt or final Fourier sum.

    Build independent static paths. The Lyot reference uses the dense Babinet
    transform in place of the full-band FFT. Allow roundoff from both matrix
    products at each pass, measured against the peak complex amplitude.
    """
    path, base, grid, modes, offset = relay
    pupil = base.grid
    source = PointSource(offset)
    # The reference needs a square. The rows of the grid are its middle ones.
    square = PixelGrid.regular((11, 11), 0.013, "arcsec")
    expected = []
    for nm in NODES:
        frame = Frame(nm, DIAMETER_M, "circumscribed")
        entrance = source.entrance_field(base, nm, DIAMETER_M)
        mask = path.stage("mask")
        if isinstance(mask, AngularMask):
            window = mask_window(pupil, 2, frame=frame)
            x, y = window.to_arcsec(nm).coordinates()
            mask = FocalPlaneMask(
                Fraunhofer(pupil, window), mask.profile.transmission(x, y)
            )
        science = Fraunhofer(pupil, square.to_lod(nm, frame))
        mono = OpticalPath(
            (
                Stage("wavefront", PhaseScreen(modes, pupil, wavelength_nm=nm)),
                Stage("mask", mask),
                Stage("lyot", path.stage("lyot")),
                Stage("science", science),
            )
        )
        out, _ = mono.propagate(entrance)
        expected.append(out.data[2:9] / frame.lod_to_arcsec(nm))
    reference = np.stack(expected)
    tol = float(ulps(128, abs(reference).max()))

    def field(nm):
        return path.focal_field(
            base, offset, nm, grid, band=BAND, diameter_m=DIAMETER_M, wavefront=modes
        ).data

    nodes = jnp.asarray(NODES)
    eager = np.stack([field(nm) for nm in NODES])
    mapped = jax.jit(jax.vmap(field))(nodes)
    looped = jax.jit(lambda waves: jax.lax.map(jax.checkpoint(field), waves))(nodes)
    for data in (eager, mapped, looped):
        np.testing.assert_allclose(data, reference, atol=tol, rtol=0)


@vv.case("linearization", "code-verification", basis="spike")
def test_field_products(relay):
    """Fails if a mode, stop, mask, offset or shift tangent is lost or conjugated.

    Scale each direction to order one. A centered step of 1e-5 leaves
    second-order truncation and roundoff below 1e-8 of each column's norm.
    Split real and imaginary parts to test the real Euclidean transpose.
    """
    path, base, grid, modes, offset = relay
    x, y = base.grid.coordinates()

    def images(z):
        wave = eqx.tree_at(lambda m: m.coeffs, modes, modes.coeffs + 100 * z[:2])
        entrance = eqx.tree_at(lambda e: e.data, base, base.data + z[2] * x)
        moved = eqx.tree_at(
            lambda p: p.stage("lyot").transmission,
            path,
            replace_fn=lambda t: t + z[3] * y,
        )
        if isinstance(path.stage("mask"), MultiScaleVortex):
            moved = eqx.tree_at(
                lambda p: p.stage("mask").levels[-1][1],
                moved,
                replace_fn=lambda a: a * (1j * z[4] + 1),
            )
        else:
            moved = eqx.tree_at(
                lambda p: p.stage("mask").profile.regions[0].amplitude,
                moved,
                0.37 + z[4],
            )

        def one(nm):
            return moved.focal_field(
                entrance,
                offset + z[5:7] * 0.03,
                nm,
                grid,
                band=BAND,
                diameter_m=DIAMETER_M,
                wavefront=wave,
                shift_arcsec=z[7:] * 0.02,
            ).data

        data = jax.vmap(one)(jnp.asarray(NODES))
        return jnp.stack([data.real, data.imag])

    origin, step = jnp.zeros(9), 1e-5
    weights = np.random.default_rng(0).normal(size=(2, len(NODES), *grid.shape))

    @jax.jit
    def products(ends):
        """Images at the ends, and every product at the origin, as one program."""
        _, push = jax.linearize(images, origin)
        _, pull = jax.vjp(images, origin)
        columns = jax.vmap(push)(jnp.eye(9))
        return jax.lax.map(images, ends), columns, pull(weights)[0]

    ends = step * np.concatenate([np.eye(9), -np.eye(9)])
    values, columns, pulled = map(np.asarray, products(ends))
    differences = (values[:9] - values[9:]) / (2 * step)
    for actual, target in zip(columns, differences, strict=True):
        assert np.linalg.norm(actual - target) < 1e-8 * np.linalg.norm(target)
    expected = columns.reshape((9, -1)) @ np.ravel(weights)
    np.testing.assert_allclose(
        pulled, expected, rtol=0, atol=float(ulps(256, abs(expected).max()))
    )


@vv.case("airy-fraunhofer", "code-verification", basis="floating-point")
def test_complex_peak_and_sampling_guards():
    """Fails if a reflection moves the peak or a bad node silently aliases.

    A uniform pupil, constant mask and quarter-wave piston give an imaginary
    peak at the source, with amplitude set by the two transmissions.
    """
    pupil = PixelGrid.pupil(10)
    flat = jnp.ones(pupil.shape)
    entrance = Field(flat, pupil, PlaneKind.PUPIL)
    mask = BandLimitedRoundMask(
        30.0, regions=(MaskRegion.box(-500, 500, -500, 500, 0.7),)
    )
    lyot = SampledOptic(0.6 * flat, pupil, PlaneKind.PUPIL)
    lod = lambda_d_to_arcsec(1.0, BAND.low_nm, DIAMETER_M)

    transform = FullBandFraunhofer(pupil, FRAME, 2)
    path = OpticalPath(
        (
            Stage("flip", CoordinateInversion(pupil)),
            Stage("mask", AngularMask(mask, transform)),
            Stage("lyot", lyot),
        )
    )
    grid = PixelGrid.regular((7, 11), lod / 3, "arcsec")
    offset = jnp.array([2, -1]) * lod / 3
    modes = ModeBasis(flat[None], jnp.array([BAND.low_nm / 4]))

    def image(p, position, nm, output=grid, shift=None):
        return p.focal_field(
            entrance,
            position,
            nm,
            output,
            band=BAND,
            diameter_m=DIAMETER_M,
            wavefront=modes,
            shift_arcsec=shift,
        )

    field = image(path, offset, BAND.low_nm)
    assert field.grid == grid and field.plane == PlaneKind.FOCAL
    peak = 0.7 * 0.6j / lod
    np.testing.assert_allclose(
        field.data[2, 7], peak, rtol=0, atol=float(ulps(32, peak))
    )
    tabulated = OpticalPath(
        (
            Stage("flip", ChromaticTable((path.stage("flip"),), (BAND.low_nm,))),
            *path.stages[1:],
        )
    )
    np.testing.assert_allclose(
        image(tabulated, offset, BAND.low_nm).data[2, 7],
        peak,
        rtol=0,
        atol=float(ulps(32, peak)),
    )
    coarse = FullBandFraunhofer(pupil, FRAME, 1)
    with pytest.raises(ValueError, match="at least 2"):
        AngularMask(mask, coarse)
    replaced = eqx.tree_at(lambda p: p.stage("mask").transform, path, coarse)
    with pytest.raises(ValueError, match="at least 2"):
        image(replaced, offset, BAND.low_nm)
    with pytest.raises(ValueError, match="undersamples"):
        image(
            path, offset, BAND.high_nm, PixelGrid.regular(grid.shape, lod / 2, "arcsec")
        )
    with pytest.raises(ValueError, match="Nyquist"):
        image(path, offset, BAND.high_nm, PixelGrid.regular((7, 31), lod / 3, "arcsec"))
    with pytest.raises(eqx.EquinoxRuntimeError, match="wavelength outside"):
        image(path, offset, BAND.low_nm - 1)

    @eqx.filter_jit
    def batch(nodes, position, shift=None):
        return jax.vmap(lambda nm: image(path, position, nm, shift=shift).data)(nodes)

    for invalid in (BAND.low_nm - 1e-7, BAND.high_nm + 1e-7, jnp.nan):
        with pytest.raises(eqx.EquinoxRuntimeError, match="wavelength outside"):
            batch(jnp.array([BAND.low_nm, invalid]), offset).block_until_ready()
    with pytest.raises(eqx.EquinoxRuntimeError, match="source offset"):
        batch(jnp.asarray(NODES[:2]), offset * 10).block_until_ready()
    with pytest.raises(eqx.EquinoxRuntimeError, match="shifted grid"):
        batch(
            jnp.asarray(NODES[:2]), offset, jnp.array([4 * lod, 0.0])
        ).block_until_ready()


@pytest.mark.parametrize("mapped", [False, True], ids=["eager", "lax_map"])
@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("mask", "AngularMask"),
        ("mask_table", "AngularMask"),
        ("fresnel", "fixed at 480 nm"),
        ("roll", "clock"),
        ("stop", "diameter"),
        ("stop_table", "diameter"),
    ],
)
def test_incompatible_stage_sampling(case, message, mapped):
    """Reject incompatible samples before binding or stacking table entries."""
    pupil = PixelGrid.pupil(8)
    entrance = Field(jnp.ones(pupil.shape), pupil, PlaneKind.PUPIL)
    grid = PixelGrid.regular((5, 5), 0.01, "arcsec")
    nodes = (BAND.low_nm, BAND.high_nm)
    if case in ("mask", "mask_table"):
        masks = tuple(
            AngularMask(
                BandLimitedRoundMask(38.0),
                FullBandFraunhofer(pupil, Frame(nm, DIAMETER_M, "circumscribed"), 2),
            ).at_wavelength(nm)
            for nm in nodes
        )
        op = masks[0] if case == "mask" else ChromaticTable(masks, nodes)
    elif case == "fresnel":
        op = Fresnel(
            pupil,
            distance_m=0.1,
            beam_diameter_m=0.1,
            wavelength_nm=BAND.low_nm,
            plane_out=PlaneKind.PUPIL,
        )
    elif case == "roll":
        c, s = 0.01 * np.array([np.cos(0.5), np.sin(0.5)])
        grid = PixelGrid(grid.shape, 2.0, 2.0, ((c, -s), (s, c)), "arcsec")
        op = CoordinateInversion(pupil)
    else:
        outline = demo_outline()
        stops = tuple(
            PlacedStop(
                outline, Placement(frame=outline.frame), pupil, pupil_diameter_m=d
            )
            for d in (DIAMETER_M, 6.0)
        )
        op = stops[1] if case == "stop" else ChromaticTable(stops, nodes)
    path = OpticalPath((Stage("relay", op),))

    def one(nm):
        return path.focal_field(
            entrance, jnp.zeros(2), nm, grid, band=BAND, diameter_m=DIAMETER_M
        ).data

    with pytest.raises(ValueError, match=message):
        if mapped:
            jax.jit(lambda waves: jax.lax.map(one, waves))(jnp.array(nodes))
        else:
            one(BAND.high_nm)


class _RoundOrSquare(eqx.Module):
    """Two profiles behind a traced switch, so that one program serves both."""

    smooth: BandLimitedRoundMask
    square: jax.Array

    def transmission(self, x_arcsec, y_arcsec):
        hard = jnp.maximum(abs(x_arcsec), abs(y_arcsec)) >= 0.12
        soft = self.smooth.transmission(x_arcsec, y_arcsec)
        return jnp.where(self.square, hard, soft)


@vv.case(
    "focal-mask-traced-profile",
    "solution-verification",
    refined_parameter="mask samples per lambda/D",
    basis="spike",
)
def test_mask_sampling_at_band_edges(record_property):
    """Check smooth-mask convergence and measure the effect of a hard edge.

    Compare on-axis leaked power over a 20 lambda/D image (blue scale)
    with a 48-sample Fourier grid. In a refinement study the smooth mask
    converged within 20 ppm at two samples and improved on each doubling.
    The 0.24 arcsec square snaps to different cells at each wavelength.
    Record the error at four samples. Refining to 16 samples brought both
    errors below 3 percent in the study.
    """
    n = 24
    pupil = PixelGrid.pupil(n)
    radius = pupil.radius()
    ap = jnp.clip((0.5 - radius) * n + 0.5, 0, 1)
    stop = jnp.clip((0.4 - radius) * n + 0.5, 0, 1)
    entrance = Field(ap, pupil, PlaneKind.PUPIL)
    lyot = SampledOptic(stop, pupil, PlaneKind.PUPIL)
    grid = PixelGrid.regular((61, 61), FRAME.lod_to_arcsec(BAND.low_nm) / 3, "arcsec")

    @partial(jax.jit, static_argnames="samples")
    def leaks(square, samples):
        profile = _RoundOrSquare(BandLimitedRoundMask(38.0), square)
        mask = AngularMask(profile, FullBandFraunhofer(pupil, FRAME, samples))
        path = OpticalPath((Stage("mask", mask), Stage("lyot", lyot)))

        def one(nm):
            field = path.focal_field(
                entrance, jnp.zeros(2), nm, grid, band=BAND, diameter_m=DIAMETER_M
            )
            return field.energy()

        return jax.lax.map(one, jnp.array([BAND.low_nm, BAND.high_nm]))

    def leak(square, samples):
        return np.asarray(leaks(jnp.array(square), samples=samples))

    reference = leak(False, 48)
    errors = np.abs([leak(False, k) / reference - 1 for k in (2, 4, 8)])
    record_property("smooth_order", (np.log2(errors[0] / errors[-1]) / 2).tolist())
    assert np.all(errors[0] < 2e-5)
    assert np.all(np.diff(errors, axis=0) < 0)
    reference = leak(True, 48)
    blue, red = abs(leak(True, 4) / reference - 1)
    record_property("square_relative_errors", [float(blue), float(red)])
    np.testing.assert_allclose(leak(True, 16), reference, rtol=0.03, atol=0)


@vv.case("focal-mask-traced-profile", "code-verification", basis="exact-algebra")
def test_chromatic_amplitude():
    """Fails if an angular mask drops dispersion or loses its complex phase.

    A spatially constant amplitude commutes with the Fourier pair. Allow
    128 peak ULPs for the round trip and its wavelength derivative.
    """

    class Film:
        def transmission(self, x_arcsec, y_arcsec, *, wavelength_nm):
            return 0.5 + 1j * (wavelength_nm / BAND.low_nm - 1)

        def spectral_breaks_nm(self):
            return np.array([NODES[1]])

    pupil = PixelGrid.pupil(8)
    mask = AngularMask(Film(), FullBandFraunhofer(pupil, FRAME, 2))
    field = Field(jnp.eye(8), pupil, PlaneKind.PUPIL)

    def propagate(nm):
        return mask.at_wavelength(nm)(field).data

    nodes = jnp.array(NODES)
    actual, slope = eqx.filter_jit(
        jax.vmap(lambda nm: jax.jvp(propagate, (nm,), (nm,)))
    )(nodes)
    expected = 1j * nodes[:, None, None] / BAND.low_nm * field.data
    np.testing.assert_allclose(
        slope, expected, atol=ulps(128, nodes.max() / BAND.low_nm), rtol=0
    )
    np.testing.assert_allclose(
        actual, expected + (0.5 - 1j) * field.data, atol=ulps(128, 1.0), rtol=0
    )
    np.testing.assert_array_equal(mask.spectral_breaks_nm(), [NODES[1]])
