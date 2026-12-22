"""A live pupil relay at the sampled-light boundary."""

from dataclasses import replace

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.conversions import lambda_d_to_arcsec
from hwoutils.testing import ulps
from optixstuff.grids import Frame, PixelGrid
from optixstuff.light import PIXEL_UNKNOWN, BandRule, Pose, Wavefront
from optixstuff.spectral import Band
from optixstuff.testing_optics import check_optics

from physicaloptix.core import Field, PlaneKind
from physicaloptix.elements import (
    AngularMask,
    BandLimitedRoundMask,
    CoordinateInversion,
    DispersiveScreen,
    MaskRegion,
    ModeBasis,
    MultiScaleVortex,
    SampledOptic,
)
from physicaloptix.live import LiveOptics
from physicaloptix.path import OpticalPath, Stage
from physicaloptix.sources import PointSource
from physicaloptix.transforms import AffineFraunhofer, FullBandFraunhofer

pytestmark = pytest.mark.float64_only(reason="sampled light requires double precision")
BAND = Band(500.0, 560.0)
D = 6.0
LOD = float(lambda_d_to_arcsec(1.0, BAND.low_nm, D))
AT = np.array([3.75, -1.55]) * LOD


def _optic(kind, clock=0.0):
    pupil = PixelGrid.pupil(24)
    x, y = pupil.coordinates()
    r = jnp.hypot(x, y)
    entrance = Field(
        jax.nn.sigmoid(96 * (0.47 - r)) * (r < 0.5), pupil, PlaneKind.PUPIL
    )
    modes = ModeBasis(
        jnp.stack([4 * x, 8 * r**2 - 1]), jnp.zeros(2), names=("tip", "focus")
    )
    stages = ()
    if kind != "open":
        stop = SampledOptic(
            jax.nn.sigmoid(96 * (0.38 - r)) * (r < 0.5), pupil, PlaneKind.PUPIL
        )
        if kind == "lyot":
            frame = Frame(BAND.low_nm, D, "circumscribed")
            mask = AngularMask(
                BandLimitedRoundMask(90.0), FullBandFraunhofer(pupil, frame, 2)
            )
        else:
            mask = MultiScaleVortex.build(6, 24, q=8, window_size=4)
        stages = (Stage("mask", mask), Stage("stop", stop))
    return LiveOptics(entrance, OpticalPath(stages), BAND, D, modes, clock)


@pytest.mark.slow(
    reason="shared contract compiles all three reads and their derivatives"
)
@pytest.mark.parametrize("kind", ("open", "lyot", "vortex"))
@pytest.mark.parametrize("clock", (0.0, 0.3))
@pytest.mark.parametrize("single", (False, True), ids=("double", "single"))
@vv.seam("physicaloptix", "optixstuff")
@vv.case("airy-fraunhofer", "code-verification", basis="spike")
def test_live_optics(kind, clock, single):
    """Fails if position, pose, spread, energy or status changes across reads.

    The energy reference stops in the pupil. Allow 10 percent for the
    wings beyond the small grid. The cell sum is exact for the same sky.
    """
    optic = replace(_optic(kind, clock), single=single)
    step = 0.45 * LOD
    grid = PixelGrid.regular((25, 25), step, "arcsec")
    if clock:
        c, s = step * np.cos(clock), step * np.sin(clock)
        grid = PixelGrid(
            (25, 25), 11.6, 12.3, ((c, -s * 1.02), (s, c * 0.97)), "arcsec"
        )
    rule = BandRule.from_band(BAND, order=2)
    science = AffineFraunhofer(optic.entrance.grid, grid, D)
    source = PointSource(science.to_clocked(AT))
    power = []
    for nm in np.asarray(rule.nodes_nm):
        field = source.entrance_field(optic.entrance, nm, D)
        out, _ = optic.path.at_wavelength(nm).propagate(field)
        power.append(out.energy() / field.energy())
    reach = optic.reach_arcsec
    # The tip map rises by four nm across the clocked pupil per nm of tip.
    shift = 4 * LOD / BAND.low_nm * np.array([np.cos(clock), np.sin(clock)])
    rtol = 1e-5 if single else 1e-9
    check_optics(
        optic,
        grid,
        rule,
        offset_arcsec=AT,
        edge_arcsec=[-reach, 0.0],
        beyond_arcsec=[0.0, 1.01 * reach],
        refused_nm=561.0,
        throughput=power,
        wavefront=Wavefront(("focus", "tip"), [-2.0, 3.0], [[0.5], [0.8]]),
        pose=Pose(np.array([0.5, -0.3]) * LOD),
        diameter_arcsec=0.1 * LOD,
        tilt=("tip", shift),
        rtol=rtol,
        sky_rtol=rtol,
        slope_rtol=1e-4 if single else 1e-5,
    )


@pytest.mark.parametrize("kind", ("open", "lyot", "vortex"))
@vv.case("airy-fraunhofer", "code-verification", basis="floating-point")
def test_node_images(kind):
    """Fails if normalization, tilt sign, mode order or color changes.

    A path ramp of one wavelength per diameter gives the same tilt as a
    positive source displacement of one lambda/D at that wavelength.
    Allow 256 ULPs of peak for phase and Fourier summation roundoff.
    """
    optic = _optic(kind)
    grid = PixelGrid.regular((11, 13), 0.41 * LOD, "arcsec")
    nodes = np.array([500.0, 517.0, 560.0])
    expected = []
    for nm in nodes:
        field = PointSource(np.array([LOD, 0.0])).entrance_field(optic.entrance, nm, D)
        out, _ = optic.path.at_wavelength(nm).propagate(field)
        focus = AffineFraunhofer(field.grid, grid, D).at_wavelength(nm)(out)
        expected.append(abs(focus.data) ** 2 / field.energy())
    wavefront = Wavefront(("focus", "tip"), [0.0, BAND.low_nm / 4])
    image = replace(optic, batch_size=2).columns(
        jnp.zeros(2), None, nodes, grid, wavefront
    )
    np.testing.assert_allclose(
        image.data, expected, rtol=0, atol=float(ulps(256, np.max(expected)))
    )


@vv.case("airy-fraunhofer", "code-verification", basis="floating-point")
@pytest.mark.parametrize("axes", ("y", "x", "yx", "xx"))
def test_reflected_tilts(axes):
    """Fails if a reflection or reordered basis reverses or swaps a tilt.

    Each one-wave ramp must land at +1 lambda/D, with the same intensity
    as a displaced source to 256 peak ULPs of Fourier roundoff.
    """
    optic = _optic("open")
    pupil = optic.entrance.grid
    x, y = pupil.coordinates()
    modes = ModeBasis(jnp.stack([y, x]), jnp.zeros(2), names=("y", "x"))
    grid = PixelGrid.regular((11, 11), LOD / 4, "arcsec")
    stages = tuple(
        Stage(f"flip{i}", CoordinateInversion(pupil, axis))
        for i, axis in enumerate(axes)
    )
    relay = replace(optic, path=OpticalPath(stages), modes=modes)

    def tilt(direction):
        wave = Wavefront(("x", "y"), direction * BAND.low_nm)
        return relay.columns(jnp.zeros(2), None, [BAND.low_nm], grid, wave).data

    def move(direction):
        return relay.columns(direction * LOD, None, [BAND.low_nm], grid).data

    expected = jax.vmap(move)(jnp.eye(2))
    np.testing.assert_array_equal(
        expected.reshape(2, -1).argmax(axis=1), [5 * 11 + 9, 9 * 11 + 5]
    )
    np.testing.assert_allclose(
        jax.vmap(tilt)(jnp.eye(2)),
        expected,
        rtol=0,
        atol=float(ulps(256, expected.max())),
    )


@vv.case("vortex-null", "code-verification", basis="exact-algebra")
def test_vortex_taper():
    """Fails if the square taper misses a shift, a rotation or a color.

    The untapered half-width is 6 blue lambda/D and 6.72 at the red edge.
    The detector is rolled by 45 degrees and shifted by (0.5, 0.25) pixels.
    """
    optic = _optic("vortex", np.pi / 4)
    mask = MultiScaleVortex.build(6, 24, q=8, window_size=4, outer_taper=0.5)
    optic = eqx.tree_at(lambda o: o.path.stage("mask"), optic, mask)
    a = 0.4 * LOD / np.sqrt(2)
    grid = PixelGrid((33, 33), 16, 16, ((a, -a), (a, a)), "arcsec")
    pose = Pose(jnp.array([a, 3 * a]) / 4)
    image = optic.columns(AT, None, [500.0, 560.0], grid, pose=pose)
    expected = np.full(grid.shape, PIXEL_UNKNOWN)
    expected[2:32, 2:32] = 0
    np.testing.assert_array_equal(image.status[0], expected)
    np.testing.assert_array_equal(image.status[1], 0)
    beyond = jnp.array([0.0, 1.01 * optic.reach_arcsec])
    lost = optic.columns(beyond, None, [500.0, 560.0], grid, pose=pose)
    marks = optic.mark_source(False, beyond, None, grid, pose)
    np.testing.assert_array_equal(lost.status, np.broadcast_to(marks, lost.data.shape))


@pytest.mark.medium(reason="forward and reverse products of the joint quadrature")
@vv.case("linearization", "code-verification", basis="spike")
def test_joint_derivatives():
    """Fails if a mask, stop, mode, covariance column or disk tangent is lost.

    The central differences use a step of 1e-4 in scaled parameters. Compare
    each independently, so a large mode cannot hide a missing weak one.
    """
    optic = _optic("lyot")
    mask = optic.path.stage("mask").profile
    region = MaskRegion.box(5, 55, -45, -4, 0.35)
    optic = eqx.tree_at(
        lambda o: o.path.stage("mask").profile, optic, replace(mask, regions=(region,))
    )
    grid = PixelGrid.regular((7, 7), 0.4 * LOD, "arcsec")
    stop = optic.path.stage("stop").transmission

    def image(z):
        trial = eqx.tree_at(
            lambda o: (
                o.path.stage("mask").profile.regions[0].amplitude,
                o.path.stage("stop").transmission,
            ),
            optic,
            (region.amplitude + z[0], stop * (1 + z[1])),
        )
        wave = Wavefront(
            optic.modes.names,
            jnp.array([5.0, -7.0]) + 10 * z[2:4],
            jnp.array([[2.0, 0.5], [-1.0, 2.0]]) + z[4:8].reshape(2, 2),
        )
        return trial.columns(
            jnp.array([0.8, -0.45]) * LOD,
            (0.15 + z[8]) * LOD,
            jnp.array([500.0, 560.0]),
            grid,
            wave,
        ).data

    evaluate = eqx.filter_jit(image)
    z = jnp.zeros(9)
    h = 1e-4
    differences = jnp.stack(
        [(evaluate(d) - evaluate(-d)) / (2 * h) for d in h * jnp.eye(9)]
    )
    slopes = eqx.filter_jit(jax.jacfwd(image))(z)
    for actual, target in zip(jnp.moveaxis(slopes, -1, 0), differences, strict=True):
        assert jnp.linalg.norm(actual - target) < 1e-6 * jnp.linalg.norm(target)
    data, pull = jax.vjp(evaluate, z)
    weights = jax.random.normal(jax.random.key(0), data.shape)
    target = jnp.tensordot(weights, slopes, axes=data.ndim)
    np.testing.assert_allclose(
        pull(weights)[0], target, atol=float(ulps(512, abs(target).max())), rtol=0
    )


@vv.case("linearization", "code-verification", basis="spike")
def test_precision_and_support():
    """Fails if the path casts the model, a derivative or a stored leak goes stale.

    Compare the density and a directional slope to double precision, allowing
    2e-5 of peak for roundoff in this shallow null.
    """
    optic = _optic("lyot")
    grid = PixelGrid.regular((9, 9), 0.4 * LOD, "arcsec")

    def read(o):
        def image(x):
            return o.columns(x * LOD, None, jnp.array([530.0]), grid).data

        return jax.jvp(image, (jnp.array([1.0, 0.4]),), (jnp.array([0.6, -0.2]),))

    single = replace(optic, single=True)
    for actual, expected in zip(read(single), read(optic), strict=True):
        assert actual.dtype == np.float64
        np.testing.assert_allclose(
            actual, expected, atol=2e-5 * abs(expected).max(), rtol=0
        )
    change = eqx.tree_at(
        lambda o: o.path.stage("mask").profile, optic, BandLimitedRoundMask(9.0)
    )
    assert (
        change.support.leak_estimate_per_arcsec2
        < optic.support.leak_estimate_per_arcsec2
    )


def test_incompatible_stages():
    """Fails if an unnamed basis, wrong diameter or clamped table is accepted."""
    optic = _optic("lyot")
    with pytest.raises(ValueError, match="batch_size"):
        replace(optic, batch_size=0)
    with pytest.raises(ValueError, match="names"):
        replace(optic, modes=replace(optic.modes, names=None))
    for names in [("tip",), ("tip", "tip")]:
        with pytest.raises(ValueError, match="names"):
            replace(optic.modes, names=names)
    with pytest.raises(ValueError, match="diameter"):
        replace(optic, diameter_m=2 * D)
    surface = DispersiveScreen(
        optic.modes,
        jnp.ones((2, 2)) * 1j,
        [510.0, 600.0],
        optic.entrance.grid,
        wavelength_nm=550.0,
    )
    with pytest.raises(ValueError, match="surface"):
        replace(
            optic, path=OpticalPath((*optic.path.stages, Stage("surface", surface)))
        )
    valid = eqx.tree_at(
        lambda s: s.table_wavelengths_nm, surface, jnp.array([490.0, 600.0])
    )
    relay = replace(optic, path=OpticalPath((Stage("surface", valid),)))
    grid = PixelGrid.regular((3, 3), 0.4 * LOD, "arcsec")

    @eqx.filter_jit
    def read(knots):
        moved = eqx.tree_at(
            lambda o: o.path.stage("surface").table_wavelengths_nm, relay, knots
        )
        return moved.columns(AT, None, [500.0], grid).data

    with pytest.raises(eqx.EquinoxRuntimeError, match="surface"):
        read(surface.table_wavelengths_nm).block_until_ready()


@vv.case("airy-fraunhofer", "code-verification", basis="mutation")
def test_fourth_order_leak():
    """Fails if a disk loses its fourth moment or its cross term with drift.

    Three samples with weights (1,-2,1) have on-axis field 2(cos(t)-1)
    before normalization. Its square is t^4 to relative error <= t^2/6.
    On the unit disk E[x^4] = 1/8 and E[x^2] = 1/4. An independent
    Gaussian tilt with the disk radius as its rms adds 3 + 6/4 to that
    fourth moment. Bound the remainder at the largest quadrature tilt.
    """
    n = 9
    pupil = PixelGrid.pupil(n)
    amplitude = jnp.zeros(pupil.shape).at[4, 3:6].set(jnp.array([1.0, -2.0, 1.0]))
    optic = LiveOptics(
        Field(amplitude, pupil, PlaneKind.PUPIL), OpticalPath(()), BAND, D
    )
    grid = PixelGrid.regular((1, 1), 0.4 * LOD, "arcsec")
    diameter = 0.1 * LOD
    light = optic.columns(jnp.zeros(2), diameter, [BAND.low_nm], grid).data.item()
    phase = np.pi * diameter / (n * LOD)
    leak = phase**4 / (8 * 6 * n**2 * LOD**2)
    np.testing.assert_allclose(light, leak, atol=0, rtol=phase**2 / 6)

    x, _ = pupil.coordinates()
    modes = ModeBasis(x[None], jnp.zeros(1), names=("tip",))
    optic = replace(optic, modes=modes)
    sigma = BAND.low_nm * diameter / (2 * LOD)
    nodes = jnp.array([500.0, 531.0, 560.0])

    def joint(o, root):
        wave = Wavefront(modes.names, [0.0], root)
        return o.columns(jnp.zeros(2), diameter, nodes, grid, wave)

    image = joint(optic, [[sigma]])
    np.testing.assert_allclose(
        image.data[0],
        leak * (1 + 8 * (3 + 6 / 4)),
        atol=0,
        rtol=((1 + np.sqrt(3)) * phase) ** 2 / 6,
    )
    # The joint point batch splits a pair and has an incomplete tail.
    padded = joint(replace(optic, batch_size=2), [[0.0, sigma, 0.0, 0.0]])
    np.testing.assert_allclose(
        padded.data, image.data, rtol=0, atol=float(ulps(256, image.data.max()))
    )
    np.testing.assert_array_equal(padded.status, image.status)


@vv.case("airy-fraunhofer", "code-verification", basis="floating-point")
def test_negative_spread_pixel():
    """Fails if a negative quadrature result is clipped or readable.

    Four equal columns each move the on-axis peak to the first null of
    a square pupil. Only the negative center weight contributes, to
    within 64 peak ULPs of Fourier roundoff.
    """
    pupil = PixelGrid.pupil(8)
    x, _ = pupil.coordinates()
    modes = ModeBasis(x[None], jnp.zeros(1), names=("tip",))
    optic = LiveOptics(
        Field(jnp.ones(pupil.shape), pupil, PlaneKind.PUPIL),
        OpticalPath(()),
        BAND,
        D,
        modes,
    )
    grid = PixelGrid.regular((1, 1), 0.4 * LOD, "arcsec")
    root = jnp.full((1, 4), BAND.low_nm / np.sqrt(3))
    wave = Wavefront(modes.names, [0.0], root)
    image = optic.columns(jnp.zeros(2), None, [BAND.low_nm], grid, wave)
    peak = 1 / LOD**2
    np.testing.assert_allclose(
        image.data, -peak / 3, rtol=0, atol=float(ulps(64, peak))
    )
    np.testing.assert_array_equal(image.status, PIXEL_UNKNOWN)
