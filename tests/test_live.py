"""A live pupil relay at the sampled-light boundary."""

from dataclasses import replace

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.conversions import arcsec_to_rad, lambda_d_to_arcsec
from hwoutils.testing import ulps
from jax.test_util import check_grads
from optixstuff.grids import Frame, PixelGrid
from optixstuff.light import PIXEL_UNKNOWN, BandRule, Lattice, Pose, Wavefront
from optixstuff.optics import AbstractOptics
from optixstuff.placement import Outline, Placement, Segment
from optixstuff.pupil import SegmentedPupil
from optixstuff.spectral import Band
from optixstuff.starlight import turned_grid
from optixstuff.testing_optics import check_optics
from scipy.integrate import quad
from scipy.signal import fftconvolve
from scipy.special import j0, j1

from physicaloptix import live, zernike_basis
from physicaloptix.core import Field, PlaneKind
from physicaloptix.design import (
    Prescription,
    SamplingPlan,
    VortexMask,
    circular_outline,
)
from physicaloptix.elements import (
    AngularMask,
    BandLimitedRoundMask,
    CoordinateInversion,
    DispersiveScreen,
    DispersiveTilt,
    MaskRegion,
    ModeBasis,
    MultiScaleVortex,
    PhaseScreen,
    PlacedStop,
    SampledOptic,
    SampledPhaseScreen,
    TabulatedPhaseScreen,
)
from physicaloptix.live import LiveOptics
from physicaloptix.path import OpticalPath, Stage
from physicaloptix.sources import PointSource
from physicaloptix.system import BeamSplitter, Branch, OpticalSystem
from physicaloptix.transforms import AffineFraunhofer, Fresnel, FullBandFraunhofer

pytestmark = pytest.mark.float64_only(reason="sampled light requires double precision")
BAND = Band(500.0, 560.0)
D = 6.0
LOD = float(lambda_d_to_arcsec(1.0, BAND.low_nm, D))
AT = np.array([3.75, -1.55]) * LOD


def _optic(kind, clock=0.0, n=24):
    pupil = PixelGrid.pupil(n)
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
            mask = MultiScaleVortex.build(6, n, q=8, window_size=4)
        stages = (Stage("mask", mask), Stage("stop", stop))
    return LiveOptics(entrance, OpticalPath(stages), BAND, D, modes, clock)


def test_splitter_loss_survives_mask_removal():
    """Fails if removing a focal mask also restores the light of another arm."""
    optic = _optic("open", n=8)
    split = BeamSplitter.energy(0.75, grid=optic.entrance.grid, plane=PlaneKind.PUPIL)
    fork = OpticalSystem(optic.path, split, (Branch("a", "transmit", optic.path),))
    channel = replace(optic, path=fork.as_channel_path("a")[0])
    out, _ = channel.without_mask().path.propagate(optic.entrance)
    np.testing.assert_array_equal(out.data, optic.entrance.data / 2)


def _with_rear(optic, maps, names, before=()):
    """Put named modes behind the stages of an optic, and more stages in front."""
    basis = ModeBasis(maps, jnp.zeros(len(names)), names=names)
    rear = PhaseScreen(basis, optic.entrance.grid, wavelength_nm=BAND.low_nm)
    stages = (*before, *optic.path.stages, Stage("rear", rear))
    return replace(optic, path=OpticalPath(stages))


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
    wings beyond the small grid. With 32 pupil samples the room of the lattice
    ends at 6.5 lambda/D.
    """
    optic = replace(_optic(kind, clock, n=32), single=single)
    optic = eqx.tree_at(lambda o: o.modes.coeffs, optic, jnp.array([4.0, -9.0]))
    wavefront = Wavefront(("focus", "tip"), [-2.0, 3.0], [[0.5], [0.8]])
    if kind == "lyot":
        x, y = optic.entrance.grid.coordinates()
        optic = _with_rear(optic, 8 * (x * y)[None], ("rear",))
        at = lambda o: o.path.stage("rear").basis.coeffs  # noqa: E731
        optic = eqx.tree_at(at, optic, jnp.array([7.0]))
        wavefront = wavefront + Wavefront(("rear",), [5.0], [[0.6]])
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
        own = SampledPhaseScreen(optic.modes.opd(), field.grid)
        out, _ = optic.path.at_wavelength(nm).propagate(own.at_wavelength(nm)(field))
        power.append(out.energy() / field.energy())
    reach = optic.reach_arcsec
    # The tip map rises by four nm across the clocked pupil per nm of tip.
    shift = 4 * LOD / BAND.low_nm * np.array([np.cos(clock), np.sin(clock)])
    rtol = 1e-5 if single else 1e-9
    pose = Pose(np.array([0.5, -0.3]) * LOD)
    # On a clocked diagonal the grid stays within half the angular band.
    edge = clock + 3 * np.pi / 4
    # Beyond the reach on the side of the corner that the points miss.
    corner = jnp.array(grid.pixel_to_unit(0, 24)) - pose.shift_arcsec
    check_optics(
        optic,
        grid,
        rule,
        offset_arcsec=AT,
        edge_arcsec=reach * np.array([np.cos(edge), np.sin(edge)]),
        beyond_arcsec=corner * (1.01 * reach / jnp.linalg.norm(corner)),
        refused_nm=561.0,
        throughput=power,
        wavefront=wavefront,
        pose=pose,
        diameter_arcsec=0.1 * LOD,
        tilt=("tip", shift),
        rtol=rtol,
        slope_rtol=1e-4 if single else 1e-5,
    )


@eqx.filter_jit
def _full_sky(optic, radiance, nodes, grid, pose):
    """Sum one complete angular period in the pupil frame, forward only."""
    pupil = optic.entrance.grid
    science = AffineFraunhofer(pupil, grid, optic.diameter_m, pose.shift_arcsec)
    offsets = jnp.stack(pupil.coordinates(), axis=-1).reshape(-1, 2) * pupil.shape[0]

    def node(pair):
        nm, level = pair
        path = optic.path.at_wavelength(nm)
        lod = lambda_d_to_arcsec(1.0, nm, optic.diameter_m)

        def add(total, offset):
            source = PointSource(offset * lod)
            field = source.entrance_field(optic.entrance, nm, optic.diameter_m)
            out, _ = path.propagate(field)
            return total + abs(science.evaluate(out, nm).data) ** 2, None

        power, _ = jax.lax.scan(add, jnp.zeros(grid.shape), offsets)
        return power * level * arcsec_to_rad(lod) ** 2 / optic.entrance.energy()

    return jax.lax.map(node, (nodes, radiance)).sum(axis=0)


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
    last = stages[-1].name
    signs = tuple(-1 if axis == axes[-1] else 1 for axis in "xy")
    assert (
        tuple(np.multiply(relay.path.parity(), relay.path.parity(before=last))) == signs
    )
    before = relay.field_before(last, AT, BAND.low_nm, grid=grid)
    focused = AffineFraunhofer(pupil, grid, D).at_wavelength(BAND.low_nm)
    after = stages[-1].op(before)
    reference = relay.columns(AT, None, [BAND.low_nm], grid).data[0]
    np.testing.assert_allclose(
        abs(focused(after).data) ** 2,
        reference,
        rtol=0,
        atol=ulps(256, reference.max()),
    )

    def image(source, ramp):
        wave = Wavefront(("x", "y"), ramp * BAND.low_nm)
        return relay.columns(source * LOD, None, [BAND.low_nm], grid, wave).data

    one, no = np.eye(2), np.zeros((2, 2))
    images = jax.vmap(image)(np.concatenate([one, no]), np.concatenate([no, one]))
    expected, tilted = np.split(np.asarray(images), 2)
    np.testing.assert_array_equal(
        expected.reshape(2, -1).argmax(axis=1), [5 * 11 + 9, 9 * 11 + 5]
    )
    np.testing.assert_allclose(
        tilted, expected, rtol=0, atol=float(ulps(256, expected.max()))
    )


@vv.case("airy-fraunhofer", "code-verification", basis="floating-point")
def test_an_image_moves_with_the_wavelength():
    """Fails if a tilt has a wrong sign, axis, reference or power of the wavelength.

    20 nm above and below 530 nm the squares of 0.02 um agree and the lines do not, so
    the image moves by (1.5, 0.75) and (-0.5, 0.75) lambda/D. Behind the mask that is
    the still image on a grid moved back, in front of it a star at another place. The
    Fourier sums round as those of the reflected tilts do.
    """
    optic, nodes_nm = _optic("lyot"), np.array([550.0, 510.0])
    moves = np.array([[1.5, 0.75], [-0.5, 0.75]]) * LOD
    shift_arcsec = np.array([[0.5, -0.25], [50.0, 0.0], [0.0, 2500.0]]) * LOD

    def tilt(shift_arcsec):
        grid = optic.entrance.grid
        return DispersiveTilt(shift_arcsec, reference_nm=530, diameter_m=D, grid=grid)

    def image(stages, nm, at=AT, move=(0.0, 0.0)):
        center = 4 + np.asarray(move) / (0.4 * LOD)
        grid = PixelGrid.regular((9, 9), 0.4 * LOD, "arcsec", center=tuple(center))
        one = replace(optic, path=OpticalPath(stages))
        return np.asarray(one.columns(at, None, [nm], grid).data[0])

    still, wedge = optic.path.stages, (Stage("wedge", tilt(shift_arcsec)),)
    for nm, move in zip(nodes_nm, moves, strict=True):
        for got, expected in (
            (image((*still, *wedge), nm), image(still, nm, move=move)),
            (image((*wedge, *still), nm), image(still, nm, at=AT + move)),
        ):
            atol = float(ulps(256, expected.max()))
            np.testing.assert_allclose(got, expected, rtol=0, atol=atol)

    def seen(scale):
        return tilt(scale * shift_arcsec).at_wavelength(550.0).transmission[::8, ::8]

    check_grads(seen, (jnp.ones((3, 2)),), order=2, eps=1e-4, atol=1e-4, rtol=1e-4)


@vv.case("airy-fraunhofer", "code-verification", basis="floating-point")
def test_named_modes_behind_the_mask():
    """Fails if a tilt acts on the wrong side of the mask or with the wrong sign.

    A tilt in front of the mask is a source that moves. One behind it is a detector
    that moves, and the light that passes the mask stays the same. Both hold with a
    reflection in the path. Allow 256 ULPs of the peak for the Fourier sums. An even
    sky with a spread behind the mask is the average over three wavefronts.
    """
    optic = _optic("lyot")
    pupil = optic.entrance.grid
    maps = jnp.stack(pupil.coordinates())
    flip = Stage("flip", CoordinateInversion(pupil, "y"))
    front = replace(optic, modes=ModeBasis(maps, jnp.zeros(2), names=("x", "y")))
    relay = _with_rear(front, maps, ("rear x", "rear y"), (flip,))
    grid = PixelGrid.regular((9, 9), 0.4 * LOD, "arcsec")
    node, at = jnp.array([BAND.low_nm]), jnp.array([0.7, 0.2]) * LOD
    move, no = jnp.array([0.5, -0.8]), jnp.zeros(2)

    def read(at, front=no, rear=no, shift=no):
        # The names decide which mode a coefficient belongs to, and not the order.
        nm = jnp.array([rear[1], front[1], front[0], rear[0]]) * BAND.low_nm
        wave = Wavefront(("rear y", "y", "x", "rear x"), nm)
        return relay.columns(at, None, node, grid, wave, Pose(shift * LOD)).data

    pointed = read(at + move * LOD)
    shifted = read(at, shift=move)
    atol = float(ulps(256, 1 / LOD**2))
    assert abs(pointed - shifted).max() > 0.02 * pointed.max()
    np.testing.assert_allclose(read(at, front=move), pointed, rtol=0, atol=atol)
    np.testing.assert_allclose(read(at, rear=move), shifted, rtol=0, atol=atol)

    few = PixelGrid.regular((2, 3), 0.4 * LOD, "arcsec")
    waves = [Wavefront(("rear x",), [400.0 * k]) for k in (0, np.sqrt(3), -np.sqrt(3))]
    skies = [relay.uniform(jnp.ones(1), node, few, w).data for w in waves]
    assert abs(skies[1] - skies[0]).max() > 1e-3 * skies[0].max()
    wide = relay.uniform(
        jnp.ones(1), node, few, Wavefront(("rear x",), [0.0], [[400.0]])
    )
    expected = (4 * skies[0] + skies[1] + skies[2]) / 6
    np.testing.assert_allclose(wide.data, expected, rtol=1e-12, atol=0)

    with pytest.raises(ValueError, match="repeat"):
        _with_rear(optic, maps[:1], ("tip",))
    with pytest.raises(ValueError, match="follow every reflection"):
        replace(relay, path=OpticalPath((*relay.path.stages, replace(flip, name="b"))))


@vv.case("vortex-null", "code-verification", basis="exact-algebra")
def test_a_mirror_out_of_the_pupil():
    """Fails if a hop through free space keeps the wavelength that it was built for.

    A wave of k periods on a mirror at a distance z behind the pupil makes a speckle at
    k lambda/D. The way back turns its phase by pi k^2 lambda z / d^2 against that of
    the same wave on a mirror in the pupil, for a beam of width d (Talbot). The light of
    the opposite speckle and at the edge of the samples leaves 6e-4. A hop that stays at
    530 nm is off by 9e-3.
    """
    k, z_m, beam_m = 6, 5.0, 0.04
    optic = _optic("open", n=48)
    pupil = optic.entrance.grid
    x, _ = pupil.coordinates()
    wave = jnp.cos(2 * jnp.pi * k * x)[None]
    basis = ModeBasis(wave, jnp.zeros(1), names=("second",))
    between = PlaneKind.INTERMEDIATE
    hop = dict(beam_diameter_m=beam_m, wavelength_nm=530.0, npad=2)
    screen = PhaseScreen(basis, pupil, wavelength_nm=530.0, plane=between)
    there = Stage("there", Fresnel(pupil, distance_m=z_m, **hop))
    back = Fresnel(
        pupil, distance_m=-z_m, plane_in=between, plane_out=PlaneKind.PUPIL, **hop
    )
    first = ModeBasis(wave, jnp.zeros(1), names=("first",))
    path = OpticalPath((there, Stage("second", screen), Stage("back", back)))
    optic = replace(optic, path=path, modes=first)
    assert optic.without_mask().path.stages == path.stages

    names = ("first", "second")
    for nm in (505.0, 555.0):
        at = k * lambda_d_to_arcsec(1.0, nm, D)
        grid = PixelGrid.regular(
            (1, 1), 0.1 * LOD, "arcsec", center=(-at / LOD / 0.1, 0)
        )

        def field(coeffs, grid=grid, nm=nm):
            wavefront = Wavefront(names, coeffs)
            nodes = jnp.array([nm])
            return optic.fields(jnp.zeros(2), None, nodes, grid, wavefront)[0, 0, 0, 0]

        # The field is complex and its argument real: one slope for each part.
        parts = jax.jacfwd(lambda c: jnp.stack([field(c).real, field(c).imag]))
        pupil_mirror, far_mirror = np.array([1, 1j]) @ parts(jnp.zeros(2))
        turn = np.pi * k**2 * nm * 1e-9 * z_m / beam_m**2
        np.testing.assert_allclose(
            far_mirror / pupil_mirror, np.exp(1j * turn), rtol=2e-3
        )

    # Extended light runs backward through the hops.
    grid = PixelGrid.regular((3, 3), 0.4 * LOD, "arcsec")
    lattice = optic.lattice(grid)
    row, column = 9, 12
    light = jnp.zeros((1, *lattice.grid.shape)).at[0, row, column].set(1.0)
    place = jnp.stack(lattice.grid.coordinates())[:, row, column]
    nodes, push = jnp.array([555.0]), Wavefront(names, [20.0, 30.0])
    summed = optic.apply(light, nodes, grid, push).data
    alone = optic.columns(place, None, nodes, grid, push).data[0]
    np.testing.assert_allclose(summed, alone, rtol=1e-6)

    for stages in (path.stages[:1], path.stages[:2]):
        with pytest.raises(ValueError, match="start and end in a pupil"):
            replace(optic, path=OpticalPath(stages))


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

    One wavefront names modes in front of the mask and behind it, in another order than
    the optic, and each column of its spread reaches both. The central differences use
    a step of 1e-4 in scaled parameters. Compare each independently, so a large mode
    cannot hide a missing weak one.
    """
    optic = _optic("lyot")
    x, y = optic.entrance.grid.coordinates()
    optic = _with_rear(optic, 8 * (x * y + x)[None], ("rear",))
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
            ("tip", "rear", "focus"),
            jnp.array([5.0, 9.0, -7.0]) + 10 * z[2:5],
            jnp.array([[2.0, 0.5], [1.5, -2.5], [-1.0, 2.0]]) + z[5:11].reshape(3, 2),
        )
        return trial.columns(
            jnp.array([0.8, -0.45]) * LOD,
            (0.15 + z[11]) * LOD,
            jnp.array([500.0, 560.0]),
            grid,
            wave,
        ).data

    z, h = jnp.zeros(12), 1e-4
    weights = np.random.default_rng(0).normal(size=(2, *grid.shape))

    @jax.jit
    def products(ends):
        """Images at the ends, and both products at the origin, as one program."""
        _, pull = jax.vjp(image, z)
        return jax.lax.map(image, ends), jax.jacfwd(image)(z), pull(weights)[0]

    ends = h * np.concatenate([np.eye(12), -np.eye(12)])
    values, slopes, pulled = map(np.asarray, products(ends))
    differences = (values[:12] - values[12:]) / (2 * h)
    for actual, target in zip(np.moveaxis(slopes, -1, 0), differences, strict=True):
        assert np.linalg.norm(actual - target) < 1e-6 * np.linalg.norm(target)
    target = np.tensordot(weights, slopes, axes=weights.ndim)
    np.testing.assert_allclose(
        pulled, target, atol=float(ulps(512, abs(target).max())), rtol=0
    )


@vv.case("linearization", "code-verification", basis="spike")
def test_precision_and_support():
    """Fails if the path casts the model or squares in 32 bits, or a leak goes stale.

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
    # The square of a field of 1e-24 is below the range of 32 bits.
    dim = SampledOptic(jnp.full((24, 24), 1e-24), optic.entrance.grid, PlaneKind.PUPIL)
    faint = replace(single, path=OpticalPath((Stage("dim", dim),)))

    @eqx.filter_jit
    def both(o):
        nodes = jnp.array([530.0])
        star = o.columns(jnp.zeros(2), None, nodes, grid).data[0]
        return star, o.uniform(jnp.ones(1), nodes, grid).data

    pairs = zip(both(faint), both(replace(faint, single=False)), strict=True)
    for actual, expected in pairs:
        assert expected.max() > 0
        np.testing.assert_allclose(actual, expected, atol=2e-5 * expected.max(), rtol=0)


def test_incompatible_stages():
    """Fails if an unnamed basis, wrong diameter or clamped table is accepted.

    So is a name in a Jones element, which a wavefront would pass over.
    """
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
    pupil = optic.entrance.grid
    table = TabulatedPhaseScreen(jnp.zeros((2, 24, 24)), [510.0, 600.0], pupil)
    with pytest.raises(ValueError, match="'table' does not cover"):
        replace(optic, path=OpticalPath((Stage("table", table),)))
    wedge = DispersiveTilt([[0, 0]], reference_nm=530, diameter_m=2 * D, grid=pupil)
    with pytest.raises(ValueError, match="'wedge' has pupil diameter"):
        replace(optic, path=OpticalPath((Stage("wedge", wedge),)))
    named = PhaseScreen(optic.modes, pupil, wavelength_nm=550.0)
    for screen in (named, valid):
        pair = OpticalPath((Stage("retarder", screen),)), OpticalPath(())
        with pytest.raises(ValueError, match="Jones element"):
            replace(optic, polarizations=pair)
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


@pytest.mark.medium(reason="columns, disks and polarized pairs of one small pupil")
@vv.case("airy-fraunhofer", "code-verification", basis="floating-point")
def test_negative_spread_pixels():
    """Fails if a negative density is clipped or readable, or a good one is marked.

    Four equal columns each move the on-axis peak to the first null of a square
    pupil. Only the center contributes, with weight -1/3, to 64 ULPs of the peak. With
    three columns no weight is negative, so no sample is marked, dark ones included.
    """
    pupil = PixelGrid.pupil(12)
    x, _ = pupil.coordinates()
    modes = ModeBasis(x[None], jnp.zeros(1), names=("tip",))
    entrance = Field(jnp.ones(pupil.shape), pupil, PlaneKind.PUPIL)
    optic = LiveOptics(entrance, OpticalPath(()), BAND, D, modes)
    node = [BAND.low_nm]

    def drift(columns, mean=0.0, step=1.0):
        root = jnp.full((1, columns), step * BAND.low_nm / np.sqrt(3))
        return Wavefront(modes.names, [mean], root)

    grid = PixelGrid.regular((1, 1), 0.4 * LOD, "arcsec")
    image = optic.columns(jnp.zeros(2), None, node, grid, drift(4))
    peak = 1 / LOD**2
    np.testing.assert_allclose(
        image.data, -peak / 3, rtol=0, atol=float(ulps(64, peak))
    )
    np.testing.assert_array_equal(image.status, PIXEL_UNKNOWN)
    # A dark point still contributes its status to the whole map.
    light = jnp.zeros((1, *optic.lattice(grid).grid.shape))
    disk = optic.apply(light, node, grid, drift(4))
    np.testing.assert_array_equal(disk.status, PIXEL_UNKNOWN)
    np.testing.assert_array_equal(disk.data, 0)

    # The other polarization is one lambda/D aside, and the average is positive.
    wedge = SampledPhaseScreen(BAND.low_nm * x, pupil)
    paths = OpticalPath(()), OpticalPath((Stage("wedge", wedge),))
    pair = replace(optic, polarizations=paths)
    image = pair.columns(jnp.zeros(2), None, node, grid, drift(4))
    assert image.data.item() > 0
    np.testing.assert_array_equal(image.status, PIXEL_UNKNOWN)

    wide = PixelGrid.regular((15, 15), 0.48 * LOD, "arcsec")
    image = optic.columns(jnp.zeros(2), None, node, wide, drift(3))
    np.testing.assert_array_equal(image.status, 0)

    # A point that is positive at every half lambda/D from zero, and not at a quarter.
    fine = PixelGrid.regular((1, 9), 0.25 * LOD, "arcsec")
    points = optic.lattice(fine).grid
    middle = points.shape[0] // 2
    light = jnp.zeros((1, *points.shape)).at[0, middle, middle].set(1)
    disk = optic.apply(light, node, fine, drift(4, mean=125.0, step=0.65))
    assert disk.data.min() < -0.05 * peak
    np.testing.assert_array_equal(disk.status, np.where(disk.data < 0, 512, 0))

    # Tilts behind a field stop of 3 lambda/D move its even sky by 4, half a period.
    edges = 1e3 * LOD * np.array([-1.5, 1.5, -1.5, 1.5])
    regions = MaskRegion.box(-1e5, 1e5, -1e5, 1e5, 0), MaskRegion.box(*edges, 1)
    window = FullBandFraunhofer(pupil, Frame(BAND.low_nm, D, "circumscribed"), 4)
    stop = Stage(
        "stop", AngularMask(BandLimitedRoundMask(1e3, regions=regions), window)
    )
    relay = _with_rear(replace(optic, path=OpticalPath((stop,))), x[None], ("rear",))
    still = relay.uniform(jnp.ones(1), node, grid).data
    for columns, status in ((3, 0), (4, PIXEL_UNKNOWN)):
        root = np.full((1, columns), 4 * BAND.low_nm / np.sqrt(3))
        sky = relay.uniform(jnp.ones(1), node, grid, Wavefront(("rear",), [0.0], root))
        np.testing.assert_allclose(
            sky.data, (1 - columns / 3) * still, rtol=0, atol=0.1 * still.max()
        )
        np.testing.assert_array_equal(sky.status, status)


@pytest.mark.medium(reason="columns, two fast disks and their sums over points")
@pytest.mark.parametrize("kind", ("open", "lyot"))
@vv.case("airy-fraunhofer", "code-verification", basis="exact-algebra")
def test_given_lattice(kind):
    """Fails if light on a given lattice, or its marks, differ from the sum over it.

    Half the angular band is 12 lambda/D for 24 samples, so 12 at the blue edge and
    13.44 blue lambda/D at the red one. Light from farther away is a copy. Some of the
    points lie beyond the reach of 9 lambda/D, and their light is left out. The points
    are sheared, off center and not the optic's own, and their light has both signs.
    Allow 1e-12 of the peak that one point has behind an open pupil, because the light
    lies off the grid.
    """
    optic = _optic(kind)
    grid = PixelGrid((1, 9), -7, 0, ((0.4 * LOD, 0.0), (0.0, 0.4 * LOD)), "arcsec")
    x = 0.4 * np.arange(7, 16)
    offset = jnp.array([-7.7 * LOD, 0.0])
    image = optic.columns(offset, None, [500.0, 560.0], grid)
    expected = [x + 7.7 > 12, x + 7.7 > 13.44]
    np.testing.assert_array_equal(image.status[:, 0] != 0, expected)

    basis = ((0.45 * LOD, 0.1 * LOD), (0.0, 0.4 * LOD))
    rng = np.random.default_rng(0)
    near = PixelGrid((3, 5), 14.9, 1.8, basis, "arcsec")
    beyond = PixelGrid((3, 5), 22.7, 1.8, basis, "arcsec")
    for points in (near, beyond):
        light = jnp.asarray(rng.uniform(-0.3, 1.0, (2, *points.shape)))
        rest = [500.0, 560.0], grid
        lattice = Lattice(points, 1 / LOD, points=None)
        disk = optic.apply(light, *rest, lattice=lattice)
        plain = AbstractOptics.apply(optic, light, *rest, lattice=lattice)
        np.testing.assert_array_equal(disk.status, plain.status)
        atol = 1e-12 * light.max() / LOD**2
        np.testing.assert_allclose(disk.data, plain.data, rtol=0, atol=atol)
    assert np.unique(plain.status).size > 1

    basis = ((0.4 * LOD, -4e-5 * LOD), (4e-5 * LOD, 0.4 * LOD))
    turned = PixelGrid((3, 3), 1, 1, basis, "arcsec")
    with pytest.raises(ValueError, match="clocked axes"):
        lattice = Lattice(turned, 1 / LOD, points=None)
        optic.apply(jnp.ones((1, 3, 3)), [500.0], grid, lattice=lattice)


@vv.case("linearization", "code-verification", basis="mutation")
def test_slopes_at_zero():
    """Fails if a point on the axis forms a NaN on the way to a finite slope."""
    optic = _optic("open")
    grid = PixelGrid.regular((3, 3), 0.4 * LOD, "arcsec")
    wave = Wavefront(optic.modes.names, [1.0, 2.0], [[1.0], [2.0]])

    def image(offset, diameter, shift):
        rest = [530.0], grid, wave, Pose(shift)
        return optic.columns(offset, diameter, *rest).data

    with jax.debug_nans(True):
        still = jnp.zeros(2), jnp.array(0.0), jnp.zeros(2)
        along = jnp.ones(2), jnp.array(1.0), jnp.ones(2)
        data, slope = jax.jvp(image, still, along)
        _, pull = jax.vjp(image, *still)
        back = pull(jnp.ones_like(data))
    np.testing.assert_allclose(
        sum(jnp.sum(part) for part in back),
        jnp.sum(slope),
        rtol=0,
        atol=float(ulps(512, jnp.sum(abs(slope)))),
    )


@pytest.mark.medium(reason="each relay against independent sums over points and sky")
@pytest.mark.parametrize("kind", ("open", "lyot", "vortex"))
@pytest.mark.parametrize("single", (False, True), ids=("double", "single"))
@vv.case("airy-fraunhofer", "code-verification", basis="spike")
def test_extended_light(kind, single):
    """Fails if a sample misses light of the sky, or gets it from the wrong side.

    The disk is compared with the sum over its points, with signed light and a drift.
    The even sky is compared with all tilts of one angular period of the pupil. The
    detector is rolled, sheared, off center and displaced, and the optic holds a
    wavefront of its own. The tolerances are the ones that apply states. The images are
    made together with another map and two more even skies, one of them dark.
    """
    optic = replace(_optic(kind, 0.3), single=single)
    optic = eqx.tree_at(lambda o: o.modes.coeffs, optic, jnp.array([12.0, -9.0]))
    c, s = 0.44 * LOD * np.cos(0.3), 0.44 * LOD * np.sin(0.3)
    grid = PixelGrid((5, 6), 2.7, 1.8, ((c, -s * 1.02), (s, c * 0.97)), "arcsec")
    nodes = jnp.array([503.0, 559.0])
    wave = Wavefront(("focus", "tip"), [3.0, -8.0], [[5.0, 1.0], [2.0, 9.0]])
    pose = Pose(np.array([0.5, -0.3]) * LOD)
    rest = nodes, grid, wave, pose
    rng = np.random.default_rng(0)
    a, b = 0.45 * LOD * np.cos(0.3), 0.45 * LOD * np.sin(0.3)
    points = PixelGrid((13, 13), 6, 6, ((a, -b), (b, a)), "arcsec")
    coarse = Lattice(points, 1 / LOD, points=None)
    light = jnp.asarray(rng.uniform(-0.3, 1.0, (2, *points.shape)))
    radiance = jnp.array([1.0, 0.7])
    maps = jnp.stack([-2 * light[::-1], light])
    evens = jnp.array([[2.0], [0.0], [1.0]]) * radiance
    together = eqx.filter_jit(LiveOptics.apply_together)
    disks, skies = together(optic, maps, evens, *rest, coarse)
    assert len(disks.data) == 2 and len(skies.data) == 3
    disk, sky = (jax.tree.map(lambda x: x[-1], images) for images in (disks, skies))
    double = replace(optic, single=False)
    summed = AbstractOptics.apply(double, light, *rest, coarse)
    np.testing.assert_array_equal(disk.status, summed.status)
    rtol = 1e-5 if single else 1e-12
    np.testing.assert_allclose(
        disk.data, summed.data, rtol=0, atol=rtol * abs(summed.data).max()
    )
    expected = _full_sky(double, radiance, nodes, grid, pose)
    np.testing.assert_allclose(
        sky.data, expected, rtol=0, atol=rtol * float(expected.max())
    )
    np.testing.assert_allclose(skies.data[0], 2 * sky.data, rtol=1e-14)
    assert not np.any(skies.data[1])


@pytest.mark.medium(reason="forward and reverse products of two backward sums")
@pytest.mark.parametrize("masked", (False, True))
@vv.case("linearization", "code-verification", basis="spike")
def test_extended_slopes(masked):
    """Fails if a disk or an even sky loses the slope of anything a fit can move.

    Stop, coefficients, spread, displacement, wavelength and light move together. The
    central difference takes a step of 1e-5 in scaled values, and its error is below
    1e-6. The reverse product has to be the transpose of the forward one.
    """
    optic = _optic("lyot", 0.3)
    if not masked:
        optic = replace(optic, path=OpticalPath(optic.path.stages[1:]))
    c, s = 0.44 * LOD * np.cos(0.3), 0.44 * LOD * np.sin(0.3)
    grid = PixelGrid((4, 5), 2.2, 1.3, ((c, -s), (s, c)), "arcsec")
    x, _ = optic.entrance.grid.coordinates()
    stop = optic.path.stage("stop").transmission
    rng = np.random.default_rng(0)
    light = jnp.asarray(rng.uniform(0.1, 1.0, (2, *optic.lattice(grid).grid.shape)))

    def images(z):
        trial = eqx.tree_at(
            lambda o: o.path.stage("stop").transmission, optic, stop * (1 + z[0] * x)
        )
        root = jnp.array([[4.0], [9.0]]) * (1 + z[3])
        wave = Wavefront(optic.modes.names, jnp.array([1.0, 3.0]) + z[1:3], root)
        pose = Pose(LOD * (jnp.array([0.1, -0.25]) + z[4:6]))
        rest = jnp.array([519.0, 542.0]) + z[6], grid, wave, pose
        moved = light.at[0, 13, 15].add(9 * z[7])[None]
        even = jnp.array([[1.0, 0.4]]) + z[7]
        disk, sky = (x.data[0] for x in trial.apply_together(moved, even, *rest))
        return jnp.stack([disk, sky / arcsec_to_rad(1.0) ** 2])

    along = jnp.asarray(rng.normal(size=8))
    zero = jnp.zeros(8)
    weights = jnp.asarray(rng.normal(size=jax.eval_shape(images, zero).shape))

    @jax.jit
    def products(ends):
        """Images at the ends, and both products at the origin, as one program."""
        _, pull = jax.vjp(images, zero)
        slope = jax.jvp(images, (zero,), (along,))[1]
        return jax.lax.map(images, ends), slope, pull(weights)[0]

    ends, slope, back = products(1e-5 * jnp.stack([along, -along]))
    for actual, target in zip(slope, (ends[0] - ends[1]) / 2e-5, strict=True):
        assert jnp.linalg.norm(actual - target) < 1e-6 * jnp.linalg.norm(target)
    size = jnp.sum(abs(weights * slope))
    assert abs(back @ along - jnp.sum(weights * slope)) <= ulps(512, size)


def test_cheapest_sum(monkeypatch):
    """Fails if a disk behind a mask is summed the way that needs more propagations.

    The lattice has 2601 points for the small grid of 25 samples and for the large one
    of 2025. Three columns of drift take seven propagations per point and no more per
    sample. Beside an even sky the maps share its pass, unless they have fewer points
    than half of the samples.
    """
    optic = _optic("lyot")
    backward = []
    extended = live.extended_images

    def spy(*args):
        backward.append(all(light is not None for light in args[1:3]))
        return extended(*args)

    monkeypatch.setattr(live, "extended_images", spy)

    def runs_backward(optic, size, wavefront=None):
        backward.clear()
        grid = PixelGrid.regular((size, size), 0.2 * LOD, "arcsec")
        light = jnp.zeros((1, *optic.lattice(grid).grid.shape))
        node = jnp.array([530.0])
        eqx.filter_eval_shape(optic.apply, light, node, grid, wavefront)
        return bool(backward)

    drift = Wavefront(("tip", "focus"), [0.0, 0.0], jnp.ones((2, 3)))
    assert runs_backward(optic, 5)
    assert not runs_backward(optic, 45)
    assert runs_backward(optic, 45, drift)
    assert runs_backward(_optic("open"), 45)

    def shares_a_pass(size):
        """Whether two maps and an even sky take one pass of samples over 9 lambda/D."""
        backward.clear()
        grid = PixelGrid.regular((size, size), 9 / size * LOD, "arcsec")
        light = jnp.zeros((2, 1, *optic.lattice(grid).grid.shape))
        rest = jnp.zeros((1, 1)), jnp.array([530.0]), grid
        eqx.filter_eval_shape(optic.apply_together, light, *rest)
        return any(backward)

    # The even sky needs a pass by itself, so the maps add only their reads to it.
    assert shares_a_pass(45) and shares_a_pass(93) and not shares_a_pass(95)


@vv.case("airy-fraunhofer", "code-verification", basis="floating-point")
def test_added_wavefront():
    """Fails if a wavefront replaces what the optic holds or shifts a mode by name.

    An optic whose coefficients already hold the sum gives the same image, to 64
    ULPs of the peak. A star of diameter zero gives the image of a point.
    """
    optic = _optic("vortex")
    optic = eqx.tree_at(lambda o: o.modes.coeffs, optic, jnp.array([20.0, -30.0]))
    moved = eqx.tree_at(lambda o: o.modes.coeffs, optic, jnp.array([20.0, -25.0]))
    grid = PixelGrid.regular((7, 7), 0.4 * LOD, "arcsec")

    def read(optic, wavefront, diameter=None):
        return optic.columns(jnp.zeros(2), diameter, [530.0], grid, wavefront).data

    every = Wavefront(("tip", "focus"), [0.0, 0.0], [[0.0], [6.0]])
    expected = read(moved, every)
    atol = float(ulps(64, expected.max()))
    focus = Wavefront(("focus",), [5.0], [[6.0]])
    for diameter in (None, 0.0):
        np.testing.assert_allclose(
            read(optic, focus, diameter), expected, rtol=0, atol=atol
        )
    np.testing.assert_array_equal(
        read(optic, Wavefront(("focus",), [0.0])), read(optic, None)
    )
    with pytest.raises(ValueError, match="'coma'"):
        read(optic, Wavefront(("coma",), [1.0]))


@pytest.mark.medium(reason="three polarized reads and independent scalar channels")
@vv.case("airy-fraunhofer", "code-verification", basis="floating-point")
def test_polarizations():
    """Fails if the two fields interfere, or if a read skips one of them.

    Compare with the average of two optics to 512 ULPs of the peak.
    A reflected axis tests the distinction between local OPD and drift.
    """
    optic = _optic("lyot")
    pupil = optic.entrance.grid
    x, y = pupil.coordinates()
    flip = Stage("flip", CoordinateInversion(pupil, "x"))
    relay = OpticalPath((flip, *optic.path.stages))
    paths = tuple(
        OpticalPath(
            (
                Stage("glass", SampledOptic(t + x / 4, pupil, PlaneKind.PUPIL)),
                Stage("figure", SampledPhaseScreen(100 * t * y, pupil)),
            )
        )
        for t in (0.55, 0.85)
    )
    pair = replace(optic, path=relay, polarizations=paths)
    grid = PixelGrid.regular((5, 6), LOD * 0.4, "arcsec")
    nodes = jnp.array([503.0, 559.0])
    wave = Wavefront(("focus", "tip"), [3.0, -8.0], [[0.5], [2.0]])
    rest = nodes, grid, wave, Pose([0.1 * LOD, 0.2 * LOD])
    light = jnp.zeros((2, *optic.lattice(grid).grid.shape)).at[:, 12, 15].set(1)
    radiance = jnp.array([0.6, 1.3])
    actual = (
        pair.columns(AT, 0.001, *rest),
        pair.apply(light, *rest),
        pair.uniform(radiance, *rest),
    )
    singles = []
    for path in paths:
        scalar = replace(optic, path=OpticalPath(path.stages + relay.stages))
        singles.append(
            (
                scalar.columns(AT, 0.001, *rest),
                AbstractOptics.apply(scalar, light, *rest),
                _full_sky(scalar, radiance, nodes, grid, rest[-1]),
            )
        )
    for result, first, second in zip(actual, *singles, strict=True):
        if isinstance(first, jax.Array):
            expected = (first + second) / 2
        else:
            np.testing.assert_array_equal(result.status, first.status | second.status)
            expected = (first.data + second.data) / 2
        np.testing.assert_allclose(
            result.data, expected, rtol=0, atol=ulps(512, expected.max())
        )
    for count in (0, 1, 3):
        with pytest.raises(ValueError, match="two or four"):
            replace(optic, polarizations=(paths * 2)[:count])
    with pytest.raises(ValueError, match="multiply"):
        replace(optic, polarizations=(OpticalPath((flip,)), OpticalPath(())))


@vv.case("airy-fraunhofer", "code-verification", basis="exact-algebra")
def test_rotated_polarization():
    """Fails if a cross term is lost, or weighted by the number of elements.

    A pupil that rotates the polarization by an angle that varies over it scatters
    light and loses none. The even sky keeps the light of the open pupil, and so does a
    star summed over one angular period of the pupil, to 512 ULPs. The two diagonal
    elements alone keep the mean of the squared cosine.
    """
    optic = _optic("open", n=16)
    pupil = optic.entrance.grid
    x, y = pupil.coordinates()
    angle = 0.3 + 2 * x - 3 * x * y
    cosine, sine = jnp.cos(angle), jnp.sin(angle)

    def element(values):
        glass = SampledOptic(values, pupil, PlaneKind.PUPIL)
        return OpticalPath((Stage("glass", glass),))

    jones = tuple(map(element, (cosine, cosine, -sine, sine)))
    full = replace(optic, polarizations=jones)
    period = PixelGrid.regular((40, 40), 0.4 * LOD, "arcsec")
    small = PixelGrid.regular((2, 2), 0.4 * LOD, "arcsec")
    node = jnp.array([BAND.low_nm])

    def star_of(optic):
        light = optic.columns(AT / 4, None, node, period).data
        return jnp.sum(light) * period.pixel_area

    star, open_star = star_of(full), star_of(optic)
    sky, open_sky = (o.uniform([1.0], node, small).data for o in (full, optic))
    np.testing.assert_allclose(open_star, 1, rtol=0, atol=float(ulps(512, 1.0)))
    np.testing.assert_allclose(star, 1, rtol=0, atol=float(ulps(512, 1.0)))
    np.testing.assert_allclose(sky, open_sky, rtol=0, atol=ulps(512, open_sky.max()))
    kept = jnp.sum(abs(optic.entrance.data * cosine) ** 2) * pupil.pixel_area
    kept = kept / optic.entrance.energy()
    star = star_of(replace(optic, polarizations=jones[:2]))
    np.testing.assert_allclose(star, kept, rtol=0, atol=float(ulps(512, 1.0)))


@vv.case("sampled-light", "code-verification")
def test_the_square_of_the_fields_is_the_image_of_a_source():
    """Fails if the field and the image of a source are not the same light.

    A point and a star with a diameter, through two Lyot planes and two elements of a
    Jones pupil. A wavefront with a spread has no one field and is refused, and so are
    samples that the image marks: here a pose looks at the far side of the band.
    """
    optic = _optic("lyot", n=16)
    pupil = optic.entrance.grid

    def element(value):
        glass = SampledOptic(jnp.full(pupil.shape, value), pupil, PlaneKind.PUPIL)
        return OpticalPath((Stage("glass", glass),))

    pair = replace(optic, polarizations=(element(0.8), element(0.3)))
    nodes = jnp.array([BAND.low_nm, BAND.high_nm])
    grid = PixelGrid.regular((6, 8), 0.45 * LOD, "arcsec")
    wave = Wavefront(("tip", "focus"), jnp.array([3.0, -2.0]))
    here = Pose(jnp.array([0.2, -0.1]) * LOD)
    for size, copies in ((None, 2), (0.001, 14)):
        fields = pair.fields(AT, size, nodes, grid, wave, here)
        image = pair.columns(AT, size, nodes, grid, wave, here).data
        assert fields.shape == (2, copies, 6, 8)
        np.testing.assert_allclose(
            jnp.sum(abs(fields) ** 2, axis=1),
            image,
            rtol=0,
            atol=float(ulps(512, image.max())),
        )
    spread = Wavefront(("tip",), jnp.zeros(1), jnp.eye(1))
    for drift in (wave, spread):
        field = pair.focal_field(AT, 0.001, nodes[0], grid, drift, here)
        image = pair.columns(AT, 0.001, nodes[:1], grid, drift, here)
        np.testing.assert_array_equal(field.status, image.status[0])
        np.testing.assert_allclose(
            field.intensity().data,
            image.data[0],
            rtol=0,
            atol=float(ulps(512, image.data.max())),
        )
        if drift is wave:
            weighted = jnp.sqrt(field.weights)[:, None, None] * field.data
            np.testing.assert_allclose(weighted, fields[0], atol=1e-12)
    with pytest.raises(ValueError, match="without a spread"):
        pair.fields(AT, None, nodes, grid, spread)
    aside = jnp.array([-2 * LOD, 0.0]), None, nodes, grid, wave
    pose = Pose(jnp.array([-6 * LOD, 0.0]))
    marked = pair.columns(*aside, pose).status & PIXEL_UNKNOWN != 0
    assert 0 < jnp.mean(marked) < 1
    with pytest.raises(RuntimeError, match="too far from the source"):
        pair.fields(*aside, pose)


@vv.case("sampled-light", "code-verification", basis="exact-algebra")
def test_a_star_may_be_one_resolution_element_wide():
    """Fails if a resolved star has another peak than its disk, or a wider one is drawn.

    A uniform disk of diameter d lowers the fringes of two samples a distance b apart to
    2 J1(x) / x with x = pi b d / lambda (van Cittert and Zernike), and the light on the
    axis is the sum over all pairs of samples. A star of one lambda/D is right to 0.1
    percent. The next one is an error, also inside a compiled function.
    """
    optic = _optic("open")
    amplitude = np.asarray(optic.entrance.data).real.ravel()
    x, y = (np.asarray(axis).ravel() for axis in optic.entrance.grid.coordinates())
    apart = np.hypot(x[:, None] - x, y[:, None] - y)
    grid = PixelGrid.regular((1, 1), 0.4 * LOD, "arcsec")

    @eqx.filter_jit
    def peak(diameter):
        return optic.columns(jnp.zeros(2), diameter, [BAND.low_nm], grid).data[0, 0, 0]

    for wide in (0.5, 1.0):
        phase = np.pi * apart * wide
        fringe = 2 * j1(phase) / np.where(phase, phase, 1) + (phase == 0)
        share = amplitude @ fringe @ amplitude / amplitude.sum() ** 2
        np.testing.assert_allclose(
            peak(wide * LOD) / peak(0.0), share, rtol=1e-3 * wide**6
        )
    for wrong in (1.01, -0.1, np.inf, np.nan):
        with pytest.raises(RuntimeError, match="nonnegative stellar diameter"):
            peak(wrong * LOD)


@vv.case("sampled-light", "code-verification")
def test_a_small_star_is_drawn_as_one_point():
    """Fails if a star has another number of points than the optic says, without a word.

    Up to the stated diameter it is the point in its middle, in an image and in a field.
    A larger star is an error, and so is a derivative in the diameter, while those in
    the place stay. What the point leaves out of the disk is the second moment of the
    disk times the curvature of the image in the place of the star.
    """
    optic = _optic("lyot", n=16)
    small = replace(optic, point_star_arcsec=0.01 * LOD)
    grid, nm = PixelGrid.regular((6, 8), 0.45 * LOD, "arcsec"), jnp.array([BAND.low_nm])

    def image(place, diameter, optic=small):
        return optic.columns(place, diameter, nm, grid).data[0]

    size = 0.009 * LOD
    point = image(AT, None)
    np.testing.assert_array_equal(image(AT, size), point)
    assert small.fields(AT, size, nm, grid).shape[1] == 1
    slope = jax.jit(jax.jacfwd(image))
    np.testing.assert_array_equal(slope(AT, size), slope(AT, None))

    bend = jnp.trace(jax.hessian(image)(AT, None), axis1=2, axis2=3)
    left_out = image(AT, size, optic) - point
    np.testing.assert_allclose(
        left_out, size**2 / 32 * bend, rtol=0, atol=1e-3 * jnp.abs(left_out).max()
    )

    for read in (small.columns, small.fields):
        for wrong, why in ((0.011, "this one is larger"), (-0.009, "nonnegative")):
            with pytest.raises(RuntimeError, match=why):
                read(AT, wrong * LOD, nm, grid)
    for derivative in (jax.jacfwd, jax.jacrev):
        with pytest.raises(ValueError, match="one point"):
            jax.jit(derivative(image, argnums=1))(AT, size)
    with pytest.raises(ValueError, match="not negative"):
        replace(optic, point_star_arcsec=-1.0)


@vv.case("image-radiometry", "code-verification", basis="exact-algebra")
def test_the_share_that_passes_a_stop_follows_the_mirror():
    """Fails if the share misses the amplitude of the mirror, a stop or an element.

    The light is summed by hand in the pupil: that of the mirror behind the stop, where
    the calibration had it, over that of the entrance. The stop of the optic stands
    elsewhere and does not count, and neither does the mask. A sample on the edge of
    the stop passes its share, so an even pupil passes the area of the rectangle.
    """
    optic = _optic("lyot", n=32)
    pupil = optic.entrance.grid
    corners = [(-2.0, -1.4), (1.0, -1.4), (1.0, 1.7), (-2.0, 1.7)]
    ends = zip(corners, corners[1:] + corners[:1], strict=True)
    outline = Outline.from_loops([[Segment(*e) for e in ends]], unit="m", frame="exit")
    then = Placement(shift_m=(0.1, 0.0), clock_rad=0.05, frame="exit")
    now = Placement(shift_m=(-0.4, 0.3), frame="exit")
    x, y = pupil.coordinates()
    maps = jnp.stack([x, x * y])
    uneven = ModeBasis(maps, jnp.array([0.3, -0.8]), kind="amplitude", names=("a", "b"))
    stop = Stage("placed", PlacedStop(outline, now, pupil, pupil_diameter_m=D))
    glass = [
        SampledOptic(jnp.full(pupil.shape, t), pupil, PlaneKind.PUPIL)
        for t in (1.0, 0.5)
    ]
    optic = replace(
        optic,
        path=OpticalPath((*optic.path.stages, stop)),
        amplitude_modes=uneven,
        polarizations=tuple(OpticalPath((Stage("glass", g),)) for g in glass),
    )
    entrance = np.abs(np.asarray(optic.entrance.data)) ** 2
    light = entrance * (1 + 0.3 * np.asarray(x) - 0.8 * np.asarray(x * y)) ** 2
    fixed = np.asarray(optic.path.stage("stop").transmission)
    held = PlacedStop(outline, then, pupil, pupil_diameter_m=D)
    behind = np.asarray(held.transmission()) * fixed**2
    share = np.sum(light * behind) / entrance.sum() * (1 + 0.5**2) / 2
    np.testing.assert_allclose(optic.passed_share(then), share, rtol=1e-12)
    even = Field(jnp.ones(pupil.shape), pupil, PlaneKind.PUPIL)
    clear = LiveOptics(even, OpticalPath((stop,)), BAND, D)
    np.testing.assert_allclose(clear.passed_share(then), 3 * 3.1 / D**2, rtol=1e-12)
    with pytest.raises(ValueError, match="0 stops with a placement"):
        _optic("lyot", n=16).passed_share(then)
    with pytest.raises(ValueError, match="frame"):
        optic.passed_share(Placement())


def test_the_entrance_may_be_a_mirror_whose_gaps_move():
    """Fails if a mirror given as an outline is not the field that it lets through.

    The image is that of the field drawn from the same outline with the same gaps, which
    are darker on each side by 0.5 mm, but for its light: that of a field is the sum of
    squares, and that of a mirror its open shares. Its slope in that offset is that of
    differences. The area that collects light is that of seven hexagons, and its slope
    the length of the edges on the gaps, 24 sides. A mirror on a pupil of another width
    is refused.
    """
    optic = _optic("lyot", n=32)
    pupil = optic.entrance.grid
    mirror = SegmentedPupil(n_rings=1, segment_point_to_point_m=0.36 * D)
    outline, here = mirror.outline, Placement(frame="pupil")
    nodes = jnp.array([BAND.center_nm])
    grid = PixelGrid.regular((9, 9), 0.45 * LOD, "arcsec")

    def camera(offset, drawn=False):
        gaps = PlacedStop(outline, here, pupil, {"gap": offset}, pupil_diameter_m=D)
        return replace(optic, entrance=gaps.lit() if drawn else gaps)

    def image(offset, drawn=False):
        own = camera(offset, drawn)
        seen = own.columns(jnp.zeros(2), None, nodes, grid).data
        shares = camera(offset).entrance.transmission()
        return seen * jnp.sum(shares**2) / jnp.sum(shares) if drawn else seen

    area_m2 = float(mirror.collecting_area_m2)
    np.testing.assert_allclose(camera(0.0).open_area_m2(), area_m2, rtol=1e-12)
    slope = jax.grad(lambda d: camera(d).open_share)(0.0) * np.pi / 4 * D**2
    np.testing.assert_allclose(slope, 24 * 0.18 * D, rtol=1e-12)

    def with_slope(offset):
        return jax.jvp(image, (offset,), (jnp.asarray(1.0),))

    offset = jnp.asarray(-5e-4)
    seen, slope = with_slope(offset)
    np.testing.assert_allclose(seen, image(offset, drawn=True), rtol=1e-12)
    want = (with_slope(offset + 1e-5)[0] - with_slope(offset - 1e-5)[0]) / 2e-5
    size = float(jnp.max(jnp.abs(want)))
    np.testing.assert_allclose(slope, want, atol=1e-6 * size)
    other = PlacedStop(outline, here, pupil, pupil_diameter_m=2 * D)
    with pytest.raises(ValueError, match="diameter_m"):
        replace(optic, entrance=other)


@vv.case("airy-fraunhofer", "code-verification", basis="exact-algebra")
def test_a_clear_mask_passes_the_even_sky_of_a_mirror():
    """Fails if a gap in the mirror counts otherwise behind a mask than behind a stop.

    An even sky of one photon per steradian gives its solid angle, whatever the mirror
    is, when neither the mask nor a stop around the whole mirror takes light away.
    """

    class Clear(eqx.Module):
        """A profile that blocks nothing."""

        def transmission(self, x_arcsec, y_arcsec):
            return jnp.ones(jnp.broadcast_shapes(x_arcsec.shape, y_arcsec.shape))

    mirror = SegmentedPupil(
        n_rings=1, segment_point_to_point_m=0.3 * D, segment_gap_m=0.02 * D
    )
    pupil, here = PixelGrid.pupil(32), Placement(frame="pupil")
    drawn = PlacedStop(mirror.outline, here, pupil, pupil_diameter_m=D)
    frame = Frame(BAND.low_nm, D, "circumscribed")
    mask = Stage("mask", AngularMask(Clear(), FullBandFraunhofer(pupil, frame, 2)))
    optic = LiveOptics(drawn, OpticalPath((mask,)), BAND, D)
    grid = PixelGrid.regular((1, 2), 0.4 * LOD, "arcsec")
    sky = optic.uniform([1.0], [530.0], grid)
    np.testing.assert_allclose(sky.data, arcsec_to_rad(1.0) ** 2, rtol=1e-12)
    # A stop that cuts samples passes its open share, also beside a map of light.
    edge = 0.305 * D
    corners = [(-edge, -edge), (edge, -edge), (edge, edge), (-edge, edge)]
    ends = zip(corners, corners[1:] + corners[:1], strict=True)
    inner = Outline.from_loops([[Segment(*e) for e in ends]], unit="m", frame="pupil")
    stop = Stage("stop", PlacedStop(inner, here, pupil, pupil_diameter_m=D))
    optic = replace(optic, path=OpticalPath((mask, stop)))
    light = jnp.ones((1, 1, *optic.lattice(grid).grid.shape))
    _, sky = optic.apply_together(light, jnp.ones((1, 1)), [530.0], grid)
    share = optic.passed_share(here) * arcsec_to_rad(1.0) ** 2
    np.testing.assert_allclose(sky.data, jnp.full((1, 1, 2), share), rtol=1e-12)


@vv.case("airy-fraunhofer", "code-verification", basis="exact-algebra")
def test_the_light_of_a_mirror_is_its_open_area():
    """Fails if a sample that a gap or the rim cuts counts for the square of its share.

    At the middle of the image all light is in phase, so an area of A gives A over the
    square of the wavelength for each unit of light. The area is that of the hexagons.
    A stop around the whole mirror passes all of its light, and all of an even sky. One
    that cuts samples passes the same share of both.
    """
    mirror = SegmentedPupil(
        n_rings=1, segment_point_to_point_m=0.3 * D, segment_gap_m=0.004 * D
    )
    pupil, here = PixelGrid.pupil(32), Placement(frame="pupil")
    drawn = PlacedStop(mirror.outline, here, pupil, pupil_diameter_m=D)
    edge = 0.499 * D
    corners = [(-edge, -edge), (edge, -edge), (edge, edge), (-edge, edge)]
    ends = zip(corners, corners[1:] + corners[:1], strict=True)
    frame = Outline.from_loops([[Segment(*e) for e in ends]], unit="m", frame="pupil")
    stop = Stage("stop", PlacedStop(frame, here, pupil, pupil_diameter_m=D))
    optic = LiveOptics(drawn, OpticalPath((stop,)), BAND, D)
    middle = PixelGrid.regular((1, 1), 0.4 * LOD, "arcsec")
    peak = optic.columns(jnp.zeros(2), None, [BAND.low_nm], middle).data.item()
    area = mirror.collecting_area_m2 / D**2
    np.testing.assert_allclose(peak, area / LOD**2, rtol=1e-12)
    np.testing.assert_allclose(optic.passed_share(here), 1.0, rtol=1e-12)
    sky = optic.uniform([1.0], [BAND.low_nm], middle).data.item()
    np.testing.assert_allclose(sky, arcsec_to_rad(1.0) ** 2, rtol=1e-12)
    # A stop whose edges cut samples passes its open share of an even sky too.
    corners = [(0.61 * x, 0.61 * y) for x, y in corners]
    ends = zip(corners, corners[1:] + corners[:1], strict=True)
    inner = Outline.from_loops([[Segment(*e) for e in ends]], unit="m", frame="pupil")
    stop = Stage("stop", PlacedStop(inner, here, pupil, pupil_diameter_m=D))
    optic = replace(optic, path=OpticalPath((stop,)))
    sky = optic.uniform([1.0], [BAND.low_nm], middle).data.item()
    share = optic.passed_share(here) * arcsec_to_rad(1.0) ** 2
    np.testing.assert_allclose(sky, share, rtol=1e-12)
    # The corners of this one lie on the edge of the grid.
    wide = SegmentedPupil(n_rings=1, segment_point_to_point_m=2.0, segment_gap_m=0.02)
    width = wide.circumscribed_diameter_m
    drawn = PlacedStop(wide.outline, here, pupil, pupil_diameter_m=width)
    optic = LiveOptics(drawn, OpticalPath(()), BAND, width)
    np.testing.assert_allclose(
        optic.open_area_m2(), wide.collecting_area_m2, rtol=1e-12
    )


@vv.case("airy-fraunhofer", "code-verification", basis="exact-algebra")
def test_modes_of_the_amplitude():
    """Fails if a relative amplitude is scaled, reflected or differentiated wrongly.

    A mode that is the same everywhere scales the whole field, and an image by the
    square. Another one is the entrance field times one plus the mode as the detector
    sees it, here upside down, and the power it takes away or adds stays visible.
    """
    optic = _optic("lyot")
    pupil = optic.entrance.grid
    x, y = pupil.coordinates()
    flip = Stage("flip", CoordinateInversion(pupil, "y"))
    relay = replace(optic, path=OpticalPath((flip, *optic.path.stages)))
    maps = jnp.stack([jnp.ones(pupil.shape), y, x])
    names = ("even", "up", "across")
    basis = ModeBasis(maps, jnp.zeros(3), "amplitude", names=names)
    seen = replace(relay, amplitude_modes=basis)
    grid = PixelGrid.regular((5, 6), 0.4 * LOD, "arcsec")
    node = jnp.array([BAND.low_nm])

    def having(coeffs):
        return eqx.tree_at(lambda o: o.amplitude_modes.coeffs, seen, coeffs)

    def reads(one):
        return (
            one.columns(AT, None, node, grid).data,
            one.uniform(jnp.ones(1), node, grid).data,
        )

    gain = 1.03
    for found, base in zip(
        reads(having(jnp.array([0.03, 0.0, 0.0]))), reads(relay), strict=True
    ):
        np.testing.assert_allclose(found, gain**2 * base, rtol=1e-11)
    np.testing.assert_allclose(
        having(jnp.array([0.03, 0.0, 0.0])).fields(AT, None, node, grid),
        gain * relay.fields(AT, None, node, grid),
        rtol=1e-11,
    )

    scaled = relay.entrance.data * (1 - 0.2 * y)
    by_hand = replace(
        relay, entrance=eqx.tree_at(lambda f: f.data, relay.entrance, scaled)
    )
    power = jnp.sum(jnp.abs(scaled) ** 2) / jnp.sum(jnp.abs(relay.entrance.data) ** 2)
    np.testing.assert_allclose(
        having(jnp.array([0.0, 0.2, 0.0])).fields(AT, None, node, grid),
        jnp.sqrt(power) * by_hand.fields(AT, None, node, grid),
        rtol=1e-11,
    )

    at = jnp.array([0.01, -0.02, 0.015])
    step = jnp.array([0.3, -0.5, 0.8])

    def image(coeffs):
        return having(coeffs).columns(AT, None, node, grid).data

    _, slope = jax.jvp(image, (at,), (step,))
    h = 1e-5
    numeric = (image(at + h * step) - image(at - h * step)) / (2 * h)
    atol = 1e-8 * float(abs(slope).max())
    np.testing.assert_allclose(slope, numeric, rtol=0, atol=atol)

    with pytest.raises(ValueError, match="amplitude modes on the entrance"):
        replace(relay, amplitude_modes=ModeBasis(maps, jnp.zeros(3), names=names))
    with pytest.raises(ValueError, match="repeat"):
        replace(
            relay,
            amplitude_modes=ModeBasis(
                maps[:1], jnp.zeros(1), "amplitude", names=("tip",)
            ),
        )


@pytest.mark.medium(reason="columns, sums over points and derivatives of two relays")
@pytest.mark.parametrize("kind", ("open", "lyot"))
@vv.case("airy-fraunhofer", "code-verification", basis="exact-algebra")
def test_the_size_of_the_image(kind):
    """Fails if a sample is not the light of the angle that the magnification names.

    Magnified by s, a sample at x shows what a sample at x / s showed, divided by s**2.
    A disk and an even sky follow their points, the factor is a line in the wavelength,
    and a size of zero changes no bit. Behind an open pupil, where nothing else depends
    on the wavelength, the image at nm is that of the wavelength nm * s.
    """
    optic = _optic(kind, 0.3)
    c, s = 0.44 * LOD * np.cos(0.3), 0.44 * LOD * np.sin(0.3)
    basis = np.array([[c, -s], [s, c]])

    def on(steps):
        return PixelGrid((5, 6), 2.7, 1.8, tuple(map(tuple, steps)), "arcsec")

    grid, node = on(basis), jnp.array([530.0])

    def sized(size):
        return replace(optic, size=size, size_reference_nm=510.0)

    zero = sized(jnp.zeros(2))
    np.testing.assert_array_equal(
        zero.columns(AT, None, node, grid).data,
        optic.columns(AT, None, node, grid).data,
    )

    grown = sized(jnp.array([0.02, 0.5]))
    factor = 1 + 0.02 + 0.5 * 0.02
    np.testing.assert_allclose(
        grown.columns(AT, None, node, grid).data,
        optic.columns(AT, None, node, on(basis / factor)).data / factor**2,
        rtol=1e-11,
    )
    if kind == "open":
        np.testing.assert_allclose(
            grown.columns(AT, None, node, grid).data,
            optic.columns(AT * factor, None, node * factor, grid).data,
            rtol=1e-11,
        )

    rng = np.random.default_rng(0)
    a, b = 0.45 * LOD * np.cos(0.3), 0.45 * LOD * np.sin(0.3)
    points = PixelGrid((13, 13), 6, 6, ((a, -b), (b, a)), "arcsec")
    given = Lattice(points, 1 / LOD, points=None)
    light = jnp.asarray(rng.uniform(0.1, 1.0, (1, *points.shape)))
    pose = Pose(np.array([0.5, -0.3]) * LOD)
    rest = node, grid, None, pose
    disk = grown.apply(light, *rest, given).data
    summed = AbstractOptics.apply(grown, light, *rest, given).data
    np.testing.assert_allclose(disk, summed, rtol=0, atol=1e-11 * summed.max())
    radiance = jnp.ones(1)
    nearer = Pose(pose.shift_arcsec / factor)
    np.testing.assert_allclose(
        grown.uniform(radiance, *rest).data,
        optic.uniform(radiance, node, on(basis / factor), None, nearer).data
        / factor**2,
        rtol=1e-11,
    )

    def reads(size):
        one = sized(size)
        return jnp.stack(
            [
                one.columns(AT, None, node, grid).data[0],
                one.apply(light, *rest, given).data,
            ]
        )

    at, along = jnp.array([0.02, 0.5]), jnp.array([1.0, -3.0])
    _, slope = jax.jvp(reads, (at,), (along,))
    step = 1e-6
    ends = [reads(at + sign * step * along) for sign in (1, -1)]
    for found, target in zip(slope, (ends[0] - ends[1]) / (2 * step), strict=True):
        assert jnp.linalg.norm(found - target) < 1e-7 * jnp.linalg.norm(target)


def test_a_lattice_of_a_smaller_mirror_is_refused():
    """Fails if light on points too coarse for the mirror is taken.

    At 8 m the response to the sky holds finer detail than the points of 6.5 m do. The
    other way round they hold it, and the image is that of the sum over them.
    """
    small = replace(_optic("open"), diameter_m=6.5)
    large = replace(small, diameter_m=8.0)
    grid = PixelGrid.regular((3, 3), 0.4 * LOD, "arcsec")
    coarse, fine = small.lattice(grid), large.lattice(grid)
    with pytest.raises(ValueError, match="cycles per arcsec"):
        large.apply(jnp.zeros((1, *coarse.grid.shape)), [530.0], grid, lattice=coarse)
    light = jnp.zeros((1, *fine.grid.shape)).at[0, 20, 24].set(1.0)
    x, y = (axis[20, 24] for axis in fine.grid.coordinates())
    image = small.apply(light, [530.0], grid, lattice=fine)
    expected = small.columns(jnp.array([x, y]), None, [530.0], grid).data[0]
    np.testing.assert_allclose(
        image.data, expected, rtol=0, atol=1e-12 * float(expected.max())
    )


def _shares(n):
    """The share of each of n by n samples that lies inside a circle of diameter 1."""
    fine = (np.arange(16 * n) - (16 * n - 1) / 2) / (16 * n)
    inside = np.hypot(*np.meshgrid(fine, fine)) <= 0.5
    return inside.reshape(n, 16, n, 16).mean((1, 3))


def _blob_image(width, r):
    """A Gaussian blob of light 1 seen through a clear round pupil, per (lambda/D)^2.

    The transform of the image is that of the blob times the overlap of two round
    pupils, and the image is its Hankel transform.
    """

    def part(f):
        overlap = 2 / np.pi * (np.arccos(f) - f * np.sqrt(1 - f**2))
        blob = np.exp(-2 * (np.pi * width * f) ** 2)
        return 2 * np.pi * f * j0(2 * np.pi * f * r) * overlap * blob

    return quad(part, 0, 1, epsabs=1e-12)[0]


def _drawn_image(share, width, r):
    """The same through a pupil that is drawn on samples, without optics code.

    The overlap of the two pupils is then the correlation of the samples, at steps of
    one sample.
    """
    n = len(share)
    both = fftconvolve(share, share[::-1, ::-1]) / (share**2).sum()
    lag = (np.arange(2 * n - 1) - (n - 1)) / n
    across, up = np.meshgrid(lag, lag)
    blob = np.exp(-2 * (np.pi * width) ** 2 * (across**2 + up**2))
    return (both * blob * np.cos(2 * np.pi * across * r)).sum() / n**2


@vv.case("airy-fraunhofer", "code-verification", basis="exact-algebra")
def test_a_blob_behind_a_round_pupil():
    """Fails if light on the lattice gives another image than the sky that it holds.

    The blob is integrated in cells of 0.125 lambda/D and put on the lattice of the
    optic. The closed form holds for a round pupil. One that is drawn on n samples
    across is off by a part that halves as n doubles, so the image of the optic is
    compared with that of its own drawing.
    """
    widths, places = (0.3, 0.6), (0, 1, 2)
    known = np.array(
        [[0.53418207, 0.07285736, 0.00498185], [0.26199111, 0.10204675, 0.00913572]]
    )
    closed = [[_blob_image(width, r) for r in places] for width in widths]
    np.testing.assert_allclose(closed, known, rtol=0, atol=5e-9)
    for n, most in ((128, 5e-3), (256, 2.6e-3)):
        drawn = [[_drawn_image(_shares(n), w, r) for r in places] for w in widths]
        np.testing.assert_allclose(drawn, known, rtol=most, atol=0)

    share = _shares(64)
    pupil = PixelGrid.pupil(64)
    entrance = Field(jnp.asarray(share), pupil, PlaneKind.PUPIL)
    optic = LiveOptics(entrance, OpticalPath(()), BAND, D)
    grid = PixelGrid.regular((1, 17), 0.25 * LOD, "arcsec")
    lattice = optic.lattice(grid)
    count = int(2 * lattice.room_arcsec / (0.125 * LOD))
    cells = PixelGrid.regular((count, count), 0.125 * LOD, "arcsec")
    x, y = (np.asarray(axis) / LOD for axis in cells.coordinates())
    apply = eqx.filter_jit(LiveOptics.apply)
    for width in widths:
        blob = np.exp(-(x**2 + y**2) / (2 * width**2)) * 0.125**2
        light = lattice.deposit_cells(blob[None] / (2 * np.pi * width**2), cells)
        image = apply(optic, light, jnp.array([BAND.low_nm]), grid)
        drawn = [_drawn_image(share, width, r) for r in places]
        np.testing.assert_allclose(
            image.data[0, 8::4] * LOD**2, drawn, rtol=1e-6, atol=0
        )


class _Disk(eqx.Module):
    """An opaque disk with a hard edge, as an angular mask reads it."""

    radius_arcsec: float = eqx.field(static=True)

    def transmission(self, x_arcsec, y_arcsec):
        inside = jnp.hypot(x_arcsec, y_arcsec) < self.radius_arcsec
        return jnp.where(inside, 0.0, 1.0).astype(x_arcsec.dtype)


def _obscured(kind, n):
    """A pupil with struts and gaps, behind a vortex or an opaque disk, and a stop."""
    pupil = PixelGrid.pupil(n)
    x, y = (np.asarray(axis) for axis in pupil.coordinates())
    r = np.hypot(x, y)

    def soft(d):
        return 1 / (1 + np.exp(-np.clip(d * 4 * n, -50, 50)))

    struts, gaps = np.ones_like(x), np.ones_like(x)
    for turn in np.radians((90, 210, 330)):
        along = x * np.cos(turn) + y * np.sin(turn)
        across = np.abs(-x * np.sin(turn) + y * np.cos(turn))
        struts = np.minimum(struts, np.where(along > 0, across, 1.0))
    for turn in np.radians((0, 60, 120)):
        along = x * np.cos(turn) + y * np.sin(turn)
        gaps = np.minimum(gaps, np.abs((along + 0.09) % 0.18 - 0.09))
    primary = soft(0.497 - r) * soft(r - 0.09) * soft(struts - 0.006)
    primary = primary * soft(gaps - 0.0015)
    stop = soft(0.43 - r) * soft(r - 0.14) * soft(struts - 0.012)
    if kind == "vortex":
        mask = MultiScaleVortex.build(6, n)
    else:
        frame = Frame(BAND.low_nm, D, "circumscribed")
        mask = AngularMask(_Disk(3 * LOD), FullBandFraunhofer(pupil, frame, 4))
    stop = SampledOptic(jnp.asarray(stop), pupil, PlaneKind.PUPIL)
    stages = Stage("mask", mask), Stage("stop", stop)
    entrance = Field(jnp.asarray(primary, complex), pupil, PlaneKind.PUPIL)
    return LiveOptics(entrance, OpticalPath(stages), BAND, D)


@pytest.mark.parametrize(
    "n",
    [
        pytest.param(64, marks=pytest.mark.medium(reason="24 sources behind a mask")),
        pytest.param(512, marks=pytest.mark.slow(reason="a pupil of full size")),
    ],
)
@pytest.mark.parametrize("kind", ("vortex", "opaque"))
@vv.case("airy-fraunhofer", "code-verification", basis="exact-algebra")
def test_a_source_on_the_lattice(kind, n):
    """Fails if a source that is put on the lattice gives another image than its own.

    The sources lie at random places, some close to the mask. Errors are shares of the
    peak of a source that no mask blocks.
    """
    optic = _obscured(kind, n)
    centers = np.array([[2.4, 0.8], [4.6, 1.3], [8.5, -4.2]]) * LOD
    # Extended light has the image, and 8 lambda/D of the red edge around it.
    aside = PixelGrid.regular(
        (2, 2), 0.45 * LOD, "arcsec", center=tuple(0.5 - centers[0] / (0.45 * LOD))
    )
    farthest = np.max(np.abs(aside.coordinates()))
    lattice = optic.lattice(aside)
    assert lattice.room_arcsec > farthest + 8 * 1.12 * LOD
    # One patch of 2 by 2 samples, 0.45 lambda/D apart, looks at three places.
    grid = PixelGrid.regular((2, 2), 0.45 * LOD, "arcsec")
    opened = replace(optic, path=OpticalPath(optic.path.stages[1:]))
    node = jnp.array([500.0])
    peak = opened.columns(jnp.zeros(2), None, node, grid).data.max()
    rng = np.random.default_rng(11)
    for center in centers:
        rest = node, grid, None, Pose(jnp.asarray(-center))
        # Near the image, where most of its light falls, and anywhere near the star.
        near = center + rng.normal(0, 0.6 * LOD, (4, 2))
        radius = 9 * LOD * np.sqrt(rng.random(4))
        angle = 2 * np.pi * rng.random(4)
        far = radius[:, None] * np.stack([np.cos(angle), np.sin(angle)], axis=1)
        for at in np.concatenate([near, far]):
            light, word = lattice.deposit(jnp.ones((1, 1)), at[None])
            assert not word.any()
            read = optic.apply(light, *rest, lattice).data
            truth = optic.columns(jnp.asarray(at), None, *rest).data[0]
            np.testing.assert_allclose(read, truth, rtol=0, atol=1e-6 * float(peak))


@vv.case("vortex-null", "code-verification", basis="spike")
@pytest.mark.parametrize("clock", (0.0, 0.3))
def test_starlight_of_the_samples_is_told_from_real_starlight(clock):
    """Fails if the light of a drawing passes for that of a telescope, or the reverse.

    A clear round pupil and a vortex of charge four null a point completely, so with 32
    samples all starlight comes from them. It is over the peak that a clear stop has in
    closed form, the area of the stop squared over that of the pupil and the square of
    the wavelength. With 64 samples a thirtieth of it is left, which the difference
    misses. With 20 nm of a wavefront error most light is real, and both drawings have
    it.
    """
    stages = (("mask", VortexMask(4)), ("stop", circular_outline(2.4)))
    design = Prescription(circular_outline(2.9), stages, 500.0, D)
    band = Band(495.0, 505.0)

    def draw(n, error_nm=0.0):
        drawn = design.draw(SamplingPlan(n))
        modes = zernike_basis(drawn.entrance.grid, 12)
        coeffs = jnp.zeros(12).at[11].set(error_nm)
        modes = ModeBasis(modes.B, coeffs, names=tuple(f"z{i}" for i in range(12)))
        return LiveOptics(drawn.entrance, drawn.path, band, D, modes, clock)

    lod = float(lambda_d_to_arcsec(1.0, 500.0, D))
    grid = turned_grid((51, 51), (25, 25), 0.4 * lod, clock)
    radius = np.hypot(*grid.coordinates()) / lod
    ring = (radius >= 2) & (radius <= 10)
    area, open_area = (np.pi * r**2 for r in (2.4, 2.9))
    peak = area**2 / open_area / 500e-9**2 * arcsec_to_rad(1.0) ** 2

    def contrast(optic):
        light = optic.columns(jnp.zeros(2), None, jnp.array([500.0]), grid)
        assert not light.status.any()
        return np.sqrt(np.mean(np.asarray(light.data[0])[ring] ** 2)) / peak

    ideal, finer = draw(32), draw(64)
    found = ideal.grid_contrast(finer)
    np.testing.assert_allclose(found, contrast(ideal), rtol=0.06)
    assert 1e-8 < found < 1e-6
    real = draw(32, 20.0)
    found = real.grid_contrast(draw(64, 20.0))
    assert found < 0.1 * contrast(real)
    for other, why in (
        (ideal, "more than 32"),
        (replace(finer, diameter_m=7.0), "one diameter"),
    ):
        with pytest.raises(ValueError, match=why):
            ideal.grid_contrast(other)
    with pytest.raises(RuntimeError, match="smaller to_lod"):
        ideal.grid_contrast(finer, to_lod=15.0)


def test_mask_keeps_thin_regions_between_planning_wavelengths():
    """A patch crosses a row at 550 nm between two samples of the band."""
    from hwoutils.conversions import arcsec_to_mas

    pupil = PixelGrid.pupil(8)
    frame = Frame(550.0, 1.0, "circumscribed")
    lens = FullBandFraunhofer(pupil, frame, 2)
    y = arcsec_to_mas(1.25 * frame.lod_to_arcsec(550.0))
    patch = MaskRegion.box(-60.0, 60.0, y - 0.3, y + 0.3, 0.0)
    mask = AngularMask(BandLimitedRoundMask(150.0, regions=(patch,)), lens)
    field = Field(jnp.ones(pupil.shape), pupil, PlaneKind.PUPIL)
    planned = mask.planned(Band(500.0, 600.0))
    np.testing.assert_allclose(
        planned.at_wavelength(550.0)(field).data,
        mask.at_wavelength(550.0)(field).data,
        atol=1e-12,
    )
