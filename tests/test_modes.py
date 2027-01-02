"""Tests for the mode-basis constructors (Zernike, segment piston/tip/tilt)."""

import dataclasses
import math
import typing

import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import TEST_FRAME
from hwoutils.testing import ulps
from optixstuff import SegmentedPupil
from optixstuff.grids import PixelGrid
from optixstuff.spectral import Band, Quadrature

from physicaloptix._moments import outline_moments
from physicaloptix.apertures import eac1_pupil
from physicaloptix.core import Field, PlaneKind
from physicaloptix.design import (
    Prescription,
    SamplingPlan,
    VortexMask,
    circular_outline,
    score_at_samplings,
)
from physicaloptix.elements import ModeBasis, SampledOptic
from physicaloptix.elements.modes import (
    fourier_dm_basis,
    noll_zernike,
    segment_amplitude_basis,
    segment_bend_basis,
    segment_ptt_basis,
    zernike_basis,
)
from physicaloptix.linearize import linearity_residual, linearize, perturbed_map
from physicaloptix.live import LiveOptics
from physicaloptix.path import OpticalPath, Stage
from physicaloptix.sources import broadcast_to_spectrum
from physicaloptix.transforms import Fraunhofer

DISK = circular_outline(0.5)
# Nineteen hexagons with a gap of a fifth of a cell at 128 samples.
SEGMENTED = SegmentedPupil(n_rings=2, segment_point_to_point_m=1.5, segment_gap_m=0.01)


@pytest.fixture(scope="module")
def primary():
    return eac1_pupil()


def _entrance(pupil, npix):
    """The exact drawing of a segmented pupil."""
    grid = PixelGrid.pupil(npix)
    opening = pupil.amplitude(grid)
    return Field(opening, grid, PlaneKind.PUPIL)


def _waves(maps, grid, places):
    """Far field of each map at places in lambda/D, with a sample as a point."""
    x, y = grid.regular_axes()
    along_x = np.exp(-2j * np.pi * np.outer(places[:, 0], x))
    along_y = np.exp(-2j * np.pi * np.outer(places[:, 1], y))
    waves = np.einsum("ky,myx,kx->mk", along_y, maps, along_x, optimize=True)
    return waves * grid.pixel_area


def _hexagon_wave(center, radius, k):
    """Transform of a flat-top hexagon at k of shape (K, 2), by its edges."""
    angle = np.arange(6) * np.pi / 3
    start = center + radius * np.stack([np.cos(angle), np.sin(angle)], axis=1)
    edge = np.roll(start, -1, axis=0) - start
    phase = np.sinc(k @ edge.T) * np.exp(-2j * np.pi * k @ (start + edge / 2).T)
    normal = k[:, 1:] * edge[:, 0] - k[:, :1] * edge[:, 1]
    return np.sum(normal * phase, axis=1) / (2j * np.pi * np.sum(k**2, axis=1))


@vv.case("airy-fraunhofer", "code-verification", basis="literature")
@pytest.mark.parametrize(("npix", "tolerance"), [(128, 2e-4), (256, 5e-5)])
def test_wave_of_a_noll_mode(npix, tolerance):
    """The far field of 1 rad of a mode over that of 1 rad of piston on the axis.

    At 5.3 lambda/D and 0.7 rad from +x, for a clear round pupil. Noll (1976, J. Opt.
    Soc. Am. 66, 207), Eq. 8: sqrt(n + 1) 2 J_(n+1)(v) / v with v = 5.3 pi, times
    (-1)^((n - m) / 2) (-i)^m, and sqrt(2) times the cosine or sine of m phi. The
    numbers are that formula worked out. The tolerance is the error of the samples,
    of second order. Fails if a mode stops at the rim or is divided by the rms of its
    samples: at 256 samples modes 4 and 11 are then off by 8e-4 and 1e-3.
    """
    known = {4: -0.01672251, 8: -0.04161413j, 11: -0.04225546, 27: 0.08016338}
    grid = PixelGrid.pupil(npix)
    cover = outline_moments(DISK, grid, 1.0)[0]
    modes = np.asarray(zernike_basis(grid, 27).B)[[j - 1 for j in known]]
    place = 5.3 * np.array([[np.cos(0.7), np.sin(0.7)]])
    waves = _waves(cover * modes, grid, place)[:, 0] / (np.pi / 4)
    np.testing.assert_allclose(waves, list(known.values()), rtol=0, atol=tolerance)


@vv.case("unit-segment-phase", "code-verification", basis="mutation")
@pytest.mark.parametrize(("npix", "tolerance"), [(64, 1.4e-2), (128, 4e-3)])
def test_waves_of_one_segment(npix, tolerance):
    """Piston and tilts of an outer segment, against the transform of a hexagon.

    A tilt is the slope of the transform along k, taken as a central difference. The
    size of a tilt of 1 nm rms comes from the transform too: near k = 0 that of a
    centered segment is its area times 1 - 2 (pi k)^2 <x^2>. Root mean square error at
    60 places from 2 to 12 lambda/D, over the wave itself. Measured 8e-3 to 1.3e-2 at
    64 samples and 2e-3 to 3.6e-3 at 128. Fails if a tilt turns about
    the middle of the pupil, if the share is left out in cells of two segments, or if
    the modes are divided by the rms of their samples.
    """
    rng = np.random.default_rng(0)
    radius, angle = rng.uniform(2, 12, 60), rng.uniform(0, 2 * np.pi, 60)
    k = radius[:, None] * np.stack([np.cos(angle), np.sin(angle)], axis=1)
    diameter_m, which = SEGMENTED.circumscribed_diameter_m, 5
    center = SEGMENTED.segment_centers_m[which] / diameter_m
    corner = SEGMENTED.segment_point_to_point_m / 2 / diameter_m
    piston = _hexagon_wave(center, corner, k)
    near = np.array([0.2, 0.4, 0.6, 0.8])
    flat = _hexagon_wave(np.zeros(2), corner, near[:, None] * [[1.0, 0.0]]).real
    *_, slope, area = np.polyfit(near**2, flat, 3)
    size = np.sqrt(-slope / area / 2) / np.pi
    truth = [piston]
    for axis in np.eye(2):
        ahead, behind = (
            _hexagon_wave(center, corner, k + sign * 1e-4 * axis) for sign in (1, -1)
        )
        moment = 1j / (2 * np.pi) * (ahead - behind) / 2e-4
        truth.append((moment - axis @ center * piston) / size)

    entrance = _entrance(SEGMENTED, npix)
    basis = segment_ptt_basis(SEGMENTED, entrance, ptt_nm=3.0)
    assert basis.B.shape == (3 * 19, npix, npix) and basis.kind == "opd"
    modes = np.asarray(basis.B)[3 * which : 3 * which + 3] / 3.0
    waves = _waves(np.asarray(entrance.data.real) * modes, entrance.grid, k)
    error = np.linalg.norm(waves - truth, axis=1) / np.linalg.norm(truth, axis=1)
    assert np.all(error < tolerance), error


@vv.case("unit-segment-phase", "code-verification", basis="floating-point")
@pytest.mark.parametrize("gap_m", [0.0, 0.01, 0.2])
def test_segments_share_the_light_of_a_cell(gap_m):
    """Fails if a segment reaches a cell without it, or if shares do not sum to one.

    The pistons of all segments together are one piston of the pupil. In a cell that
    segments share, each has its part of the open area, for touching segments, for a
    gap within a cell and for one of two cells.
    """
    pupil = SegmentedPupil(n_rings=1, segment_point_to_point_m=2.0, segment_gap_m=gap_m)
    entrance = _entrance(pupil, 64)
    opening = np.asarray(entrance.data.real)
    modes = np.asarray(segment_ptt_basis(pupil, entrance).B).reshape(7, 3, 64, 64)
    lit = opening > 1e-9
    share = modes[:, 0]
    together = share.sum(axis=0)
    np.testing.assert_allclose(together, lit, atol=float(ulps(4096, 1.0)), rtol=0)
    d_m = pupil.circumscribed_diameter_m
    for edge, part in zip(pupil.segment_outlines, share, strict=True):
        own = outline_moments(edge, entrance.grid, d_m)[0]
        # The areas of a cell are differences of sums along its row.
        np.testing.assert_allclose(
            part * opening, own, atol=float(ulps(4096, 1.0)), rtol=0
        )
    assert np.all(modes[np.broadcast_to(share[:, None] == 0, modes.shape)] == 0)


def test_segments_bend_apart_from_piston_and_tilt():
    """Fails if a moment of the hexagon is wrong, or a bend reaches another segment.

    Cells count with their exact open share, and a shape with its value at the center of
    a cell. That errs by the square of the cell: the worst entry is off by 1.3e-2,
    3.3e-3 and 7.5e-4 at 80, 160 and 320 samples. A sphere of known depth on one
    segment, ``s * r**2`` with ``r`` over the radius to a corner, has to come back as
    focus ``s * sqrt(43 / 720)`` and piston ``5 / 12 * s``, and as nothing else there or
    elsewhere.
    """
    pupil = SegmentedPupil(n_rings=1, segment_point_to_point_m=2.0, segment_gap_m=0.2)
    entrance = _entrance(pupil, 160)
    grid, width_m = entrance.grid, pupil.circumscribed_diameter_m
    bases = segment_ptt_basis(pupil, entrance), segment_bend_basis(pupil, entrance)
    stacks = [np.asarray(one.B).reshape(7, 3, *grid.shape) for one in bases]
    modes = np.concatenate(stacks, axis=1).reshape(42, *grid.shape)
    opening = np.asarray(entrance.data.real)
    area = opening.sum() / 7
    gram = np.einsum("iyx,jyx,yx->ij", modes, modes, opening, optimize=True) / area
    np.testing.assert_allclose(gram, np.eye(42), rtol=0, atol=4e-3)

    which, depth_nm = 3, 20.0
    x_m, y_m = width_m * np.asarray(grid.coordinates())
    east_m, north_m = pupil.segment_centers_m[which]
    own = stacks[0][which, 0] > 0
    sphere = depth_nm * own * ((x_m - east_m) ** 2 + (y_m - north_m) ** 2)
    found = np.einsum("iyx,yx,yx->i", modes, sphere, opening, optimize=True) / area
    wanted = np.zeros(42)
    wanted[6 * which] = depth_nm * 5 / 12
    wanted[6 * which + 3] = depth_nm * np.sqrt(43 / 720)
    np.testing.assert_allclose(found, wanted, rtol=0, atol=4e-3 * depth_nm)


@pytest.mark.float64_only(reason="LiveOptics requires float64")
@pytest.mark.parametrize("gap_m", [0.0, 0.2])
def test_a_segment_brightens_its_own_light(gap_m):
    """Fails if a shared cell takes the gain of one segment whole, or a gain is halved.

    The field of a pupil is the sum of those of its segments, each times ``1 + c``. So
    behind a stop that opens one segment the light goes with ``(1 + c)**2``, and with
    all at one ``c`` so does the picture of the whole pupil. What one segment adds is
    its own exact drawing, also where it touches the next one. Light is quadratic in
    ``c``, so a central difference is its slope but for rounding.
    """
    pupil = SegmentedPupil(n_rings=1, segment_point_to_point_m=2.0, segment_gap_m=gap_m)
    entrance = _entrance(pupil, 64)
    basis = segment_amplitude_basis(pupil, entrance)
    assert basis.kind == "amplitude" and basis.n_modes == pupil.n_segments
    opening, maps = np.asarray(entrance.data.real), np.asarray(basis.B)
    width_m = pupil.circumscribed_diameter_m
    for edge, mode in zip(pupil.segment_outlines, maps, strict=True):
        own = outline_moments(edge, entrance.grid, width_m)[0]
        atol = float(ulps(4096, 1.0))
        np.testing.assert_allclose(opening * mode, own, rtol=0, atol=atol)
    shared = np.sum(maps > 0, axis=0) > 1
    assert shared.any() == (gap_m == 0.0)

    basis = dataclasses.replace(basis, names=tuple(map(str, range(pupil.n_segments))))
    alone = jnp.asarray(maps[2] == 1.0, dtype=opening.dtype)
    stop = Stage("stop", SampledOptic(alone, entrance.grid, PlaneKind.PUPIL))
    grid = PixelGrid.regular((6, 5), 0.005, "arcsec")
    band = Band(545.0, 555.0)

    def light(coeffs, path):
        seen = dataclasses.replace(basis, coeffs=coeffs)
        optic = LiveOptics(entrance, path, band, width_m, amplitude_modes=seen)
        at = jnp.array([0.004, -0.003])
        return optic.columns(at, None, jnp.array([550.0]), grid).data

    one, still = jnp.eye(pupil.n_segments)[2], jnp.zeros(pupil.n_segments)
    for path, step in (
        (OpticalPath((stop,)), one),
        (OpticalPath(()), jnp.ones_like(one)),
    ):
        calm = light(still, path)
        atol = float(ulps(4096, 4 * calm.max()))
        for c in (1.0, -0.002):
            found = light(c * step, path)
            np.testing.assert_allclose(found, (1 + c) ** 2 * calm, rtol=0, atol=atol)
    whole = OpticalPath(())
    _, slope = jax.jvp(lambda c: light(c, whole), (still,), (one,))
    numeric = (light(0.5 * one, whole) - light(-0.5 * one, whole)) / 1.0
    np.testing.assert_allclose(slope, numeric, rtol=0, atol=atol)
    assert abs(slope).max() > 0.01 * calm.max()


@pytest.mark.parametrize(
    ("light", "same"),
    [
        (lambda grid, opening: 0.3 * opening, True),
        (lambda grid, opening: opening * (abs(grid.coordinates().x) > 0.02), True),
        (lambda grid, opening: jnp.round(SEGMENTED.amplitude(grid)), False),
        (lambda grid, opening: outline_moments(DISK, grid, 1.0)[0], False),
        (lambda grid, opening: 0 * opening, False),
        (lambda grid, opening: opening.at[0, 0].set(jnp.nan), False),
        (lambda grid, opening: opening * jnp.minimum(4 * grid.radius() ** 2, 1), False),
        (
            lambda grid, opening: (
                _entrance(
                    SegmentedPupil(n_rings=2, segment_point_to_point_m=1.5), 96
                ).data
            ),
            False,
        ),
    ],
    ids=[
        *("scaled", "strut", "points", "round"),
        *("dark", "not a number", "gray mask", "no gaps"),
    ],
)
def test_segment_modes_need_the_entrance_of_their_outline(light, same):
    """Fails if modes are made for an entrance that is not the drawn outline.

    With cells in or out the wave of a mode errs by 1.5 to 4.6 percent at 128 samples.
    A dimmer light and a strut in front of the segments stay allowed. A gray mask that
    rises toward the rim cannot be told from another pupil.
    """
    drawn = _entrance(SEGMENTED, 96)
    entrance = Field(light(drawn.grid, drawn.data), drawn.grid, PlaneKind.PUPIL)
    if same:
        modes = segment_ptt_basis(SEGMENTED, entrance).B
        np.testing.assert_array_equal(modes, segment_ptt_basis(SEGMENTED, drawn).B)
        return
    with pytest.raises(ValueError, match=r"without the mask|needs finite light"):
        segment_ptt_basis(SEGMENTED, entrance)


def test_a_coefficient_means_the_same_on_every_grid():
    """Fails if a factor comes from the samples of a grid.

    Every third center of a grid with 99 samples is a center of the one with 33.
    Disks are compared at the centers inside, and segments where a cell of both grids
    lies inside of one.
    """
    coarse, fine = PixelGrid.pupil(33), PixelGrid.pupil(99)
    for make in (
        lambda grid: zernike_basis(grid, 22, rms_nm=2.0),
        lambda grid: fourier_dm_basis(grid, n_actuators=12, rms_nm=2.0),
    ):
        old, new = np.asarray(make(coarse).B), np.asarray(make(fine).B)[:, 1::3, 1::3]
        inside = np.hypot(*np.meshgrid(*coarse.regular_axes())) <= 0.5
        old, new = old[:, inside], new[:, inside]
        atol = float(ulps(64, np.abs(old).max()))
        np.testing.assert_allclose(new, old, rtol=0, atol=atol)
    old, new = (
        np.asarray(segment_ptt_basis(SEGMENTED, _entrance(SEGMENTED, n)).B)
        for n in (33, 99)
    )
    new = new[:, 1::3, 1::3]
    whole = np.repeat((abs(old[::3] - 1) < 1e-6) & (abs(new[::3] - 1) < 1e-6), 3, 0)
    assert np.all(whole.any(axis=(1, 2)))
    np.testing.assert_allclose(new[whole], old[whole], rtol=0, atol=float(ulps(256, 2)))


@vv.case(
    "airy-fraunhofer",
    "solution-verification",
    refined_parameter="npix",
    basis="mutation",
)
def test_modes_are_orthonormal_over_the_exact_disk():
    """Fails if a mode has a part of another one, a wrong size or an edge of its own.

    The samples count with the share of their cell inside of the disk. Measured worst
    entry of the Gram matrix less one: 8.3e-3, 2.2e-3 and 5.7e-4 at 64, 128 and 256
    samples, of order 1.9. Modes that stop at the rim and are divided by the rms of
    their samples give 3.6e-2, 1.9e-2 and 8.9e-3.
    """
    worst = []
    for npix in (64, 128, 256):
        grid = PixelGrid.pupil(npix)
        cover = outline_moments(DISK, grid, 1.0)[0]
        modes = np.asarray(zernike_basis(grid, 11, rms_nm=3.0).B) / 3.0
        gram = np.einsum("iyx,jyx,yx->ij", modes, modes, cover) / cover.sum()
        worst.append(np.abs(gram - np.eye(11)).max())
    order = np.log2(np.divide(worst[:-1], worst[1:]))
    assert np.all(order > 1.7), order
    assert worst[-1] < 8e-4


@vv.case("airy-fraunhofer", "code-verification", basis="exact-algebra")
@pytest.mark.parametrize("diameter", [1.0, 63 / 64])
def test_a_mode_is_held_beyond_the_last_lit_cell(diameter):
    """Fails if a cell that the disk touches loses its value, or a dark one grows.

    The plain polynomial of mode 37 reaches 48,000 in the corners of a grid 1.5 disks
    wide. Held, no mode goes beyond 1.5 times its largest value under the light.
    """
    grid = PixelGrid.regular((96, 96), 1 / 64, "pupil_diameter")
    x, y = np.meshgrid(*grid.regular_axes())
    rho, theta = np.hypot(x, y) / (diameter / 2), np.arctan2(y, x)
    lit = outline_moments(circular_outline(diameter / 2), grid, 1.0)[0] > 0
    modes = np.asarray(zernike_basis(grid, 37, diameter=diameter).B)
    plain = np.stack([noll_zernike(j, rho, theta) for j in range(1, 38)])
    np.testing.assert_array_equal(modes[:, lit], plain.astype(modes.dtype)[:, lit])
    peak = np.abs(modes[:, lit]).max(axis=1)
    assert np.abs(plain[36]).max() > 40_000
    assert np.all(np.abs(modes).max(axis=(1, 2)) < 1.5 * peak)


@vv.case("airy-fraunhofer", "code-verification", basis="exact-algebra")
@pytest.mark.parametrize("nm", [1.0, 300.0])
def test_no_light_and_no_slope_from_beyond_the_rim(nm):
    """Fails if the far part of a mode reaches the image or makes it NaN.

    Mode 37 on a grid 1.5 disks wide. The brightness at one place and its derivative,
    forward and in reverse, are those of the mode without its far part, to the last
    bit: as a path, and as a mode of the amplitude over a band.
    """
    grid = PixelGrid.regular((96, 96), 1.5 / 96, "pupil_diameter")
    light = jnp.asarray(outline_moments(DISK, grid, 1.0)[0])
    mode = zernike_basis(grid, 37).B[36]
    cut = jnp.where(light > 0, mode, 0.0)
    x, y = grid.coordinates()
    tilt = jnp.exp(-2j * jnp.pi * (4.0 * x + 1.5 * y))
    rule = Quadrature.build((Band(500.0, 600.0),), order=2)
    band = broadcast_to_spectrum(Field(light, grid, PlaneKind.PUPIL), rule)

    def as_path(coeff, shape):
        phase = 2 * jnp.pi / 550.0 * coeff * shape
        return jnp.abs(jnp.sum(light * jnp.exp(1j * phase) * tilt)) ** 2

    def as_amplitude(coeff, shape):
        basis = ModeBasis(shape[None], jnp.zeros(1), "amplitude")
        field = perturbed_map(
            OpticalPath(()), band, basis, 550.0, wavelengths_nm=rule.nodes_nm[0]
        )
        return jnp.sum(jnp.abs(jnp.sum(field(coeff[None]) * tilt, (-2, -1))) ** 2)

    coeff = jnp.asarray(nm)
    for brightness, size in ((as_path, coeff), (as_amplitude, coeff / 300)):
        for derivative in (jax.value_and_grad(brightness), jax.jacfwd(brightness)):
            far, near = derivative(size, mode), derivative(size, cut)
            assert np.all(np.isfinite(far)) and np.all(np.asarray(far) != 0)
            np.testing.assert_array_equal(far, near)


@pytest.mark.parametrize("turn", [False, True])
def test_modes_follow_a_turned_grid(turn):
    """Fails if a maker reads the axes of a turned grid as those of a straight one.

    On a grid turned by a quarter, row i and column j hold what row j and column
    n - 1 - i of the straight one hold.
    """
    straight, step = PixelGrid.pupil(48), 1 / 48
    basis = ((0.0, -step), (step, 0.0)) if turn else straight.basis
    grid = PixelGrid((48, 48), 23.5, 23.5, basis, "pupil_diameter")

    def maps(grid):
        cover = outline_moments(
            SEGMENTED.outline, grid, SEGMENTED.circumscribed_diameter_m
        )[0]
        entrance = Field(cover, grid, PlaneKind.PUPIL)
        return (
            zernike_basis(grid, 11).B,
            fourier_dm_basis(grid, n_actuators=6).B,
            segment_ptt_basis(SEGMENTED, entrance).B,
        )

    for new, old in zip(maps(grid), maps(straight), strict=True):
        expected = np.swapaxes(old[..., ::-1], -1, -2) if turn else old
        atol = float(ulps(4096, np.abs(old).max()))
        np.testing.assert_allclose(new, expected, rtol=0, atol=atol)


def test_a_wrong_grid_or_disk_is_refused():
    """Fails if meters pass as pupil diameters, or a disk without a size as a disk."""
    with pytest.raises(ValueError, match="pupil diameters"):
        fourier_dm_basis(PixelGrid.regular((8, 8), 0.1, "meter"), n_actuators=4)
    with pytest.raises(ValueError, match="positive diameter"):
        zernike_basis(PixelGrid.pupil(8), 3, diameter=0.0)


@pytest.mark.medium(reason="digs a dark hole at 128 pupil samples, 6 s cold")
@pytest.mark.float64_only(reason="a dark hole five decades below its start")
@vv.case("design-sampling", "code-verification", basis="mutation")
def test_a_hole_dug_with_modes_is_there_on_another_drawing():
    """Fails if modes have an edge of their own that a solver can use.

    A round pupil, a vortex of charge four, a round stop, and 3 nm rms of waves of a
    closed form. Zernike modes 4 to 45 null the star at 16 places on 128 samples, and
    the same coefficients meet a drawing with 97. What is left there is what a drawing
    of the pupil errs by: 3.3e-10 of the peak, from 4.0e-6. Modes that stop at the rim
    leave 6.8e-8.
    """
    rng = np.random.default_rng(2)
    cycles, phases = rng.uniform(-7, 7, (40, 2)), rng.uniform(0, 2 * np.pi, 40)
    size_nm = rng.normal(0, 1, 40) / (1 + np.hypot(*cycles.T) ** 1.5)
    size_nm *= 3.0 / np.sqrt(np.sum(size_nm**2) / 2)
    angle = np.linspace(-1.2, 1.2, 8)
    ring = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    places = np.concatenate([3.5 * ring, 5.0 * ring])
    peak = (np.pi / 4 * (2.5 / 3.0) ** 2) ** 2
    stages = (("mask", VortexMask(4, 64)), ("stop", circular_outline(2.5)))
    design = Prescription(circular_outline(3.0), stages, 550.0, 6.0)

    def star(drawn):
        """The field of the star at the places, as a function of the coefficients."""
        entrance, grid = drawn.entrance, drawn.entrance.grid
        x, y = grid.coordinates()
        arg = 2 * jnp.pi * jnp.tensordot(cycles, jnp.stack([x, y]), axes=1)
        own_nm = jnp.tensordot(size_nm, jnp.cos(arg + phases[:, None, None]), axes=1)
        modes = zernike_basis(grid, 45).B[3:]
        waves = jnp.exp(-2j * jnp.pi * places @ jnp.stack([x.ravel(), y.ravel()]))

        def field(coeffs):
            opd_nm = own_nm + jnp.tensordot(coeffs, modes, axes=1)
            light = entrance.data * jnp.exp(2j * jnp.pi * opd_nm / 550.0)
            pupil, _ = drawn.path.propagate(Field(light, grid, entrance.plane))
            return waves @ pupil.data.ravel() * grid.step**2

        return field

    plans = [SamplingPlan(128), SamplingPlan(97)]
    field = star(design.draw(plans[0]))

    @jax.jit
    def step(coeffs):
        value, rows = field(coeffs), jax.jacfwd(field)(coeffs)
        rows = jnp.concatenate([rows.real, rows.imag])
        value = jnp.concatenate([value.real, value.imag])
        return coeffs - jnp.linalg.lstsq(rows, value, rcond=1e-8)[0]

    start = dug = jnp.zeros(42)
    for _ in range(8):
        dug = step(dug)

    def contrast(drawn):
        fields = jnp.stack([star(drawn)(coeffs) for coeffs in (start, dug)])
        return jnp.mean(jnp.abs(fields) ** 2, axis=1) / peak

    before, after = score_at_samplings(design, plans, contrast).T
    np.testing.assert_allclose(before, 4.0e-6, rtol=0.05)
    assert after[0] < 1e-12
    assert after[1] < 1e-9


class TestNollIdentity:
    """Mode j must BE Noll mode j, not merely an orthonormal basis member.

    The test of orthonormality survives an index permutation or a sin/cos swap in
    the (n, m) mapping; a wrong Noll order silently corrupts every downstream WFE
    budget labeled "Z4 defocus". Explicit polynomials pin identity, sign and size;
    the swapped-parity control pins Noll's odd-j-is-sine rule.
    """

    _FORMS: typing.ClassVar = {
        2: lambda rho, th: 2.0 * rho * np.cos(th),
        3: lambda rho, th: 2.0 * rho * np.sin(th),
        4: lambda rho, th: np.sqrt(3.0) * (2.0 * rho**2 - 1.0),
        5: lambda rho, th: np.sqrt(6.0) * rho**2 * np.sin(2.0 * th),
        6: lambda rho, th: np.sqrt(6.0) * rho**2 * np.cos(2.0 * th),
        11: lambda rho, th: np.sqrt(5.0) * (6.0 * rho**4 - 6.0 * rho**2 + 1.0),
    }

    @staticmethod
    def _polar(grid):
        x_grid, y_grid = np.meshgrid(*grid.regular_axes())
        return 2.0 * np.hypot(x_grid, y_grid), np.arctan2(y_grid, x_grid)

    def test_modes_match_the_explicit_noll_polynomials(self):
        """Compare values in every cell, held beyond the rim, with host polynomials.

        The quartic uses two powers, coefficient products and adds, allowing 16
        roundings at peak mode amplitude."""
        grid = PixelGrid.pupil(128)
        basis = zernike_basis(grid, 11, rms_nm=1.0)
        rho, theta = self._polar(grid)
        rho = np.minimum(rho, 1 + np.sqrt(2) / 128)
        for j, form in self._FORMS.items():
            mode = np.asarray(basis.B[j - 1])
            np.testing.assert_allclose(
                mode,
                form(rho, theta),
                rtol=0,
                atol=float(ulps(16, abs(mode).max())),
                err_msg=f"Noll j={j}",
            )

    def test_parity_control_rejects_a_sin_cos_swap(self):
        """Noll j=5 is the SINE astigmatism: its correlation with the cosine
        form must vanish (a swapped mapping would score ~1 above and ~0
        here)."""
        grid = PixelGrid.pupil(128)
        basis = zernike_basis(grid, 6, rms_nm=1.0)
        rho, theta = self._polar(grid)
        aperture = rho <= 1.0
        mode5 = np.asarray(basis.B[4])[aperture]
        wrong = (np.sqrt(6.0) * rho**2 * np.cos(2.0 * theta))[aperture]
        corr = (mode5 * wrong).sum() / np.sqrt((mode5**2).sum() * (wrong**2).sum())
        assert abs(corr) < 0.05


def _science_path(pupil, npix_focal=32):
    focal = PixelGrid.focal(npix_focal, 0.5, TEST_FRAME)
    return OpticalPath(
        stages=(Stage("science", Fraunhofer(grid_in=pupil, grid_out=focal)),)
    )


class TestLinearizeIntegration:
    def test_zernike_basis_linearizes_cleanly(self):
        """A Zernike basis feeds linearize: G has the right shape and the
        linear model's error scales quadratically with the coefficient.

        A quarter-nanometer command at 500 nm gives a milliradian-scale phase and a
        resolvable quadratic residual; doubling the command must still quadruple the
        residual.
        """
        pupil = PixelGrid.pupil(48)
        path = _science_path(pupil)
        field = Field(outline_moments(DISK, pupil, 1.0)[0], pupil, PlaneKind.PUPIL)
        basis = zernike_basis(pupil, 6, rms_nm=1.0)
        lin = linearize(path, field, basis, wavelength_nm=500.0)
        assert lin.response.G[0].shape == (6, 32, 32)
        direction = jnp.asarray(np.random.default_rng(0).standard_normal(6))
        r1 = linearity_residual(lin, path, field, basis, 0.25 * direction)
        r2 = linearity_residual(lin, path, field, basis, 0.5 * direction)
        assert r1 < 1e-4
        assert r2 / r1 == pytest.approx(4.0, rel=0.3)

    def test_segment_ptt_basis_linearizes_cleanly(self, primary):
        """The segment PTT basis feeds linearize on the real EAC pupil.

        A quarter-nanometer command at 500 nm gives a milliradian-scale phase and a
        resolvable quadratic residual; doubling the command must still quadruple the
        residual.

        Args:
            primary: Segmented entrance pupil geometry.
        """
        field = _entrance(primary, 48)
        path = _science_path(field.grid)
        basis = segment_ptt_basis(primary, field, ptt_nm=1.0)
        lin = linearize(path, field, basis, wavelength_nm=500.0)
        assert lin.response.G[0].shape == (3 * primary.n_segments, 32, 32)
        direction = jnp.asarray(
            np.random.default_rng(1).standard_normal(3 * primary.n_segments)
        )
        r1 = linearity_residual(lin, path, field, basis, 0.25 * direction)
        r2 = linearity_residual(lin, path, field, basis, 0.5 * direction)
        assert r1 < 1e-4
        assert r2 / r1 == pytest.approx(4.0, rel=0.3)


class TestNollIndexing:
    def test_noll_table_through_radial_order_four(self):
        from physicaloptix.elements.modes import noll_to_nm

        expected = [
            (0, 0), (1, 1), (1, -1), (2, 0), (2, -2), (2, 2), (3, -1), (3, 1),
            (3, -3), (3, 3), (4, 0), (4, 2), (4, -2), (4, 4), (4, -4),
        ]  # fmt: skip
        assert [noll_to_nm(j) for j in range(1, 16)] == expected

    def test_even_j_is_cosine_member(self):
        from physicaloptix.elements.modes import noll_to_nm

        for j in range(2, 60):
            _, m = noll_to_nm(j)
            if m != 0:
                assert (m > 0) == (j % 2 == 0)

    def test_names_and_fallback(self):
        from physicaloptix.elements.modes import zernike_name

        assert zernike_name(4) == "defocus"
        assert zernike_name(11) == "primary spherical"
        assert zernike_name(16) == "Z(5, 1)"

    def test_invalid_index_raises(self):
        from physicaloptix.elements.modes import noll_to_nm

        for j in (0, 2.5):  # half an index gave a complex order
            with pytest.raises(ValueError, match="Noll index"):
                noll_to_nm(j)


class TestNollZernike:
    """The analytic coordinate-level Noll function against closed forms."""

    RHO = np.array([0.0, 0.3, 0.7, 1.0, 1.1])
    THETA = np.array([0.0, 0.5, 2.0, -1.2, 3.0])
    TOL = 1e-13  # tol: algorithm, float64 evaluation of polynomials of degree <= 6

    def test_order_48_at_half_area_and_rim(self):
        """Fails if cancellation corrupts the first order with a wrong rim value.

        Noll j=1177 is sqrt(49) times the Legendre polynomial P_24(2 rho^2 - 1).
        At half the disk area its argument is zero, and at the rim it is one.
        """
        rho = np.array([np.sqrt(0.5), 1.0])
        expected = 7.0 * np.array([math.comb(24, 12) / 2**24, 1.0])
        np.testing.assert_array_max_ulp(
            noll_zernike(1177, rho, 0.0), expected, maxulp=24
        )

    def test_orders_to_six_match_closed_forms(self):
        r, t = self.RHO, self.THETA
        closed = {
            1: np.ones_like(r),
            2: 2 * r * np.cos(t),
            3: 2 * r * np.sin(t),
            4: np.sqrt(3) * (2 * r**2 - 1),
            5: np.sqrt(6) * r**2 * np.sin(2 * t),
            6: np.sqrt(6) * r**2 * np.cos(2 * t),
            7: np.sqrt(8) * (3 * r**3 - 2 * r) * np.sin(t),
            8: np.sqrt(8) * (3 * r**3 - 2 * r) * np.cos(t),
            11: np.sqrt(5) * (6 * r**4 - 6 * r**2 + 1),
            # Above j = 11: the sin/cos pairs at j = 9 and 10, 12 and 13, 14 and
            # 15, 16 and 17, a three-fold mode of radial order five, and an
            # m = 0 mode of order six.
            9: np.sqrt(8) * r**3 * np.sin(3 * t),
            10: np.sqrt(8) * r**3 * np.cos(3 * t),
            12: np.sqrt(10) * (4 * r**4 - 3 * r**2) * np.cos(2 * t),
            13: np.sqrt(10) * (4 * r**4 - 3 * r**2) * np.sin(2 * t),
            14: np.sqrt(10) * r**4 * np.cos(4 * t),
            15: np.sqrt(10) * r**4 * np.sin(4 * t),
            16: np.sqrt(12) * (10 * r**5 - 12 * r**3 + 3 * r) * np.cos(t),
            17: np.sqrt(12) * (10 * r**5 - 12 * r**3 + 3 * r) * np.sin(t),
            18: np.sqrt(12) * (5 * r**5 - 4 * r**3) * np.cos(3 * t),
            19: np.sqrt(12) * (5 * r**5 - 4 * r**3) * np.sin(3 * t),
            22: np.sqrt(7) * (20 * r**6 - 30 * r**4 + 12 * r**2 - 1),
        }
        for j, expected in closed.items():
            np.testing.assert_allclose(
                noll_zernike(j, r, t), expected, rtol=0, atol=self.TOL
            )

    def test_unit_rms_over_the_unit_disk(self):
        axis = (np.arange(400) + 0.5) / 400 * 2 - 1
        x, y = np.meshgrid(axis, axis)
        rho = np.hypot(x, y)
        inside = rho <= 1
        theta = np.arctan2(y, x)
        for j in range(1, 12):
            z = noll_zernike(j, rho, theta)[inside]
            assert np.sqrt(np.mean(z**2)) == pytest.approx(1.0, abs=2e-2)

    # tol: algorithm, the quadrature below is exact for these polynomials, so
    # only float64 round-off remains (measured worst entry 1.4e-14 in both
    # precision lanes, because the host evaluation is NumPy float64); the bound
    # is about 4x the measured worst entry, headroom for another BLAS or libm
    GRAM_TOL = 6e-14

    def test_modes_are_orthonormal_over_the_unit_disk(self):
        """Truth source: the Zernike orthonormality definition,
        ``(1/pi) int Z_i Z_j dA = delta_ij``, evaluated with a quadrature that
        is exact for the integrand: Gauss-Legendre in ``rho`` (20 nodes, exact
        to degree 39, the integrand has degree at most 2 * 7 + 1) and uniform
        samples in ``theta`` (64, exact for harmonics below 64). A swapped
        prefactor or radial polynomial moves a Gram entry by order one. A consistent
        swap of a cos/sin pair only permutes labels and leaves the Gram matrix
        the identity; the parity test below covers that."""
        nodes, weights = np.polynomial.legendre.leggauss(20)
        rho_1d = 0.5 * (nodes + 1.0)
        w_rho = 0.5 * weights * rho_1d
        n_theta = 64
        theta_1d = 2.0 * np.pi * np.arange(n_theta) / n_theta
        rho, theta = np.meshgrid(rho_1d, theta_1d, indexing="ij")
        weight = (w_rho[:, None] * np.ones(n_theta)[None, :]) * (2.0 * np.pi / n_theta)
        modes = np.stack([noll_zernike(j, rho, theta) for j in range(1, 37)])
        gram = np.einsum("irt,jrt,rt->ij", modes, modes, weight) / np.pi
        np.testing.assert_allclose(gram, np.eye(36), rtol=0, atol=self.GRAM_TOL)

    def test_cosine_and_sine_members_follow_the_noll_parity_rule(self):
        """Fails if any cos/sin pair is swapped, at any order up to j = 36.

        Cosine terms are even under ``theta -> -theta`` and sine terms odd, and
        Noll's rule makes the even-j member of a pair the cosine; ``m = 0``
        modes are even. Each mode also repeats with period ``2 pi / |m|``,
        which ties it to the azimuthal order that ``noll_to_nm`` reports.
        """
        from physicaloptix.elements.modes import noll_to_nm

        r, t = self.RHO, self.THETA
        for j in range(1, 37):
            _, m = noll_to_nm(j)
            even = noll_zernike(j, r, t) + noll_zernike(j, r, -t)
            odd = noll_zernike(j, r, t) - noll_zernike(j, r, -t)
            is_cosine = m == 0 or j % 2 == 0
            wrong_half = odd if is_cosine else even
            np.testing.assert_allclose(
                wrong_half, 0.0, rtol=0, atol=self.TOL, err_msg=f"Noll j={j}"
            )
            if m != 0:
                shifted = noll_zernike(j, r, t + 2.0 * np.pi / abs(m))
                np.testing.assert_allclose(
                    shifted,
                    noll_zernike(j, r, t),
                    rtol=0,
                    atol=self.TOL * 10,
                    err_msg=f"Noll j={j}",
                )

    def test_invalid_index_raises(self):
        with pytest.raises(ValueError, match="Noll index"):
            noll_zernike(0, 0.5, 0.0)
