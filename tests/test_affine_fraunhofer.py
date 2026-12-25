"""``AffineFraunhofer`` and ``PolychromaticPath.node_fractions``.

Truth source: a direct Fourier sum, in float64 NumPy, over every sample of a
16 by 16 pupil at the exact sky angles of the grid,

    E(n) = (dxi^2 / lod) sum_pq f(xi_pq) exp(-2 pi i theta(n) . xi_pq / lod),
    theta(n) = B (n - c) - d,

with ``xi`` the sky pupil coordinates (the clocked samples rotated by the
basis rotation, built here from the explicit rotation the test used to make
``B``). It shares no code with the evaluator. The tolerance basis is
floating-point: the evaluator rounds through two products of 16 terms and a
phase, the sum through 256 terms, and ``ulps(4 * npup**2, peak)`` bounds both
with margin. Each acceptance test also records its failing mutants: the same
comparison on a deliberately broken evaluator input must miss by more than
ten times the tolerance.
"""

import math

import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.conversions import lambda_d_to_arcsec
from hwoutils.testing import ulps
from optixstuff.grids import Frame, PixelGrid
from optixstuff.spectral import Band, SpectralRow

from physicaloptix.core import ChromaticTable, Field, PlaneKind
from physicaloptix.core.grid import grid_axis
from physicaloptix.elements import (
    CoordinateInversion,
    ModeBasis,
    PhaseScreen,
    SampledOptic,
    SampledPhaseScreen,
)
from physicaloptix.path import OpticalPath, Stage
from physicaloptix.polychromatic import PolychromaticPath
from physicaloptix.sources import PointSource
from physicaloptix.transforms import AffineFraunhofer, Fraunhofer

NP = 16
WAVELENGTH_NM = 2000.0
DIAMETER_M = 6.5
LOD = lambda_d_to_arcsec(1.0, WAVELENGTH_NM, DIAMETER_M)
SHAPE = (18, 22)
CENTRE = (9.3, 7.6)  # (column, row), fractional
DISPLACEMENT = (0.021, -0.013)  # arcsec (x, y), signed on both axes
TOL_OPS = 4 * NP**2


def _rot(angle):
    return np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])


# name -> (rotation, upper-triangular scales): unequal scales and shear; the SIAF-like
# map is 0.063 arcsec per pixel with 0.13 degrees of rotation; the reflected map has
# a negative determinant.
TRIANGLES = {
    "sheared": np.array([[0.034, 0.006], [0.0, 0.029]]),
    "siaf_like": np.array([[0.0630, 0.0003], [0.0, 0.0629]]),
    "reflected": np.array([[0.034, 0.006], [0.0, -0.029]]),
}
ROTATIONS = {"sheared": 0.35, "siaf_like": np.radians(0.13), "reflected": -0.2}
ROLLS = (0.0, 0.9)  # radians added to the basis rotation: the two exposures' rolls


def _basis(name, roll=0.0):
    return _rot(ROTATIONS[name] + roll) @ TRIANGLES[name]


def _grid_out(basis, shape=SHAPE, centre=CENTRE):
    return PixelGrid(
        shape,
        centre[0],
        centre[1],
        tuple(tuple(map(float, row)) for row in basis),
        "arcsec",
    )


def _field_fn(xi_x, xi_y):
    """An asymmetric complex pupil field with no symmetry to hide a swap."""
    amp = np.exp(-(((xi_x - 0.05) ** 2 + 2 * (xi_y + 0.08) ** 2) / (2 * 0.2**2)))
    phase = 2 * np.pi * (0.3 * xi_x**2 - 0.7 * xi_x * xi_y + 0.4 * xi_y)
    return amp * np.exp(1j * phase)


def _clocked_samples(clock):
    """Pupil samples on the clocked frame and their sky coordinates."""
    axis = np.asarray(grid_axis(PixelGrid.pupil(NP)))
    cx, cy = np.meshgrid(axis, axis)
    sky = _rot(clock) @ np.stack([cx.ravel(), cy.ravel()])
    values = _field_fn(sky[0], sky[1]).reshape(NP, NP)
    return values, sky


def _direct_sum(values, sky, grid, displacement, wavelength_nm=WAVELENGTH_NM):
    lod = lambda_d_to_arcsec(1.0, wavelength_nm, DIAMETER_M)
    ny, nx = grid.shape
    col, row = np.meshgrid(np.arange(nx) - grid.center_x, np.arange(ny) - grid.center_y)
    basis = np.asarray(grid.basis)
    theta_x = basis[0, 0] * col + basis[0, 1] * row - displacement[0]
    theta_y = basis[1, 0] * col + basis[1, 1] * row - displacement[1]
    phase = (
        -2j * np.pi * (theta_x[..., None] * sky[0] + theta_y[..., None] * sky[1]) / lod
    )
    return (1.0 / NP**2 / lod) * np.sum(values.ravel() * np.exp(phase), axis=-1)


def _evaluate(values, grid, displacement, wavelength_nm=WAVELENGTH_NM):
    pupil = PixelGrid.pupil(NP)
    op = AffineFraunhofer(
        pupil, grid, DIAMETER_M, jnp.asarray(displacement)
    ).at_wavelength(wavelength_nm)
    field = Field(jnp.asarray(values), pupil, PlaneKind.PUPIL)
    return op, np.asarray(op(field).data)


def _tol_cells(expected, area):
    """Energy-per-cell tolerance: twice the amplitude roundoff times the amplitude."""
    amplitude = np.sqrt(np.max(expected) / area)
    return 2 * float(ulps(TOL_OPS, amplitude)) * amplitude * area


def _error(out, expected):
    return float(np.max(np.abs(out - expected)))


def _tol(expected):
    return float(ulps(TOL_OPS, np.max(np.abs(expected))))


@vv.case("affine-direct-sum", "code-verification", basis="floating-point")
@pytest.mark.parametrize("roll", ROLLS, ids=["roll0", "roll1"])
@pytest.mark.parametrize("name", list(TRIANGLES))
def test_signed_two_axis_displacement_matches_direct_sum(name, roll, record_property):
    """Fails if the evaluator disagrees with a direct Fourier sum at the sky angles
    ``B (n - c) - d`` of a sheared, rotated (or reflected) off-centre grid with a
    signed two-axis displacement at two rolls, or if the clock it reports is not
    the rotation that built ``B``."""
    basis = _basis(name, roll)
    grid = _grid_out(basis)
    clock = ROTATIONS[name] + roll
    values, sky = _clocked_samples(clock)
    op, out = _evaluate(values, grid, DISPLACEMENT)
    expected = _direct_sum(values, sky, grid, DISPLACEMENT)
    # A reflected basis moves its sign into the triangle: the clock is still proper.
    np.testing.assert_allclose(op.clock_rad, clock, atol=1e-12)
    error, tol = _error(out, expected), _tol(expected)
    record_property("error", error)
    assert error < tol


@vv.case("affine-direct-sum", "code-verification", basis="floating-point")
@pytest.mark.parametrize("name", [*TRIANGLES, "lower"])
def test_the_pupil_can_follow_the_second_pixel_axis(name):
    """Fails if a pupil turned like the rows of slanted pixels is imaged elsewhere.

    ``clock`` asks for the angle of the second pixel axis from +y, which is
    ``atan2(-B01, B11)``. The sum is then that over pupil samples turned by it.
    """
    lower = np.array([[0.062016, 0.0], [-0.000303, 0.062832]])
    basis = _rot(0.3) @ lower if name == "lower" else _basis(name)
    grid, pupil = _grid_out(basis), PixelGrid.pupil(NP)
    clock = math.atan2(-basis[0, 1], basis[1, 1])
    if np.linalg.det(basis) < 0:
        clock = math.atan2(basis[0, 1], -basis[1, 1])
    values, sky = _clocked_samples(clock)
    op = AffineFraunhofer(
        pupil, grid, DIAMETER_M, jnp.asarray(DISPLACEMENT), clock=clock
    ).at_wavelength(WAVELENGTH_NM)
    out = np.asarray(op(Field(jnp.asarray(values), pupil, PlaneKind.PUPIL)).data)
    expected = _direct_sum(values, sky, grid, DISPLACEMENT)
    np.testing.assert_allclose(op.clock_rad, clock, atol=1e-12)
    assert _error(out, expected) < _tol(expected)
    # The first axis, which is the default, has another angle on these pixels.
    usual = AffineFraunhofer(pupil, grid, DIAMETER_M).clock_rad
    assert abs(usual - clock) > 1e-3


MUTANTS = ("swapped_displacement_axes", "swapped_pupil_axes", "registration_sign")


@vv.case("affine-direct-sum", "code-verification", basis="floating-point")
@pytest.mark.parametrize("mutant", (*MUTANTS, "no_area_normalization"))
def test_failing_mutants_miss_the_direct_sum(mutant, record_property):
    """Fails if a broken evaluator still reproduces the direct sum: swapped
    displacement axes, swapped pupil axes, the registration added instead of
    subtracted, or the area normalization omitted."""
    basis = _basis("sheared", ROLLS[1])
    grid = _grid_out(basis)
    values, sky = _clocked_samples(ROTATIONS["sheared"] + ROLLS[1])
    expected = _direct_sum(values, sky, grid, DISPLACEMENT)
    displacement, field_values = DISPLACEMENT, values
    if mutant == "swapped_displacement_axes":
        displacement = DISPLACEMENT[::-1]
    elif mutant == "swapped_pupil_axes":
        field_values = values.T
    elif mutant == "registration_sign":
        displacement = tuple(-v for v in DISPLACEMENT)
    _, out = _evaluate(field_values, grid, displacement)
    if mutant == "no_area_normalization":
        out = out * LOD  # the 1 / lod of the cell-area normalization dropped
    error = _error(out, expected)
    record_property("mutant_error", error)
    assert error > 10 * _tol(expected)


@vv.case("affine-direct-sum", "code-verification", basis="floating-point")
def test_registration_alone_shifts_the_image_toward_higher_indices():
    """Fails if a positive registration does not move the image toward higher
    column and row (it moves it by ``d`` on the sky): the image at displacement
    ``d`` equals the undisplaced image evaluated at ``theta - d``, and its peak
    lies at higher indices than the undisplaced peak on both axes."""
    basis = _basis("sheared")
    grid = _grid_out(basis, shape=(40, 40), centre=(20.0, 20.0))
    values, sky = _clocked_samples(ROTATIONS["sheared"])
    values = np.exp(-((sky[0] ** 2 + sky[1] ** 2) / (2 * 0.1**2))).reshape(NP, NP)
    shift = tuple(basis @ np.array([3.0, 2.0]))  # three columns and two rows
    _, plain = _evaluate(values, grid, (0.0, 0.0))
    _, moved = _evaluate(values, grid, shift)
    expected = _direct_sum(values, sky, grid, shift)
    np.testing.assert_allclose(moved, expected, rtol=0, atol=_tol(expected))
    peak = lambda a: np.unravel_index(np.argmax(np.abs(a)), a.shape)  # noqa: E731
    (r0, c0), (r1, c1) = peak(plain), peak(moved)
    assert (c1 - c0, r1 - r0) == (3, 2)


def _mask_chain(source_arcsec):
    """Pupil to a Lyot-plane field through a hard focal occulter, one source."""
    pupil = PixelGrid.pupil(NP)
    nfoc = 32
    focal = PixelGrid.focal(
        nfoc, 0.5, Frame(WAVELENGTH_NM, DIAMETER_M, "circumscribed")
    )
    axis = np.asarray(grid_axis(focal))
    xx, yy = np.meshgrid(axis, axis)
    occulter = jnp.asarray((xx**2 + yy**2 > 4.0**2).astype(float))  # 4 samples radius
    path = OpticalPath(
        (
            Stage(
                "to_focal",
                Fraunhofer(
                    pupil,
                    focal,
                    on_undersampled="record",
                ),
            ),
            Stage(
                "mask",
                SampledOptic(
                    occulter,
                    focal,
                    PlaneKind.FOCAL,
                ),
            ),
            Stage(
                "to_lyot",
                Fraunhofer(
                    focal,
                    pupil,
                    plane_in=PlaneKind.FOCAL,
                    plane_out=PlaneKind.PUPIL,
                    on_undersampled="record",
                ),
            ),
        )
    )
    axis_p = np.asarray(grid_axis(pupil))
    px, py = np.meshgrid(axis_p, axis_p)
    entrance = Field(jnp.asarray(_field_fn(px, py)), pupil, PlaneKind.PUPIL)
    source = PointSource(jnp.asarray(source_arcsec))
    tilted = source.entrance_field(entrance, WAVELENGTH_NM, DIAMETER_M)
    lyot, _ = path.propagate(tilted)
    return pupil, lyot


@vv.case("affine-direct-sum", "code-verification", basis="floating-point")
def test_registration_moves_the_mask_shadow_and_pointing_does_not(record_property):
    """Fails if registration acts anywhere but on the final evaluation. Behind
    a fixed focal occulter, an on-axis source displaced by registration ``d`` is
    the undisplaced image moved rigidly (dark core included), equal to the
    direct sum of the same Lyot-plane field at ``theta - d``; the same displacement
    as a source pointing change gives a different image, because the mask stays
    where it is."""
    grid = _grid_out(_basis("sheared"))
    shift = (0.9 * LOD, -0.6 * LOD)
    pupil, lyot_axis = _mask_chain((0.0, 0.0))
    op = AffineFraunhofer(pupil, grid, DIAMETER_M, jnp.asarray(shift)).at_wavelength(
        WAVELENGTH_NM
    )
    registered = np.asarray(op(lyot_axis).data)
    axis = np.asarray(grid_axis(pupil))
    cx, cy = np.meshgrid(axis, axis)
    sky = np.stack([cx.ravel(), cy.ravel()])
    # the clock of this basis is nonzero: compare on the clocked frame it declares
    clock = op.clock_rad
    assert abs(clock) > 0.1
    clocked_sky = _rot(clock) @ sky
    expected = _direct_sum(np.asarray(lyot_axis.data), clocked_sky, grid, shift)
    np.testing.assert_allclose(registered, expected, rtol=0, atol=_tol(expected))
    # the same displacement as pointing: the source is tilted in front of the mask
    _, lyot_moved = _mask_chain(shift)
    still = AffineFraunhofer(pupil, grid, DIAMETER_M).at_wavelength(WAVELENGTH_NM)
    pointed = np.asarray(still(lyot_moved).data)
    gap = np.linalg.norm(pointed - registered) / np.linalg.norm(registered)
    record_property("pointing_vs_registration_gap", float(gap))
    assert gap > 0.1


REFLECT_Y = (
    (1.0, 0.0),
    (0.0, -1.0),
)  # detector to entrance offsets
IDENTITY = ((1.0, 0.0), (0.0, 1.0))


def _node_path(entrance_map, with_reflection, amplitude=1.0, scale=0.4, basis=None):
    pupil = PixelGrid.pupil(NP)
    stages = []
    if with_reflection:
        stages.append(Stage("relay", CoordinateInversion(pupil, axis="y")))
    stages.append(
        Stage(
            "detector",
            AffineFraunhofer(
                pupil,
                _grid_out(TRIANGLES["siaf_like"] * scale if basis is None else basis),
                DIAMETER_M,
            ),
        )
    )
    axis = np.asarray(grid_axis(pupil))
    px, py = np.meshgrid(axis, axis)
    entrance = Field(jnp.asarray(amplitude * _field_fn(px, py)), pupil, PlaneKind.PUPIL)
    return PolychromaticPath(
        OpticalPath(tuple(stages)),
        entrance,
        SpectralRow(Band(1800, 2200), (1800.0, 2200.0), (200.0, 200.0)),
        DIAMETER_M,
        entrance_from_detector=entrance_map,
    )


def _oracle_fractions(position, wavelength_nm, grid):
    """Reflected-pupil image of a source at ``position`` (arcsec): the fraction of
    the entrance pupil power per cell."""
    axis = np.asarray(grid_axis(PixelGrid.pupil(NP)))
    px, py = np.meshgrid(axis, axis)
    values = _field_fn(px, -py)  # the relay reflects the pupil in y
    sky = np.stack([px.ravel(), py.ravel()])
    shifted = _direct_sum(values, sky, grid, position, wavelength_nm)
    power = np.sum(np.abs(values) ** 2) / NP**2  # entrance power, pupil in diameters
    return np.abs(shifted) ** 2 * grid.pixel_area / power


@vv.case("affine-direct-sum", "code-verification", basis="floating-point")
def test_node_fractions_place_a_companion_through_the_reflection(record_property):
    """Fails if ``node_fractions`` weights or normalizes its images, takes the
    energy anywhere but after the last element, or places a companion wrongly
    behind a y-reflecting relay: with the offset given in the detector frame the path
    applies its own entrance map and the companion image is the reflected-pupil image
    at its detector-frame position at every node, and the mutant, a path whose map is
    the identity in front of the reflecting relay, keeps the separation from the star
    but mirrors the position."""
    companion = np.array([0.045, 0.071])
    star = np.array([0.0, 0.0])
    model = _node_path(REFLECT_Y, True)
    sources = (
        PointSource(
            jnp.asarray(star), flux=7.0, spectral_weights=jnp.asarray([3.0, 5.0])
        ),
        PointSource(jnp.asarray(companion), flux=0.3),
    )
    product = model.node_fractions(sources)
    assert product.data.shape == (2, 2, *SHAPE)
    grid = product.grid
    for k, wavelength_nm in enumerate(model.row.wavelengths_nm):
        for i, position in enumerate((star, companion)):
            expected = _oracle_fractions(position, wavelength_nm, grid)
            np.testing.assert_allclose(
                np.asarray(product.data[i, k]),
                expected,
                rtol=0,
                atol=_tol_cells(expected, grid.pixel_area),
            )
    # a path that forgets the reflection mirrors the companion: separation kept,
    # position wrong
    forgot = PointSource(jnp.asarray(companion))
    wrong = _node_path(IDENTITY, True).node_fractions(forgot).data[0, 0]
    expected = _oracle_fractions(companion, model.row.wavelengths_nm[0], grid)
    mirrored = _oracle_fractions(companion * [1, -1], model.row.wavelengths_nm[0], grid)
    np.testing.assert_allclose(
        np.asarray(wrong),
        mirrored,
        rtol=0,
        atol=_tol_cells(mirrored, grid.pixel_area),
    )
    assert np.hypot(*(companion * [1, -1])) == np.hypot(*companion)
    miss = float(np.max(np.abs(np.asarray(wrong) - expected)))
    record_property("mirrored_miss", miss)
    assert miss > 0.1 * float(np.max(expected))
    # A map that turns, unlike one that mirrors, is not its own inverse.
    turned = _node_path(((0.8, -0.6), (0.6, 0.8)), False).node_fractions(forgot)
    x, y = companion
    there = PointSource(jnp.array([0.8 * x - 0.6 * y, 0.6 * x + 0.8 * y]))
    right = _node_path(IDENTITY, False).node_fractions(there).data
    atol = _tol_cells(np.asarray(right), grid.pixel_area)
    np.testing.assert_allclose(turned.data, right, rtol=0, atol=atol)


@vv.case("affine-direct-sum", "code-verification", basis="exact-algebra")
def test_node_fractions_do_not_depend_on_the_entrance_amplitude():
    """Fails if the fractions are not divided by the entrance power: scaling the
    entrance amplitude by 3 would scale them by 9. The fractions stay below
    the power that reached the cropped detector, so downstream loss remains in
    them."""
    source = PointSource(jnp.asarray([0.02, 0.03]))
    base = _node_path(IDENTITY, False).node_fractions(source)
    scaled = _node_path(IDENTITY, False, amplitude=3.0).node_fractions(source)
    # basis: floating-point, the same as the direct-sum comparisons
    np.testing.assert_allclose(
        np.asarray(scaled.data),
        np.asarray(base.data),
        rtol=0,
        atol=_tol_cells(np.asarray(base.data), base.grid.pixel_area),
    )
    per_node = np.sum(np.asarray(base.data), axis=(0, -2, -1))
    assert np.all((per_node > 0.0) & (per_node < 1.0))


def test_affine_optical_cutoff_per_pixel_axis():
    """The cutoff along each pixel axis is the basis column length over lambda/D;
    the sheared grid here is sampled at or just above Nyquist."""
    pupil = PixelGrid.pupil(NP)
    basis = TRIANGLES["sheared"]
    op = AffineFraunhofer(pupil, _grid_out(basis), DIAMETER_M)
    with pytest.raises(ValueError, match="unbound"):
        op.optical_cutoff_cycles_per_pixel()
    cutoff = op.at_wavelength(WAVELENGTH_NM).optical_cutoff_cycles_per_pixel()
    expect = np.array([np.hypot(0.034, 0.0), np.hypot(0.006, 0.029)]) / LOD
    np.testing.assert_allclose(cutoff, expect, rtol=1e-12)  # tol: float64 algebra


@vv.case("affine-direct-sum", "code-verification", basis="floating-point")
def test_complete_grid_sums_to_the_exit_energy(record_property):
    """Fails if the cell-area normalization is wrong: on a grid that is complete
    for a smooth field, the sum of ``|E|^2 |det B|`` equals the pupil energy."""
    pupil = PixelGrid.pupil(NP)
    axis = np.asarray(grid_axis(pupil))
    px, py = np.meshgrid(axis, axis)
    basis = _rot(0.2) @ (0.4 * LOD * np.array([[1.0, 0.3], [0.0, 0.8]]))
    grid = _grid_out(basis, shape=(40, 40), centre=(19.5, 19.5))
    sky = _rot(0.2) @ np.stack([px.ravel(), py.ravel()])
    clocked = (
        np.exp(-((sky[0] ** 2 + sky[1] ** 2) / (2 * 0.1**2)))
        * np.exp(2j * np.pi * 0.3 * sky[0])
    ).reshape(NP, NP)
    _, out = _evaluate(clocked, grid, (0.0, 0.0))
    energy_out = np.sum(np.abs(out) ** 2) * grid.pixel_area
    energy_in = np.sum(np.abs(clocked) ** 2) / NP**2
    record_property("relative_gap", float(abs(energy_out / energy_in - 1)))
    assert (
        abs(energy_out / energy_in - 1) < 1e-4
    )  # Poisson sampling of |E|^2, basis: spike


NODE_NM = (1800.0, 2200.0)
SOURCES_DET = (np.array([0.045, 0.071]), np.array([-0.032, 0.018]))  # detector frame


def _clocked_oracle(position, total_rotation, grid, wavelength_nm, entrance, tilt):
    """Fraction image of a source at detector offset ``position`` (arcsec) behind a
    y-reflecting relay and an evaluator clocked by ``total_rotation``, by a direct sum
    built from the explicit rotation and reflection: the relay flips the entrance rows,
    the pupil samples lie on the clocked frame, and the source tilt is a phase ramp
    ``exp(2 pi i s . xi / lod)`` on the sky pupil coordinates ``xi = Q xi_clocked``.
    ``tilt`` picks the mutants: ``"sky"`` is the physics, ``"clocked"`` ramps the
    offset on the clocked coordinates unrotated, ``"transposed"`` rotates it by the
    wrong sign."""
    axis = np.asarray(grid_axis(PixelGrid.pupil(NP)))
    cx, cy = np.meshgrid(axis, axis)
    clocked = np.stack([cx.ravel(), cy.ravel()])
    sky = _rot(total_rotation) @ clocked
    lod = lambda_d_to_arcsec(1.0, wavelength_nm, DIAMETER_M)
    if tilt == "sky":
        ramp = position @ sky
    elif tilt == "clocked":
        ramp = position @ clocked
    else:
        ramp = (_rot(total_rotation) @ position) @ clocked
    reflected = entrance[::-1, :]
    values = reflected.ravel() * np.exp(2j * np.pi * ramp / lod)
    image = _direct_sum(values.reshape(NP, NP), sky, grid, REGISTRATION, wavelength_nm)
    power = np.sum(np.abs(entrance) ** 2) / NP**2
    return np.abs(image) ** 2 * grid.pixel_area / power


REGISTRATION = (0.021, -0.013)
SCALES = {"sheared": 0.7, "siaf_like": 0.4}  # sub-Nyquist at the 1800 nm node


@vv.case("affine-direct-sum", "code-verification", basis="floating-point")
@pytest.mark.float64_only(reason="traced focal fields require x64")
def test_unmasked_relay_with_chromatic_surfaces():
    """Fails if a post-stop surface freezes or the shift rotates with the wrong sign.

    Compare the complex field to a direct sum with explicit sky coordinates.
    The two OPDs and node-dependent instrument map are in the exit pupil.
    """
    pupil = PixelGrid.pupil(NP)
    grid = _grid_out(_basis("sheared") * SCALES["sheared"])
    values, sky = _clocked_samples(ROTATIONS["sheared"])
    entrance = Field(jnp.asarray(values), pupil, PlaneKind.PUPIL)
    x, y = np.asarray(pupil.coordinates())
    stop = 0.75 - 0.2 * x
    maps = (400 * x, -320 * y)
    phasors = tuple(
        SampledOptic(jnp.exp(2j * np.pi * opd / nm), pupil, PlaneKind.PUPIL)
        for opd, nm in zip(maps, NODE_NM, strict=True)
    )
    basis = ModeBasis(jnp.asarray([x * y]), jnp.array([850.0]))
    relay = OpticalPath(
        (
            Stage("reflection", CoordinateInversion(pupil)),
            Stage("stop", SampledOptic(stop, pupil, PlaneKind.PUPIL)),
            Stage("instrument", ChromaticTable(phasors, NODE_NM)),
            Stage("offset", SampledPhaseScreen(250 * x**2, pupil)),
            Stage("mirror", PhaseScreen(basis, pupil, wavelength_nm=WAVELENGTH_NM)),
        )
    )
    position = SOURCES_DET[0]

    def one(nm, shift):
        return relay.focal_field(
            entrance,
            position,
            nm,
            grid,
            band=Band(*NODE_NM),
            diameter_m=DIAMETER_M,
            clock_rad=ROTATIONS["sheared"],
            wavefront=None,
            shift_arcsec=shift,
        ).data

    nodes = jnp.array(NODE_NM)
    shift = jnp.array(REGISTRATION)
    mapped = jax.jit(jax.vmap(one, in_axes=(0, None)))(nodes, shift)
    scanned = jax.lax.map(lambda nm: one(nm, shift), nodes)
    for i, nm in enumerate(NODE_NM):
        lod = lambda_d_to_arcsec(1.0, nm, DIAMETER_M)
        tilt = (position @ sky).reshape(pupil.shape) / lod
        phase = tilt + (maps[i] + 250 * x**2 + 850 * x * y) / nm
        exit_pupil = values[::-1] * stop * np.exp(2j * np.pi * phase)
        expected = _direct_sum(exit_pupil, sky, grid, REGISTRATION, nm)
        for actual in (one(nm, shift), mapped[i], scanned[i]):
            np.testing.assert_allclose(actual, expected, atol=_tol(expected), rtol=0)


@vv.case("affine-direct-sum", "code-verification", basis="floating-point")
@pytest.mark.parametrize("roll", ROLLS, ids=["roll0", "roll1"])
@pytest.mark.parametrize("name", ["sheared", "siaf_like"])
def test_sources_and_registration_share_one_clocked_frame(name, roll, record_property):
    """Fails if a source and the registration are placed in different frames on a
    clocked, reflected path: nonzero clock, nonzero registration and offsets given in
    the detector frame together, at two rolls and two wavelengths, against a direct sum
    that rotates by the explicit angle it built the basis from and shares no code with
    ``to_clocked``. The mutants, the source ramp left unrotated (the registration
    alone rotated) and rotated by the wrong sign, each miss by over ten times the
    tolerance."""
    basis = _rot(ROTATIONS[name] + roll) @ (TRIANGLES[name] * SCALES[name])
    total = ROTATIONS[name] + roll
    model = _node_path(REFLECT_Y, True, basis=basis)
    sources = tuple(PointSource(jnp.asarray(s)) for s in SOURCES_DET)
    product = model.node_fractions(sources, registration_arcsec=REGISTRATION)
    entrance = np.asarray(model.entrance.data)
    for i, position in enumerate(SOURCES_DET):
        for k, wavelength_nm in enumerate(model.row.wavelengths_nm):
            truth = _clocked_oracle(
                position, total, product.grid, wavelength_nm, entrance, "sky"
            )
            tol = _tol_cells(truth, product.grid.pixel_area)
            error = float(np.max(np.abs(np.asarray(product.data[i, k]) - truth)))
            record_property("error", error)
            assert error < tol
            if not jax.config.jax_enable_x64 and abs(total) < 0.01:
                # A 0.13 degree clock moves the image by 0.007 pixel, near the float32
                # floor of this tolerance: the mutants are resolved in float64 only.
                continue
            for tilt in ("clocked", "transposed"):
                broken = _clocked_oracle(
                    position, total, product.grid, wavelength_nm, entrance, tilt
                )
                miss = float(np.max(np.abs(np.asarray(product.data[i, k]) - broken)))
                record_property(f"mutant_{tilt}", miss)
                assert miss > 10 * tol


def test_node_fractions_tag_the_band_limit_and_refuse_aliasing():
    """Fails if the node image does not carry the per-axis maximum optical cutoff over
    the nodes (the shortest wavelength dominates) or accepts a grid that is not
    strictly sub-Nyquist at the shortest node."""
    model = _node_path(IDENTITY, False)
    image = model.node_fractions(PointSource(jnp.asarray([0.01, 0.02])))
    op = model.path.stages[-1].op
    expect = np.max(
        [op.at_wavelength(w).optical_cutoff_cycles_per_pixel() for w in NODE_NM], axis=0
    )
    np.testing.assert_allclose(
        image.cutoff_cycles_per_sample, expect, rtol=1e-12
    )  # tol: float64 algebra
    shortest = op.at_wavelength(min(NODE_NM)).optical_cutoff_cycles_per_pixel()
    np.testing.assert_allclose(image.cutoff_cycles_per_sample, shortest, rtol=1e-12)
    assert all(c < 0.5 for c in image.cutoff_cycles_per_sample)
    coarse = _node_path(IDENTITY, False, scale=0.5)  # 0.55 cycles at 1800 nm
    with pytest.raises(ValueError, match="under-sampled"):
        coarse.node_fractions(PointSource(jnp.asarray([0.0, 0.0])))


def test_a_registration_needs_an_affine_evaluator():
    """Fails if a registration is silently dropped by a path that has no evaluator to
    take it."""
    pupil = PixelGrid.pupil(NP)
    axis = np.asarray(grid_axis(pupil))
    px, py = np.meshgrid(axis, axis)
    entrance = Field(jnp.asarray(_field_fn(px, py)), pupil, PlaneKind.PUPIL)
    focal = PixelGrid.focal(NP, 1.0, Frame(2000.0, DIAMETER_M, "circumscribed"))
    model = PolychromaticPath(
        OpticalPath((Stage("to_focal", Fraunhofer(pupil, focal)),)),
        entrance,
        SpectralRow(Band(2000, 2000), (2000.0,), (1.0,)),
        DIAMETER_M,
    )
    with pytest.raises(ValueError, match="AffineFraunhofer"):
        model.node_fractions(PointSource(jnp.zeros(2)), registration_arcsec=(0.1, 0.0))


@pytest.mark.parametrize("n_sources", [33, 64, 200])
def test_the_source_axis_is_mapped_not_unrolled(n_sources):
    """Fails if the trace grows with the number of sources (a Python loop over them):
    the equations inside the mapped bodies of ``node_fractions`` are the same at
    33 sources (one batch and a remainder) and at ``n_sources``, and the images
    equal the one-source result row by row."""
    model = _node_path(IDENTITY, False)
    positions = jnp.asarray(np.linspace(-0.04, 0.04, 2 * n_sources).reshape(-1, 2))

    def run(p):
        return model.node_fractions(tuple(PointSource(row) for row in p), chunk=32).data

    def body_eqns(jaxpr):
        return sum(
            len(e.params["jaxpr"].eqns)
            for e in jaxpr.eqns
            if e.primitive.name == "scan"
        )

    base = jax.make_jaxpr(run)(positions[:33]).jaxpr  # one batch and a remainder
    many = jax.make_jaxpr(run)(positions).jaxpr
    assert body_eqns(base) > 100  # the propagation sits in the mapped bodies
    assert body_eqns(many) == body_eqns(base)
    last = model.node_fractions(PointSource(positions[-1])).data[0]
    np.testing.assert_allclose(
        np.asarray(run(positions)[-1]), np.asarray(last), rtol=0, atol=_tol(last)
    )
