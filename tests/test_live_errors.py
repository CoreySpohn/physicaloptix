"""Errors on the pupil of a live optic, and the light that they make behind it."""

from dataclasses import replace

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.conversions import lambda_d_to_arcsec
from optixstuff.grids import PixelGrid
from optixstuff.light import Wavefront
from optixstuff.wavefront_error import fit_contrast

from physicaloptix.elements import CoordinateInversion, ModeBasis
from physicaloptix.path import OpticalPath, Stage
from tests.test_live import LOD, D, _optic

pytestmark = pytest.mark.float64_only(reason="fields of picometers of path")
NODES = np.array([505.0, 550.0])


def _grid(clock=0.0, shape=(5, 5), at=(0.0, 0.0)):
    c, s = 0.4 * LOD * np.cos(clock), 0.4 * LOD * np.sin(clock)
    middle = [(n - 1) / 2 - a / 0.4 for n, a in zip(shape[::-1], at, strict=True)]
    return PixelGrid(shape, *middle, ((c, -s), (s, c)), "arcsec")


@pytest.mark.medium(reason="fields and images of a star and a point")
def test_an_image_is_the_square_of_its_fields():
    """Fails if a field misses a copy, a weight or a wavefront of its image."""
    optic, grid = _optic("lyot"), _grid(at=(2.0, 1.0))
    drift = Wavefront(("focus",), [7.0])
    for at, diameter in ((np.array([2.2, 1.1]) * LOD, None), (np.zeros(2), 0.2 * LOD)):
        fields = optic.fields(at, diameter, NODES, grid, drift)
        image = optic.columns(at, diameter, NODES, grid, drift).data
        square = np.sum(np.abs(fields) ** 2, axis=1)
        np.testing.assert_allclose(square, image, atol=1e-13 * float(image.max()))


@pytest.mark.medium(reason="fields of a clocked optic with and without an error")
@pytest.mark.parametrize("clock", (0.0, 0.3))
def test_a_ripple_of_path_is_two_faint_copies(clock):
    """Fails if a copy stands at the wrong place, wavelength, side or phase.

    A path of ``a * cos(2 pi f u)`` sends light to the places of ``f`` and ``-f``
    cycles, each with the amplitude ``i pi a / wavelength``. The next order is smaller
    by the phase, 1e-4 here.
    """
    optic, grid = _optic("vortex", clock), _grid(clock, at=(2.0, 1.0))
    x, y = optic.entrance.grid.coordinates()
    size_nm, wave = 1e-2, np.array([3.0, 1.0])
    path = size_nm * np.cos(2 * np.pi * (wave[0] * x + wave[1] * y))
    disturbed = optic.with_errors(path, np.zeros(path.shape))
    still = optic.fields(np.zeros(2), None, NODES, grid)
    change = disturbed.fields(np.zeros(2), None, NODES, grid) - still
    c, s = np.cos(clock), np.sin(clock)
    cycles = np.array([c * wave[0] - s * wave[1], s * wave[0] + c * wave[1]])
    copies = 0.0
    for side in (1, -1):
        at = [side * cycles * lambda_d_to_arcsec(1.0, nm, D) for nm in NODES]
        pairs = zip(at, NODES, strict=True)
        copies += np.stack([optic.fields(p, None, [nm], grid)[0] for p, nm in pairs])
    expected = 1j * np.pi * size_nm / NODES[:, None, None, None] * copies
    assert np.abs(change - expected).max() < 1e-3 * np.abs(expected).max()


@pytest.mark.medium(reason="fields with errors of both signs, and their transpose")
@pytest.mark.parametrize("kind", ("vortex", "lyot", "upside down", "uneven"))
def test_the_answer_of_the_pupil_is_the_change_of_the_field(kind):
    """Fails if the transpose loses a phase, a mask, a turn of the grid or a drift.

    One optic turns the pupil over in front of its mask, as NIRCam does. Path and
    amplitude of a sample then still belong to that sample of the entrance. The mirror
    of another has less light on one side, and errors count from their mean over that.

    Rough errors of path and amplitude go through the whole optic with both signs, so
    that what is left is of third order. The star's light turned as a whole is no change
    that a camera sees, so that part of the difference is taken out.
    """
    optic, clock = _optic("vortex" if kind == "vortex" else "lyot", 0.3), 0.3
    if kind == "upside down":
        flip = Stage("flip", CoordinateInversion(optic.entrance.grid, "y"))
        optic = replace(optic, path=OpticalPath((flip, *optic.path.stages)))
    if kind == "uneven":
        x, _ = optic.entrance.grid.coordinates()
        dust = ModeBasis(x[None], jnp.array([0.8]), "amplitude", names=("dust",))
        optic = replace(optic, amplitude_modes=dust)
    grid, drift = _grid(clock, at=(2.0, 1.0)), Wavefront(("focus",), [7.0])
    rows, columns = np.array([0, 1, 2, 4]), np.array([1, 3, 2, 0])
    star = np.array([0.02, -0.01]) * LOD
    rng = np.random.default_rng(0)
    path, amplitude = rng.normal(size=(2, *optic.entrance.grid.shape)) * 1e-4
    path *= NODES[0] / (2 * np.pi)

    def field(size):
        disturbed = optic.with_errors(size * path, size * amplitude)
        return np.asarray(disturbed.fields(star, None, NODES, grid, drift))[
            ..., rows, columns
        ]

    x_m, y_m = optic.pupil_axes_m()
    answer = optic.pupil_response(NODES, grid, rows, columns, drift, offset_arcsec=star)
    turn = 2 * np.pi / NODES[:, None, None, None, None]
    found = np.sum(answer * (amplitude + 1j * turn * path), axis=(-2, -1))
    change, known = (field(1.0) - field(-1.0)) / 2, field(0.0)
    left = np.array(change - found)
    for one, star in zip(left, known, strict=True):  # each wavelength turns by its own
        one -= 1j * (np.vdot(star, one) / np.vdot(star, star)).imag * star
    assert np.abs(left).max() < 1e-5 * np.abs(change).max()
    assert found.shape == (len(NODES), known.shape[1], len(rows))
    np.testing.assert_allclose(np.diff(x_m), D * optic.entrance.grid.step)
    assert len(y_m) == path.shape[0]


@pytest.mark.medium(reason="fields of a star with 200 rough wavefronts")
@pytest.mark.parametrize("masked", (False, True))
def test_a_contrast_gives_back_the_noise_on_the_pupil(masked):
    """Fails if a unit, a peak, a share or the transmission of the mask is lost.

    Every sample of the pupil has a path error of its own. Its spectrum is even, and is
    the variance times the area of a sample. The contrast that the images show, with or
    without the mask, has to lead back to it. The light of the errors is the square of
    the change of the field. The difference of two images also lacks what they take away
    from the star.
    """
    optic, grid = _optic("vortex"), _grid(shape=(7, 7), at=(3.0, 0.0))
    seen, nm = optic if masked else optic.without_mask(), 520.0
    grid_x, grid_y = (np.asarray(part) for part in grid.coordinates())
    size_nm, rng = 0.2, np.random.default_rng(3)
    shape = optic.entrance.grid.shape

    @eqx.filter_jit
    def light(path):
        fields = [
            seen.with_errors(sign * path, jnp.zeros(shape)).fields(
                jnp.zeros(2), None, jnp.array([nm]), grid
            )
            for sign in (1, -1)
        ]
        return jnp.sum(jnp.abs(fields[0] - fields[1]) ** 2, axis=(0, 1)) / 4

    paths = jnp.asarray(rng.normal(size=(200, *shape)) * size_nm)
    light = np.mean([light(path) for path in paths], axis=0)
    clear = optic.without_mask()
    peak = clear.columns(np.zeros(2), None, [nm], _grid(shape=(1, 1))).data.max()
    far = np.hypot(grid_x, grid_y)
    at = np.array([2.0, 3.0, 4.0]) * LOD
    curve = np.array([np.mean(light[np.abs(far - r) < 0.4 * LOD]) for r in at]) / peak
    error, made = fit_contrast(
        curve, optic, nm, 3600.0, at, masked=masked, amplitude_share=0.0
    )
    truth = size_nm**2 * (optic.entrance.grid.step * D) ** 2
    np.testing.assert_allclose(np.mean(error.path_nm2), truth, rtol=0.1)
    np.testing.assert_allclose(made, curve, rtol=0.1)
    assert not np.any(error.amplitude)
    turned = _optic("vortex", 0.3)
    even, _ = fit_contrast(curve[1], turned, nm, 3600.0, at[1], masked=masked)
    np.testing.assert_allclose(even.path_nm2 * 2, truth, rtol=0.1)


def test_errors_of_amplitude_keep_the_light_of_the_star():
    """Fails if an amplitude error adds light instead of moving it.

    The peak of the star is the square of the summed field over the light of the pupil,
    written out here. An even sky keeps all of its light. An error of the amplitude that
    the optic has by itself stays, with all the light that it leaves.
    """
    optic = _optic("open")
    x, _ = optic.entrance.grid.coordinates()
    waves = 0.05 * np.cos(2 * np.pi * 3 * np.asarray(x))
    disturbed = optic.with_errors(np.zeros(x.shape), waves)
    light, grid = np.ones(1), _grid()
    sky = [o.uniform(light, NODES[:1], grid).data for o in (optic, disturbed)]
    np.testing.assert_allclose(sky[1], sky[0], rtol=1e-12)
    stars = [
        o.columns(np.zeros(2), None, NODES[:1], grid).data[0, 2, 2]
        for o in (optic, disturbed)
    ]
    pupil = np.asarray(optic.entrance.data)
    peaks = [np.sum(f) ** 2 / np.sum(f**2) for f in (pupil, pupil * np.exp(waves))]
    np.testing.assert_allclose(stars[1] / stars[0], peaks[1] / peaks[0], rtol=1e-12)
    dust = ModeBasis(x[None] ** 2, jnp.array([2.0]), "amplitude", names=("dust",))
    dusty = replace(optic, amplitude_modes=dust).with_errors(np.zeros(x.shape), waves)
    star = dusty.columns(np.zeros(2), None, NODES[:1], grid).data[0, 2, 2]
    behind = pupil * (1 + 2 * np.asarray(x) ** 2)
    light = np.sum(behind**2) / np.sum(pupil**2)
    field = behind * np.exp(waves)
    seen = light * np.sum(field) ** 2 / np.sum(field**2)
    np.testing.assert_allclose(star / stars[0], seen / peaks[0], rtol=1e-12)


def test_errors_on_top_of_errors_are_their_sum():
    """Fails if a second set of errors takes the place of the first, or is refused.

    Both sets have a share of the same wave of amplitude, which is 3 percent. Fails too
    if each keeps the light of a bare mirror: the image would then be off by 2e-3. A
    mode of the optic has a name like those that errors get.
    """
    optic, grid = _optic("lyot"), _grid(at=(2.0, 1.0))
    x, y = map(np.asarray, optic.entrance.grid.coordinates())
    named = replace(optic.modes, names=("path that nobody names 1", "focus"))
    optic = replace(optic, modes=named)
    some = [np.cos(2 * np.pi * (a * x + b * y)) for a, b in ((3, 1), (-1, 4), (2, 5))]
    one, other = ((2.0 * w, 3e-2 * some[2]) for w in some[:2])
    both = tuple(a + b for a, b in zip(one, other, strict=True))

    def star(disturbed):
        return disturbed.columns(np.zeros(2), None, NODES, grid).data

    twice = star(optic.with_errors(*one).with_errors(*other))
    np.testing.assert_allclose(twice, star(optic.with_errors(*both)), rtol=1e-10)
    assert np.max(np.abs(twice / star(optic.with_errors(*one)) - 1)) > 0.1


def test_contrast_of_duplicate_polarizations():
    """Splitting a field into equal incoherent paths preserves inferred power."""
    one = _optic("vortex")
    pair = replace(one, polarizations=(OpticalPath(()), OpticalPath(())))

    def power(optic):
        return fit_contrast(1e-9, optic, 520.0, 100.0)[0].path_nm2

    np.testing.assert_allclose(power(pair), power(one), rtol=1e-10)


@pytest.mark.parametrize("method", ["fields", "columns"])
def test_limb_outside_band(method):
    """The center is sampled but one side of the disk aliases."""
    optic = _optic("open")
    grid = PixelGrid(
        (1, 1), -119.0, 0.0, ((0.1 * LOD, 0.0), (0.0, 0.1 * LOD)), "arcsec"
    )
    args = jnp.zeros(2), LOD, jnp.array([float(optic.band.low_nm)]), grid
    if method == "columns":
        assert optic.columns(*args).status.item() != 0
    else:
        with pytest.raises(Exception, match="too far"):
            optic.fields(*args)


def test_wrapped_clock():
    """A full turn gives the same orientation and focal field."""
    optic = _optic("open")
    grid = _grid(clock=-np.pi / 2)

    def field(angle):
        return (
            OpticalPath(())
            .focal_field(
                optic.entrance,
                jnp.zeros(2),
                520.0,
                grid,
                band=optic.band,
                diameter_m=D,
                clock_rad=angle,
            )
            .data
        )

    np.testing.assert_allclose(field(-np.pi / 2), field(1.5 * np.pi), atol=1e-12)
