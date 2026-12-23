"""A drawn dark hole: the star of a linearized path, moved by a drawn history."""

import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from optixstuff.delivered_star import star_of
from optixstuff.grids import Frame, PixelGrid
from optixstuff.spectral import Band

from physicaloptix.core import Field, PlaneKind
from physicaloptix.elements import (
    AngularMask,
    BandLimitedRoundMask,
    ModeBasis,
    SampledOptic,
)
from physicaloptix.linearize import linearize
from physicaloptix.live import LiveOptics
from physicaloptix.path import OpticalPath, Stage
from physicaloptix.transforms import Fraunhofer, FullBandFraunhofer

pytestmark = pytest.mark.float64_only(reason="starlight behind a coronagraph")
NM, D, N, MEMORY_S = 550.0, 6.0, 32, 1000.0
FRAME, PUPIL = Frame(NM, D, "circumscribed"), PixelGrid.pupil(N)
SEEN = PixelGrid.focal(40, 0.25, FRAME)
"""Every pixel lies on a sample of the field, four from its edge."""
NAMES = ("focus", *(f"ripple {i}" for i in range(6)))
RMS_NM = jnp.array([0.05, 0.1, 0.1, 0.15, 0.1, 0.05, 0.2])


@pytest.fixture(scope="module")
def hole():
    """A Lyot coronagraph with a figure of 0.3 nm, live and as a process.

    The figure is a part of the entrance field, so the still star leaks, and the drift
    interferes with it.
    """
    x, y = map(np.asarray, PUPIL.coordinates())
    r, rng = np.hypot(x, y), np.random.default_rng(0)

    def wave():
        along, across, start = rng.uniform((2, -5, 0), (5, 5, 6))
        return np.sqrt(2) * np.cos(2 * np.pi * (along * x + across * y) + start)

    maps = np.stack([8 * r**2 - 1, *(wave() for _ in range(6))])
    figure = 0.3 * sum(wave() for _ in range(8)) / np.sqrt(8)
    entrance, stop = (
        jax.nn.sigmoid(200 * (edge - r)) * (r < 0.5) for edge in (0.47, 0.31)
    )
    entrance = Field(
        entrance * jnp.exp(2j * np.pi * figure / NM), PUPIL, PlaneKind.PUPIL
    )
    lens = FullBandFraunhofer(PUPIL, FRAME, 2)
    mask = AngularMask(BandLimitedRoundMask(25.0), lens)
    stages = (
        Stage("mask", mask),
        Stage("stop", SampledOptic(stop, PUPIL, PlaneKind.PUPIL)),
    )
    modes = ModeBasis(jnp.asarray(maps), jnp.zeros(len(maps)), names=NAMES)
    band = Band(NM, NM)
    live = LiveOptics(entrance, OpticalPath(stages), band, D, modes, batch_size=8)
    focus = Fraunhofer(PUPIL, PixelGrid.focal(48, 0.25, FRAME))
    path = OpticalPath((*stages, Stage("focus", focus))).at_wavelength(NM)
    process = linearize(path, entrance, modes, wavelength_nm=NM).to_speckle_process(
        per_mode_rms=RMS_NM, knee_hz=1 / (2 * np.pi * MEMORY_S)
    )
    return live, process, star_of(process.response, live, reach_nm=1.0)


def share_per_pixel(optic, wavefront):
    """Return the share of the star's light in each pixel, and check its marks."""
    grid = SEEN.to_arcsec(NM)
    seen = optic.columns(jnp.zeros(2), jnp.zeros(()), jnp.array([NM]), grid, wavefront)
    return jnp.where(seen.status[0] == 0, seen.data[0], jnp.nan) * grid.pixel_area


@vv.seam("physicaloptix", "optixstuff")
@vv.case("linearization", "code-verification", basis="exact-algebra")
def test_a_drawn_history_moves_the_live_optic_alike(hole):
    """Fails if a name, a unit, a sign, the energy or an axis of the response is wrong.

    The live optic propagates the whole wavefront and knows nothing of the response.
    For 0.3 nm rms in all the line is right to 1 percent of the mean light. An instant
    and a window of time are asked for: a table with 40 samples in a memory.
    """
    live, process, star = hole
    history = process.draw(jax.random.PRNGKey(1), jnp.arange(0.0, 4000.0, 25.0))
    assert history.names == NAMES
    still = share_per_pixel(star, None)
    np.testing.assert_allclose(still, share_per_pixel(live, None), atol=1e-12)
    for window in ((710.0, 710.0), (500.0, 3500.0)):
        wavefront = history.over(*window)
        true, seen = (share_per_pixel(optic, wavefront) for optic in (live, star))
        assert np.abs(seen - true).max() < 0.02 * true.mean()
        assert np.abs(true - still).max() > 2 * still.mean()


@vv.case("speckle-statistics", "code-verification", basis="monte-carlo")
def test_the_moments_are_those_of_the_images(hole):
    """Fails if the images of drawn histories have another mean or variance than stated.

    Images of the star at an instant, in 8000 draws. In each of 1600 pixels the mean and
    the variance are within 5 of the errors that the draws themselves show. Over the
    hole the errors are 1.1 percent of the mean light and 2.5 of the mean variance, and
    3 of them are allowed. Without the interference of the drift with the still light
    the variance would be 31 percent too small.
    """
    _, process, star = hole
    times, keys = jnp.array([0.0, 1.0]), jax.random.split(jax.random.PRNGKey(0), 8000)
    radius = np.hypot(*map(np.asarray, SEEN.coordinates()))
    dark = (radius > 2.0) & (radius < 4.5)

    @jax.jit
    def image(key):
        wavefront = process.draw(key, times, renormalize=False).over(0.0, 0.0)
        return share_per_pixel(star, wavefront)

    images = np.asarray(jax.lax.map(image, keys)) - share_per_pixel(star, None)
    moments = process.moments()
    mean, var = (m[4:-4, 4:-4] for m in (moments.mean_map, moments.var_map))
    n, off = len(keys), images - images.mean(axis=0)
    error = images.std(axis=0) / np.sqrt(n)
    assert np.abs((images.mean(axis=0) - mean) / error).max() < 5
    error = np.std(off**2, axis=0) / np.sqrt(n)
    assert np.abs((images.var(axis=0) - var) / error).max() < 5
    for each, stated, limit in ((images, mean, 0.012), (off**2, var, 0.028)):
        own, stated = each[:, dark].mean(axis=1), stated[dark].mean()
        error = own.std() / np.sqrt(n)
        assert abs(own.mean() - stated) < 3 * error
        assert error < limit * stated
    halo = moments.gamma_pixel_map**2 + jnp.abs(moments.p_pixel_map) ** 2
    halo = halo[4:-4, 4:-4][dark].mean() / process.response.input_energy[0] ** 2
    assert halo < 0.75 * var[dark].mean()
