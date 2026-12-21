"""A traced post-mask image shift on the live path coronagraph reads.

Truth sources: the unshifted read of the same model (identity and
integer-pixel roll), a central finite difference (gradient), a Python loop
(vmap) and a trace counter (compile count). The source offset (``x_lod``) and
the shift are independent: the shift moves the finished image.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from optixstuff.grids import PixelGrid
from test_path_sampling import REFERENCE_NM, _square

N = 24
PITCH_LOD = 0.25


@pytest.fixture(scope="module")
def square():
    """The open square-pupil live model."""
    return _square()


@pytest.fixture(scope="module")
def grid(square):
    """A lambda/D grid at the native pitch, inside the native extent."""
    return PixelGrid.focal(N, PITCH_LOD, square.frame)


def _psf(model, grid, shift, x_lod=1.0):
    result = model.source_psfs(
        REFERENCE_NM, jnp.array([x_lod]), jnp.array([0.0]), grid=grid, **shift
    )
    return result.image.data[0]


def test_none_and_zero_shift_are_the_unshifted_read(square, grid):
    """Fails if the keyword alters the read when None or zero.

    Truth: the call without the keyword; None is the same path (bitwise), a
    zero array reorders one addition, 8 ulp of the peak.
    """
    base = _psf(square, grid, {})
    np.testing.assert_array_equal(_psf(square, grid, {"shift_xy_px": None}), base)
    zero = _psf(square, grid, {"shift_xy_px": jnp.zeros(2)})
    atol = 8 * np.finfo(base.dtype).eps * float(base.max())
    np.testing.assert_allclose(zero, base, rtol=0, atol=atol)
    star = square.stellar_map(REFERENCE_NM, 0.0, grid=grid)
    again = square.stellar_map(REFERENCE_NM, 0.0, grid=grid, shift_xy_px=None)
    np.testing.assert_array_equal(again.data, star.data)


@pytest.mark.float64_only(reason="finite-difference gradient reference")
def test_shift_gradient_matches_central_difference(square, grid):
    """Fails if the derivative with respect to the shift is wrong.

    Truth: central difference of the same scalar, step 1e-3 pixel; the
    truncation error ~h^2 f''' is under 1e-6 relative for a PSF core 4 pixels
    wide; tolerance 1e-5 relative, for the offset source and the star.
    """
    weights = jnp.asarray(np.random.default_rng(5).normal(size=(N, N)))

    def source(shift):
        return jnp.sum(weights * _psf(square, grid, {"shift_xy_px": shift}))

    def star(shift):
        image = square.stellar_map(REFERENCE_NM, 0.0, grid=grid, shift_xy_px=shift)
        return jnp.sum(weights * image.data)

    shift = jnp.array([0.4, -0.3])
    h = 1e-3
    for scalar in (source, star):
        gradient = jax.grad(scalar)(shift)
        for axis in range(2):
            step = jnp.zeros(2).at[axis].set(h)
            fd = (scalar(shift + step) - scalar(shift - step)) / (2 * h)
            np.testing.assert_allclose(gradient[axis], fd, rtol=1e-5)


def test_one_compile_and_vmap_equals_loop(square, grid):
    """Fails if a new shift retraces, or a batch differs from the loop.

    Truth: a trace counter (three shifts, one trace) and the loop, 64 ulp of
    the peak for batched-matmul reordering.
    """
    traces = []

    @eqx.filter_jit
    def render(model, shift):
        traces.append(1)
        return _psf(model, grid, {"shift_xy_px": shift})

    shifts = jnp.array([[0.0, 0.0], [0.3, -0.2], [-1.5, 2.2]])
    loop = jnp.stack([render(square, s) for s in shifts])
    assert len(traces) == 1
    batched = jax.vmap(lambda s: _psf(square, grid, {"shift_xy_px": s}))(shifts)
    atol = 64 * np.finfo(loop.dtype).eps * float(loop.max())
    np.testing.assert_allclose(batched, loop, rtol=0, atol=atol)


def test_whole_pixel_shift_rolls_the_offset_source_toward_plus_x(square, grid):
    """Fails on a wrong sign, wrong unit, or a shift that does not compose.

    The source sits at x_lod = 1, then the image is shifted by two columns
    and minus one row. Truth: np.roll of the unshifted read away from the
    wrapped rows and columns; the detector lies inside the native extent, so
    the whole-pixel shift permutes the interpolation weights exactly and the
    tolerance is round-off: 1e-9 of the peak in float64, 1e-4 in float32.
    Sign anchor: the peak column rises by two.
    """
    base = np.asarray(_psf(square, grid, {}))
    shifted = np.asarray(_psf(square, grid, {"shift_xy_px": jnp.array([2.0, -1.0])}))
    tol = (1e-9 if base.dtype == np.float64 else 1e-4) * base.max()
    rolled = np.roll(base, (-1, 2), axis=(0, 1))
    inner = (slice(0, -1), slice(2, None))
    np.testing.assert_allclose(shifted[inner], rolled[inner], rtol=0, atol=tol)
    peak_col = np.unravel_index(shifted.argmax(), shifted.shape)[1]
    assert peak_col == np.unravel_index(base.argmax(), base.shape)[1] + 2


def test_sky_map_moves_with_the_star_and_a_shift_needs_a_grid(square, grid):
    """Fails if the sky transmission ignores the shift or a grid-less shift passes.

    Truth: np.roll of the unshifted sky map by two columns, interior, 1e-9 of
    its peak in float64 and 1e-4 in float32; the star read with the same shift
    moves identically.
    """
    plain = np.asarray(square.uniform_sky_map(REFERENCE_NM, grid=grid).data)
    moved = square.uniform_sky_map(
        REFERENCE_NM, grid=grid, shift_xy_px=jnp.array([2.0, 0.0])
    )
    tol = (1e-9 if plain.dtype == np.float64 else 1e-4) * plain.max()
    inner = (slice(None), slice(2, None))
    np.testing.assert_allclose(
        np.asarray(moved.data)[inner],
        np.roll(plain, 2, axis=1)[inner],
        rtol=0,
        atol=tol,
    )
    with pytest.raises(ValueError, match="needs a grid"):
        square.stellar_map(REFERENCE_NM, 0.0, shift_xy_px=jnp.zeros(2))
    with pytest.raises(ValueError, match="shape"):
        square.stellar_map(REFERENCE_NM, 0.0, grid=grid, shift_xy_px=jnp.zeros(3))
