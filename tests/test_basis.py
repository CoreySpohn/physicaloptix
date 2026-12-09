"""Tests for ModeBasis and the executable differentiation contract."""

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.testing import ulps
from optixstuff.grids import PixelGrid

from physicaloptix.core import Field, PlaneKind
from physicaloptix.diff import diff_spec
from physicaloptix.elements import ModeBasis, tilt_free_basis, tilt_free_colouring


@pytest.fixture
def basis():
    rng = np.random.default_rng(0)
    b = jnp.asarray(rng.standard_normal((3, 16, 16)))
    return ModeBasis(B=b, coeffs=jnp.zeros(3))


class TestModeBasis:
    def test_opd_is_coefficient_weighted_sum(self, basis):
        coeffs = jnp.array([1.0, -2.0, 0.5])
        withc = eqx.tree_at(lambda m: m.coeffs, basis, coeffs)
        expected = jnp.tensordot(coeffs, basis.B, axes=1)
        np.testing.assert_allclose(
            np.asarray(withc.opd()), np.asarray(expected), rtol=1e-14
        )

    def test_n_modes(self, basis):
        assert basis.n_modes == 3

    def test_default_kind_is_opd(self, basis):
        assert basis.kind == "opd"

    def test_mode_shape_must_be_3d(self):
        with pytest.raises(ValueError, match="mode"):
            ModeBasis(B=jnp.zeros((16, 16)), coeffs=jnp.zeros(1))

    def test_coeffs_must_match_mode_count(self):
        with pytest.raises(ValueError, match="coeffs"):
            ModeBasis(B=jnp.zeros((3, 8, 8)), coeffs=jnp.zeros(2))


class TestDiffSpec:
    def test_marks_only_hot_leaves(self, basis):
        grid = PixelGrid.pupil(16)
        field = Field(
            data=jnp.ones((16, 16), dtype=complex),
            grid=grid,
            plane=PlaneKind.PUPIL,
        )
        tree = {"field": field, "basis": basis, "extra": jnp.ones(4)}
        spec = diff_spec(tree)
        assert spec["field"].data is True
        assert spec["basis"].coeffs is True
        assert spec["basis"].B is False
        assert spec["extra"] is False

    def test_grad_flows_only_to_coeffs(self, basis):
        spec = diff_spec(basis)
        params, static = eqx.partition(basis, spec)

        def loss(params):
            b = eqx.combine(params, static)
            return jnp.sum(b.opd() ** 2)

        grads = jax.grad(loss)(params)
        assert grads.coeffs.shape == (3,)
        assert grads.B is None


# Tilt-free bases. The pupil is a 32 by 32 grid in metres with a smooth,
# unequal weight and a central obstruction, split into four tiles standing in
# for segments. The reference projection is an independent weighted
# least-squares fit of {1, x, y}.

N_GRID = 32


def _pupil():
    ax = (np.arange(N_GRID) - (N_GRID - 1) / 2) * 0.3
    x, y = np.meshgrid(ax, ax)
    r = np.hypot(x, y)
    weight = np.where((r < 4.4) & (r > 0.9), 1.0 + 0.5 * np.cos(x) * np.sin(y), 0.0)
    return weight, np.stack([x, y])


def _lstsq_project(maps, weight, xy):
    """Independent reference: weighted least-squares fit of {1, x, y}."""
    a = np.stack([np.ones(N_GRID**2), xy[0].ravel(), xy[1].ravel()], axis=1)
    sw = np.sqrt(weight.ravel())
    flat = np.asarray(maps, dtype=np.float64).reshape(len(maps), -1)
    coef = np.linalg.lstsq(a * sw[:, None], (flat * sw).T, rcond=None)[0]
    return (flat - (a @ coef).T).reshape(maps.shape)


def _tile_ptt(weight, xy):
    """Piston, tip and tilt of each of four tiles, 12 modes."""
    x, y = xy
    modes = []
    for tx in (x < 0, x >= 0):
        for ty in (y < 0, y >= 0):
            tile = (tx & ty).astype(float)
            cx = (tile * x).sum() / tile.sum()
            cy = (tile * y).sum() / tile.sum()
            modes += [tile, tile * (x - cx), tile * (y - cy)]
    return np.stack(modes)


def _bases():
    weight, xy = _pupil()
    x, y = xy
    rng = np.random.default_rng(3)
    random = rng.standard_normal((6, N_GRID, N_GRID))
    with_ptt = np.concatenate([np.stack([np.ones_like(x), x, y]), random])
    return {
        "random": random,
        "contains-ptt": with_ptt,
        "tile-ptt": _tile_ptt(weight, xy),
    }


@pytest.fixture(scope="module")
def pupil():
    return _pupil()


def _overlaps(basis_maps, weight, xy):
    """Cosines between each mode and each of piston, tip and tilt, weighted."""
    a = np.stack([np.ones_like(xy[0]), xy[0], xy[1]])
    b = np.asarray(basis_maps, dtype=np.float64)
    num = np.einsum("myx,jyx,yx->mj", b, a, weight)
    den = np.sqrt(np.einsum("myx,yx->m", b**2, weight))[:, None] * np.sqrt(
        np.einsum("jyx,yx->j", a**2, weight)
    )
    return np.abs(num) / np.maximum(den, np.finfo(np.float64).tiny)


@vv.case("tilt-free-basis", "code-verification", basis="floating-point")
@pytest.mark.parametrize("name", ["random", "contains-ptt", "tile-ptt"])
def test_tilt_free_modes_orthogonal_to_piston_tip_tilt_under_weight(name, pupil):
    """A mode that keeps a piston, tip or tilt component under the weight, or a
    projection under another weight (the unit weight here), fails."""
    weight, xy = pupil
    free = tilt_free_basis(_bases()[name], weight, xy)
    bound = float(ulps(64, 1.0))
    assert _overlaps(free.B, weight, xy).max() <= bound


@vv.case("tilt-free-basis", "code-verification", basis="exact-algebra")
@pytest.mark.parametrize("name", ["random", "contains-ptt", "tile-ptt"])
def test_tilt_free_projection_matches_weighted_least_squares(name, pupil):
    """The retained map space is the weighted least-squares residual of the
    input modes, so the combined span is unchanged apart from removed nulls."""
    weight, xy = pupil
    modes = _bases()[name]
    free = tilt_free_basis(modes, weight, xy)
    ref = _lstsq_project(modes, weight, xy)
    # Coefficients map through ``retained``: retained @ ref is the new stack.
    expect = np.tensordot(np.asarray(free.retained, dtype=np.float64), ref, axes=1)
    scale = np.abs(ref).max()
    eps = float(jnp.finfo(free.B.dtype).eps)
    np.testing.assert_allclose(free.B, expect, atol=64 * eps * scale)


def test_tilt_free_removes_exactly_the_null_directions(pupil):
    weight, xy = pupil
    modes = _bases()
    assert tilt_free_basis(modes["random"], weight, xy).n_removed == 0
    assert tilt_free_basis(modes["contains-ptt"], weight, xy).n_removed == 3
    assert tilt_free_basis(modes["tile-ptt"], weight, xy).n_removed == 3


@vv.case("tilt-free-basis", "code-verification", basis="exact-algebra")
def test_segment_relative_tilts_are_retained(pupil):
    """Twelve tile modes lose three global combinations and keep nine; the
    projected tilt of one tile alone stays in the retained span with a norm of
    the same order as the unprojected mode."""
    weight, xy = pupil
    modes = _tile_ptt(weight, xy)
    free = tilt_free_basis(modes, weight, xy)
    assert free.B.shape[0] == 9
    one_tile_tip = _lstsq_project(modes[1:2], weight, xy)[0]
    flat = np.asarray(free.B, dtype=np.float64).reshape(9, -1)
    fit = np.linalg.lstsq(flat.T, one_tile_tip.ravel(), rcond=None)[0]
    resid = np.linalg.norm(flat.T @ fit - one_tile_tip.ravel())
    assert resid <= 1e-5 * np.linalg.norm(one_tile_tip)
    assert np.linalg.norm(one_tile_tip) >= 0.3 * np.linalg.norm(modes[1])


@vv.case("tilt-free-basis", "code-verification", basis="exact-algebra")
@pytest.mark.parametrize("name", ["random", "contains-ptt", "tile-ptt"])
def test_dense_route_preserves_prior_covariance(name, pupil):
    """The map covariance ``B.T C B`` is the projected input covariance, with
    and without removed null directions. Dropping the prior transform fails
    on the cases with nulls."""
    weight, xy = pupil
    modes = _bases()[name]
    m = modes.shape[0]
    rng = np.random.default_rng(4)
    root = rng.standard_normal((m, m))
    cov = root @ root.T + np.eye(m)
    free = tilt_free_basis(modes, weight, xy, prior_cov=cov)
    ref = _lstsq_project(modes, weight, xy).reshape(m, -1)
    want = ref.T @ cov @ ref
    got = np.asarray(free.B, dtype=np.float64).reshape(free.B.shape[0], -1)
    got = got.T @ np.asarray(free.prior_cov, dtype=np.float64) @ got
    eps = float(jnp.finfo(free.B.dtype).eps)
    np.testing.assert_allclose(got, want, atol=1e3 * eps * np.abs(want).max())


def _fft_colour(shape, dc):
    """A real, linear, translation-invariant colouring with a falling spectrum."""
    ky = np.fft.fftfreq(shape[0])[:, None] * shape[0]
    kx = np.fft.rfftfreq(shape[1])[None, :] * shape[1]
    amp = (1.0 + kx**2 + ky**2) ** -0.5
    amp[0, 0] = dc

    def colour(white):
        spec = jnp.fft.rfft2(white) * jnp.asarray(amp, dtype=white.dtype)
        return jnp.fft.irfft2(spec, s=shape)

    return colour


def _dense_operator(colour, shape):
    eye = jnp.eye(int(np.prod(shape))).reshape(-1, *shape)
    return np.asarray(jax.vmap(colour)(eye), dtype=np.float64).reshape(len(eye), -1).T


@vv.case("tilt-free-basis", "code-verification", basis="exact-algebra")
@pytest.mark.parametrize(("dc", "removed"), [(1.0, 3), (0.0, 2)], ids=["full", "no-dc"])
def test_matrix_free_route_preserves_prior_covariance(dc, removed, pupil):
    """Retained white coordinates keep the unit prior and the map covariance is
    ``P L L^T P^T``. A colouring with no piston response has two null
    directions, not three. Skipping the reflectors fails."""
    weight, xy = pupil
    colour = _fft_colour(weight.shape, dc)
    free = tilt_free_colouring(colour, weight, xy)
    assert free.n_removed == removed
    n = weight.size
    kept = jnp.eye(n - removed, dtype=free.weight.dtype)
    maps = np.asarray(jax.vmap(free)(kept), dtype=np.float64).reshape(n - removed, -1)
    # Orthogonality under the weight, mode by mode.
    assert _overlaps(maps.reshape(-1, *weight.shape), weight, xy).max() <= float(
        ulps(1024, 1.0)
    )
    lmat = _dense_operator(colour, weight.shape)
    proj = _lstsq_project(lmat.T.reshape(n, *weight.shape), weight, xy)
    proj = proj.reshape(n, n).T  # columns: projected response to each white input
    want = proj @ proj.T
    got = maps.T @ maps
    eps = float(jnp.finfo(free.weight.dtype).eps)
    np.testing.assert_allclose(got, want, atol=1e5 * eps * np.abs(want).max())


@pytest.mark.parametrize("build", ["dense", "matrix-free"])
def test_weight_stamp_refuses_another_pupil(build, pupil):
    weight, xy = pupil
    if build == "dense":
        free = tilt_free_basis(_bases()["random"], weight, xy)
    else:
        free = tilt_free_colouring(_fft_colour(weight.shape, 1.0), weight, xy)
    free.check_weight(weight)
    with pytest.raises(ValueError, match="different weight"):
        free.check_weight(weight * 1.01)


def test_tilt_free_refuses_bad_inputs(pupil):
    weight, xy = pupil
    modes = _bases()["random"]
    with pytest.raises(ValueError, match="xy_m"):
        tilt_free_basis(modes, weight, xy[:1])
    with pytest.raises(ValueError, match="does not match the weight"):
        tilt_free_basis(modes[:, :16], weight, xy)
    line = np.zeros_like(weight)
    line[16, :] = 1.0
    with pytest.raises(ValueError, match="piston, tip and tilt"):
        tilt_free_basis(modes, line, xy)
    with pytest.raises(ValueError, match="prior_cov"):
        tilt_free_basis(modes, weight, xy, prior_cov=np.eye(2))
