"""Moment, covariance and cumulant checks for weighted focal intensities."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.testing import ulps
from scipy import stats
from test_error_budget_registry import register

from physicaloptix.field_factor import (
    FieldFactor,
    StatisticContraction,
    contract,
    contract_incoherent,
    cumulants,
    quadratic_share,
)
from physicaloptix.stats import genchi2_cumulants


@pytest.fixture
def field():
    rng = np.random.default_rng(0)
    e = rng.normal(size=64) + 1j * rng.normal(size=64)
    f = (rng.normal(size=(64, 12)) + 1j * rng.normal(size=(64, 12))) / np.sqrt(12)
    return FieldFactor(e, f), jnp.asarray(rng.uniform(-0.25, 1, 64))


def test_field_draws(field, record_property):
    ff, weights = field
    c = contract(ff, weights)
    mean, var, _, k4 = np.asarray(cumulants(c))
    rng = np.random.default_rng(np.random.SeedSequence(0, spawn_key=(1,)))
    n = 100_000
    samples = []
    for _ in range(n // 1000):
        a = rng.normal(size=(1000, 12))
        intensity = abs(np.asarray(ff.e_nom) + a @ np.asarray(ff.factor).T) ** 2
        samples.append(intensity @ np.asarray(weights))
    t = np.concatenate(samples)
    errors = [
        abs(t.mean() - mean) / np.sqrt(var / n),
        abs(t.var(ddof=1) - var) / np.sqrt(k4 / n + 2 * var**2 / (n - 1)),
    ]
    record_property("standard_errors", [float(e) for e in errors])
    mean_test = register("field draw mean", tails=2, level=1e-4)
    variance_test = register("field draw variance", tails=2, level=1e-4)
    assert errors[0] < stats.norm.isf(mean_test.tail_level)
    assert errors[1] < stats.norm.isf(variance_test.tail_level)


def test_dense_covariance(field, record_property):
    ff, w = field
    e, f = np.asarray(ff.e_nom), np.asarray(ff.factor)
    cov, pseudo = f @ f.conj().T, f @ f.T
    cov_i = abs(cov) ** 2 + abs(pseudo) ** 2
    cov_i += 2 * (e.conj()[:, None] * (cov * e + pseudo * e.conj())).real
    dense = np.asarray(w) @ cov_i @ np.asarray(w)
    variance = cumulants(contract(ff, w), 2)[1]
    record_property("relative_error", float(abs(variance / dense - 1)))
    # Two pixel reductions, two factor contractions and their complex products.
    assert abs(variance - dense) <= ulps(2 * 64 + 4 * 12, variance)


def test_quadratic_share(field, record_property):
    ff, w = field
    assert quadratic_share(contract(FieldFactor(0 * ff.e_nom, ff.factor), w)) == 1

    def odds(scale):
        q = quadratic_share(contract(FieldFactor(ff.e_nom, scale * ff.factor), w))
        return q / (1 - q)

    ratio = odds(1.5) / odds(1)
    record_property("variance_odds_ratio", float(ratio))
    assert abs(ratio - 1.5**2) <= ulps(2 * 64 + 4 * 12, ratio)


def test_zero_rank_refusal():
    with pytest.raises(ValueError, match="rank zero"):
        FieldFactor(jnp.ones(5), jnp.zeros((5, 0)))
    with pytest.raises(ValueError, match="rank zero"):
        StatisticContraction(1.0, jnp.zeros(0), jnp.zeros((0, 0)))


@pytest.mark.parametrize(
    ("m", "b", "expected"),
    [([[1.0]], [1.0], 2 / 3), ([[2.0, 1.0], [1.0, -1.0]], [0.5, -2.0], None)],
)
def test_quadratic_share_from_cumulants(m, b, expected):
    # The quadratic variance is kappa_2 - b.b, so the share follows from the
    # cumulants. With M = [[1]] and b = [1]: variance 2 + 1, share 2 / 3.
    c = StatisticContraction(0.3, jnp.array(b), jnp.array(m))
    kappa_2 = cumulants(c, 2)[1]
    from_cumulants = (kappa_2 - c.linear @ c.linear) / kappa_2
    if expected is not None:
        assert abs(quadratic_share(c) - expected) <= ulps(8, expected)
    assert abs(quadratic_share(c) - from_cumulants) <= ulps(8, from_cumulants)


@pytest.mark.parametrize("kind", ["zero weights", "zero root"])
def test_constant_statistic(kind):
    ff = FieldFactor([2, 1], [[0], [1j]] if kind == "zero weights" else [[0], [0]])
    c = contract(ff, [0, 0] if kind == "zero weights" else [1, 1])
    expected = 0 if kind == "zero weights" else 5
    np.testing.assert_array_equal(cumulants(c), [expected, 0, 0, 0])
    assert jnp.isnan(quadratic_share(c))
    assert jnp.isnan(jax.jit(quadratic_share)(c))


@pytest.mark.parametrize("rotation_rate", [0.0, 0.5])
def test_full_plane_flux_under_refinement(rotation_rate):
    # Rotate two orthonormal Fourier modes on the unit square. The exact
    # field has unit flux at every angle. Its affine tangent has additional
    # flux rotation_rate**2 * a**2, and is exactly conserved at zero rate.
    angle = 0.37
    for n in (4, 8):
        y, x = np.indices((n, n)) / n
        u, v = np.exp(2j * np.pi * x), np.exp(2j * np.pi * y)
        e = np.cos(angle) * u + np.sin(angle) * v
        f = rotation_rate * (-np.sin(angle) * u + np.cos(angle) * v)
        ff = FieldFactor(e.ravel(), f.reshape(-1, 1), pixel_area=1 / n**2)
        c = contract(ff, np.ones(n**2))
        tol = ulps(n**2, c.constant)
        np.testing.assert_allclose(c.constant, 1, rtol=0, atol=tol)
        np.testing.assert_allclose(c.linear, [0], rtol=0, atol=tol)
        np.testing.assert_allclose(c.quadratic, [[rotation_rate**2]], rtol=0, atol=tol)


def test_incoherent_shared_latent():
    fields = (
        FieldFactor([1, 1j], [[0.5j, 1], [1j, 0.5]], input_energy=2, pixel_area=0.25),
        FieldFactor(
            [1j, 2], [[1, 1j], [2, 0.5j]], input_energy=3, pixel_area=[0.5, 0.25]
        ),
    )
    w = np.array([1.0, 0.75])
    combined = contract_incoherent(fields, w)
    first, second = (contract(ff, w) for ff in fields)
    for name in ("constant", "linear", "quadratic"):
        np.testing.assert_array_equal(
            getattr(combined, name), getattr(first, name) + getattr(second, name)
        )

    n = 50_000
    a = np.random.default_rng(42).normal(size=(n, 2))
    samples = np.zeros(n)
    for ff in fields:
        intensity = abs(np.asarray(ff.e_nom) + a @ np.asarray(ff.factor).T) ** 2
        samples += intensity @ (w * np.asarray(ff.pixel_area) / float(ff.input_energy))
    mean, var, _, k4 = np.asarray(cumulants(combined))
    variance_se = np.sqrt(k4 / n + 2 * var**2 / (n - 1))
    mean_test = register("field factor mean", tails=2, level=1e-4)
    variance_test = register("field factor variance", tails=2, level=1e-4)
    z_mean = stats.norm.isf(mean_test.tail_level)
    z_variance = stats.norm.isf(variance_test.tail_level)
    assert abs(samples.mean() - mean) < z_mean * np.sqrt(var / n)
    assert abs(samples.var(ddof=1) - var) < z_variance * variance_se
    independent_variance = cumulants(first, 2)[1] + cumulants(second, 2)[1]
    assert abs(samples.var(ddof=1) - independent_variance) > 10 * variance_se


def test_incoherent_requires_common_mode_space():
    modes = [FieldFactor([1], np.ones((1, r))) for r in (1, 2)]
    with pytest.raises(ValueError, match="mode"):
        contract_incoherent(modes, [1])


@pytest.mark.float64_only(reason="host reference and 1e-10 cumulant comparison")
def test_cgf_derivatives(field, record_property):
    ff, weights = field
    c = contract(ff, weights)
    lam, vectors = np.linalg.eigh(c.quadratic)
    beta = vectors.T @ np.asarray(c.linear)
    expected = np.array(genchi2_cumulants(lam, beta))
    # The reference describes Q. Translation to c + Q changes only its mean.
    expected[0] += c.constant

    def cgf(s):
        d = 1 - 2 * s * lam
        return s * c.constant + jnp.sum(s**2 * beta**2 / d - jnp.log(d)) / 2

    derivatives = []
    for _ in range(4):
        cgf = jax.grad(cgf)
        derivatives.append(cgf(0.0))
    error = np.max(np.abs(np.asarray([derivatives, cumulants(c)]) / expected - 1))
    record_property("max_relative_error", float(error))
    assert error < 1e-10
