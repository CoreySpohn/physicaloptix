"""Moment, covariance and cumulant checks for weighted focal intensities."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.precision import PrecisionError
from hwoutils.testing import ulps
from scipy import stats
from slopes import check_slopes
from test_error_budget_registry import register

from physicaloptix.field_factor import (
    FieldFactor,
    StatisticContraction,
    contract,
    cumulants,
)


@pytest.fixture
def field():
    rng = np.random.default_rng(0)
    e = rng.normal(size=64) + 1j * rng.normal(size=64)
    f = (rng.normal(size=(64, 12)) + 1j * rng.normal(size=(64, 12))) / np.sqrt(12)
    return FieldFactor(e, f), jnp.asarray(rng.uniform(-0.25, 1, 64))


@pytest.mark.float64_only(reason="the law of a statistic requires float64")
def test_field_draws(field, record_property):
    """Fails if the moments or the law are not those of the light that is drawn."""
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
    # Three standard deviations above the mean, where a normal law has half as much.
    threshold = mean + 3 * np.sqrt(var)
    chance = float(jnp.exp(c.law().log_chance_above(threshold)))
    assert chance > 1.5 * stats.norm.sf(3)
    share = register("field draw tail", tails=2, level=1e-4)
    error = np.sqrt(chance * (1 - chance) / n)
    assert (
        abs(np.mean(t > threshold) - chance) < stats.norm.isf(share.tail_level) * error
    )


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


def test_zero_rank_refusal():
    with pytest.raises(ValueError, match="rank zero"):
        FieldFactor(jnp.ones(5), jnp.zeros((5, 0)))
    with pytest.raises(ValueError, match="rank zero"):
        StatisticContraction(1.0, jnp.zeros(0), jnp.zeros((0, 0)))


@pytest.mark.parametrize("kind", ["zero weights", "zero root"])
def test_constant_statistic(kind):
    ff = FieldFactor([2, 1], [[0], [1j]] if kind == "zero weights" else [[0], [0]])
    c = contract(ff, [0, 0] if kind == "zero weights" else [1, 1])
    expected = 0 if kind == "zero weights" else 5
    np.testing.assert_array_equal(cumulants(c), [expected, 0, 0, 0])


@pytest.mark.float64_only(reason="the law of a statistic requires float64")
def test_slopes_of_a_chance_in_the_field():
    """Fails if a chance has a wrong slope in a field or a threshold.

    The weights have both signs, and the last two modes scatter alike.
    """
    rng = np.random.default_rng(0)
    e = jnp.array(rng.normal(size=5) + 1j * rng.normal(size=5))
    f = jnp.array(rng.normal(size=(5, 3)) + 1j * rng.normal(size=(5, 3)))
    f = f.at[:, 2].set(1j * f[:, 1])
    weights = jnp.array([-1.0, 0.5, -0.3, 0.8, 0.2])

    def chance(threshold, e, f):
        return contract(FieldFactor(e, f), weights).law().log_chance_above(threshold)

    check_slopes(chance, (jnp.array(6.0), e, f), eps=1e-5, atol=1e-7, rtol=1e-6)


@pytest.mark.float32_only(reason="float64 passes")
def test_the_law_of_a_statistic_requires_float64():
    """Fails if single precision gives a chance of light of 1e-10."""
    with pytest.raises(PrecisionError, match="float64"):
        StatisticContraction(1.0, jnp.ones(2), jnp.eye(2)).law()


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


@pytest.mark.float64_only(reason="host reference and 1e-10 cumulant comparison")
def test_cgf_derivatives(field, record_property):
    ff, weights = field
    c = contract(ff, weights)
    lam, vectors = np.linalg.eigh(c.quadratic)
    beta = vectors.T @ np.asarray(c.linear)
    expected = np.array(
        [
            c.constant + np.sum(lam),
            np.sum(2 * lam**2 + beta**2),
            np.sum(8 * lam**3 + 6 * lam * beta**2),
            np.sum(48 * lam**4 + 48 * lam**2 * beta**2),
        ]
    )

    def cgf(s):
        d = 1 - 2 * s * lam
        return s * c.constant + jnp.sum(s**2 * beta**2 / d - jnp.log(d)) / 2

    @jax.jit
    def derivatives(s):
        found = [jax.grad(cgf)]
        for _ in range(3):
            found.append(jax.grad(found[-1]))
        return jnp.stack([slope(s) for slope in found])

    found = np.asarray([derivatives(0.0), cumulants(c)])
    error = np.max(np.abs(found / expected - 1))
    record_property("max_relative_error", float(error))
    assert error < 1e-10
