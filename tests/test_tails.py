"""Survival probabilities for Gaussian linear and quadratic forms."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.precision import PrecisionError
from hwoutils.testing import ulps
from jax.test_util import check_grads
from scipy import optimize, special, stats

from physicaloptix.field_factor import FieldFactor, StatisticContraction, contract
from physicaloptix.stats import genchi2_sf
from physicaloptix.tails import saddlepoint_logsf, saddlepoint_sf

wide = pytest.mark.float64_only(reason="saddlepoint tails require float64")
PROBS = np.array([1e-3, 1e-6, 1e-9])
batched_sf = jax.jit(jax.vmap(saddlepoint_sf, (None, 0)))


def diagonal(lam, beta, constant=2.5):
    return StatisticContraction(constant, beta, jnp.diag(jnp.asarray(lam)))


def mixed(n):
    lam = np.linspace(0.85, 1.15, n)
    lam[::4] *= -1
    return lam, np.linspace(-1.5, 1, n)


def mixed_quantiles(lam, beta, probs):
    # These are quantiles of the unshifted sum Q.
    def reference(x):
        return genchi2_sf(x, lam, beta, n_u=8193, u_max_sigmas=256)

    sd = np.sqrt(np.sum(2 * lam**2 + beta**2))
    return np.array(
        [
            optimize.brentq(
                lambda x, p=p: reference(x) - p, lam.sum(), lam.sum() + 30 * sd
            )
            for p in probs
        ]
    )


@wide
def test_gaussian(record_property):
    c = diagonal([0, 0], [0.6, -0.8])
    z = stats.norm.isf([0.9, 0.5, 1e-3, 1e-9, 1e-12])
    logp = jax.vmap(saddlepoint_logsf, (None, 0))(c, c.constant + z)
    expected = special.log_ndtr(-z)
    record_property("max_abs_log_error", float(max(abs(logp - expected))))
    assert jnp.all(abs(logp - expected) <= ulps(12, expected))


@wide
@pytest.mark.parametrize("n", [1, 4, 16, 100])
def test_gamma(n, record_property):
    c = diagonal(np.ones(n), np.zeros(n))
    thresholds = 2 * special.gammainccinv(n / 2, PROBS)
    predicted = batched_sf(c, thresholds + c.constant)
    errors = abs(predicted / special.gammaincc(n / 2, thresholds / 2) - 1)
    record_property("relative_errors", np.asarray(errors).tolist())
    assert max(errors) <= 1 / (6 * n)


@wide
@pytest.mark.parametrize("n", [16, 100])
@pytest.mark.slow(reason="invert a mixed characteristic function at three quantiles")
def test_mixed_inversion(n, record_property):
    lam, beta = mixed(n)
    c = diagonal(lam, beta)
    threshold = mixed_quantiles(lam, beta, PROBS) + c.constant
    ref = genchi2_sf(threshold - c.constant, lam, beta, n_u=16385, u_max_sigmas=384)
    assert np.all(abs(ref / PROBS - 1) < 1e-4)
    predicted = batched_sf(c, threshold)
    errors = abs(predicted / ref - 1)
    record_property("relative_errors", np.asarray(errors).tolist())
    # Require the gamma allowance alone, even with the inversion error.
    assert max(errors) <= 1 / (6 * n)


@wide
def test_shifted_gaussian_against_inversion():
    lam, beta = np.array([0.0]), np.array([1.0])
    c = diagonal(lam, beta, constant=5.0)
    threshold = 6.0
    ref = genchi2_sf(threshold - c.constant, lam, beta, n_u=1025, u_max_sigmas=16)
    assert abs(saddlepoint_sf(c, threshold) - ref) < 1e-12


@wide
@pytest.mark.parametrize("function", [saddlepoint_sf, saddlepoint_logsf])
def test_constant_statistic(function):
    ff = FieldFactor([1, 2j], [[1j], [1]])
    c = contract(ff, jnp.zeros(2))
    with pytest.raises(RuntimeError, match="statistic is constant"):
        jax.jit(function)(c, 0.0).block_until_ready()


@wide
@pytest.mark.slow(reason="ten million four-mode Gaussian realizations")
def test_mixed_monte_carlo(record_property):
    lam, beta = mixed(4)
    (x,) = mixed_quantiles(lam, beta, [1e-3])
    c = diagonal(lam, beta)
    predicted = saddlepoint_sf(c, c.constant + x)
    rng = np.random.default_rng(0)
    hits = 0
    n = 10_000_000
    for _ in range(n // 50_000):
        a = rng.normal(size=(50_000, 4))
        hits += np.count_nonzero(np.sum(a * (lam * a + beta), axis=1) > x)
    p = hits / n
    record_property("hits", hits)
    record_property("saddlepoint_sf", float(predicted))
    assert abs(predicted - p) <= 4 * np.sqrt(p * (1 - p) / n) + p / (6 * 4)


@wide
@pytest.mark.medium(reason="forward and reverse differentiation of complex fields")
def test_field_and_threshold_gradients(record_property):
    rng = np.random.default_rng(0)
    e = jnp.array(rng.normal(size=5) + 1j * rng.normal(size=5))
    f = jnp.array(rng.normal(size=(5, 3)) + 1j * rng.normal(size=(5, 3)))
    weights = jnp.array([-1.0, 0.5, -0.3, 0.8, 0.2])

    @jax.jit
    def logsf(t, e, f):
        return saddlepoint_logsf(contract(FieldFactor(e, f), weights), t)

    # Central differences at step 1e-5 in independent complex directions.
    for i, value in enumerate((jnp.array(6.0), e, f)):

        def vary(v, i=i):
            args = [jnp.array(6.0), e, f]
            args[i] = v
            return logsf(*args)

        direction = jnp.ones_like(value) / jnp.sqrt(value.size)
        analytic = jax.jvp(vary, (value,), (direction,))[1]
        fd = (vary(value + 1e-5 * direction) - vary(value - 1e-5 * direction)) / 2e-5
        record_property(
            ("threshold", "e_nom", "factor")[i], float(abs(analytic / fd - 1))
        )
        check_grads(
            vary, (value,), 1, modes=("fwd", "rev"), eps=1e-5, atol=1e-8, rtol=1e-6
        )


@wide
def test_mean_crossing(record_property):
    lam, beta = mixed(4)
    c = diagonal(lam, beta)
    mean = c.constant + sum(lam)
    sd = np.sqrt(np.sum(2 * lam**2 + beta**2))
    skew = np.sum(8 * lam**3 + 6 * lam * beta**2) / sd**3
    expected = 0.5 - skew / (6 * np.sqrt(2 * np.pi))
    t = mean + np.arange(-10, 11) * sd * 1e-6
    p = batched_sf(c, t)
    record_property("mean_sf", float(p[10]))
    assert abs(p[10] - expected) <= ulps(32, expected)
    assert np.all(np.isfinite(p)) and np.all(np.diff(p) < 0)
    grad = jax.jit(jax.grad(saddlepoint_sf, argnums=1))(c, mean)
    assert abs(grad - (p[11] - p[9]) / (t[11] - t[9])) < 1e-8 / sd


@wide
@pytest.mark.medium(reason="compile scalar and batched tails and compare eager calls")
def test_transforms(record_property):
    lam, beta = mixed(4)
    c = diagonal(lam, beta)
    t = jnp.asarray([-6.0, 1, 15, 45])
    eager = jnp.stack([saddlepoint_logsf(c, x) for x in t])
    jitted = jnp.stack([jax.jit(saddlepoint_logsf)(c, x) for x in t])
    batch = jax.vmap(saddlepoint_logsf, (None, 0))(c, t)
    error = jnp.maximum(abs(jitted - eager), abs(batch - eager))
    record_property("max_log_difference", float(max(error)))
    assert jnp.all(error <= ulps(64, eager))


@pytest.mark.parametrize("function", [saddlepoint_sf, saddlepoint_logsf])
@pytest.mark.parametrize("xp", [np, jnp], ids=["numpy", "jax"])
def test_requires_float64(function, xp):
    narrow = xp.ones(2, dtype=xp.float32)
    c = StatisticContraction(narrow[0], narrow, xp.diag(narrow))
    with pytest.raises(PrecisionError, match="float64"):
        jax.jit(function)(c, 4.0)


@wide
def test_support_and_null_modes():
    c = diagonal([-1, 0], [2.0, 0.0])
    assert saddlepoint_sf(c, c.constant + 1) == 0
    assert saddlepoint_logsf(c, c.constant + 1.5) == -jnp.inf
    reflected = diagonal([1, 0], [-2.0, 0.0], -c.constant)
    assert saddlepoint_sf(reflected, -c.constant - 1) == 1
    for t in [c.constant - 15, c.constant + 0.99]:
        assert abs(saddlepoint_sf(c, t) + saddlepoint_sf(reflected, -t) - 1) <= ulps(
            32, 1.0
        )
    c = diagonal([-1, 0], [2.0, 1.0])
    assert 0 < saddlepoint_sf(c, c.constant + 5) < 1


@wide
def test_below_sf_underflow():
    c = diagonal([1, 1], [0.0, 0.0], 0.0)
    # Two equal modes form an exponential law with log survival -t/2.
    logp = saddlepoint_logsf(c, 2000.0)
    assert abs(jnp.expm1(logp + 1000)) <= 1 / 12


@wide
@pytest.mark.parametrize("eigenvalue", [0.0, 1.0])
def test_gradient_at_repeated_eigenvalues(eigenvalue):
    # Rotating a repeated eigenspace must leave the derivative well defined.
    b = jnp.array([0.4, -0.8])
    m = eigenvalue * jnp.eye(2)
    direction = jnp.array([[0.1, 0.8], [0.8, -0.3]])

    @jax.jit
    def logsf(step):
        return saddlepoint_logsf(
            StatisticContraction(0.0, b, m + step * direction), 2.0
        )

    check_grads(
        logsf,
        (jnp.array(0.0),),
        1,
        modes=("fwd", "rev"),
        eps=1e-5,
        rtol=1e-6,
        atol=1e-8,
    )


@wide
def test_deep_logsf_near_pole():
    # Evaluate the four-mode LR formula at its analytic saddlepoint.
    t = 1e8
    c = diagonal(np.ones(4), np.zeros(4), 0.0)
    w = np.sqrt(t - 4 - 4 * np.log(t / 4))
    u = (t - 4) / np.sqrt(8)
    mills = np.sqrt(np.pi / 2) * special.erfcx(w / np.sqrt(2))
    expected = -(w**2 + np.log(2 * np.pi)) / 2 + np.log((mills - 1 / w) + 1 / u)
    assert abs(saddlepoint_logsf(c, t) - expected) <= ulps(8, expected)


@wide
def test_intensity_units():
    # Changing intensity units rescales every coefficient and the threshold.
    lam, beta = mixed(4)
    c = diagonal(lam, beta, 0.0)
    expected = saddlepoint_logsf(c, 24.0)
    for scale in [1e-120, 1e120]:
        scaled = diagonal(scale * lam, scale * beta, 0.0)
        assert abs(saddlepoint_logsf(scaled, scale * 24.0) - expected) <= ulps(
            32, expected
        )
