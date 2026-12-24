"""Survival probabilities for Gaussian linear and quadratic forms."""

from decimal import Decimal, localcontext

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.precision import PrecisionError
from hwoutils.testing import ulps
from jax.test_util import check_grads
from scipy import optimize, special, stats
from test_error_budget_registry import register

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


# Measured |relative error| of saddlepoint_sf against an exact reference at the
# survival probabilities in PROBS. A case passes while its error stays within
# TABLE_MARGIN of the stored value. The same table is published in the
# saddlepoint_sf docstring.
TABLE_MARGIN = 1.01
MEASURED = {
    "gamma-1": [3.380e-2, 5.924e-2, 7.329e-2],
    "gamma-2": [1.532e-2, 2.573e-2, 3.208e-2],
    "gamma-4": [5.870e-3, 9.922e-3, 1.264e-2],
    "gamma-16": [6.663e-4, 1.172e-3, 1.568e-3],
    "gamma-100": [3.138e-5, 5.513e-5, 7.569e-5],
    "pairs-2": [1.532e-2, 2.573e-2, 3.208e-2],
    "pairs-4": [1.539e-2, 2.580e-2, 3.213e-2],
    "pairs-8": [9.342e-3, 2.470e-2, 3.187e-2],
}
# Mixed-sign spectrum from mixed(n) with a linear part, against a numerical
# inversion of the characteristic function: stored error and the inversion's
# own relative error at each probability. Only 1e-3 and 1e-6 are used at n = 4,
# where the inversion is not converged at 1e-9.
MIXED = {
    4: ([8.692e-3, 2.717e-2], [1e-5, 3e-3]),
    16: ([1.177e-3, 1.244e-3, 1.874e-3], [1e-6] * 3),
    100: ([6.713e-4, 4.819e-4, 3.361e-4], [1e-6] * 3),
}


def hypoexponential_sf(t, eigenvalues):
    """Survival function of sum(lam_i * chi2_2) for distinct lam_i, in 120 digits."""
    with localcontext() as ctx:
        ctx.prec = 120
        lam = [Decimal(float(x)) for x in eigenvalues]
        total = Decimal(0)
        for i, li in enumerate(lam):
            weight = Decimal(1)
            for j, lj in enumerate(lam):
                if j != i:
                    weight *= li / (li - lj)
            total += weight * (-Decimal(float(t)) / (2 * li)).exp()
        return total


def hypoexponential_isf(p, eigenvalues):
    lo, hi = 0.0, 4 * max(eigenvalues) * (len(eigenvalues) + np.log(1 / p))
    for _ in range(200):
        mid = (lo + hi) / 2
        if hypoexponential_sf(mid, eigenvalues) > Decimal(p):
            lo = mid
        else:
            hi = mid
    return hi


def exact_case(name):
    """Return the spectrum, thresholds and exact survival probabilities."""
    kind, count = name.split("-")
    count = int(count)
    if kind == "gamma":
        lam = np.ones(count)
        t = 2 * special.gammainccinv(count / 2, PROBS)
        return lam, t, special.gammaincc(count / 2, t / 2)
    unique = np.geomspace(1, 100, count)
    t = np.array([hypoexponential_isf(p, unique) for p in PROBS])
    return (
        np.repeat(unique, 2),
        t,
        np.array([float(hypoexponential_sf(x, unique)) for x in t]),
    )


def gamma4_logsf_reference(t):
    """Lugannani-Rice log survival for four unit modes, in 80 digits.

    The saddlepoint is analytic: x = 2 s = 1 - 4 / t. The normal tail comes from
    its Taylor series for w <= 3 and from the continued fraction beyond.
    """
    with localcontext() as ctx:
        ctx.prec = 80
        n, t = Decimal(4), Decimal(float(t))
        x = 1 - n / t
        w = (n * (x / (1 - x) + (1 - x).ln())).sqrt() * (1 if x > 0 else -1)
        u = x / 2 * t * (2 / n).sqrt()
        pi = Decimal("3.14159265358979323846264338327950288419716939937510582097")
        root = (2 * pi).sqrt()
        density = (-(w * w) / 2).exp() / root
        if abs(w) <= 3:
            term, series, fact = w, Decimal(0), Decimal(1)
            for k in range(80):
                series += (-1) ** k * term / (Decimal(2) ** k * fact * (2 * k + 1))
                term *= w * w
                fact *= k + 1
            tail = Decimal(1) / 2 - series / root
            return float((tail + density * (1 / u - 1 / w)).ln())
        ratio = Decimal(0)
        for k in range(400, 0, -1):
            ratio = k / (w + ratio)
        mills = 1 / (w + ratio)
        return float((density * (mills - 1 / w + 1 / u)).ln())


@wide
def test_gaussian(record_property):
    c = diagonal([0, 0], [0.6, -0.8])
    z = stats.norm.isf([0.9, 0.5, 1e-3, 1e-9, 1e-12])
    logp = jax.vmap(saddlepoint_logsf, (None, 0))(c, c.constant + z)
    expected = special.log_ndtr(-z)
    record_property("max_abs_log_error", float(max(abs(logp - expected))))
    assert jnp.all(abs(logp - expected) <= ulps(12, expected))


@wide
@pytest.mark.parametrize("case", list(MEASURED))
def test_exact_reference(case, record_property):
    lam, t, exact = exact_case(case)
    np.testing.assert_allclose(exact / PROBS, 1, rtol=1e-12)
    c = diagonal(lam, np.zeros(lam.size), 0.0)
    errors = abs(batched_sf(c, t) / exact - 1)
    record_property("relative_errors", np.asarray(errors).tolist())
    assert np.all(errors <= TABLE_MARGIN * np.array(MEASURED[case]))
    if case == "gamma-1":
        # The one-mode error at 1e-3 identifies the formula (3 to 4 percent).
        assert 0.03 < errors[0] < 0.04


@wide
@pytest.mark.parametrize("n", [4, 16, 100])
def test_mixed_inversion(n, record_property):
    stored, inversion = MIXED[n]
    probs = PROBS[: len(stored)]
    lam, beta = mixed(n)
    c = diagonal(lam, beta)
    threshold = mixed_quantiles(lam, beta, probs) + c.constant
    ref = genchi2_sf(threshold - c.constant, lam, beta, n_u=16385, u_max_sigmas=384)
    assert np.all(abs(ref / probs - 1) <= inversion)
    errors = abs(batched_sf(c, threshold) / ref - 1)
    record_property("relative_errors", errors.tolist())
    assert np.all(errors <= TABLE_MARGIN * np.array(stored) + inversion)


@wide
def test_shifted_gaussian_against_inversion():
    lam, beta = np.array([0.0]), np.array([1.0])
    c = diagonal(lam, beta, constant=5.0)
    threshold = 6.0
    ref = genchi2_sf(threshold - c.constant, lam, beta, n_u=1025, u_max_sigmas=16)
    assert abs(saddlepoint_sf(c, threshold) - ref) < 1e-12


@wide
@pytest.mark.parametrize("kind", ["zero weights", "zero root"])
def test_constant_statistic_is_the_step(kind):
    ff = FieldFactor([1, 2j], [[1j], [1]] if kind == "zero weights" else [[0], [0]])
    c = contract(ff, jnp.zeros(2) if kind == "zero weights" else jnp.ones(2))
    level = float(c.constant)
    t = jnp.array([level - 1, level - 1e-9, level, level + 1e-9, level + 1, -jnp.inf])
    t = jnp.concatenate([t, jnp.array([jnp.inf])])
    expected = jnp.array([1, 1, 0, 0, 0, 1, 0.0])
    np.testing.assert_array_equal(jax.vmap(saddlepoint_sf, (None, 0))(c, t), expected)
    logp = jax.jit(jax.vmap(saddlepoint_logsf, (None, 0)))(c, t)
    np.testing.assert_array_equal(logp, jnp.log(expected))


@wide
@pytest.mark.medium(reason="compile a batched tail and its gradient, 5 s cold")
def test_constant_lane_leaves_a_batch_finite():
    lanes = [
        diagonal([1.0, -0.5], [0.3, 1.0], 1.0),
        diagonal([0.0, 0.0], [0.0, 0.0], 1.0),
        diagonal([2.0, 0.5], [0.0, 0.2], 1.0),
    ]
    batch = jax.tree.map(lambda *x: jnp.stack(x), *lanes)
    t = jnp.array([4.0, 0.5, 6.0])
    logp = jax.jit(jax.vmap(saddlepoint_logsf))(batch, t)
    grad = jax.jit(jax.vmap(jax.grad(saddlepoint_logsf, argnums=1)))(batch, t)
    loop = jnp.stack([saddlepoint_logsf(c, x) for c, x in zip(lanes, t, strict=True)])
    slope = jax.jit(jax.grad(saddlepoint_logsf, argnums=1))
    loop_grad = jnp.stack([slope(c, x) for c, x in zip(lanes, t, strict=True)])
    assert logp[1] == 0 and grad[1] == 0
    assert jnp.all(jnp.isfinite(grad))
    ok = jnp.array([0, 2])
    assert jnp.all(abs(logp[ok] - loop[ok]) <= ulps(64, loop[ok]))
    assert jnp.all(abs(grad[ok] - loop_grad[ok]) <= ulps(64, loop_grad[ok]))


@wide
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
    record_property("hits", int(hits))
    record_property("saddlepoint_sf", float(predicted))
    # The stored n = 4 mixed error at 1e-3 plus the inversion error of x.
    allowance = TABLE_MARGIN * MIXED[4][0][0] + MIXED[4][1][0]
    z = stats.norm.isf(
        register("mixed saddlepoint frequency", tails=2, level=1e-4).tail_level
    )
    assert abs(predicted - p) <= z * np.sqrt(p * (1 - p) / n) + 1e-3 * allowance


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
@pytest.mark.medium(reason="compile scalar, batched and differentiated tails")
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
    # vmap of the gradient equals a loop of gradients.
    slope = jax.grad(saddlepoint_logsf, argnums=1)
    # One compiled gradient per point; an eager loop would retrace the solver each call.
    looped = jnp.stack([jax.jit(slope)(c, x) for x in t])
    batched = jax.vmap(slope, (None, 0))(c, t)
    assert jnp.all(abs(batched - looped) <= ulps(64, looped))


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


@wide
@pytest.mark.parametrize("pad", [0.0, 1e-20])
def test_padding_invariance(pad):
    # Appended modes with zero eigenvalue and no linear part change nothing;
    # a eigenvalue far below the scale of M moves the tail by about pad times
    # its derivative in that eigenvalue, below the ulp allowance used here.
    lam, beta = mixed(4)
    base = diagonal(lam, beta)
    padded = diagonal(np.r_[lam, [pad] * 3], np.r_[beta, np.zeros(3)])
    t = jnp.array([-6.0, 1.0, 15.0, 45.0])
    expected = jax.vmap(saddlepoint_logsf, (None, 0))(base, t)
    got = jax.vmap(saddlepoint_logsf, (None, 0))(padded, t)
    assert jnp.all(abs(got - expected) <= ulps(64, expected))


def _near_switch(centers, width):
    return np.concatenate([[c * (1 - width), c * (1 + width)] for c in centers])


@wide
@pytest.mark.parametrize("branch", ["series", "deep"])
def test_branch_switches(branch, record_property):
    # Four unit modes have the analytic saddlepoint x = 2 s = 1 - 4 / t. The
    # series for the deviance terms is used for |x| < 1/16, the asymptotic
    # normal tail for w > 12. Sample both sides of each switch, and points
    # well inside each branch, against the 80-digit Lugannani-Rice value.
    if branch == "series":
        x = np.r_[_near_switch([-1 / 16, 1 / 16], 1e-6), -0.1, 0.1, -1e-3, 1e-3, 0.3]
        t = 4 / (1 - x)
        tol_ulps = 64
    else:

        def deviate(t):
            return np.sqrt(t - 4 - 4 * np.log(t / 4))

        w = [*_near_switch([12.0], 1e-7), 5.0, 8.0, 11.9, 13.0, 30.0]
        t = np.array(
            [
                optimize.brentq(
                    lambda t, w=w: deviate(t) - w, 4.01, 1e5, xtol=1e-14, rtol=1e-15
                )
                for w in w
            ]
        )
        tol_ulps = 64
    c = diagonal(np.ones(4), np.zeros(4), 0.0)
    logsf = jax.jit(jax.vmap(saddlepoint_logsf, (None, 0)))
    slope = jax.jit(jax.vmap(jax.grad(saddlepoint_logsf, argnums=1), (None, 0)))
    expected = np.array([gamma4_logsf_reference(x) for x in t])
    assert np.all(abs(logsf(c, t) - expected) <= ulps(tol_ulps, expected))
    # Central difference of the reference in a relative step of 1e-4: truncation
    # error about 1e-9 relative.
    step = 1e-4 * t
    fd = np.array(
        [
            (gamma4_logsf_reference(x + h) - gamma4_logsf_reference(x - h)) / (2 * h)
            for x, h in zip(t, step, strict=True)
        ]
    )
    error = abs(slope(c, t) / fd - 1)
    record_property("max_derivative_error", float(error.max()))
    assert np.all(error <= 1e-8)
