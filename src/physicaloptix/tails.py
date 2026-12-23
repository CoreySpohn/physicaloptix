"""Differentiable Lugannani-Rice tails of real Gaussian quadratic forms.

References: Lugannani and Rice (1980, Adv. Appl. Probab. 12, 475) and
Butler (2007, Saddlepoint Approximations with Applications).
"""

import jax
import jax.numpy as jnp
from hwoutils import linalg
from hwoutils.precision import require_float64
from jax import lax
from jax.scipy.special import log_ndtr
from jaxtyping import Array

from physicaloptix.field_factor import StatisticContraction


def _resolvent(s, m, lam, vectors, b):
    """Apply (I - 2sM)^-1, differentiating the solve even at repeated roots."""

    def solve(_, rhs):
        return vectors @ ((vectors.T @ rhs) / (1 - 2 * s * lam))

    return lax.custom_linear_solve(
        lambda x: x - 2 * s * (m @ x), b, solve, symmetric=True
    )


def _tilted_mean(s, m, lam, vectors, b):
    y = _resolvent(s, m, lam, vectors, b)
    return jnp.sum(lam / (1 - 2 * s * lam)) + s / 2 * (y @ (b + y))


@jax.custom_jvp
def _root(m, lam, vectors, b, level):
    """Bisect K'(s) = threshold on the side of zero containing the root."""
    beta = vectors.T @ b
    delta = level - lam.sum()
    sign = jnp.where(delta >= 0, 1.0, -1.0)
    largest = jnp.max(sign * lam)
    fp = jnp.finfo(lam.dtype)
    pole = 0.5 / jnp.where(largest > 0, largest, 1.0)
    upper = jnp.where(largest > 0, jnp.nextafter(pole, 0.0), fp.max)
    lower = jnp.minimum(fp.tiny, upper)

    def bisect(_, bounds):
        lo, hi = bounds
        # Geometric bisection first spans the floating-point exponent range.
        mid = jnp.where(hi / 4 > lo, jnp.sqrt(lo) * jnp.sqrt(hi), lo + (hi - lo) / 2)
        s = sign * mid
        x = 2 * s * lam
        inv = 1 / (1 - x)
        shift = (s * beta) * (beta * inv) * (1 + inv) / 2
        # Center near the mean, retain the small absolute mean near a support edge.
        residual = jnp.where(
            jnp.max(abs(x)) < 0.5,
            jnp.sum(x * inv * lam + shift) - delta,
            jnp.sum(lam * inv + shift) - level,
        )
        above = sign * residual >= 0
        return jnp.where(above, lo, mid), jnp.where(above, mid, hi)

    # At most 11 geometric steps span the exponents; 53 more resolve a mantissa.
    lo, hi = lax.fori_loop(0, 80, bisect, (lower, upper))
    root = sign * (lo + (hi - lo) / 2)
    return jnp.where(delta == 0, 0.0, root)


@_root.defjvp
def _root_jvp(primals, tangents):
    _, lam, vectors, b, _ = primals
    s = _root(*primals)
    _, mean_dot = jax.jvp(
        lambda *args: _tilted_mean(s, *args), primals[:-1], tangents[:-1]
    )
    inv = 1 / (1 - 2 * s * lam)
    curvature = jnp.sum(2 * (lam * inv) ** 2 + ((vectors.T @ b) * inv) ** 2 * inv)
    return s, (tangents[-1] - mean_dot) / curvature


def _deviance_terms(x):
    """Return h=(x/(1-x)+log(1-x))/x^2 and g=(h-0.5/(1-x)^2)/x."""
    small = abs(x) < 0.0625
    safe = jnp.where(small, 0.5, x)
    inv = 1 / (1 - safe)
    h = (safe * inv + jnp.log1p(-safe)) / safe**2
    g = (h - 0.5 * inv**2) / safe
    # At |x| < 1/16, terms beyond degree 15 contribute less than one ulp.
    k = jnp.arange(15, -1, -1)
    arg = jnp.where(small, x, 0.0)
    h_series = jnp.polyval((k + 1) / (k + 2), arg)
    g_series = jnp.polyval(-(k + 1) * (k + 2) / (2 * (k + 3)), arg)
    return jnp.where(small, h_series, h), jnp.where(small, g_series, g)


def _log_upper(w, u, correction):
    """Log of Phi(-w) + phi(w) * correction."""
    log_normal = log_ndtr(-w)
    log_density = -(w**2 + jnp.log(2 * jnp.pi)) / 2

    def deep():
        # Mills ratio minus 1/w. Keeping 1/u separate avoids cancellation
        # when the leading normal-tail term and -1/w nearly coincide.
        inv_sq = 1 / w**2
        term = -inv_sq / w
        remainder = term
        for k in range(2, 14):
            term *= -(2 * k - 1) * inv_sq
            remainder += term
        return log_density + jnp.log(1 / u + remainder)

    return lax.cond(
        w > 12,
        deep,
        lambda: log_normal + jnp.log1p(correction * jnp.exp(log_density - log_normal)),
    )


def _interior(m, lam, vectors, b, level):
    s = _root(m, lam, vectors, b, level)
    x = 2 * s * lam
    inv = 1 / (1 - x)
    y = _resolvent(s, m, lam, vectors, b)
    z = _resolvent(s, m, lam, vectors, y)
    h, g = _deviance_terms(x)
    # A = w^2/s^2, D = K''(s). Form (A-D)/s directly, including at s=0.
    a = (2 * lam) ** 2 @ h + y @ y
    d = 2 * jnp.sum((lam * inv) ** 2) + y @ z
    difference = (2 * lam) ** 3 @ g - 2 * y @ (m @ z)
    sqrt_a, sqrt_d = jnp.sqrt(a), jnp.sqrt(d)
    correction = difference / (sqrt_a * sqrt_d * (sqrt_a + sqrt_d))
    w, u = s * sqrt_a, s * sqrt_d

    def stationary_deviate():
        # Near a pole a one-ulp root error can move K'(s) appreciably.
        # Evaluate s*t - K(s) at the supplied threshold: its first derivative
        # in s vanishes there, even for a probability below float64 range.
        twice_action = 2 * s * (level - s / 2 * (b @ y)) + jnp.sum(jnp.log1p(-x))
        return jnp.sign(s) * jnp.sqrt(twice_action)

    w = lax.cond((abs(w) > 12) & (jnp.max(x) > 0.5), stationary_deviate, lambda: w)
    return lax.cond(
        w < -1,
        lambda: jnp.log1p(-jnp.exp(_log_upper(-w, -u, -correction))),
        lambda: _log_upper(w, u, correction),
    )


def saddlepoint_logsf(contraction: StatisticContraction, threshold: Array) -> Array:
    """Return log P(T > threshold) in float64, retaining deep-tail precision.

    A fixed-count bracketed solve finds the exponential tilt. Its JVP follows
    by implicit differentiation with derivative K'' at the root. The
    Lugannani-Rice correction uses its analytic continuation at the mean.
    A constant statistic (no linear part and a zero quadratic part) is the
    step: the survival function is one below the constant and zero at or above
    it. The step, the support edge of a semidefinite form and the rank
    decision behind them are not differentiable; the gradient there is zero.

    Args:
        contraction: Coefficients of the statistic.
        threshold: Threshold in the units of the statistic.

    Returns:
        The log survival probability.
    """
    threshold = jnp.asarray(threshold)
    require_float64("saddlepoint_logsf", contraction, threshold)
    b, m = contraction.linear, contraction.quadratic
    level = threshold - contraction.constant
    # Changing the intensity unit leaves this probability invariant. Remove
    # that scale before taking squares and cubes in the mean continuation.
    scale = contraction._scale()
    constant = scale == 0
    # A constant lane runs the solve on a harmless unit Gaussian and is then
    # replaced by the step, so batches stay finite in value and gradient.
    unit = jnp.zeros_like(b).at[0].set(1.0)
    b = jnp.where(constant, unit, b / jnp.where(constant, 1.0, scale))
    m = jnp.where(constant, 0.0, m / jnp.where(constant, 1.0, scale))
    level = jnp.where(constant, 0.0, level / jnp.where(constant, 1.0, scale))
    lam, vectors = linalg.eigh(m)
    # Eigenvectors only implement solves and locate support. Their derivatives
    # are undefined in repeated eigenspaces; the resolvent itself is smooth.
    vectors = lax.stop_gradient(vectors)
    beta = vectors.T @ b
    null = lam == 0
    gaussian_mode = jnp.any(null & (beta != 0))
    edge = -jnp.sum(jnp.where(null, 0.0, beta**2 / (4 * jnp.where(null, 1.0, lam))))
    below = ~gaussian_mode & (lam[0] >= 0) & (level <= edge)
    above = ~gaussian_mode & (lam[-1] <= 0) & (level >= edge)
    tail = lax.cond(
        below | above | jnp.isinf(level),
        lambda: jnp.where(above | (level == jnp.inf), -jnp.inf, 0.0),
        lambda: _interior(m, lam, vectors, b, level),
    )
    step = jnp.where(threshold < contraction.constant, 0.0, -jnp.inf)
    return jnp.where(constant, step, tail)


def saddlepoint_sf(contraction: StatisticContraction, threshold: Array) -> Array:
    """Approximate P(T > threshold) for a float64 Gaussian quadratic form.

    The Lugannani-Rice formula is a first-order asymptotic approximation with
    no error bound. Its accuracy is stated only for the cases measured here, as
    the absolute relative error ``abs(sf / exact - 1)`` in percent at three survival
    probabilities. With T = c + b.a + a.M.a, the eigenvalues of M and the
    linear coefficients in their eigenbasis define each case. "gamma-n" is n
    unit eigenvalues and no linear part (exact reference: regularized
    incomplete gamma function). "pairs-k" is k distinct eigenvalues spaced
    geometrically from 1 to 100, each repeated twice, with no linear part
    (exact reference: the hypoexponential closed form). "mixed-n" is n
    eigenvalues spaced from 0.85 to 1.15 with every fourth negative and linear
    coefficients spaced from -1.5 to 1 (reference: numerical inversion of the
    characteristic function, accurate to 1e-5 at 1e-3, 3e-3 at 1e-6 and 1e-6 at
    n = 16 and 100).

    ========== ======= ======= =======
    spectrum    1e-3    1e-6    1e-9
    ========== ======= ======= =======
    gamma-1     3.380   5.924   7.329
    gamma-2     1.532   2.573   3.208
    gamma-4     0.587   0.992   1.264
    gamma-16    0.0666  0.117   0.157
    gamma-100   0.0031  0.0055  0.0076
    pairs-2     1.532   2.573   3.208
    pairs-4     1.539   2.580   3.213
    pairs-8     0.934   2.470   3.187
    mixed-4     0.869   2.72    --
    mixed-16    0.118   0.124   0.208
    mixed-100   0.067   0.048   0.0037
    ========== ======= ======= =======

    At one or two equal modes use the exact gamma survival function. A
    consumer outside these cases has no accuracy statement.

    A constant statistic is the step described in saddlepoint_logsf.

    References: Lugannani and Rice (1980, Adv. Appl. Probab. 12, 475) and
    Butler (2007, Saddlepoint Approximations with Applications).

    Args:
        contraction: Coefficients of the statistic.
        threshold: Threshold in the units of the statistic.

    Returns:
        The survival probability.
    """
    return jnp.exp(saddlepoint_logsf(contraction, threshold))
