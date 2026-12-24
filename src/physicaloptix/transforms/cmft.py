"""The continuous-FT matrix Fourier transform pair.

The foundation of the library, after Soummer's matrix Fourier transform: a
two-sided matrix DFT carrying the input grid's integration weight, so
focal-plane values approximate the continuous Fourier integral. That property
is what lets multi-scale vortex levels at different samplings add coherently
and Babinet subtractions cancel exactly, which a discrete-FT-normalized MFT
cannot do across scales.

Everything is dimensionless: pupil coordinates in pupil diameters
([-0.5, 0.5] spans the pupil), focal coordinates in lambda/D. ``backward`` is
the adjoint (conjugate-transpose kernels with the output weight), which is a
forward-model primitive (semi-analytic Lyot chains), not just a gradient.

Leading batch axes (e.g. wavelength) broadcast through the matrix products.
"""

import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.precision import like


def _field_samples(data, *axes):
    """Use the precision of the field and device axes, or the axes for a mask."""
    data = jnp.asarray(data)
    coords = jax.tree.leaves(axes)
    owners = [
        value
        for value in (data, *coords)
        if isinstance(value, jax.Array) and jnp.issubdtype(value.dtype, jnp.inexact)
    ]
    return data.astype(jnp.result_type(*(owners or coords), 0.0))


def _spacing(axis, samples):
    """Difference host coordinates before rounding and avoid integer overflow."""
    a, b = axis[0], axis[1]
    if isinstance(a, jax.Array) or isinstance(b, jax.Array):
        # The coordinates in the middle are small, and so is the roundoff of their gap.
        middle = len(axis) // 2
        a, b = axis[middle - 1], axis[middle]
        return like(b, samples) - like(a, samples)
    # Native Python integers can represent the full signed or unsigned gap.
    a, b = np.asarray((a, b)).tolist()
    return like(b - a, samples)


def _matmul(a, b, precision):
    """``a @ b``, with an explicit matmul precision when one is given."""
    if precision is None:
        return a @ b
    return jnp.matmul(a, b, precision=precision)


def cmft_norm_bound(x, u):
    """Bound the two-dimensional MFT gain in the cell-area weighted norm.

    Compare its one-dimensional kernel to a rectangular submatrix of a
    DFT. Centering either coordinate axis only changes unitary phase factors.
    Each entry's perturbation is bounded by its phase difference, and the
    Frobenius norm bounds the spectral norm of the perturbation. This costs
    linear time in the coordinate counts, including for a nonconjugate grid.

    Args:
        x: Input coordinates in pupil diameters.
        u: Output coordinates in lambda/D.

    Returns:
        Upper bound on the induced MFT norm, also valid for its adjoint.
    """
    device_x, device_u = isinstance(x, jax.Array), isinstance(u, jax.Array)
    xp = jnp if device_x or device_u else np
    x = xp.asarray(x, dtype=xp.result_type(x, 0.0))
    u = xp.asarray(u, dtype=xp.result_type(u, 0.0))
    n, m = len(x), len(u)
    dx = _spacing(x, x) if device_x else x[1] - x[0]
    du = _spacing(u, u) if device_u else u[1] - u[0]
    step_x, step_u = (x[-1] - x[0]) / (n - 1), (u[-1] - u[0]) / (m - 1)
    q = xp.abs(step_x * step_u)
    period = xp.maximum(1.0, xp.rint(1.0 / xp.where(q > 0, q, 1.0)))
    i, j = xp.arange(n) - n // 2, xp.arange(m) - m // 2
    xc, uc = x - x[n // 2], u - u[m // 2]
    # |xc*uc - sign(step_x*step_u)*i*j/period|, bounded on the full grid.
    x_error = xp.max(xp.abs(xc - step_x * i))
    u_error = xp.max(xp.abs(uc - step_u * j))
    phase_cycles = (
        x_error * xp.max(xp.abs(uc))
        + xp.abs(step_x) * (n // 2) * u_error
        + xp.abs(q - 1.0 / period) * (n // 2) * (m // 2)
    )
    frobenius = np.sqrt(float(n * m))
    # Beyond one period, each DFT row or column is repeated at most ceil(k/N)
    # times, increasing the associated sampling norm by its square root.
    dft_norm = xp.sqrt(period * xp.ceil(n / period) * xp.ceil(m / period))
    kernel_bound = xp.minimum(
        frobenius, dft_norm + 2.0 * np.pi * frobenius * phase_cycles
    )
    return xp.abs(dx * du) * kernel_bound**2


def kernel_fwd(x, u):
    """The forward kernel ``exp(-2j pi u x^T)`` on host coordinates, complex128.

    Args:
        x: 1D pupil coordinates in pupil diameters (host).
        u: 1D focal coordinates in lambda/D (host).

    Returns:
        NumPy array, shape ``(len(u), len(x))``.
    """
    return np.exp(-2j * np.pi * np.outer(np.asarray(u, float), np.asarray(x, float)))


def cmft_fwd_kernels(f, ky, kx, dx, precision=None):
    """``dx**2 * ky @ f @ kx.T`` with the kernels given, cast to the field dtype.

    Args:
        f: Complex pupil field, shape ``(..., m, p)``.
        ky: Row kernel, shape ``(nfoc, m)``.
        kx: Column kernel, shape ``(nfoc, p)``.
        dx: Pupil sample spacing in pupil diameters.
        precision: Optional ``jax.lax.Precision`` for the matrix products.

    Returns:
        Complex focal field, shape ``(..., nfoc, nfoc)``.
    """
    f = jnp.asarray(f)
    ky, kx = like(ky, f), like(kx, f)
    return like(dx, f) ** 2 * _matmul(_matmul(ky, f, precision), kx.T, precision)


def cmft_fwd(f, x, u, ux=None, precision=None):
    """Continuous-FT MFT: pupil field f(x) -> focal field F(u).

    Args:
        f: Complex pupil field, shape ``(..., n, n)`` over ``x``.
        x: 1D pupil coordinates in pupil diameters.
        u: 1D row focal coordinates in lambda/D.
        ux: Optional independent column focal coordinates; defaults to ``u``.
        precision: Optional ``jax.lax.Precision`` for the matrix products
            (default: the backend's).

    Returns:
        Complex focal field, shape ``(..., len(u), len(u))``, or
        ``(..., len(u), len(ux))`` when column coordinates are supplied.
    """
    f = _field_samples(f, x, u, u if ux is None else ux)
    dx = _spacing(x, f)
    x, u = like(x, f), like(u, f)
    k = jnp.exp(-2j * jnp.pi * jnp.outer(u, x))  # (nfoc, npup)
    kx = k if ux is None else jnp.exp(-2j * jnp.pi * jnp.outer(like(ux, f), x))
    return dx**2 * _matmul(_matmul(k, f, precision), kx.T, precision)


def cmft_bwd(field, x, u, precision=None):
    """Adjoint continuous-FT MFT: focal field F(u) -> pupil field f(x).

    Args:
        field: Complex focal field, shape ``(..., n, n)`` over ``u``.
        x: 1D pupil coordinates in pupil diameters.
        u: 1D focal coordinates in lambda/D.
        precision: Optional ``jax.lax.Precision`` for the matrix products
            (default: the backend's).

    Returns:
        Complex pupil field, shape ``(..., len(x), len(x))``.
    """
    field = _field_samples(field, x, u)
    du = _spacing(u, field)
    x, u = like(x, field), like(u, field)
    k = jnp.exp(2j * jnp.pi * jnp.outer(x, u))  # (npup, nfoc)
    return du**2 * _matmul(_matmul(k, field, precision), k.T, precision)
