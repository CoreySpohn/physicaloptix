"""Diagnostics: sampling gates on static grids.

The sampling metrics run in plain Python when a propagator is constructed, at
zero traced cost. An undersampled kernel gives a warning by default.
With ``on_undersampled="raise"`` construction fails before propagation.
With ``"record"`` the propagator stores the metric silently. The formulas
adapt the advisory metrics of abcdLux.
"""

import warnings

import numpy as np


def check_sampling(policy, parameter, kernel):
    """Apply the sampling policy of a propagator at its construction.

    Args:
        policy: What to do where the parameter is below 1: "raise", "warn" or "record".
        parameter: Nyquist ratio of the kernel.
        kernel: What the parameter belongs to, for the error or warning.

    Raises:
        ValueError: The policy is unknown, or it is "raise" and the kernel is
            undersampled.
    """
    if policy not in ("raise", "warn", "record"):
        raise ValueError(f"on_undersampled must be raise/warn/record, got {policy!r}")
    if parameter >= 1.0 or policy == "record":
        return
    message = f"{kernel} is undersampled: sampling parameter {parameter:.3g} < 1"
    if policy == "raise":
        raise ValueError(message)
    warnings.warn(message, stacklevel=3)


def mft_sampling_parameter(x_in, x_out):
    """Nyquist ratio of the MFT kernel ``exp(-2j pi outer(x_out, x_in))``.

    The kernel's fastest input-direction phase step is
    ``2 pi * max|x_out| * dx_in`` (and symmetrically for the output
    direction); the Nyquist criterion is a step of at most pi. Returns
    ``p = min(p_in, p_out)``:

    - ``p >= 1``: the kernel is Nyquist-sampled in both directions.
    - ``p < 1``: aliasing is expected somewhere in the kernel.

    Args:
        x_in: 1D input coordinates.
        x_out: 1D output coordinates.

    Returns:
        The scalar Nyquist ratio.
    """
    x_in = np.asarray(x_in, float)
    x_out = np.asarray(x_out, float)
    dx_in = np.max(np.abs(np.diff(x_in)), initial=0.0)
    dx_out = np.max(np.abs(np.diff(x_out)), initial=0.0)
    fastest = max(np.max(np.abs(x_out)) * dx_in, np.max(np.abs(x_in)) * dx_out)
    return float(0.5 / fastest) if fastest else float("inf")


def fresnel_sampling_parameter(grid, alpha):
    """Nyquist ratio of the paraxial angular-spectrum chirp ``exp(-i pi alpha nu^2)``.

    The transfer function's fastest fringe sits at the grid's Nyquist frequency;
    sampling it without aliasing on the ``npix``-point frequency grid gives

        p = (npix * dx) / sqrt(npix * abs(alpha))     [ == D / sqrt(N lambda abs(z)) ]

    the dimensionless form of abcdLux's ``asm_sampling_parameter`` (Desdoigts;
    the same advisory-metric lineage as :func:`mft_sampling_parameter`). ``p``
    scales as the square root of the grid-point count, so real-domain padding
    improves it: padding by ``1 / p**2`` reaches ``p = 1``.

    - ``p >= 1``: the transfer function is Nyquist-sampled.
    - ``p < 1``: aliasing is expected (a worst-case OPERATOR bound, so it is
      conservative for band-limited fields).

    Args:
        grid: The (same in/out) propagation grid.
        alpha: The dimensionless Fresnel parameter ``lambda * z / D^2``.

    Returns:
        The scalar Nyquist ratio (``inf`` when ``alpha == 0``).
    """
    if alpha == 0.0:
        return float("inf")
    extent = grid.shape[0] * grid.step
    return float(extent / np.sqrt(grid.shape[0] * abs(alpha)))
