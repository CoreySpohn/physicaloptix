"""Speckle statistics: pure functions over (E_nom, G, mode variances).

Public statistics require float64.

The linear speckle model ``E = E_nom + G eps`` with zero-mean independent
mode coefficients splits the focal intensity into a coherent part
``Ic = |E_nom|^2`` and an incoherent halo ``Is = sum_k Var(eps_k) |G_k|^2``,
and the pointwise intensity follows the modified Rician distribution with
mean ``Ic + Is``. Everything here is a plain function of arrays, usable on
live propagations and frozen exports alike.

The ``pixel_*`` and ``genchi2_*`` laws below are all HOST-SIDE numpy
float64 overlay and validation code, deliberately not jit-safe, but they
cover two different contracts.

The ``genchi2_*`` family (``genchi2_pdf``, ``genchi2_sf``,
``genchi2_cumulants``) is the generic law of a quadratic form in
independent standard normals, ``Q = sum_i lam_i z_i^2 + beta_i z_i``,
parameterized by the per-mode eigenvalues ``lam`` and linear coefficients
``beta``. Its ``x`` is a raw value of ``Q``, not a pixel quantity.

The ``pixel_*`` family (``pixel_pdf``, ``pixel_sf``) is the per-pixel
intensity law in DELTA-REFERENCED form -- ``x`` is the flux-fraction
contrast delta, total intensity ``I = i_c + x * norm`` -- with
``(i_c, gamma, p_kernel/p_p, phi_c, norm)`` = (coherent intensity, halo
Gamma, pseudo-covariance P, coherent phase, flux-fraction divisor); see
each function's docstring for its exact parameter names. The modified
Rician above is the ``p -> 0`` special case in raw-intensity form.
"""

import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_complex_leaf, as_float_leaf
from hwoutils.precision import require_float64
from jax.scipy.special import i0e
from jax.scipy.special import ndtr as _jndtr


def dark_zone_mask(grid, *, inner_working_angle_lod, outer_working_angle_lod):
    """Boolean annulus mask on a focal grid (radii in lambda/D).

    Args:
        grid: The focal-plane ``PixelGrid`` (coordinates in lambda/D).
        inner_working_angle_lod: Inner working angle.
        outer_working_angle_lod: Outer working angle.

    Returns:
        Boolean array of shape ``grid.shape``.

    Raises:
        PrecisionError: If float64 is unavailable or an owner has narrower precision.
    """
    require_float64(
        "physicaloptix.stats.dark_zone_mask",
        grid,
        inner_working_angle_lod,
        outer_working_angle_lod,
    )
    radius = grid.radius()
    return (radius >= inner_working_angle_lod) & (radius <= outer_working_angle_lod)


def coherent_intensity(e_nom):
    """The deterministic (coherent) intensity ``Ic = |E_nom|^2``.

    Args:
        e_nom: Complex nominal field.

    Returns:
        Squared magnitude of the nominal field, with the shape of the input.

    Raises:
        PrecisionError: If float64 is unavailable or an owner has narrower precision.
    """
    require_float64("physicaloptix.stats.coherent_intensity", e_nom)
    e_nom = as_complex_leaf(e_nom)
    return e_nom.real**2 + e_nom.imag**2


def incoherent_intensity(G, per_mode_rms):
    """The incoherent halo ``Is = sum_k rms_k^2 |G_k|^2``.

    Args:
        G: Complex sensitivity stack, shape ``(m, y, x)``.
        per_mode_rms: Per-mode rms drift, shape ``(m,)``, in the mode units
            of ``G``'s mode coordinate.

    Returns:
        The halo intensity map, shape ``(y, x)``.

    Raises:
        PrecisionError: If float64 is unavailable or an owner has narrower precision.
    """
    require_float64("physicaloptix.stats.incoherent_intensity", G, per_mode_rms)
    G = as_complex_leaf(G)
    per_mode_rms = as_float_leaf(per_mode_rms)
    abs2 = G.real**2 + G.imag**2
    return jnp.tensordot(per_mode_rms**2, abs2, axes=1)


def modified_rician_pdf(intensity, ic, is_):
    """The modified Rician intensity distribution p(I; Ic, Is).

    ``p(I) = exp(-(I + Ic)/Is) I0(2 sqrt(I Ic)/Is) / Is`` (Soummer/Aime),
    evaluated with the exponentially-scaled Bessel function for numerical
    stability at deep-contrast arguments. Its mean is ``Ic + Is``.

    Args:
        intensity: Intensity samples ``I >= 0``.
        ic: Coherent intensity at the pixel.
        is_: Incoherent (halo) intensity at the pixel.

    Returns:
        The probability density at ``intensity``.

    Raises:
        PrecisionError: If float64 is unavailable or an owner has narrower precision.
    """
    require_float64("physicaloptix.stats.modified_rician_pdf", intensity, ic, is_)
    intensity, ic, is_ = (as_float_leaf(value) for value in (intensity, ic, is_))
    arg = 2.0 * jnp.sqrt(intensity * ic) / is_
    return jnp.exp(-((jnp.sqrt(intensity) - jnp.sqrt(ic)) ** 2) / is_) * i0e(arg) / is_


def _ndtr(x):
    """Standard normal CDF, numpy in / numpy out, via jax.scipy.special.

    A local choice: this module stays on jax.scipy.special and imports no
    scipy (scipy is a runtime dependency only for the lazily imported J1 of
    the NIRCam round mask). Requires x64 (the deep-tail values these laws live
    on underflow in float32).
    """
    require_float64("physicaloptix.stats._ndtr", x)
    return np.asarray(_jndtr(as_float_leaf(x)))


def genchi2_pdf(x_grid, lam, beta, n_u=4000, u_max_sigmas=60.0):
    """Density of a noncentral generalized chi-square, by CF inversion.

    Host-side numpy float64; not jit-safe.

    The pdf of ``sum_i lam_i z_i^2 + beta_i z_i`` for iid standard normal
    ``z``, obtained by Gil-Pelaez inversion of the characteristic function
    ``phi(u) = prod_i (1 - 2i lam_i u)^-0.5 exp(-beta_i^2 u^2 / (2 (1 - 2i
    lam_i u)))``.

    Args:
        x_grid: Points at which to evaluate the density.
        lam: Per-mode quadratic-form eigenvalues.
        beta: Per-mode linear-term coefficients (same shape as ``lam``).
        n_u: Number of quadrature points along the characteristic-function
            frequency axis.
        u_max_sigmas: Frequency-axis cutoff, in units of standard deviations
            of the distribution (``1 / scale``).

    Returns:
        The probability density at each point in ``x_grid``.

    Raises:
        PrecisionError: If float64 is unavailable or an owner has narrower precision.
    """
    require_float64("physicaloptix.stats.genchi2_pdf", x_grid, lam, beta)
    x_grid, lam, beta = (np.asarray(a, dtype=np.float64) for a in (x_grid, lam, beta))
    scale = np.sqrt(np.sum(2.0 * lam**2 + beta**2))
    if scale == 0:
        raise ValueError("a point mass has no density")
    u = np.linspace(0.0, u_max_sigmas / scale, n_u)
    denom = 1.0 - 2j * lam[:, None] * u[None, :]
    log_phi = (-0.5 * np.log(denom)).sum(axis=0) - 0.5 * np.sum(
        beta[:, None] ** 2 * u[None, :] ** 2 / denom, axis=0
    )
    phi = np.exp(log_phi)
    return (
        np.trapezoid(
            np.real(phi[None, :] * np.exp(-1j * u[None, :] * x_grid[:, None])),
            u,
            axis=1,
        )
        / np.pi
    )


def genchi2_cumulants(lam, beta):
    """Closed-form cumulants k1..k4 of a noncentral generalized chi-square.

    Host-side numpy float64; not jit-safe.

    Args:
        lam: Per-mode quadratic-form eigenvalues.
        beta: Per-mode linear-term coefficients (same shape as ``lam``).

    Returns:
        Tuple ``(k1, k2, k3, k4)`` of the first four cumulants.

    Raises:
        PrecisionError: If float64 is unavailable or an owner has narrower precision.
    """
    require_float64("physicaloptix.stats.genchi2_cumulants", lam, beta)
    lam, beta = (np.asarray(a, dtype=np.float64) for a in (lam, beta))
    k1 = lam.sum()
    k2 = np.sum(2.0 * lam**2 + beta**2)
    k3 = np.sum(8.0 * lam**3 + 6.0 * lam * beta**2)
    k4 = np.sum(48.0 * lam**4 + 48.0 * lam**2 * beta**2)
    return k1, k2, k3, k4


def genchi2_sf(x_grid, lam, beta, n_u=100000, u_max_sigmas=20000.0, chunk=8):
    """P(Q > x) for Q = sum_i lam_i z_i^2 + beta_i z_i, z standard normal.

    Host-side numpy float64; not jit-safe. Gil-Pelaez inversion in survival
    form on the characteristic-function grid of :func:`genchi2_pdf`.

    The accuracy is absolute, about 1e-6 or better at the defaults, not
    relative: it degrades in the deep tail once ``sf`` nears that floor. Raise
    ``n_u`` and ``u_max_sigmas`` together, keeping their ratio, for a deeper
    tail. The frequency grid is refined for distant thresholds up to
    64 standard deviations, beyond which the smaller tail is below 2e-16.
    Peak memory scales as ``max(chunk, len(lam)) * n_u`` complex128
    elements, so ``chunk`` alone does not bound it at a large mode count.

    Args:
        x_grid: Points at which to evaluate the survival function. A scalar
            is accepted and returns a scalar.
        lam: Per-mode quadratic-form eigenvalues.
        beta: Per-mode linear-term coefficients (same shape as ``lam``).
        n_u: Number of quadrature points along the characteristic-function
            frequency axis.
        u_max_sigmas: Frequency-axis cutoff, in units of standard deviations
            of the distribution (``1 / scale``).
        chunk: Number of ``x_grid`` points processed per pass; bounds the
            per-chunk integrand buffer only.

    Returns:
        The survival probability ``P(Q > x)`` at each point in ``x_grid``
        (or a scalar if ``x_grid`` was a scalar), clipped to ``[0, 1]``.

    Raises:
        PrecisionError: If float64 is unavailable or an owner has narrower precision.
    """
    require_float64("physicaloptix.stats.genchi2_sf", x_grid, lam, beta)
    lam, beta = (np.asarray(a, dtype=np.float64) for a in (lam, beta))
    x_grid = np.asarray(x_grid, dtype=np.float64)
    scalar_input = x_grid.ndim == 0
    x_grid = np.atleast_1d(x_grid)
    scale = np.sqrt(np.sum(2.0 * lam**2 + beta**2))
    if scale == 0:
        result = (x_grid < 0).astype(float)
        return result[0] if scalar_input else result
    # The Gaussian quadratic form has one-sided tails <= exp(-t) beyond
    # sqrt(2*t) * scale + 2*t * max(abs(lam)). At t=38 this is <64 sigma.
    # Avoid allocating a frequency grid proportional to a remote threshold.
    z = (x_grid - np.sum(lam)) / scale
    remote = np.abs(z) > 64
    x_grid = np.where(remote, np.sum(lam), x_grid)
    span = np.max(np.where(remote, 0.0, np.abs(z)), initial=0.0)
    n_u = max(n_u, int(u_max_sigmas * (span + 2) / np.pi) + 2)
    u = np.linspace(0.0, u_max_sigmas / scale, n_u)
    denom = 1.0 - 2j * lam[:, None] * u[None, :]
    log_phi = (-0.5 * np.log(denom)).sum(axis=0) - 0.5 * np.sum(
        beta[:, None] ** 2 * u[None, :] ** 2 / denom, axis=0
    )
    phi = np.exp(log_phi)
    sf = np.empty_like(x_grid)
    for lo in range(0, x_grid.shape[0], chunk):
        hi = min(lo + chunk, x_grid.shape[0])
        xg = x_grid[lo:hi]
        integrand = (
            np.imag(phi[None, :] * np.exp(-1j * u[None, :] * xg[:, None]))
            / np.where(u == 0, 1.0, u)[None, :]
        )
        integrand[:, 0] = np.sum(lam) - xg
        sf[lo:hi] = 0.5 + np.trapezoid(integrand, u, axis=1) / np.pi
    sf = np.where(remote, z < 0, np.clip(sf, 0.0, 1.0))
    return sf[0] if scalar_input else sf


def pixel_sf(thresholds, i_c, gamma, p_kernel, phi_c, norm, chunk=4096, gl_nodes=96):
    """P(delta > x) per pixel and threshold, in an all-positive form.

    Host-side numpy float64; not jit-safe.

    Returns an (npix, nthresh) array. The rotated frame diagonalizes the
    quadrature covariance: ``sigma1^2 = (Gamma + |P|)/2`` along P's
    principal axis, ``sigma2^2 = (Gamma - |P|)/2`` across it, static
    offset (mu1, mu2). After relabeling so W1 contributes more to the
    variance of the intensity, the survival probability is the
    ``|W2| > sqrt(x)`` Gaussian mass plus the inside-strip integral of
    the W1 tail masses. The strip is clipped at ten standard deviations
    (less than 2e-23 omitted mass). For rank one the two normal tails
    suffice. With no halo the contrast delta is identically zero.

    ``i_c``, ``gamma``, ``p_kernel``, ``phi_c`` are VECTOR per-pixel
    parameters, shape ``(npix,)``; ``thresholds`` and the returned delta
    axis are in contrast-delta units, total intensity ``I = i_c + x * norm``.

    Args:
        thresholds: Contrast-delta thresholds at which to evaluate the
            survival function, shape ``(nthresh,)``.
        i_c: Per-pixel coherent intensity, shape ``(npix,)``.
        gamma: Per-pixel halo Gamma (incoherent intensity), shape
            ``(npix,)``.
        p_kernel: Per-pixel complex pseudo-covariance P, shape ``(npix,)``.
        phi_c: Per-pixel coherent phase, shape ``(npix,)``.
        norm: Flux-fraction divisor relating a contrast delta to total
            intensity, ``I = i_c + thresholds * norm``.
        chunk: Number of pixels processed per pass, bounding peak memory to
            ``chunk * thresholds.shape[0] * gl_nodes`` elements per
            intermediate array -- the ``u``, ``half``, ``tails``, and
            ``dens`` buffers inside the loop each carry the Gauss-Legendre
            axis alongside the pixel and threshold axes.
        gl_nodes: Number of Gauss-Legendre nodes for the inside-strip
            integral; controls the accuracy of the conditional tail masses.

    Returns:
        The survival probability ``P(delta > x)``, shape
        ``(npix, nthresh)``.

    Raises:
        PrecisionError: If float64 is unavailable or an owner has narrower precision.
    """
    require_float64(
        "physicaloptix.stats.pixel_sf", thresholds, i_c, gamma, p_kernel, phi_c, norm
    )
    thresholds, i_c, gamma, phi_c, norm = (
        np.asarray(a, dtype=np.float64) for a in (thresholds, i_c, gamma, phi_c, norm)
    )
    p_kernel = np.asarray(p_kernel, dtype=np.complex128)
    nodes, weights = np.polynomial.legendre.leggauss(gl_nodes)
    npix = gamma.shape[0]
    out = np.zeros((npix, thresholds.shape[0]))
    for lo in range(0, npix, chunk):
        hi = min(lo + chunk, npix)
        gam = gamma[lo:hi, None]
        pk = p_kernel[lo:hi, None]
        alpha = 0.5 * np.angle(pk)
        s1 = np.sqrt((gam + np.abs(pk)) / 2.0)
        s2 = np.sqrt(np.maximum(gam - np.abs(pk), 0.0) / 2.0)

        amp_c = np.sqrt(i_c[lo:hi, None])
        mu1 = amp_c * np.cos(phi_c[lo:hi, None] - alpha)
        mu2 = amp_c * np.sin(phi_c[lo:hi, None] - alpha)
        x_int = i_c[lo:hi, None] + thresholds[None, :] * norm
        rad = np.sqrt(np.maximum(x_int, 0.0))
        # Condition on the component contributing less intensity variance.
        # This keeps the conditional CDF smooth even for a bright off-axis mean.
        swap = s2**2 * (2 * mu2**2 + s2**2) > s1**2 * (2 * mu1**2 + s1**2)
        mu1, mu2 = np.where(swap, mu2, mu1), np.where(swap, mu1, mu2)
        s1, s2 = np.where(swap, s2, s1), np.where(swap, s1, s2)
        # Integrate in standard deviations of the chosen component. The
        # sine substitution resolves the square root at the strip edges.
        a = np.where(s1 > 0, s1, 1.0)
        b = np.where(s2 > 0, s2, 1.0)
        low, high = (-rad - mu2) / b, (rad - mu2) / b
        outside = _ndtr(low) + _ndtr(-high)
        low, high = np.clip(low, -10, 10), np.clip(high, -10, 10)
        mid, span = (high + low) / 2, (high - low) / 2
        theta = nodes * np.pi / 2
        u = mid[..., None] + span[..., None] * np.sin(theta)
        half = np.sqrt(
            np.maximum(x_int[..., None] - (mu2[..., None] + b[..., None] * u) ** 2, 0.0)
        )
        tails = _ndtr((mu1[..., None] - half) / a[..., None]) + _ndtr(
            (-mu1[..., None] - half) / a[..., None]
        )
        dens = np.exp(-(u**2) / 2) / np.sqrt(2 * np.pi)
        inside = span * np.sum(
            weights * np.cos(theta) * (np.pi / 2) * tails * dens, axis=-1
        )
        radius = np.sqrt(np.maximum(x_int - mu2**2, 0.0))
        line = _ndtr((mu1 - radius) / a) + _ndtr((-mu1 - radius) / a)
        sf = np.where(s2 == 0, line, outside + inside)
        sf = np.where(
            gam == 0,
            thresholds[None, :] < 0,
            np.where(x_int <= 0, 1.0, np.clip(sf, 0.0, 1.0)),
        )
        out[lo:hi] = sf
    return out


def pixel_pdf(x_grid, i_c_p, gamma_p, p_p, phi_c_p, norm, n_theta=4096):
    """Exact per-pixel contrast pdf via the polar-angle integral (rank 2).

    Host-side numpy float64; not jit-safe.

    p_I(x) = (1/2) int_0^{2pi} f_W(sqrt(x) cos t, sqrt(x) sin t) dt over the
    rotated-frame 2D Gaussian; smooth, positive, and free of the ringing a
    truncated characteristic-function inversion shows in the tails. n_theta
    must resolve the angular width sigma2 / sqrt(x) of the near-degenerate
    axis at the largest x plotted.

    ``i_c_p``, ``gamma_p``, ``p_p``, ``phi_c_p`` are SCALAR pixel
    parameters; ``x_grid`` is a vector of contrast deltas, total intensity
    ``I = i_c_p + x_grid * norm``. Returns the density in delta units -- the
    ``norm *`` prefactor is exactly the change-of-variables Jacobian.

    Below zero total intensity the density vanishes. A singular law has no
    two-dimensional Gaussian density. Use pixel_sf for its probabilities.

    Args:
        x_grid: Contrast-delta points at which to evaluate the density,
            shape (n,).
        i_c_p: Scalar per-pixel coherent intensity.
        gamma_p: Scalar per-pixel halo Gamma (incoherent intensity).
        p_p: Scalar per-pixel complex pseudo-covariance P.
        phi_c_p: Scalar per-pixel coherent phase.
        norm: Flux-fraction divisor relating a contrast delta to total
            intensity, ``I = i_c_p + x_grid * norm``.
        n_theta: Number of polar-angle quadrature points.

    Returns:
        The probability density at each point in ``x_grid``, in delta
        units, shape ``(n,)``.

    Raises:
        PrecisionError: If float64 is unavailable or an owner has narrower precision.
    """
    require_float64(
        "physicaloptix.stats.pixel_pdf", x_grid, i_c_p, gamma_p, p_p, phi_c_p, norm
    )
    x_grid, i_c_p, gamma_p, phi_c_p, norm = (
        np.asarray(a, dtype=np.float64) for a in (x_grid, i_c_p, gamma_p, phi_c_p, norm)
    )
    p_p = np.asarray(p_p, dtype=np.complex128)
    alpha = 0.5 * np.angle(p_p)
    s1 = np.sqrt((gamma_p + abs(p_p)) / 2.0)
    if gamma_p <= abs(p_p):
        raise ValueError("pixel_pdf requires two positive quadrature variances")
    s2 = np.sqrt((gamma_p - abs(p_p)) / 2)
    mu1 = np.sqrt(i_c_p) * np.cos(phi_c_p - alpha)
    mu2 = np.sqrt(i_c_p) * np.sin(phi_c_p - alpha)
    theta = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    x_int = i_c_p + x_grid * norm
    r = np.sqrt(np.maximum(x_int, 0.0))[:, None]
    w1 = r * np.cos(theta)[None, :]
    w2 = r * np.sin(theta)[None, :]
    dens = np.exp(-0.5 * ((w1 - mu1) / s1) ** 2 - 0.5 * ((w2 - mu2) / s2) ** 2) / (
        2.0 * np.pi * s1 * s2
    )
    return np.where(x_int < 0, 0.0, norm * np.pi * dens.mean(axis=1))
