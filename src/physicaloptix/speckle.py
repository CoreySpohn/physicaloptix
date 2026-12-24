"""A dark hole that boils: how the modes of a wavefront wander, and the light of it.

``SpeckleProcess`` holds the linear response of a path and the spectrum of each of its
modes. It draws a ``WavefrontHistory``, and states the mean and the variance of the
starlight in closed form::

    process = linearize(path, field, basis, wavelength_nm=550.0).to_speckle_process(
        decorr_hours=2.0, total_rms=0.1
    )
    history = process.draw(key, times_s)
    star = star_of(process.response, rest, reach_nm=0.5)

An observatory with this star as its optic and this history on its telescope makes
images and frames of the hole. ``star_of`` is that of ``optixstuff.delivered_star``.
"""

from dataclasses import dataclass
from math import factorial

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf, is_concrete
from hwoutils.numerics import COARSEST
from hwoutils.precision import float_dtype, like
from jaxtyping import Array
from optixstuff import FocalResponse, LinearRemainder
from optixstuff.grids import PixelGrid
from optixstuff.history import WavefrontHistory
from optixstuff.spectral import trapezoid_weights

from physicaloptix.transforms.fraunhofer import Fraunhofer


def _exposure_parts(exposure_s):
    """Represent seconds as a normal mantissa and a binary exponent."""
    mantissa, exponent = jnp.frexp(exposure_s)
    # JAX frexp flushes subnormals. Decode their integer significand before
    # any arithmetic touches the stored seconds.
    dtype = mantissa.dtype
    info = jnp.finfo(dtype)
    bits = exposure_s.astype(dtype).view(np.dtype(f"u{dtype.itemsize}"))
    fraction = bits & ((1 << info.nmant) - 1)
    subnormal = (fraction != 0) & (((bits >> info.nmant) & ((1 << info.nexp) - 1)) == 0)
    fraction_mantissa, fraction_exponent = jnp.frexp(fraction.astype(dtype))
    negative = (bits >> (info.bits - 1)) != 0
    return (
        jnp.where(
            subnormal,
            jnp.where(negative, -fraction_mantissa, fraction_mantissa),
            mantissa,
        ),
        jnp.where(subnormal, fraction_exponent + info.minexp - info.nmant, exponent),
    )


def ou_exposure_neff(timescales_s, exposure_s):
    """Independent realizations an OU mode averages over in one exposure.

    A detector integrates, so averaging a mode over a window of length ``T``
    suppresses its variance by ``1 / N_eff``. For the exponential kernel this
    integrates in closed form,

        1 / N_eff = 2 (u - 1 + e^-u) / u^2,     u = T / tau,

    with no quadrature, no ensemble, and no spectral grid -- and unlike the
    spectral synthesis' version it is exact at EVERY exposure length, because
    the kernel it integrates is exact at every lag. It runs from 1 for a
    frozen field (``T`` far below ``tau``) to the familiar ``T / (2 tau)``
    once the exposure spans many decorrelation times.

    Use it to read the moments of an instant for an exposure: at ``N_eff`` near 1
    an instant IS the exposure, and at large ``N_eff`` an instant overstates the
    speckle fluctuation by ``sqrt(N_eff)``.

    Args:
        timescales_s: Per-mode decorrelation timescale in seconds, a scalar
            or shape ``(m,)``.
        exposure_s: Nonnegative exposure length in seconds, a scalar or an array
            broadcast against the mode axis.

    Returns:
        ``N_eff`` with shape ``(m,) + jnp.shape(exposure_s)``, matching
        ``physicaloptix.SpeckleProcess.exposure_neff``. A zero-length exposure
        gives exactly 1 and has a slope of 1 / (3 tau).

    Raises:
        ValueError: If a timescale is not strictly positive.
    """
    tau = np.atleast_1d(np.asarray(timescales_s, dtype=float))
    if not np.all(tau > 0.0):
        raise ValueError("timescales_s must be positive")
    tau_mantissa, tau_exponent = np.frexp(tau)
    if isinstance(exposure_s, jax.Array) or not is_concrete(exposure_s):
        duration = jnp.asarray(exposure_s, dtype=jnp.result_type(exposure_s, 1.0))
        result = _ou_device_neff(
            duration, like(tau_mantissa, duration), jnp.asarray(tau_exponent)
        )
        return result.reshape((tau.size, *duration.shape))

    mantissa, exponent = np.frexp(np.asarray(exposure_s, dtype=np.float64))
    mantissa = jnp.asarray(mantissa, dtype=float_dtype())
    half = _ou_half_ratio(
        mantissa,
        jnp.asarray(exponent),
        like(tau_mantissa, mantissa),
        jnp.asarray(tau_exponent),
    )
    return _ou_neff_from_half_ratio(half).reshape((tau.size, *mantissa.shape))


def _ou_half_ratio(mantissa, exponent, tau_mantissa, tau_exponent):
    """Scale before division and keep u/2 even when u would overflow."""
    return jnp.ldexp(
        mantissa.reshape(-1)[None, :] / tau_mantissa[:, None],
        exponent.reshape(-1)[None, :] - tau_exponent[:, None] - 1,
    )


def _ou_neff_from_half_ratio(half):
    """Evaluate the reciprocal variance reduction from half the ratio."""
    # Below u=1/8 the alternating series through u**10 has a remainder
    # <= 2*(1/8)**11/13!. Guard both branches for the zero-exposure tangent.
    small = half.astype(COARSEST) <= 0.0625
    safe = jnp.where(small, 0.5, half)
    twice = 2.0 * jnp.minimum(safe, jnp.finfo(safe.dtype).max / 2)
    direct = safe / (1.0 + jnp.expm1(-twice) * (0.5 / safe))
    tiny = 2.0 * jnp.where(small, half, 0.0)
    series = 2.0 / factorial(12)
    for k in reversed(range(10)):
        series = 2.0 / factorial(k + 2) - tiny * series
    return jnp.where(small, 1.0 / series, direct)


@jax.custom_jvp
def _ou_device_neff(exposure, tau_mantissa, tau_exponent):
    """Evaluate from the bits of a device duration."""
    mantissa, exponent = _exposure_parts(exposure)
    half = _ou_half_ratio(mantissa, exponent, tau_mantissa, tau_exponent)
    return _ou_neff_from_half_ratio(half)


@_ou_device_neff.defjvp
def _ou_device_neff_jvp(primals, tangents):
    """Differentiate the ratio before applying its time scale."""
    exposure, tau_mantissa, tau_exponent = primals
    exposure_dot, _, _ = tangents
    mantissa, exponent = _exposure_parts(exposure)
    half = _ou_half_ratio(mantissa, exponent, tau_mantissa, tau_exponent)
    value, slope = jax.jvp(_ou_neff_from_half_ratio, (half,), (jnp.ones_like(half),))
    # The slope with respect to seconds can fit when 1/tau does not.
    rate = jnp.ldexp(slope / tau_mantissa[:, None], -tau_exponent[:, None] - 1)
    return value, rate * exposure_dot.reshape(-1)[None, :]


def telescope_peak(field, grid_out):
    """Peak intensity density of the unocculted telescope PSF.

    Propagates ``field`` (monochromatic, pupil plane) through a bare
    Fraunhofer transform to ``grid_out`` and returns the maximum intensity
    density. A flux fraction per pixel times ``input_energy / (peak *
    grid.pixel_area)`` is a contrast (:meth:`SpeckleProcess.photometry`).
    Computed on the grid in use because the sampled peak value depends on the
    pixel scale; do not cache it across grids.

    Args:
        field: The unocculted aperture ``Field`` at the pupil plane.
        grid_out: The focal ``PixelGrid`` the peak is sampled on.

    Returns:
        The peak intensity density as a float.
    """
    transform = Fraunhofer(field.grid, grid_out)
    return float(jnp.max(transform.forward(field).intensity().data))


class SpeckleMoments(eqx.Module):
    """Closed-form ensemble moments of the starlight of a :class:`SpeckleProcess`.

    The frozen output of :meth:`SpeckleProcess.moments`: the per-pixel mean and
    variance maps of the flux-fraction delta at an instant, which is the light of
    the star over that of the still optics, the raw kernels they are built from
    (``Gamma``, the complex pseudo-covariance ``P``, and the pinning-quadrature
    variance ``Var(X)``, in energy-per-pixel units), and -- when a dark-zone mask
    is supplied -- the mask-averaged mean and variance.

    Attributes:
        grid: Focal grid of the maps.
        mean_map: E[delta] per pixel, in flux-fraction units.
        var_map: Var[delta] per pixel, in flux-fraction units squared.
        gamma_pixel_map: ``Gamma = sum_k rms_k^2 |g_k|^2`` per pixel, real and
            nonnegative.
        p_pixel_map: P = sum_k rms_k^2 g_k^2 per pixel, the complex pseudo-covariance.
        var_x_pixel_map: Var(X) per pixel, the pinning-quadrature variance.
        annulus_mean: Mask-averaged E[delta], or None when no mask was given.
        annulus_var: Mask-averaged Var[delta], or None when no mask was given.
    """

    grid: PixelGrid
    mean_map: Array  # E[delta] per pixel (flux-fraction units)
    var_map: Array  # Var[delta] per pixel (flux-fraction units^2)
    gamma_pixel_map: Array  # Gamma = sum_k rms_k^2 |g_k|^2 (real, >= 0)
    p_pixel_map: Array  # P = sum_k rms_k^2 g_k^2 (complex pseudo-covariance)
    var_x_pixel_map: Array  # Var(X), the pinning-quadrature variance
    annulus_mean: Array | None = None  # mask-averaged E[delta]
    annulus_var: Array | None = None  # mask-averaged Var[delta]

    def impropriety(self) -> Array:
        """Degree of impropriety ``eta = |P| / Gamma`` per pixel, ``(y, x)``.

        The single-band counterpart of :meth:`CrossBandMoments.impropriety`:
        how far the drifting field is from circular at each pixel, bounded in
        ``[0, 1]`` by Cauchy-Schwarz on the modal sum.

        The two poles are worth naming, because they bracket every real case:

        - ``eta = 0`` is the classical circular limit, where the
          modified-Rician intensity law is exactly right. It is reached when
          the drift is statistically homogeneous (translation-invariant),
          because translation invariance pairs each spatial frequency's two
          quadratures and cancels ``P`` term by term.
        - ``eta = 1`` is the opposite pole, where the field is confined to a
          line in the complex plane rather than filling an ellipse. A single
          real-coefficient mode does this exactly, as does any
          definite-parity family through a parity-preserving train.

        A large ``eta`` is therefore not automatically a statement about the
        optics: a mode basis carrying one quadrature per spatial frequency
        forces ``eta`` upward by construction, whatever the hardware does.
        Read this together with how the basis was built.

        Pixels with no modal response (``Gamma == 0``) return ``0.0`` rather
        than NaN; the doubled ``where`` also keeps reverse-mode gradients
        finite there.

        Returns:
            Degree of impropriety per pixel, (y, x), dimensionless in [0, 1].
        """
        live = self.gamma_pixel_map > 0
        safe = jnp.where(live, self.gamma_pixel_map, 1.0)
        return jnp.where(live, jnp.abs(self.p_pixel_map) / safe, 0.0)


@dataclass(frozen=True)
class Photometry:
    """The photometric contract of a :class:`SpeckleProcess`, with guards.

    A plain frozen report, deliberately not a PyTree: it is meant to be
    printed and eyeballed on the host, not carried through a transformation.

    Stores input energy and the actual grid. contrast_scale, when a telescope
    peak density is supplied, is input_energy / (peak * grid.pixel_area).
    No cached density divisor is carried into the field law.

    Attributes:
        input_energy: Input energy, a scalar or (w,) for a chromatic process.
        grid: Focal grid of the process.
        e_nom_flux_fraction: Energy in e_nom as a fraction of input_energy.
        contrast_scale: input_energy divided by the peak-pixel energy, or None when no
            telescope peak was supplied.
        warnings: Messages describing photometric inconsistencies; empty when there are
            none.
    """

    input_energy: Array  # scalar, or (w,) for a chromatic process
    grid: PixelGrid
    e_nom_flux_fraction: Array  # energy in e_nom, as a fraction of input_energy
    contrast_scale: Array | None  # input_energy / peak-pixel energy
    warnings: tuple[str, ...]

    def __str__(self) -> str:
        """One field per line, with any warnings appended.

        Returns:
            One line per field, with any warnings appended.
        """
        lines = [
            f"input_energy        {np.asarray(self.input_energy)}",
            f"grid                {self.grid}",
            f"e_nom flux fraction {np.asarray(self.e_nom_flux_fraction)}",
        ]
        if self.contrast_scale is not None:
            lines.append(f"contrast_scale      {np.asarray(self.contrast_scale)}")
        lines += [f"WARNING: {w}" for w in self.warnings]
        return "\n".join(lines)


class CrossBandMoments(eqx.Module):
    """Closed-form joint band-pair moments of a chromatic :class:`SpeckleProcess`.

    The frozen output of :meth:`SpeckleProcess.cross_band_moments`: per pixel,
    the exact second-order description of the flux-fraction deltas across the
    process's wavelength channels, which share one real mode trajectory. The
    field-level kernels are

        Gamma_ij = sum_k rms_k^2 rho_k(tau) G_k(i) conj(G_k(j))
        P_ij     = sum_k rms_k^2 rho_k(tau) G_k(i) G_k(j)

    (``P`` is the pseudo-covariance -- the phase-sensitive correlation of the
    improper complex Gaussian field; it vanishes for circular statistics but
    not in general) and the intensity-level covariance is the complex Gaussian
    moment theorem, exact and noncentral::

        N_i N_j Cov[delta_i, delta_j] = |Gamma_ij|^2 + |P_ij|^2
            + 2 Re[conj(A_i) A_j Gamma_ij + conj(A_i) conj(A_j) P_ij]

    with ``A_i = e_nom[i] * sqrt(grid.pixel_area)`` and ``N_i = input_energy[i]``.
    ``tau_s`` is the lag both kernels are damped by
    (``rho_k`` is the synthesis autocorrelation); the equal-time container has
    ``tau_s = 0.0`` and its band-diagonal reproduces the per-channel
    :meth:`SpeckleProcess.moments` exactly. ``mean_map`` is time-independent.

    Attributes:
        grid: Focal grid of the maps.
        mean_map: E[delta] per channel, (w, y, x), in flux-fraction units.
        cov_map: Cov[delta_i(t), delta_j(t + tau_s)], (w, w, y, x), in flux-fraction
            units squared.
        gamma_pixel_map: Complex Gamma_ij, (w, w, y, x).
        p_pixel_map: Complex pseudo-covariance P_ij, (w, w, y, x).
        tau_s: Lag in seconds by which both kernels are damped; zero for the equal-time
            container.
        annulus_mean: Mask-averaged mean, (w,), or None when no mask was given.
        annulus_cov: Mask-averaged covariance, (w, w), or None when no mask was given.
    """

    grid: PixelGrid
    mean_map: Array  # (w, y, x): E[delta] per channel (flux-fraction units)
    cov_map: Array  # (w, w, y, x): Cov[delta_i(t), delta_j(t + tau_s)]
    gamma_pixel_map: Array  # (w, w, y, x) complex: Gamma_ij
    p_pixel_map: Array  # (w, w, y, x) complex: P_ij (pseudo-covariance)
    tau_s: float = eqx.field(static=True)
    annulus_mean: Array | None = None  # (w,): mask-averaged mean
    annulus_cov: Array | None = None  # (w, w): mask-averaged covariance

    def _require_equal_time(self, name):
        """Raise unless this is an equal-time (tau_s == 0) container."""
        if self.tau_s != 0.0:
            raise ValueError(
                f"{name} is defined on the equal-time container; rebuild with tau_s=0.0"
            )

    def correlation(self) -> Array:
        """Band-pair intensity correlation ``rho_ij`` per pixel, ``(w, w, y, x)``.

        ``cov_map`` normalized by the per-band standard deviations; the
        diagonal is exactly 1. Equal-time only (a lagged container's diagonal
        is not the variance).

        Returns:
            Band-pair intensity correlation, (w, w, y, x), dimensionless.
        """
        self._require_equal_time("correlation")
        d = jnp.sqrt(jnp.einsum("iiyx->iyx", self.cov_map))
        return self.cov_map / (d[:, None] * d[None, :])

    def n_eff(self) -> Array:
        """Effective independent spectral channels per pixel, ``(y, x)``.

        The participation ratio ``(tr S)^2 / tr(S^2)`` of the band-band
        intensity covariance at each pixel: 1 when the channels are perfectly
        correlated (the achromatic limit), the channel count when they are
        independent. Bounded by the covariance rank, which the shared mode
        vector caps at ``m (m + 3) / 2`` regardless of how finely the band is
        sampled. Equal-time only.

        Returns:
            Effective number of independent spectral channels per pixel, (y, x).
        """
        self._require_equal_time("n_eff")
        scale = jnp.max(jnp.abs(self.cov_map), axis=(0, 1))
        scaled = self.cov_map / jnp.where(scale > 0, scale, 1.0)
        trace = jnp.einsum("iiyx->yx", scaled)
        power = jnp.einsum("ijyx,jiyx->yx", scaled, scaled)
        return trace**2 / jnp.where(power > 0, power, 1.0)

    def impropriety(self) -> Array:
        """Cross-band degree of impropriety ``|P_ij| / sqrt(Gamma_ii Gamma_jj)``.

        The band-pair generalization of the single-band ``|P| / Gamma``; it is
        bounded by 1 (Cauchy-Schwarz) and vanishes for statistically
        homogeneous (translation-invariant) residuals, whose quadrature pairing
        cancels the pseudo-covariance at every pair of wavelengths. Shape
        ``(w, w, y, x)``. Equal-time only.

        Returns:
            Cross-band degree of impropriety, (w, w, y, x), dimensionless.
        """
        self._require_equal_time("impropriety")
        g = jnp.real(jnp.einsum("iiyx->iyx", self.gamma_pixel_map))
        active = g > 0
        root = jnp.sqrt(jnp.where(active, g, 1.0))
        return jnp.where(
            active[:, None] & active[None, :],
            jnp.abs(self.p_pixel_map) / (root[:, None] * root[None, :]),
            0.0,
        )


class SpeckleProcess(eqx.Module):
    """One parameter set for the linear speckle process; views derive from it.

    Holds a density-amplitude FocalResponse together with the
    per-mode temporal PSD specification (knee + slope + per-mode rms), so the
    drawn histories and any future inference view (the state-space ``(A, Q)``
    of a filter) derive from the SAME parameters and cannot drift apart ("one
    parameter set, two views").

    :meth:`draw` gives the modes at the times that are asked for, as a
    ``WavefrontHistory``: a sum of cosines with amplitudes from the PSD and random
    phases. Ensembles are many draws with different keys. The history goes to the
    ``Telescope`` of a camera, and ``optixstuff.delivered_star.star_of`` makes the
    star from ``response``. The names of the modes are those of the response.

    **The moments are those of an instant.** They are of the light over that of the
    still optics, ``|e_nom + G eps|^2 - |e_nom|^2``, with the interference of the two.
    For the halo alone take a response with an ``e_nom`` of zeros. An exposure sees the
    same mean and less variance: that of the interference falls by
    :meth:`exposure_neff`, and that of the halo faster.

    All responses retain their leading wavelength axis. A response with
    no analytic law supplies its own interpolation nodes, and one history moves
    all of its channels. Use ``cross_band_moments`` for their joint statistics.

    The PSD is the SCoOB-style knee form ``(1 + (f / knee)^2)^(slope / 2)``,
    evaluated on a log-spaced frequency grid straddling the knee. ``knee_hz``
    and ``slope`` are scalars shared by every mode (one shared grid) or
    ``(m,)`` for per-mode timescales (one grid per mode, so the modes drift on
    different timescales); ``per_mode_rms`` is in the same mode units as
    ``G``'s mode coordinate.

    Spectral lines carry the quadrature weight ``S(f_j) df_j`` with
    trapezoid widths, so the synthesized autocorrelation approximates the
    continuous PSD's transform. A ``slope=-2`` (Lorentzian) process
    decorrelates as ``exp(-2 pi knee tau)``, matching the time requested
    through :meth:`from_decorrelation`.

    The synthesis is exact for the frequency band it truncates, not for the
    continuous PSD. Power below ``knee * 10**-decades_below`` is dropped, so
    the kernel stops decaying past a few decorrelation times. Equal-time
    quantities and short lags are unaffected. Finite-exposure quantities
    (:meth:`exposure_neff`, :meth:`autocorrelation`, :meth:`draw`, and the
    nonzero-lag cross-band moments) need ``decades_below`` large enough for
    the exposure length, or the analytic Ornstein-Uhlenbeck helpers such as
    :func:`ou_exposure_neff`. With the defaults (``n_freq=64``,
    ``decades_below=1.7``, ``decades_above=2.3``) the exposure-averaged
    variance at ``T = 100 tau`` is understated by about 55 to 57 percent;
    ``decades_below=9`` brings that to 1.3 to 1.6 percent, while raising
    ``n_freq`` alone does not help. A
    ``priorities.Process`` has no such limit: its histories cover all
    frequencies.

    Attributes:
        response: Complex density amplitudes and their photometric reference.
        per_mode_rms: RMS drift per mode, shape (m,), in the mode units of the response.
        knee_hz: Temporal PSD knee frequency per mode in Hz, shape (m,).
        slope: High-frequency PSD slope per mode, shape (m,).
        n_freq: Number of spectral-synthesis frequencies.
        decades_below: Frequency-grid extent below the knee, in decades.
        decades_above: Frequency-grid extent above the knee, in decades.
        per_mode_freq: True when modes have different knees or slopes, so each has its
            own frequency grid.
    """

    response: FocalResponse
    per_mode_rms: Array  # float (m,): rms drift per mode
    knee_hz: Array  # float (m,): per-mode temporal PSD knee
    slope: Array  # float (m,): per-mode high-frequency PSD slope
    n_freq: int = eqx.field(static=True)
    decades_below: float = eqx.field(static=True)
    decades_above: float = eqx.field(static=True)
    per_mode_freq: bool = eqx.field(static=True)

    @property
    def wavelengths_nm(self):
        """Table nodes, or None for a single analytic response."""
        return (
            self.response.wavelengths_nm
            if self.response.wavelength_law is None
            else None
        )

    @property
    def remainder(self) -> LinearRemainder | None:
        """The bound on the physical command displacement, if available."""
        return self.response.remainder

    def __init__(
        self,
        response: FocalResponse,
        per_mode_rms,
        knee_hz,
        *,
        slope=-2.0,
        n_freq=64,
        decades_below=1.7,
        decades_above=2.3,
        wavelengths_nm=None,
    ):
        """Build the process parameter object.

        Args:
            response: Complex density amplitudes and their photometric reference.
            per_mode_rms: Per-mode rms drift, scalar (broadcast to every
                mode) or shape ``(m,)``.
            knee_hz: Temporal PSD knee frequency in Hz
                (``1 / (2 pi tau)`` for a decorrelation time ``tau``);
                scalar (shared by every mode) or shape ``(m,)`` for
                per-mode timescales.
            slope: High-frequency PSD power-law slope. Default -2; scalar
                or shape ``(m,)`` for per-mode slopes.
            n_freq: Number of spectral-synthesis frequencies.
            decades_below: Frequency-grid extent below the knee (decades).
                Default 1.7, which puts the lowest line about 50x below the
                knee so lags out to several decorrelation times do not ring
                off the end of the grid.
            decades_above: Frequency-grid extent above the knee (decades).
            wavelengths_nm: Optional check against the response's table nodes.
        """
        self.response = response
        m = response.G.shape[-3]
        dtype = jnp.result_type(response.G.real, 0.0)
        self.per_mode_rms = jnp.broadcast_to(
            jnp.asarray(per_mode_rms, dtype=dtype), (m,)
        )
        self.knee_hz = jnp.broadcast_to(jnp.asarray(knee_hz, dtype=dtype), (m,))
        self.slope = jnp.broadcast_to(jnp.asarray(slope, dtype=dtype), (m,))
        # Per-mode frequency grids/PSDs are only needed when the modes drift
        # on different timescales or with different slopes; when they agree
        # (the scalar case) keep the single shared 1D grid, so a scalar-knee
        # process stays bit-identical to the pre-per-mode behavior.
        self.per_mode_freq = not (
            bool(jnp.all(self.knee_hz == self.knee_hz[0]))
            and bool(jnp.all(self.slope == self.slope[0]))
        )
        if wavelengths_nm is not None:
            if response.wavelength_law is not None:
                raise ValueError("chromatic ingredients require a table")
            if not np.array_equal(wavelengths_nm, response.wavelengths_nm):
                raise ValueError("wavelengths_nm must match the linearization's nodes")
        self.n_freq = n_freq
        self.decades_below = decades_below
        self.decades_above = decades_above

    def __check_init__(self):
        """Validate mode parameters, native geometry and ingredient layout."""
        if self.response.grid.unit != "lod":
            raise ValueError("speckle ingredients require their native lod grid")
        m = (self.response.G.shape[-3],)
        for name, value in (
            ("per_mode_rms", self.per_mode_rms),
            ("knee_hz", self.knee_hz),
            ("slope", self.slope),
        ):
            if value.shape != m:
                raise ValueError(
                    f"{name} has shape {value.shape}; expected {m} to match "
                    "G's mode axis"
                )

    @classmethod
    def from_decorrelation(
        cls,
        response: FocalResponse,
        *,
        decorr_hours,
        total_rms,
        **kwargs,
    ):
        """Parameterize by decorrelation time and a total WFE budget.

        The knee is ``1 / (2 pi tau)`` so the field decorrelates over roughly
        ``decorr_hours``, and the budget is split evenly over the modes
        (``per_mode_rms = total_rms / sqrt(m)``; rms adds in quadrature).

        Args:
            response: Complex density amplitudes and their photometric reference.
            decorr_hours: Decorrelation time in hours.
            total_rms: Total WFE budget, split evenly over the modes, in the mode units
                of the response.
            **kwargs: Forwarded to the ``SpeckleProcess`` constructor.

        Returns:
            The process parameter object.
        """
        tau_s = decorr_hours * 3600.0
        m = response.G.shape[-3]
        return cls(
            response,
            total_rms / jnp.sqrt(float(m)),
            1.0 / (2.0 * jnp.pi * tau_s),
            **kwargs,
        )

    def frequencies_hz(self) -> Array:
        """The log-spaced spectral-synthesis frequency grid.

        Shape ``(f,)`` when every mode shares one knee and slope (one grid
        straddling the common knee, the default), or ``(m, f)`` when the
        modes carry per-mode timescales (one grid straddling each mode's own
        knee).

        Returns:
            Log-spaced synthesis frequencies in Hz, shape (f,) or (m, f).
        """
        base = like(10.0, self.knee_hz)
        if not self.per_mode_freq:
            log_knee = jnp.log10(self.knee_hz[0])
            return jnp.logspace(
                log_knee - self.decades_below,
                log_knee + self.decades_above,
                self.n_freq,
                base=base,
            )
        return self._mode_frequencies()

    def _mode_frequencies(self):
        """Keep fitted modes independent even when their initial values agree."""
        base = like(10.0, self.knee_hz)
        log_knee = jnp.log10(self.knee_hz)
        return jax.vmap(
            lambda lk: jnp.logspace(
                lk - self.decades_below, lk + self.decades_above, self.n_freq, base=base
            )
        )(log_knee)  # (m, f)

    def psd(self, frequencies_hz) -> Array:
        """Temporal PSD (knee form) evaluated at ``frequencies_hz``.

        Follows the grid rank: a ``(f,)`` grid uses the shared knee/slope
        and returns ``(f,)``; an ``(m, f)`` grid uses each mode's own
        knee/slope and returns ``(m, f)``.

        Args:
            frequencies_hz: Frequencies in Hz, shape (f,) or (m, f).

        Returns:
            Temporal PSD values at those frequencies, with the shape of the input.
        """
        f = jnp.asarray(frequencies_hz)
        if f.ndim >= 2:
            knee = self.knee_hz[:, None]
            slope = self.slope[:, None]
        else:
            knee = self.knee_hz[0]
            slope = self.slope[0]
        return (1.0 + (f / knee) ** 2) ** (slope / 2.0)

    def _lines(self):
        """Resolve each mode separately for fits and draws."""
        f = self._mode_frequencies()
        return f, self.psd(f) * trapezoid_weights(f)

    def line_weights(self) -> Array:
        """Per-line spectral power weights, shape ``(m, f)``.

        The spectral-synthesis coefficient of line ``j`` carries mean power
        proportional to this weight before per-draw normalization. Fixed-rms
        draws use the expectation of normalized random powers instead.
        The weight is the trapezoid quadrature element ``S(f_j) df_j``
        of ``int S(f) df``.

        Returned unnormalized (callers divide by the sum), and always
        broadcast to the full ``(m, f)`` mode axis.

        Returns:
            Unnormalized per-line spectral power weights, shape (m, f).
        """
        _, weights = self._lines()
        return jnp.broadcast_to(weights, (self.response.G.shape[-3], self.n_freq))

    def _line_average(self, times, kernel, renormalized):
        """Average over the expected fraction of power in each line."""
        f, weights = self._lines()
        if renormalized:
            # For independent standard normals, integrate the Laplace transform
            # of 1/sum(w Z^2) on a log grid to get E[w_i Z_i^2 / sum(w Z^2)].
            def fractions(w):
                w = w / w.sum()
                u = jnp.linspace(-32.0, 48.0, 321, dtype=w.dtype)
                q = w[:, None] * jnp.exp(u)
                kernel_mass = jnp.exp(-0.5 * jnp.log1p(2 * q).sum(axis=0))
                return jnp.trapezoid(q / (1 + 2 * q) * kernel_mass, u, axis=-1)

            weights = jax.lax.map(fractions, weights)
        t = like(times, f)
        values = kernel(f[..., None], t.reshape(-1))
        total = jnp.sum(weights[..., None] * values, axis=-2)
        average = total / jnp.sum(weights, axis=-1, keepdims=True)
        result = average.reshape((*f.shape[:-1], *t.shape))
        return jnp.broadcast_to(result, (self.response.G.shape[-3], *t.shape))

    def autocorrelation(self, lag_s, *, renormalized=True) -> Array:
        """Realized modal autocorrelation ``rho(tau)`` of the synthesis.

        The spectral synthesis makes each mode's realized autocorrelation
        ``rho_k(tau) = sum_j w_kj cos(2 pi f_kj tau) / sum_j w_kj`` for the
        expected line power fractions. This is the generator's
        temporal kernel AS BUILT -- the quantity that sets decorrelation
        times, ADI floors, and any two-time statistic -- so it is worth
        checking against the continuous transform of the PSD it names rather
        than assuming they agree.

        For ``slope=-2`` (a Lorentzian PSD) the continuous target is the
        Ornstein-Uhlenbeck kernel ``exp(-2 pi knee tau)``, which the
        synthesis reproduces over the lags its grid
        spans.

        Args:
            renormalized: Use fixed-rms shares, or False for Gaussian weights.
            lag_s: Lag ``tau`` in seconds; scalar or array, broadcast against
                the mode axis.

        Returns:
            ``rho`` with shape ``(m,) + jnp.shape(lag_s)``.
        """
        return self._line_average(
            lag_s, lambda f, t: jnp.cos(2.0 * jnp.pi * f * t), renormalized
        )

    def exposure_neff(self, exposure_s, *, renormalized=True) -> Array:
        """Independent realizations a mode averages over in one exposure.

        A detector integrates, so the quantity a frame carries is the
        exposure-averaged coefficient, not an instantaneous one. Averaging a
        stationary process over a window of length ``T`` suppresses its
        variance by the factor

            1 / N_eff = (2 / T^2) int_0^T (T - tau) rho(tau) dtau,

        which for this synthesis' line spectrum is exactly
        ``sum_j w_kj sinc^2(f_kj T) / sum_j w_kj`` (``sinc(x) =
        sin(pi x) / (pi x)``) with expected power shares. The time
        integral of each line is analytic.

        Read it as a regime test rather than a correction factor. ``N_eff``
        near 1 means the exposure is short against the mode's decorrelation
        time, the field is effectively frozen, and one instant IS the exposure.
        Large ``N_eff`` means the exposure averages over many independent
        speckle realizations, so an instant overstates the fluctuation by
        ``sqrt(N_eff)``.

        For fixed-rms draws the expected shares are integrated numerically.
        As in :meth:`autocorrelation`, the finite line sum
        stops decaying past a few decorrelation times, so against the
        Lorentzian a ``slope=-2`` process names -- exact factor
        ``2(u - 1 + e^-u) / u^2`` at ``u = T / tau`` -- it agrees to a percent
        out to about one ``tau``, to ten percent at ten, and is about twice
        optimistic by a hundred. For exposures that long, generate an explicit
        trajectory whose kernel is exact at every lag rather than trusting
        either number.

        Args:
            renormalized: Use fixed-rms shares, or False for Gaussian weights.
            exposure_s: Exposure length in seconds; scalar or array,
                broadcast against the mode axis.

        Returns:
            ``N_eff`` with shape ``(m,) + jnp.shape(exposure_s)``.
        """
        reduction = self._line_average(
            exposure_s, lambda f, t: jnp.sinc(f * t) ** 2, renormalized
        )
        return 1.0 / reduction

    def draw(self, key, times_s, *, renormalize=True) -> WavefrontHistory:
        """Draw the modes of the wavefront at some times.

        A history is the wavefront at these instants, so it says nothing finer than
        they do. The path is one function of time: with the same key, other times are
        other samples of the same path. Independent keys give independent paths.

        **How fine the times have to be.** Between two of them the history puts the
        light on a line. That is right on average at any step, and one exposure errs
        by chance. For the default spectrum, and ``tau = 1 / (2 pi knee_hz)`` of the
        mode with the shortest memory, a step of ``tau / 30`` keeps the mean light of
        an exposure that lasts one ``tau`` to 1 percent (rms, for one mode alone). An
        exposure of ten ``tau`` allows ``tau / 20``. A coarse step ``h`` errs by
        ``sqrt(2 / (3 tau T)) h`` over an exposure ``T``: 8 percent at ``tau / 10`` for
        one ``tau``.

        **``renormalize``** selects the statistics of the draw:

        - ``True`` (default): Gaussian amplitudes with the shape of the PSD, scaled so
          that the lines of each mode have EXACTLY ``per_mode_rms[k]`` together
          (``0.5 sum_j a_kj^2 = rms_k^2``). This is the rms over the whole path, and
          not over the times asked for: a table that lasts 1, 10 or 100 memories
          has on average 0.52, 0.91 or 0.995 of it about its own mean (default
          spectrum), and its mean square scatters by 1.0, 0.38 or 0.08 of
          ``rms_k^2`` between draws. Forcing every short table to the same rms would
          hide the slow part of the drift. The scaling makes the fourth moment
          sub-Gaussian by order ``1 / N_eff`` (see :meth:`moments`).
        - ``False``: a circularly-symmetric complex-normal spectrum (Rayleigh
          amplitudes, PSD-weighted so the ENSEMBLE ``Var[eps_k] = rms_k^2``).
          The equal-time modal coefficients are then exactly Gaussian, so the
          ensemble is the exact improper-Gaussian process :meth:`moments`
          describes -- the oracle-exact draw.

        Args:
            key: JAX random key; independent keys give independent realizations.
            times_s: Times in seconds from the epoch of the scene, which grow. Two or
                more.
            renormalize: True gives the lines of each mode exactly its rms in every
                draw; False draws the exact improper-Gaussian ensemble.

        Returns:
            The modes at these times, with the names of ``response`` and in its unit.
        """
        times = as_float_leaf(times_s)
        shape = (self.response.G.shape[-3], self.n_freq)
        f, weights = (jnp.broadcast_to(x, shape) for x in self._lines())
        rms = self.per_mode_rms[:, None]
        draw = self._draw_renormalized if renormalize else self._draw_gaussian

        def path(lines):
            hertz, amplitudes, phases = (like(x, times) for x in lines)
            turns = hertz * times[:, None]
            return jnp.cos(2.0 * jnp.pi * turns + phases) @ amplitudes

        nm = jax.lax.map(path, (f, *draw(key, weights, rms, shape))).T
        return WavefrontHistory(self.response.names, times, nm, held="linear")

    @staticmethod
    def _draw_renormalized(key, power, rms, shape):
        """Amplitudes and phases of the draw that fixes each mode's rms exactly."""
        dtype = power.dtype
        k_amp, k_phase = jax.random.split(key)
        amp = jnp.sqrt(power) * jax.random.normal(k_amp, shape, dtype=dtype)
        amp = amp * (rms / jnp.sqrt(0.5 * jnp.sum(amp**2, axis=1, keepdims=True)))
        phases = jax.random.uniform(
            k_phase,
            shape,
            dtype=dtype,
            minval=like(0.0, power),
            maxval=like(2.0 * jnp.pi, power),
        )
        return amp, phases

    @staticmethod
    def _draw_gaussian(key, power, rms, shape):
        """Amplitudes and phases of the exact improper-Gaussian ensemble draw."""
        dtype = power.dtype
        # weights sum to 2 over frequency, the amplitude-squared convention
        # that gives ensemble Var[eps_k] = rms_k^2 (matches the correlated
        # spectral draw in the tiptilt family, here for diagonal covariance).
        weights = 2.0 * power / jnp.sum(power, axis=1, keepdims=True)
        k_real, k_imag = jax.random.split(key)
        z = (
            jax.random.normal(k_real, shape, dtype=dtype)
            + 1j * jax.random.normal(k_imag, shape, dtype=dtype)
        ) / jnp.sqrt(like(2.0, power))
        c = jnp.sqrt(weights) * rms * z
        return jnp.abs(c), jnp.angle(c)

    def renormalization_kurtosis(self, n_points=4000) -> Array:
        """Closed-form excess kurtosis of the ``renormalize=True`` modal draw.

        The renormalized draw of mode ``k`` is
        ``eps_k = rms_k sqrt(2) sum_j omega_kj cos(theta_kj)`` with ``omega``
        the unit-normalized vector of weight-shaped Gaussian amplitudes, so
        the per-draw rms constraint makes the marginal sub-Gaussian with
        excess kurtosis ``kappa_k = -(3/2) E[sum_j omega_kj^4]`` where, for
        line weights ``s_j`` (:meth:`line_weights`, any overall scale),

            E[sum_j omega^4] = 3 int_0^inf t prod_l (1 + 2 s_l t)^{-1/2}
                                 sum_j s_j^2 (1 + 2 s_j t)^{-2} dt,

        evaluated here as a 1D log-grid quadrature. Equal weights recover
        the uniform-sphere value ``-9 / (2 (F + 2))`` for ``F`` frequencies.
        The draw's odd moments vanish (the phases are symmetric), so this is
        the only non-Gaussian correction :meth:`moments` needs for a
        ``renormalize=True`` ensemble.

        Args:
            n_points: Quadrature points for the log-grid integral.

        Returns:
            Excess kurtosis per mode, shape ``(m,)`` (identical entries when
            every mode shares one frequency grid).
        """
        _, weights = self._lines()

        def kappa_of(s):
            s = s / jnp.max(s)
            t = jnp.logspace(-8.0, 10.0, n_points)
            st = s[:, None] * t[None, :]
            log_prod = -0.5 * jnp.sum(jnp.log1p(2.0 * st), axis=0)
            inner = jnp.sum(s[:, None] ** 2 / (1.0 + 2.0 * st) ** 2, axis=0)
            integrand = t**2 * jnp.exp(log_prod) * inner  # dt = t dlog(t)
            return -1.5 * 3.0 * jnp.trapezoid(integrand, jnp.log(t))

        return jax.lax.map(kappa_of, weights)

    def photometry(self, *, telescope_peak=None, unity_tol=1e-6) -> "Photometry":
        """Report the photometric primitives, the derived divisor, and guards.

        A host-side diagnostic, **not** jit-compatible: it inspects values to
        decide whether to warn. Call it once when wiring a process up, not on
        a hot path.

        The failure mode this exists to catch is silent. ``input_energy`` and
        a peak intensity are both "a number describing how bright the star
        is", they differ by a factor of order ten to a hundred, and a process
        built with the wrong one runs perfectly happily while every contrast
        it reports is wrong by that factor. Two checks are applied:

        - **Energy conservation** (rigorous). The energy in ``e_nom``, which
          is ``sum |e_nom|^2 * grid.pixel_area``, cannot exceed the energy
          that entered. A ratio above 1 proves ``input_energy`` is not a total
          energy. For a coronagraph the honest value is far below 1, since
          the stop discards most of the starlight and the stored grid is a
          crop of the focal plane.
        - **Degenerate contrast scale** (heuristic, needs ``telescope_peak``).
          If ``input_energy / (telescope_peak * grid.pixel_area)`` is exactly 1, then
          ``input_energy`` was almost certainly obtained as
          ``telescope_peak * grid.pixel_area`` rather than measured. The star of
          a camera and the moments would then be contrasts, where their readers
          take them for shares of the star's light.

        Args:
            telescope_peak: Peak intensity density of the unocculted
                telescope PSF on this field's grid, from
                :func:`telescope_peak`. Enables ``contrast_scale`` and the
                second guard.
            unity_tol: Relative tolerance for the degenerate-scale check.

        Returns:
            A :class:`Photometry` report; ``warnings`` is empty when both
            checks pass.
        """
        energy = self.response.input_energy
        nominal = self.response.e_nom
        if self.wavelengths_nm is None:
            energy, nominal = energy[0], nominal[0]
        du2 = self.response.grid.pixel_area
        e_energy = jnp.sum(jnp.abs(nominal) ** 2, axis=(-2, -1)) * du2
        flux_fraction = e_energy / energy
        contrast_scale = (
            None
            if telescope_peak is None
            else energy / (self.response.grid.pixel_area * telescope_peak)
        )

        warnings: list[str] = []
        worst = float(jnp.max(flux_fraction))
        if worst > 1.0:
            warnings.append(
                f"the nominal field already carries {worst:.3g}x the stated "
                "input_energy, which is not physically possible: input_energy "
                "must be the TOTAL energy of the field entering the "
                "coronagraph (FocalResponse.input_energy), not a peak intensity"
            )
        if contrast_scale is not None and bool(
            jnp.all(jnp.abs(contrast_scale - 1.0) <= unity_tol)
        ):
            warnings.append(
                "input_energy / peak-pixel energy is 1, so input_energy looks "
                "like telescope_peak * grid.pixel_area rather than a "
                "measured energy; the moments and the star would then be "
                "contrasts, where a share of the star's light is expected. Pass "
                "the real input energy, and multiply by contrast_scale wherever "
                "contrast is wanted"
            )

        return Photometry(
            input_energy=energy,
            grid=self.response.grid,
            e_nom_flux_fraction=flux_fraction,
            contrast_scale=contrast_scale,
            warnings=tuple(warnings),
        )

    def moments(self, *, mask=None, renormalized=False) -> "SpeckleMoments":
        """Closed-form ensemble moments of the light at an instant.

        The delta is the light of the star over that of the still optics, as a
        fraction of the light that entered, per pixel.

        Implements the improper (non-circular) complex-Gaussian moment
        theorem for the diagonal modal covariance ``C_a = diag(rms_k^2)``:
        per focal-plane pixel, with ``Gamma = sum_k rms_k^2 |g_pixel_k|^2``,
        ``P = sum_k rms_k^2 g_pixel_k^2``, ``I_C = |e_nom|^2 * grid.pixel_area``,
        ``phi_C = angle(e_nom)`` and pinning-quadrature variance
        ``Var(X) = (Gamma + Re[P e^{-2 i phi_C}]) / 2``::

            E[delta]   = Gamma / norm
            Var[delta] = (4 I_C Var(X) + Gamma^2 + |P|^2) / norm^2

        These are EXACT for a ``renormalize=False``
        ensemble (Gaussian modal coefficients). A ``renormalize=True``
        ensemble is sub-Gaussian; ``renormalized=True`` adds its closed-form
        correction ``sum_k kappa_k rms_k^4 |g_k|^4 / norm^2`` to the
        speckle-speckle term, with ``kappa_k`` from
        :meth:`renormalization_kurtosis` (no ensemble needed).

        Args:
            mask: Optional boolean dark-zone mask over the focal grid; when
                given the result also carries the annulus-averaged mean and
                variance (mask-weighted means of the maps).
            renormalized: Predict a ``renormalize=True`` ensemble (per-draw
                rms exact) instead of the exact-Gaussian ``renormalize=False``
                ensemble. Default ``False``.

        Returns:
            A :class:`SpeckleMoments` with the per-pixel maps (and the annulus
            reductions when ``mask`` is given).
        """
        if self.wavelengths_nm is not None:
            raise NotImplementedError(
                "moments is monochromatic; select a channel's (e_nom, G) "
                "first, or use cross_band_moments for the joint band "
                "statistics"
            )
        e_pixel, g_pixel = self.response.per_pixel()
        e_pixel, g_pixel = e_pixel[0], g_pixel[0]
        rms2 = self.per_mode_rms**2
        gamma = jnp.einsum("k,kyx->yx", rms2, jnp.abs(g_pixel) ** 2)
        p = jnp.einsum("k,kyx->yx", rms2, g_pixel**2)
        i_c = jnp.abs(e_pixel) ** 2
        phi_c = jnp.angle(e_pixel)
        var_x = 0.5 * (gamma + jnp.real(p * jnp.exp(-2j * phi_c)))
        norm = self.response.input_energy[0]
        mean_map = gamma / norm
        var_map = (4.0 * i_c * var_x + gamma**2 + jnp.abs(p) ** 2) / norm**2
        if renormalized:
            kappa = self.renormalization_kurtosis()
            var_map = var_map + (
                jnp.einsum("k,kyx->yx", kappa * rms2**2, jnp.abs(g_pixel) ** 4)
                / norm**2
            )
        annulus_mean = annulus_var = None
        if mask is not None:
            w = like(mask, mean_map)
            denom = jnp.sum(w)
            annulus_mean = jnp.sum(mean_map * w) / denom
            annulus_var = jnp.sum(var_map * w) / denom
        return SpeckleMoments(
            grid=self.response.grid,
            mean_map=mean_map,
            var_map=var_map,
            gamma_pixel_map=gamma,
            p_pixel_map=p,
            var_x_pixel_map=var_x,
            annulus_mean=annulus_mean,
            annulus_var=annulus_var,
        )

    def cross_band_moments(
        self, *, mask=None, tau_s=0.0, renormalized=False
    ) -> "CrossBandMoments":
        """Exact joint band-pair moments of a chromatic process.

        Because every wavelength channel is driven by the SAME real mode
        trajectory, the channels are one jointly improper complex Gaussian
        field; this returns its complete per-pixel second-order description
        (see :class:`CrossBandMoments` for the formulas). The result scales
        as ``w^2 * y * x`` in memory -- about 40 MB of complex kernels for
        six channels on a 256 x 256 grid; pass wide-band, fine grids through
        ``mask``-reduced or per-pair workflows if that grows too large.

        Args:
            mask: Optional boolean dark-zone mask over the focal grid; when
                given the result also carries the mask-averaged mean ``(w,)``
                and covariance ``(w, w)``.
            tau_s: Two-time lag in seconds. The returned ``cov_map`` is then
                ``Cov[delta_i(t), delta_j(t + tau_s)]``: both kernels carry
                the per-mode synthesis autocorrelation ``rho_k(tau_s)``
                (:meth:`autocorrelation`), which is exactly 1 at lag 0.
            renormalized: Add the closed-form sub-Gaussian correction for a
                ``renormalize=True`` ensemble (per-draw rms exact), the
                cross-band mirror of ``moments(renormalized=True)``:
                ``sum_k kappa_k rms_k^4 |G_k(i)|^2 |G_k(j)|^2``. Equal-time
                only; raises with a nonzero ``tau_s``. Default ``False``
                (the exact-Gaussian ``renormalize=False`` ensemble).

        Returns:
            A :class:`CrossBandMoments` with the per-pixel maps (and the
            annulus reductions when ``mask`` is given).

        Raises:
            ValueError: On a monochromatic process (use :meth:`moments`).
            NotImplementedError: For ``renormalized=True`` with ``tau_s != 0``.
        """
        if self.wavelengths_nm is None:
            raise ValueError(
                "cross_band_moments needs a chromatic process (wavelengths_nm "
                "set); use moments for a monochromatic one"
            )
        if renormalized and tau_s != 0.0:
            raise NotImplementedError(
                "the renormalization correction is equal-time only; pass "
                "tau_s=0.0 or renormalized=False"
            )
        e_pixel, g_pixel = self.response.per_pixel()
        rms2 = self.per_mode_rms**2
        damped = rms2 * self.autocorrelation(tau_s, renormalized=False)
        gamma = jnp.einsum("m,imyx,jmyx->ijyx", damped, g_pixel, jnp.conj(g_pixel))
        p = jnp.einsum("m,imyx,jmyx->ijyx", damped, g_pixel, g_pixel)
        w = self.wavelengths_nm.shape[0]
        norms = jnp.broadcast_to(self.response.input_energy, (w,))
        denom = norms[:, None, None, None] * norms[None, :, None, None]
        a_i, a_j = jnp.conj(e_pixel)[:, None], e_pixel[None, :]
        cov = jnp.abs(gamma) ** 2 + jnp.abs(p) ** 2
        cov = cov + 2.0 * jnp.real(a_i * a_j * gamma + a_i * jnp.conj(a_j) * p)
        if renormalized:
            cov = cov + jnp.einsum(
                "m,imyx,jmyx->ijyx",
                self.renormalization_kurtosis() * rms2**2,
                jnp.abs(g_pixel) ** 2,
                jnp.abs(g_pixel) ** 2,
            )
        cov = cov / denom
        mean = (
            jnp.einsum("m,wmyx->wyx", rms2, jnp.abs(g_pixel) ** 2)
            / norms[:, None, None]
        )
        annulus_mean = annulus_cov = None
        if mask is not None:
            weights = like(mask, mean)
            total = jnp.sum(weights)
            annulus_mean = jnp.einsum("wyx,yx->w", mean, weights) / total
            annulus_cov = jnp.einsum("ijyx,yx->ij", cov, weights) / total
        return CrossBandMoments(
            grid=self.response.grid,
            mean_map=mean,
            cov_map=cov,
            gamma_pixel_map=gamma,
            p_pixel_map=p,
            tau_s=float(tau_s),
            annulus_mean=annulus_mean,
            annulus_cov=annulus_cov,
        )

    def joint_covariance(self, mask, *, tau_s=0.0) -> Array:
        """The full joint covariance over (band, pixel) pairs on a pixel set.

        The per-pixel maps of :meth:`cross_band_moments` are the coincident
        diagonal of the complete two-point object; spatio-spectral statistics
        (band-weighted aperture sums, matched filters across channels) need
        the cross-pixel terms too. This returns
        ``Cov[delta(band i, pixel p, t), delta(band j, pixel q, t + tau_s)]``
        with shape ``(w, p, w, p)`` over the ``mask`` pixels in raster order.
        Memory scales as ``(w * p)^2``, so the selection is capped at
        ``w * p <= 4096``. Like :meth:`cross_band_moments` with
        ``renormalized=False`` (the default), this describes the exact-Gaussian
        ``renormalize=False`` ensemble; there is no renormalized-ensemble
        variant of this method.

        Args:
            mask: Boolean array over the focal grid selecting the pixels;
                must be concrete (the selection happens host-side, so this
                method is not jittable). Must match the focal grid shape.
            tau_s: Two-time lag in seconds, as in :meth:`cross_band_moments`.

        Returns:
            The real covariance array, shape ``(w, p, w, p)``.

        Raises:
            ValueError: On a monochromatic process, when ``w * p`` exceeds
                4096, or when ``mask``'s shape does not match the focal grid.
        """
        if self.wavelengths_nm is None:
            raise ValueError(
                "joint_covariance needs a chromatic process (wavelengths_nm "
                "set); use moments for a monochromatic one"
            )
        rows, cols = np.nonzero(np.asarray(mask))
        w = self.wavelengths_nm.shape[0]
        if w * rows.size > 4096:
            raise ValueError(
                f"w * p = {w * rows.size} exceeds the 4096 cap; the "
                "(w p) x (w p) covariance would be too large -- select fewer "
                "pixels"
            )
        if tuple(np.shape(mask)) != tuple(self.response.G.shape[-2:]):
            raise ValueError(
                f"mask shape {tuple(np.shape(mask))} does not match the focal "
                f"grid {tuple(self.response.G.shape[-2:])}"
            )
        e, g = self.response.per_pixel(pixels=(rows, cols))
        damped = self.per_mode_rms**2 * self.autocorrelation(tau_s, renormalized=False)
        gamma = jnp.einsum("m,imp,jmq->ipjq", damped, g, jnp.conj(g))
        p_kern = jnp.einsum("m,imp,jmq->ipjq", damped, g, g)
        a_i, a_j = jnp.conj(e)[:, :, None, None], e[None, None, :, :]
        cov = jnp.abs(gamma) ** 2 + jnp.abs(p_kern) ** 2
        cov = cov + 2.0 * jnp.real(a_i * a_j * gamma + a_i * jnp.conj(a_j) * p_kern)
        norms = jnp.broadcast_to(self.response.input_energy, (w,))
        return cov / (norms[:, None, None, None] * norms[None, None, :, None])
