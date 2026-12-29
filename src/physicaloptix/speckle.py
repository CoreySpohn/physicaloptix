"""A dark hole that boils: how the modes of a wavefront wander, and the light of it.

``SpeckleProcess`` holds the linear response of a path and the drift of its modes, a
``priorities.Process``. It draws a ``WavefrontHistory``, and states the mean and the
variance of the starlight in closed form::

    process = linearize(path, field, basis, wavelength_nm=550.0).to_speckle_process(
        decorr_hours=2.0, total_rms=0.1
    )
    history = process.draw(key, times_s)
    star = star_of(process.response, rest, reach_nm=0.5)

An observatory with this star as its optic and this history on its telescope makes
images and frames of the hole. ``star_of`` is that of ``optixstuff.delivered_star``.
"""

from dataclasses import dataclass, replace
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.precision import like
from jaxtyping import Array
from optixstuff import FocalResponse, LinearRemainder
from optixstuff.grids import PixelGrid
from optixstuff.history import WavefrontHistory
from priorities import Process

from physicaloptix.transforms.fraunhofer import Fraunhofer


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
        gamma_pixel_map: ``Gamma`` per pixel, the mean light of the drift alone, real
            and nonnegative.
        p_pixel_map: ``P`` per pixel, the complex pseudo-covariance.
        var_x_pixel_map: Var(X) per pixel, the pinning-quadrature variance.
        annulus_mean: Mask-averaged E[delta], or None when no mask was given.
        annulus_var: Mask-averaged Var[delta], or None when no mask was given.
    """

    grid: PixelGrid
    mean_map: Array  # E[delta] per pixel (flux-fraction units)
    var_map: Array  # Var[delta] per pixel (flux-fraction units^2)
    gamma_pixel_map: Array  # Gamma (real, >= 0)
    p_pixel_map: Array  # P (complex pseudo-covariance)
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

        Gamma_ij = sum_kl C_kl(tau) G_k(i) conj(G_l(j))
        P_ij     = sum_kl C_kl(tau) G_k(i) G_l(j)

    where ``C_kl(tau)`` is the covariance of mode ``k`` with mode ``l`` a time ``tau``
    later. Without noise that modes share it is ``rms_k^2 rho_k(tau)`` for ``k = l`` and
    zero otherwise.

    (``P`` is the pseudo-covariance -- the phase-sensitive correlation of the
    improper complex Gaussian field; it vanishes for circular statistics but
    not in general) and the intensity-level covariance is the complex Gaussian
    moment theorem, exact and noncentral::

        N_i N_j Cov[delta_i, delta_j] = |Gamma_ij|^2 + |P_ij|^2
            + 2 Re[conj(A_i) A_j Gamma_ij + conj(A_i) conj(A_j) P_ij]

    with ``A_i = e_nom[i] * sqrt(grid.pixel_area)`` and ``N_i = input_energy[i]``.
    ``tau_s`` is the lag both kernels are damped by. The equal-time container has
    ``tau_s = 0.0``, and its band-diagonal reproduces the per-channel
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
        diagonal is 1 where the variance is positive. This view requires
        zero lag because a lagged diagonal does not give the variance.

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
        correlated, the channel count when they are uncorrelated with equal
        positive variances. Bounded by the covariance rank, which the shared mode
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
    """A dark hole whose wavefront drifts: a linear response, and the law of the modes.

    The drift is a ``priorities.Process`` with the names of the modes of the response,
    in their order and unit. The histories, the moments here and the belief of a filter
    all read that one object, so they cannot drift apart. ``Process.from_knee`` makes it
    for a spectrum with a knee and any slope from -4 to -1, ``Process.from_covariance``
    for modes that are pushed together. Ask it for what concerns the modes alone::

        process.drift.correlation(lag_s)  # how alike each mode is to itself
        process.drift.covariance([0.0], [exposure_s])  # of their means in an exposure

    :meth:`draw` gives the modes at the times that are asked for, as a
    ``WavefrontHistory``. Ensembles are many draws with different keys. The history goes
    to the ``Telescope`` of a camera, and ``optixstuff.delivered_star.star_of`` makes
    the star from ``response``.

    **The moments are those of an instant.** They are of the light over that of the
    still optics, ``|e_nom + G eps|^2 - |e_nom|^2``, with the interference of the two.
    For the halo alone take a response with an ``e_nom`` of zeros. An exposure sees the
    same mean and less variance: that of the interference falls as the variance of the
    mean of the modes over it does, and that of the halo faster.

    All responses retain their leading wavelength axis. A response with
    no analytic law supplies its own interpolation nodes, and one history moves
    all of its channels. Use ``cross_band_moments`` for their joint statistics.

    Attributes:
        response: Complex density amplitudes and their photometric reference.
        drift: How the modes of the response move by themselves.
    """

    response: FocalResponse
    drift: Process

    def __check_init__(self):
        """Refuse a drift of other modes, or a response on another kind of grid."""
        if self.response.grid.unit != "lod":
            raise ValueError("speckle ingredients require their native lod grid")
        if self.drift.names != self.response.names:
            raise ValueError(
                f"the drift moves {self.drift.names}, and the response knows "
                f"{self.response.names}: both need the same modes in the same order"
            )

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

    def _modal_covariance(self, tau_s=0.0) -> Array:
        """Covariance of each mode now with each mode a time later, ``(m, m)``."""
        apart = self.drift.covariance([0.0, tau_s])[0, :, 1]
        return like(apart, self.response.G.real)

    def draw(self, key, times_s) -> WavefrontHistory:
        """Draw the modes of the wavefront at some times.

        A history is the wavefront at these instants, so it says nothing finer than
        they do. The step from one to the next is exact at any distance, and the modes
        are normal numbers with the variance and the memory of the drift. Independent
        keys give independent histories, and so do other times: ``drift.path(key)`` is
        one history that can be read at any time and over any window.

        **How fine the times have to be.** Between two of them the history puts the
        light on a line. That is right on average at any step, and one exposure errs
        by chance. For a slope of -2, and ``tau = 1 / (2 pi knee_hz)`` of the
        mode with the shortest memory, a step of ``tau / 80`` keeps the mean light of
        an exposure that lasts one ``tau`` to 1 percent (rms, for one mode alone). An
        exposure of ten ``tau`` allows ``tau / 26``. A coarse step ``h`` errs by
        ``sqrt(2 / (3 tau T)) h`` over an exposure ``T``: 8 percent at ``tau / 10`` for
        one ``tau``.

        Args:
            key: JAX random key; independent keys give independent realizations.
            times_s: Times in seconds from the epoch of the scene, which grow. Two or
                more.

        Returns:
            The modes at these times, with the names of ``response`` and in its unit.
        """
        nm = self.drift.sample(key, times_s)
        return WavefrontHistory(self.response.names, times_s, nm, held="linear")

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

    def moments(self, *, mask=None) -> "SpeckleMoments":
        """Closed-form ensemble moments of the light at an instant.

        The delta is the light of the star over that of the still optics, as a
        fraction of the light that entered, per pixel.

        Implements the improper (non-circular) complex-Gaussian moment
        theorem for the covariance ``C`` of the modes at an instant, which is
        ``diag(rms_k^2)`` unless modes share noise or pieces:
        per focal-plane pixel, with ``Gamma = sum_kl C_kl g_pixel_k conj(g_pixel_l)``,
        ``P = sum_kl C_kl g_pixel_k g_pixel_l``, ``I_C = |e_nom|^2 * grid.pixel_area``,
        ``phi_C = angle(e_nom)`` and pinning-quadrature variance
        ``Var(X) = (Gamma + Re[P e^{-2 i phi_C}]) / 2``::

            E[delta]   = Gamma / norm
            Var[delta] = (4 I_C Var(X) + Gamma^2 + |P|^2) / norm^2

        These are exact, because the modes are normal numbers at any instant.

        Args:
            mask: Optional boolean dark-zone mask over the focal grid; when
                given the result also carries the annulus-averaged mean and
                variance (mask-weighted means of the maps).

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
        return _moments(self, mask)

    def _moments(self, mask):
        e_pixel, g_pixel = self.response.per_pixel()
        e_pixel, g_pixel = e_pixel[0], g_pixel[0]
        moved = jnp.einsum("kl,lyx->kyx", self._modal_covariance(), g_pixel)
        gamma = jnp.real(jnp.sum(moved * jnp.conj(g_pixel), axis=0))
        p = jnp.sum(moved * g_pixel, axis=0)
        # Project before squaring to retain a weak quadrature. At a null
        # report the real quadrature, as for zero nominal phase.
        reference = jnp.where(e_pixel == 0, 1.0, e_pixel)
        direction = jnp.conj(reference) / jnp.abs(reference)
        var_x = jnp.sum((direction * g_pixel).real * (direction * moved).real, axis=0)
        pinning = jnp.sum(
            (jnp.conj(e_pixel) * g_pixel).real * (jnp.conj(e_pixel) * moved).real,
            axis=0,
        )
        norm = self.response.input_energy[0]
        mean_map = gamma / norm
        var_map = (4.0 * pinning + gamma**2 + jnp.abs(p) ** 2) / norm**2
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

    def cross_band_moments(self, *, mask=None, tau_s=0.0) -> "CrossBandMoments":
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
                ``Cov[delta_i(t), delta_j(t + tau_s)]``: both kernels carry the
                covariance of the modes now with the modes a time later.

        Returns:
            A :class:`CrossBandMoments` with the per-pixel maps (and the
            annulus reductions when ``mask`` is given).

        Raises:
            ValueError: On a monochromatic process (use :meth:`moments`).
        """
        if self.wavelengths_nm is None:
            raise ValueError(
                "cross_band_moments needs a chromatic process (wavelengths_nm "
                "set); use moments for a monochromatic one"
            )
        lag = like(tau_s, self.drift.sigma)
        return replace(_cross_band_moments(self, mask, lag), tau_s=float(tau_s))

    def _cross_band_moments(self, mask, tau_s):
        e_pixel, g_pixel = self.response.per_pixel()
        later = jnp.einsum("kl,jlyx->jkyx", self._modal_covariance(tau_s), g_pixel)
        gamma = jnp.einsum("ikyx,jkyx->ijyx", g_pixel, jnp.conj(later))
        p = jnp.einsum("ikyx,jkyx->ijyx", g_pixel, later)
        w = self.wavelengths_nm.shape[0]
        norms = jnp.broadcast_to(self.response.input_energy, (w,))
        denom = norms[:, None, None, None] * norms[None, :, None, None]
        # Contract the real interference coefficients directly. The two
        # complex covariance terms can cancel almost completely.
        reference = jnp.conj(e_pixel)[:, None]
        cov = jnp.abs(gamma) ** 2 + jnp.abs(p) ** 2
        cov += 4.0 * jnp.einsum(
            "ikyx,jkyx->ijyx", (reference * g_pixel).real, (reference * later).real
        )
        cov = cov / denom
        now = jnp.einsum("kl,wlyx->wkyx", self._modal_covariance(), g_pixel)
        mean = jnp.real(jnp.sum(now * jnp.conj(g_pixel), axis=1))
        mean = mean / norms[:, None, None]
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
            tau_s=0.0,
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
        ``w * p <= 4096``.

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
        lag = like(tau_s, self.drift.sigma)
        return _joint_covariance(self, (rows, cols), lag)

    def _joint_covariance(self, pixels, tau_s):
        w = self.wavelengths_nm.shape[0]
        e, g = self.response.per_pixel(pixels=pixels)
        later = jnp.einsum("kl,jlq->jkq", self._modal_covariance(tau_s), g)
        gamma = jnp.einsum("ikp,jkq->ipjq", g, jnp.conj(later))
        p_kern = jnp.einsum("ikp,jkq->ipjq", g, later)
        reference = jnp.conj(e)[:, None]
        cov = jnp.abs(gamma) ** 2 + jnp.abs(p_kern) ** 2
        cov += 4.0 * jnp.einsum(
            "ikp,jkq->ipjq", (reference * g).real, (reference * later).real
        )
        norms = jnp.broadcast_to(self.response.input_energy, (w,))
        return cov / (norms[:, None, None, None] * norms[None, None, :, None])


# By hand each operation is a program of its own for every shape, a hundred in all.
# Inside of another program nothing changes.
_compiled = partial(eqx.filter_jit, inline=jax.Inline.JAX_EARLY)
_moments = _compiled(SpeckleProcess._moments)
_cross_band_moments = _compiled(SpeckleProcess._cross_band_moments)
_joint_covariance = _compiled(SpeckleProcess._joint_covariance)
