"""Independent integrals of the point-sampled pupil's Fourier intensity."""

import math

import numpy as np
from hwoutils.precision import require_float64
from scipy.integrate import dblquad, quad
from scipy.signal import correlate
from scipy.special import j1

from physicaloptix.design.problem import RectangleRegion


def square_mean(n, region):
    """Integrate the finite geometric sum for an open unit square.

    Args:
        n: Samples per pupil diameter.
        region: Rectangle or annulus in lambda/D.

    Returns:
        Mean intensity from adaptive integration to 1e-13 absolute accuracy.
    """

    def intensity(u_lod):
        """Evaluate one axis of the separable intensity, including its origin.

        Args:
            u_lod: Sky coordinate in lambda/D.

        Returns:
            Squared Dirichlet factor at the given coordinate.
        """
        return (np.sinc(u_lod) / np.sinc(u_lod / n)) ** 2

    if isinstance(region, RectangleRegion):
        result = 1.0
        for low_lod, high_lod in (
            (region.x_min_lod, region.x_max_lod),
            (region.y_min_lod, region.y_max_lod),
        ):
            length_lod = high_lod - low_lod
            integral, _ = quad(
                intensity, low_lod, high_lod, epsabs=length_lod * 1e-13, epsrel=0
            )
            result *= integral / length_lod
        return result

    x_lod, y_lod = region.center_x_lod, region.center_y_lod
    area_lod2 = math.pi * (region.outer_lod**2 - region.inner_lod**2)
    result, _ = dblquad(
        lambda angle_rad, r_lod: (
            intensity(x_lod + r_lod * math.cos(angle_rad))
            * intensity(y_lod + r_lod * math.sin(angle_rad))
            * r_lod
            / area_lod2
        ),
        region.inner_lod,
        region.outer_lod,
        0.0,
        math.tau,
        epsabs=1e-13,
        epsrel=0,
    )
    return result


def _disc_transform(radius_lod, rho_diam):
    """Fourier transform of a centered disc with unit transmission.

    Args:
        radius_lod: Disc radius in lambda/D.
        rho_diam: Radial pupil lags in diameters.

    Returns:
        Area times the normalized Bessel profile, with its limit at zero.
    """
    argument = math.tau * radius_lod * rho_diam
    profile = np.divide(
        2 * j1(argument), argument, out=np.ones_like(argument), where=argument != 0
    )
    return math.pi * radius_lod**2 * profile


def raster_integral(pupil, region, *, mean):
    """Pair the linear autocorrelation with the region's Fourier transform.

    A common origin cancels in every pair of samples. Group by displacement
    to retain only (2n - 1)**2 terms for an n by n raster.

    Args:
        pupil: Final pupil including its unattenuated entrance normalizations.
        region: Rectangle or annulus, including a translated disc.
        mean: Average peak-normalized intensity if true, integrate intensity
            normalized by entering energy otherwise.

    Returns:
        Finite-sum statistic and the sum of absolute lag terms before cancellation.

    Raises:
        PrecisionError: The raster requires double precision.
    """
    require_float64("raster reference", pupil.field)
    n = pupil.field.shape[0]
    lag_diam = np.arange(1 - n, n) * pupil.pitch_diam
    dx_diam, dy_diam = lag_diam, lag_diam[:, None]
    if isinstance(region, RectangleRegion):
        x_lod = (region.x_min_lod + region.x_max_lod) / 2
        y_lod = (region.y_min_lod + region.y_max_lod) / 2
        width_lod = region.x_max_lod - region.x_min_lod
        height_lod = region.y_max_lod - region.y_min_lod
        area_lod2 = width_lod * height_lod
        transform = (
            area_lod2 * np.sinc(width_lod * dx_diam) * np.sinc(height_lod * dy_diam)
        )
    else:
        x_lod, y_lod = region.center_x_lod, region.center_y_lod
        area_lod2 = math.pi * (region.outer_lod**2 - region.inner_lod**2)
        rho_diam = np.hypot(dx_diam, dy_diam)
        transform = _disc_transform(region.outer_lod, rho_diam) - _disc_transform(
            region.inner_lod, rho_diam
        )

    phase = np.exp(-1j * math.tau * (x_lod * dx_diam + y_lod * dy_diam))
    correlation = correlate(pupil.field, pupil.field, mode="full", method="fft")
    scale = pupil.entrance_peak * area_lod2 if mean else pupil.entering_energy_diam2
    terms = correlation * phase * transform * (pupil.pitch_diam**4 / scale)
    return math.fsum(terms.real.flat), math.fsum(np.abs(terms).flat)


def cut_intensity_bounds(coeffs, x_min_lod, x_max_lod, step_lod):
    """Bounds on the peak intensity along the image x axis, in closed form.

    For these strips alone on a unit square pupil, the focal field on the
    x axis is the real slit integral
    ``F(u) = sum_k c_k [sin(2 pi u e) / (pi u)]`` taken between the strip
    edges ``e``, in units where the unobscured on-axis field is one and
    ``u`` is in wavelengths per side length. The integral is evaluated
    exactly on a mesh of pitch ``step_lod``; between mesh points the field
    differs from its linear interpolant by at most ``M step^2 / 8`` with
    ``M = (8 pi^2 / 3) sum_k c_k (e_{k+1}^3 - e_k^3)`` bounding ``|F''|``.

    Args:
        coeffs: Transmission of each mirrored strip pair, center outward.
        x_min_lod: Lower end of the interval, in lambda/D, positive.
        x_max_lod: Upper end of the interval, in lambda/D.
        step_lod: Mesh pitch, in lambda/D.

    Returns:
        ``(lower, upper)`` host floats bracketing the maximum of ``F^2``
        over the closed interval: the largest exact mesh value and the
        interpolation bound.

    Raises:
        ValueError: A coefficient is negative.
    """
    coeffs = np.asarray(coeffs)
    if np.any(coeffs < 0):
        raise ValueError("the curvature bound needs non-negative coefficients")
    edges = np.linspace(0.0, 0.5, len(coeffs) + 1)
    count = max(1, round((x_max_lod - x_min_lod) / step_lod))
    u = np.linspace(x_min_lod, x_max_lod, count + 1)
    primitive = np.sin(2 * np.pi * u[:, None] * edges) / (np.pi * u[:, None])
    mesh_peak = np.max(np.abs(np.diff(primitive, axis=1) @ coeffs))
    curvature = 8 * np.pi**2 * (np.diff(edges**3) @ coeffs) / 3
    upper = mesh_peak + curvature * (u[1] - u[0]) ** 2 / 8
    return float(mesh_peak**2), float(upper**2)
