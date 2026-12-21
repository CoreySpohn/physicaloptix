"""Mode-basis constructors: physically meaningful ``ModeBasis`` stacks.

These build the ``B`` stack that ``linearize`` propagates into the sensitivity
``G``. Two contracts they all honor, both easy to get silently wrong:

- **Units.** ``linearize`` reads an OPD basis in the SAME length unit as the
  wavelength (nanometers), so every constructor returns ``B`` already scaled to
  nanometers. A coefficient of 1 on a mode produces that mode's ``*_nm``
  amount of wavefront error, not a dimensionless shape.
- **PixelGrid.** The modes live on the dimensionless pupil ``PixelGrid`` the field uses
  (coordinates in pupil diameters), not on a meter grid.
"""

import math

import jax.numpy as jnp
import numpy as np
from scipy.special import eval_jacobi

from physicaloptix.core.grid import grid_axis
from physicaloptix.elements.basis import ModeBasis

_ZERNIKE_NAMES = {
    1: "piston",
    2: "tip",
    3: "tilt",
    4: "defocus",
    5: "oblique astigmatism",
    6: "vertical astigmatism",
    7: "vertical coma",
    8: "horizontal coma",
    9: "vertical trefoil",
    10: "oblique trefoil",
    11: "primary spherical",
    12: "vertical secondary astigmatism",
    13: "oblique secondary astigmatism",
    14: "vertical quadrafoil",
    15: "oblique quadrafoil",
}


def noll_to_nm(j):
    """Map a 1-based Noll index to the Zernike ``(n, m)``.

    ``n`` is the radial order and ``m`` the signed azimuthal frequency: a
    positive ``m`` is the ``cos(m theta)`` member of the pair and a negative
    ``m`` the ``sin(|m| theta)`` member. Noll's ordering walks the radial
    orders in turn, gives even ``j`` to the cosine member and odd ``j`` to
    the sine member, and within an order takes ``|m|`` from low to high.

    Args:
        j: The 1-based Noll index.

    Returns:
        The ``(n, m)`` pair as Python ints.

    Raises:
        ValueError: ``j`` is less than 1.
    """
    if j < 1:
        raise ValueError(f"Noll index must be >= 1, got {j}")
    n = 0
    remainder = j - 1
    while remainder > n:
        n += 1
        remainder -= n
    m = (-1) ** j * ((n % 2) + 2 * ((remainder + ((n + 1) % 2)) // 2))
    return n, m


def zernike_name(j):
    """The conventional aberration name of Noll mode ``j``.

    Names follow the optical-shop vocabulary for the first 15 modes (piston
    through the quadrafoils); a higher mode is named by its indices.

    Args:
        j: The 1-based Noll index.

    Returns:
        The name, e.g. ``"defocus"`` for ``j = 4``, or ``"Z(n, m)"`` beyond
        the named modes.
    """
    if j in _ZERNIKE_NAMES:
        return _ZERNIKE_NAMES[j]
    n, m = noll_to_nm(j)
    return f"Z({n}, {m})"


def _zernike_radial(n, m, rho):
    """The Zernike radial polynomial ``R_n^{|m|}(rho)`` (unnormalized)."""
    m = abs(m)
    k = (n - m) // 2
    if n > 10:
        # The integer-degree Jacobi recurrence avoids cancellation between
        # large alternating terms. See Janssen (2011), Eq. (2).
        return rho**m * eval_jacobi(k, 0, m, 2 * rho**2 - 1)

    # Preserve low-order rounding by summing in descending powers. Generate
    # the coefficients exactly from the ratio of successive terms.
    coefficient = math.comb(n, k)
    radial = coefficient * rho**n
    for s in range(k):
        coefficient = -coefficient * (k - s) * (n - k - s) // ((s + 1) * (n - s))
        radial += coefficient * rho ** (n - 2 * (s + 1))
    return radial


def _zernike(n, m, rho, theta):
    """A single unnormalized Zernike ``Z_n^m`` on ``(rho, theta)``."""
    radial = _zernike_radial(n, m, rho)
    if m > 0:
        return radial * np.cos(m * theta)
    if m < 0:
        return radial * np.sin(-m * theta)
    return radial


def noll_zernike(j, rho, theta):
    """Noll Zernike ``Z_j`` evaluated analytically on polar coordinates.

    This is the coordinate-level counterpart of ``zernike_basis``: no grid, no
    aperture mask, no discrete normalization. It is defined for any ``rho``,
    including ``rho > 1`` (the polynomial continues past the unit circle). It is
    NumPy-only and runs on the host: the arguments are converted with
    ``np.asarray``, so a traced ``rho`` or ``theta`` fails under ``jax.jit``.
    ``proper.ops.noll_z6`` stays a separate traced implementation in the running
    precision because this function is NumPy float64.

    Conventions follow Noll (1976, J. Opt. Soc. Am. 66, 207), with ``(n, m)``
    from ``noll_to_nm``: ordering is Noll's, an even ``j`` is the
    ``cos(m theta)`` member and an odd ``j`` the ``sin(|m| theta)`` member, and
    ``theta`` is measured counterclockwise from the ``+x`` axis. The
    normalization is Noll's: each mode has unit RMS over the unit disk, so the
    prefactor is ``sqrt(n + 1)`` for ``m = 0`` and ``sqrt(2 (n + 1))``
    otherwise, with no sign flip (``Z_2 = 2 rho cos(theta)``,
    ``Z_4 = sqrt(3) (2 rho^2 - 1)``).

    Args:
        j: The 1-based Noll index.
        rho: Radius in units of the aperture radius.
        theta: Azimuth in radians.

    Returns:
        A float array broadcast from ``rho`` and ``theta`` (dimensionless).

    Raises:
        ValueError: ``j`` is less than 1.
    """
    n, m = noll_to_nm(j)
    rho = np.asarray(rho, dtype=float)
    theta = np.asarray(theta, dtype=float)
    scale = math.sqrt(n + 1) if m == 0 else math.sqrt(2 * (n + 1))
    return scale * _zernike(n, m, rho, theta)


def segment_ptt_basis(pupil, grid, *, ptt_nm=1.0, subpixels=1):
    """Per-segment piston, tip, and tilt modes as an OPD ``ModeBasis``.

    Three modes per segment (piston, then the x- and y-tilts), ordered by
    ``pupil.segment_centers_m`` (center segment first). Each mode is confined
    to its own segment and normalized so a coefficient of 1 gives ``ptt_nm`` of
    area-weighted RMS wavefront error over that segment. This is the dominant
    segment-phasing basis for a segmented aperture (the PASTIS control set).

    Args:
        pupil: A ``SegmentedPupil`` with an exact segment size.
        grid: The pupil ``PixelGrid`` the field is sampled on (sets ``npix`` and the
            dimensionless tilt coordinates).
        ptt_nm: Per-mode RMS amplitude in nanometers for a unit coefficient.
        subpixels: Midpoints per axis, matching the entrance pupil sampling.

    Returns:
        A ``ModeBasis`` with ``B`` of shape ``(3 * n_segments, npix, npix)`` in
        nanometers, zero coefficients, and ``kind="opd"``.
    """
    masks = np.asarray(
        pupil.sample(grid, subpixels=subpixels, per_segment=True), dtype=float
    )
    coords = np.asarray(grid_axis(grid))
    x_grid, y_grid = np.meshgrid(coords, coords)
    centers = np.asarray(pupil.segment_centers_m, dtype=float)
    if grid.unit == "pupil_diameter":
        centers = centers / float(pupil.diameter("circumscribed"))

    modes = []
    for mask, (cx, cy) in zip(masks, centers, strict=True):
        area = mask.sum()
        for ramp in (np.ones_like(mask), x_grid - cx, y_grid - cy):
            shape = mask * ramp
            rms = np.sqrt((shape**2).sum() / area)
            modes.append(ptt_nm * shape / rms)

    stack = jnp.asarray(np.stack(modes))
    return ModeBasis(B=stack, coeffs=jnp.zeros(stack.shape[0]))


def fourier_dm_basis(grid, *, n_actuators, k_min=1.0, k_max=None, rms_nm=1.0):
    """Band-limited cosine/sine modes of a Fourier deformable mirror.

    A deformable mirror with ``n_actuators`` across the pupil controls spatial
    frequencies up to its Nyquist ``n_actuators / 2`` cycles per aperture, and a
    pupil-phase frequency of ``k`` cycles per aperture places a focal-plane
    speckle at radius ``k`` lambda/D. The mode set spanning
    ``k_min <= |k| <= k_max`` is therefore exactly the control basis that carves
    a dark hole over that annulus. Each half-plane integer frequency
    ``(kx, ky)`` contributes a cosine and a sine mode (the two focal
    quadratures a two-sided or broadband hole needs), each normalized so a unit
    coefficient gives ``rms_nm`` of RMS wavefront error over the aperture.

    Args:
        grid: The pupil ``PixelGrid`` the field is sampled on.
        n_actuators: Actuators across the pupil; sets the Nyquist frequency cap
            ``n_actuators / 2`` on the controllable region.
        k_min: Smallest controlled frequency (inner working angle in lambda/D).
        k_max: Largest controlled frequency; clamped to the Nyquist cap and
            defaulting to it when ``None`` (outer working angle in lambda/D).
        rms_nm: Per-mode RMS amplitude in nanometers for a unit coefficient.

    Returns:
        A ``ModeBasis`` with ``B`` of shape ``(n_modes, npix, npix)`` in
        nanometers and zero coefficients, ``n_modes`` even (cosine/sine pairs).

    Raises:
        ValueError: If the band selects no frequencies.
    """
    nyquist = n_actuators / 2.0
    upper = nyquist if k_max is None else min(k_max, nyquist)
    coords = np.asarray(grid_axis(grid))
    x_grid, y_grid = np.meshgrid(coords, coords)
    aperture = (x_grid**2 + y_grid**2) <= 0.25

    modes = []
    kcap = int(np.floor(upper))
    for kx in range(0, kcap + 1):
        for ky in range(-kcap, kcap + 1):
            if kx == 0 and ky <= 0:  # keep one of each +/- pair (half-plane)
                continue
            if not (k_min <= math.hypot(kx, ky) <= upper):
                continue
            arg = 2.0 * np.pi * (kx * x_grid + ky * y_grid)
            for shape in (np.cos(arg), np.sin(arg)):
                rms = np.sqrt((shape[aperture] ** 2).mean())
                modes.append(rms_nm * shape / rms)

    if not modes:
        raise ValueError(f"no modes in band [{k_min}, {upper}] cycles per aperture")
    stack = jnp.asarray(np.stack(modes))
    return ModeBasis(B=stack, coeffs=jnp.zeros(stack.shape[0]))


def zernike_basis(grid, n_modes, *, rms_nm=1.0, diameter=1.0):
    """Noll-ordered Zernike modes over a circular pupil as an OPD ``ModeBasis``.

    Mode ``j`` (1-based Noll) is evaluated on the aperture disk, zeroed
    outside it, and normalized so a coefficient of 1 gives ``rms_nm`` of RMS
    wavefront error over the aperture. Modes are mutually orthogonal over the
    aperture to the discretization limit.

    Args:
        grid: The pupil ``PixelGrid`` the field is sampled on.
        n_modes: Number of Noll modes, starting from piston (j = 1).
        rms_nm: Per-mode RMS amplitude in nanometers for a unit coefficient.
        diameter: Aperture diameter in grid units (1.0 fills the pupil grid,
            whose coordinates span one diameter).

    Returns:
        A ``ModeBasis`` with ``B`` of shape ``(n_modes, npix, npix)`` in
        nanometers, zero coefficients, and ``kind="opd"``.
    """
    coords = np.asarray(grid_axis(grid))
    x_grid, y_grid = np.meshgrid(coords, coords)
    radius = diameter / 2.0
    r = np.sqrt(x_grid**2 + y_grid**2)
    aperture = r <= radius
    rho = np.where(aperture, r / radius, 0.0)
    theta = np.arctan2(y_grid, x_grid)
    npupil = aperture.sum()

    modes = []
    for j in range(1, n_modes + 1):
        n, m = noll_to_nm(j)
        z = _zernike(n, m, rho, theta) * aperture
        rms = np.sqrt((z**2).sum() / npupil)
        modes.append(rms_nm * z / rms)

    stack = jnp.asarray(np.stack(modes))
    return ModeBasis(B=stack, coeffs=jnp.zeros(n_modes))
