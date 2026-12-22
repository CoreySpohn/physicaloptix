"""Mode-basis constructors: physically meaningful ``ModeBasis`` stacks.

These build the ``B`` stack that ``linearize`` propagates into the sensitivity
``G``. Three contracts they all honor, all easy to get silently wrong:

- **Units.** ``linearize`` reads an OPD basis in the SAME length unit as the
  wavelength (nanometers), so every constructor returns ``B`` already scaled to
  nanometers.
- **Size.** A coefficient of 1 is ``rms_nm`` or ``ptt_nm`` nm rms over the full disk or
  the full segment, without the obstructions of the pupil. The factor is a closed form
  and not the rms of the samples, so a coefficient means the same on every grid.
- **No edge.** The pupil ends the light, and a mode does not. A mode that stopped at the
  rim would put a step into the cells there, another one on every grid, and an optimizer
  would use it. Mask a map before you plot it or take its rms.
"""

import math

import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import is_concrete
from scipy.special import eval_jacobi, j1

from physicaloptix.elements.basis import ModeBasis
from physicaloptix.elements.stop_renderer import meters_per_unit, outline_coverage

# A part of a cell below this can be the rounding of its area, and holds no light.
_DUST = 1e-9  # tol: algorithm, of a cell

# Light above the open share of a cell that is taken for the same drawing. An edge that
# is off by this much of a cell errs by far less than the samples do.
_SAME_DRAWING = 1e-4  # tol: algorithm, of the brightest cell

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

    ``zernike_basis`` is this function at the centers of the cells of a grid. It is
    defined for any ``rho``, including ``rho > 1`` (the polynomial continues past the
    unit circle). It is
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


def segment_ptt_basis(pupil, entrance, *, ptt_nm=1.0):
    """Piston, tip and tilt of each segment as an OPD ``ModeBasis``.

    A coefficient of 1 is ``ptt_nm`` nm rms over the full segment, without the
    obstructions of the pupil, on every grid.

    In a cell that a segment shares with another one, its modes are multiplied by its
    share of what is open there. Then the light times the path is right to first order
    in every cell, if the light is the open share too. So the entrance and the modes
    have to come from one outline, ``pupil.outline``. This function compares them, and
    nothing does so later: do not use the modes under another entrance.

    Args:
        pupil: A ``SegmentedPupil``.
        entrance: Field that the modes act on, from ``pupil.outline``: the ``entrance``
            that ``Prescription.draw`` returns, or ``outline_coverage`` in a ``Field``.
            It may have less light than the segments let through, for example behind
            struts. Its grid, in meters or circumscribed diameters, is that of the
            modes.
        ptt_nm: Per-mode RMS amplitude in nanometers for a unit coefficient.

    Returns:
        A ``ModeBasis`` with ``B`` of shape ``(3 * n_segments, npix, npix)`` in
        nanometers and zero coefficients: piston and the tilts along x and y of each
        segment, in the order of ``pupil.segment_centers_m``.

    Raises:
        ValueError: The entrance has light where the segments leave no opening for it.
            A traced entrance is not compared.
    """
    grid, diameter_m = entrance.grid, pupil.diameter("circumscribed")
    opening = outline_coverage(pupil.outline, grid, diameter_m)
    if is_concrete(entrance.data):
        light = np.abs(np.asarray(entrance.data, dtype=complex))
        brightest = light.max(axis=(-2, -1), keepdims=True)
        if np.any(light * opening.max() > brightest * (opening + _SAME_DRAWING)):
            raise ValueError(
                "the entrance has light where the segments leave no opening for it, so "
                "it is another pupil or another drawing of this one; draw it from "
                "pupil.outline, not with SegmentedPupil.sample or amplitude"
            )
    scale_m = meters_per_unit(grid, diameter_m)
    x_m, y_m = (scale_m * axis for axis in np.meshgrid(*grid.regular_axes()))
    # The mean of x**2 over a hexagon is 5/24 of its squared radius to a corner.
    rms_m = math.sqrt(5 / 24) * pupil.segment_point_to_point_m / 2
    modes = np.zeros((pupil.n_segments, 3, *grid.shape))
    for maps, edge, center_m in zip(
        modes, pupil.segment_outlines, pupil.segment_centers_m, strict=True
    ):
        part = outline_coverage(edge, grid, diameter_m)
        inside = part > _DUST
        share = ptt_nm * part[inside] / opening[inside]
        maps[0, inside] = share
        maps[1, inside] = share * (x_m[inside] - center_m[0]) / rms_m
        maps[2, inside] = share * (y_m[inside] - center_m[1]) / rms_m
    stack = jnp.asarray(modes.reshape(-1, *grid.shape))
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
    quadratures a two-sided or broadband hole needs).

    A coefficient of 1 is ``rms_nm`` nm rms over the full disk of diameter 1, without
    the obstructions of the pupil, on every grid.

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
    x_grid, y_grid = np.meshgrid(*grid.regular_axes())

    modes = []
    kcap = int(np.floor(upper))
    for kx in range(0, kcap + 1):
        for ky in range(-kcap, kcap + 1):
            if kx == 0 and ky <= 0:  # keep one of each +/- pair (half-plane)
                continue
            if not (k_min <= math.hypot(kx, ky) <= upper):
                continue
            arg = 2.0 * np.pi * (kx * x_grid + ky * y_grid)
            # cos(arg)**2 is (1 + cos(2 * arg)) / 2, and a wave of 2 k cycles has the
            # mean 2 J1(2 pi k) / (2 pi k) over the disk.
            edge = 2.0 * np.pi * math.hypot(kx, ky)
            mean = 2.0 * j1(edge) / edge
            modes.append(rms_nm * np.cos(arg) / math.sqrt((1.0 + mean) / 2.0))
            modes.append(rms_nm * np.sin(arg) / math.sqrt((1.0 - mean) / 2.0))

    if not modes:
        raise ValueError(f"no modes in band [{k_min}, {upper}] cycles per aperture")
    stack = jnp.asarray(np.stack(modes))
    return ModeBasis(B=stack, coeffs=jnp.zeros(stack.shape[0]))


def zernike_basis(grid, n_modes, *, rms_nm=1.0, diameter=1.0):
    """Noll-ordered Zernike modes as an OPD ``ModeBasis``.

    Mode ``j`` (1-based Noll) is ``noll_zernike`` at the center of every cell. A
    coefficient of 1 is ``rms_nm`` nm rms over the full disk of ``diameter``, without
    the obstructions of the pupil, on every grid.

    The polynomial goes on beyond the rim, where a high mode grows as a power of the
    radius: mode 37 reaches 50,000 nm in the corners of a grid 1.5 disks wide. No light
    and no slope comes from there, because the pupil is zero. For modes of the amplitude
    set the far cells to zero first, because their exponential can overflow.

    Args:
        grid: The pupil ``PixelGrid`` the field is sampled on.
        n_modes: Number of Noll modes, starting from piston (j = 1).
        rms_nm: Per-mode RMS amplitude in nanometers for a unit coefficient.
        diameter: Diameter of the disk in grid units (1.0 fills the pupil grid,
            whose coordinates span one diameter).

    Returns:
        A ``ModeBasis`` with ``B`` of shape ``(n_modes, npix, npix)`` in
        nanometers, zero coefficients, and ``kind="opd"``.
    """
    x_grid, y_grid = np.meshgrid(*grid.regular_axes())
    rho = np.hypot(x_grid, y_grid) / (diameter / 2.0)
    theta = np.arctan2(y_grid, x_grid)
    modes = [rms_nm * noll_zernike(j, rho, theta) for j in range(1, n_modes + 1)]
    return ModeBasis(B=jnp.asarray(np.stack(modes)), coeffs=jnp.zeros(n_modes))
