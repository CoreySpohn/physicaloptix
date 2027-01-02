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
  would use it. Take the rms of a map under the light, and not over the whole grid.
"""

import math

import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import is_concrete
from optixstuff.placement import units_per_grid_unit
from scipy.special import eval_jacobi, j1

from physicaloptix._moments import outline_moments
from physicaloptix.elements.basis import ModeBasis

# A part of a cell below this can be the rounding of its area. It counts as none, even
# where nothing else opens the cell, and holds no more light than this.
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
        ValueError: ``j`` is less than 1 or no whole number.
    """
    if j < 1 or j % 1:
        raise ValueError(f"Noll index must be a whole number >= 1, got {j}")
    j = int(j)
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

    ``zernike_basis`` is this function at the centers of the cells that a disk can
    light. It is defined for any ``rho``, including ``rho > 1`` (the polynomial
    continues past the unit circle). It is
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
    rho, theta = np.broadcast_arrays(rho, np.asarray(theta, dtype=float))
    scale = math.sqrt(n + 1) if m == 0 else math.sqrt(2 * (n + 1))
    return scale * _zernike(n, m, rho, theta)


def _coordinates(grid):
    """Host x and y of the center of every cell, on a turned or shifted grid too."""
    return np.tensordot(grid.basis, np.meshgrid(*grid.centered_axes()), axes=1)


def segment_ptt_basis(pupil, entrance, *, ptt_nm=1.0):
    """Piston, tip and tilt of each segment as an OPD ``ModeBasis``.

    A coefficient of 1 is ``ptt_nm`` nm rms over the full segment, without the
    obstructions of the pupil, on every grid.

    In a cell that a segment shares with another one, its modes are multiplied by its
    share of what is open there. Then the light times the path is right to first order
    in the path, if the light is the open share too. So the entrance and the modes have
    to come from one outline, ``pupil.outline``. This function compares them, and
    nothing does so later: do not use the modes under another entrance.

    The next order is half the product of the two shares times the square of the phase
    step between the segments: 5 percent of the field in an evenly shared cell for a
    step of 100 nm at 1000 nm, because one path cannot dim the cell. Where a strut
    covers a part of a shared cell, the shares are those without the strut.

    Args:
        pupil: A ``SegmentedPupil``.
        entrance: Field that the modes act on, from ``pupil.outline``: the ``entrance``
            that ``Prescription.draw`` returns, or ``pupil.amplitude`` in a ``Field``.
            It may have less light than the segments let through, for example behind
            struts. With a gray mask in the entrance, make the modes from the entrance
            without the mask. Its grid, in meters or circumscribed diameters, is that
            of the modes.
        ptt_nm: Per-mode RMS amplitude in nanometers for a unit coefficient.

    Returns:
        A ``ModeBasis`` with ``B`` of shape ``(3 * n_segments, ny, nx)`` in nanometers
        and zero coefficients: piston and the tilts along x and y of each segment, in
        the order of ``pupil.segment_centers_m``.

    Raises:
        ValueError: The entrance has light where the segments leave no opening for it,
            no light at all, or a value that is not finite. A traced entrance is not
            checked.
    """
    rms = math.sqrt(5 / 24)  # of x over a hexagon with its corners at a radius of 1
    return _segment_modes(
        pupil, entrance, lambda x, y: (np.ones_like(x), x / rms, y / rms), ptt_nm
    )


def segment_bend_basis(pupil, entrance, *, rms_nm=1.0):
    """Focus and the two astigmatisms of each segment as an OPD ``ModeBasis``.

    Segments bend when their temperature or their mounts change, and piston and tilts
    cannot say so. The shapes are orthonormal over the full hexagon and orthogonal to
    its piston and tilts, so a coefficient of 1 is ``rms_nm`` nm rms over the full
    segment, and they can stand beside :func:`segment_ptt_basis`, whose notes on shared
    cells hold here too.

    With ``x`` and ``y`` from the center of a segment over its radius to a corner they
    are ``x**2 + y**2 - 5/12``, ``x**2 - y**2`` and ``2 * x * y``, each over its rms.

    Args:
        pupil: A ``SegmentedPupil``.
        entrance: Field that the modes act on, from ``pupil.outline``, with the same
            rules as for :func:`segment_ptt_basis`.
        rms_nm: Per-mode RMS amplitude in nanometers for a unit coefficient.

    Returns:
        A ``ModeBasis`` with ``B`` of shape ``(3 * n_segments, ny, nx)`` in nanometers
        and zero coefficients: focus, the astigmatism along x and y and the one along
        the diagonals of each segment, in the order of ``pupil.segment_centers_m``.

    Raises:
        ValueError: As for :func:`segment_ptt_basis`.
    """
    # Over the hexagon r**2 has the mean 5/12 and r**4 has 7/30. What goes as the cosine
    # or the sine of twice the angle has half of the latter in its square.
    focus, astigmatism = math.sqrt(7 / 30 - (5 / 12) ** 2), math.sqrt(7 / 60)

    def shapes(x, y):
        return (
            (x**2 + y**2 - 5 / 12) / focus,
            (x**2 - y**2) / astigmatism,
            2 * x * y / astigmatism,
        )

    return _segment_modes(pupil, entrance, shapes, rms_nm)


def segment_amplitude_basis(pupil, entrance):
    """Brightness of each segment as an amplitude ``ModeBasis``.

    A coefficient ``c`` multiplies the field from its segment by ``1 + c``, so the light
    that the segment reflects by ``(1 + c)**2``. A reflectance that is 0.2 percent
    higher is a coefficient of 0.001. All segments at one ``c`` scale the whole picture
    by ``(1 + c)**2``.

    In a cell that a segment shares with another one, its mode is its share of what is
    open there, as in :func:`segment_ptt_basis`. The field is a line in the amplitude,
    so here that is exact for a coefficient of any size, and not only to first order.

    Args:
        pupil: A ``SegmentedPupil``.
        entrance: Field that the modes act on, from ``pupil.outline``, with the same
            rules as for :func:`segment_ptt_basis`.

    Returns:
        A ``ModeBasis`` of kind ``"amplitude"`` with ``B`` of shape
        ``(n_segments, ny, nx)`` without unit and zero coefficients, in the order of
        ``pupil.segment_centers_m``. Its modes have no names yet, and
        ``LiveOptics.amplitude_modes`` asks for them.

    Raises:
        ValueError: As for :func:`segment_ptt_basis`.
    """
    stack = jnp.asarray(_segment_shares(pupil, entrance))
    return ModeBasis(B=stack, coeffs=jnp.zeros(stack.shape[0]), kind="amplitude")


def _segment_modes(pupil, entrance, shapes, size_nm):
    """Path modes of each segment: its share of a cell times some shapes.

    ``shapes`` gives them at ``x`` and ``y`` from the center of a segment, over its
    radius to a corner.
    """
    grid, diameter_m = entrance.grid, pupil.diameter("circumscribed")
    shares = _segment_shares(pupil, entrance)
    places_m = units_per_grid_unit("m", grid, diameter_m) * _coordinates(grid)
    radius_m = pupil.segment_point_to_point_m / 2
    modes = []
    for share, center_m in zip(shares, pupil.segment_centers_m, strict=True):
        inside = share > 0
        x, y = (places_m[:, inside] - np.asarray(center_m)[:, None]) / radius_m
        values = size_nm * share[inside] * np.stack(shapes(x, y))
        maps = np.zeros((len(values), *grid.shape))
        maps[:, inside] = values
        modes.append(maps)
    stack = jnp.asarray(np.concatenate(modes))
    return ModeBasis(B=stack, coeffs=jnp.zeros(stack.shape[0]))


def _segment_shares(pupil, entrance):
    """Share of each segment in what is open in a cell, ``(n_segments, ny, nx)``."""
    grid, diameter_m = entrance.grid, pupil.diameter("circumscribed")
    shares = np.stack(
        [outline_moments(edge, grid, diameter_m)[0] for edge in pupil.segment_outlines]
    )
    opening = shares.sum(axis=0)
    if is_concrete(entrance.data):
        _check_entrance(np.abs(np.asarray(entrance.data, dtype=complex)), opening)
    for share in shares:
        inside = share > _DUST
        share[~inside] = 0
        share[inside] /= opening[inside]
    return shares


def _check_entrance(light, opening):
    """Refuse light that cannot come through the open share of each cell."""
    brightest = light.max(axis=(-2, -1), keepdims=True)
    if not np.all(np.isfinite(light)) or not np.all(brightest > 0):
        raise ValueError("the entrance needs finite light, and some of it")
    if np.any(light * opening.max() > brightest * (opening + _SAME_DRAWING)):
        raise ValueError(
            "the entrance has light where the segments leave no opening for it, so it "
            "is another pupil or another drawing of this one; draw it from "
            "pupil.outline. If it holds a gray mask, make the modes from the entrance "
            "without the mask, and put the mask on afterwards"
        )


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
        grid: The pupil ``PixelGrid`` the field is sampled on, in pupil diameters.
        n_actuators: Actuators across the pupil; sets the Nyquist frequency cap
            ``n_actuators / 2`` on the controllable region.
        k_min: Smallest controlled frequency (inner working angle in lambda/D).
        k_max: Largest controlled frequency; clamped to the Nyquist cap and
            defaulting to it when ``None`` (outer working angle in lambda/D).
        rms_nm: Per-mode RMS amplitude in nanometers for a unit coefficient.

    Returns:
        A ``ModeBasis`` with ``B`` of shape ``(n_modes, ny, nx)`` in
        nanometers and zero coefficients, ``n_modes`` even (cosine/sine pairs).

    Raises:
        ValueError: If the band selects no frequencies, or the grid is not in pupil
            diameters.
    """
    if grid.unit != "pupil_diameter":
        raise ValueError(f"cycles per aperture need pupil diameters, not {grid.unit}")
    nyquist = n_actuators / 2.0
    upper = nyquist if k_max is None else min(k_max, nyquist)
    x_grid, y_grid = _coordinates(grid)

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

    The polynomial goes on to the last cell that the disk can light, and beyond it a
    mode holds the value that it has there, along each direction from the center. So
    nothing grows in the dark corners of the grid, and there is no step at the rim. A
    pupil that is wider than ``diameter`` gets the value of the rim in its outer part,
    where tip and tilt are no planes then.

    Args:
        grid: The pupil ``PixelGrid`` the field is sampled on.
        n_modes: Number of Noll modes, starting from piston (j = 1).
        rms_nm: Per-mode RMS amplitude in nanometers for a unit coefficient.
        diameter: Diameter of the disk in grid units (1.0 fills the pupil grid,
            whose coordinates span one diameter).

    Returns:
        A ``ModeBasis`` with ``B`` of shape ``(n_modes, ny, nx)`` in
        nanometers, zero coefficients, and ``kind="opd"``. Its modes have no names yet,
        and ``LiveOptics`` asks for them::

            names = tuple(zernike_name(j) for j in range(1, n_modes + 1))
            modes = dataclasses.replace(basis, names=names)

    Raises:
        ValueError: The diameter is not positive.
    """
    if not diameter > 0:
        raise ValueError(f"the disk needs a positive diameter, got {diameter}")
    x_grid, y_grid = _coordinates(grid)
    # A cell that the disk touches has its center within half a diagonal of the rim.
    diagonals = np.asarray(grid.basis) @ [[1, 1], [1, -1]]
    hold = 1.0 + np.hypot(*diagonals).max() / diameter
    rho = np.minimum(np.hypot(x_grid, y_grid) / (diameter / 2.0), hold)
    theta = np.arctan2(y_grid, x_grid)
    modes = [rms_nm * noll_zernike(j, rho, theta) for j in range(1, n_modes + 1)]
    return ModeBasis(B=jnp.asarray(np.stack(modes)), coeffs=jnp.zeros(n_modes))
