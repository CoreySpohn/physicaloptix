"""Positive-phase multipliers for pupil fields."""

import jax
import jax.numpy as jnp
from hwoutils.constants import nm2m, two_pi
from jax.typing import ArrayLike
from jaxtyping import Array


@jax.jit
def tilt_phasor(pupil_xy_diam: tuple, offset_xy_lod: tuple) -> Array:
    """Tilt a pupil toward increasing focal coordinates.

    Args:
        pupil_xy_diam: Broadcast x (columns) and y (rows) in pupil diameters,
            centered on the geometric pixel center.
        offset_xy_lod: Signed x and y offsets in lambda/D at the node.

    Returns:
        Complex unit amplitudes on the pupil grid.
    """
    x, y = pupil_xy_diam
    u, v = offset_xy_lod
    return jnp.exp(1j * two_pi * (x * u + y * v))


@jax.jit
def opd_phasor(opd_nm: ArrayLike, wavelength_nm: ArrayLike) -> Array:
    """Apply positive optical path difference at each wavelength.

    Args:
        opd_nm: Signed optical path difference in nm, including any reflection.
        wavelength_nm: Wavelength in nm with singleton image axes for a stack.

    Returns:
        Complex unit amplitudes at the broadcast sample positions.
    """
    # Round the generator once, as in the analytic sensitivity columns.
    phase = phase_slope_per_nm(wavelength_nm).imag * opd_nm
    return jax.lax.complex(jnp.cos(phase), jnp.sin(phase))


def phase_slope_per_nm(wavelength_nm: ArrayLike) -> ArrayLike:
    """Return the imaginary OPD generator per nm.

    Args:
        wavelength_nm: Wavelength in nm.

    Returns:
        Derivative of the OPD phasor at zero optical path difference.
    """
    return 1j * two_pi / wavelength_nm


@jax.jit
def quadratic_phasor(
    radius_squared_m2: ArrayLike, curvature_per_m: ArrayLike, wavelength_nm: ArrayLike
) -> Array:
    """Apply a signed spherical curvature in the paraxial approximation.

    Args:
        radius_squared_m2: Squared radius in square meters at the chosen origin.
        curvature_per_m: Signed reciprocal radius in inverse meters.
        wavelength_nm: Wavelength in nm.

    Returns:
        Complex amplitudes with phase pi times curvature times r^2 / lambda.
    """
    return jnp.exp(
        (0.5j * two_pi * curvature_per_m / (wavelength_nm * nm2m)) * radius_squared_m2
    )
