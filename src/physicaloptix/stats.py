"""Speckle statistics: pure functions over (E_nom, G, mode variances).

The linear speckle model ``E = E_nom + G eps`` with zero-mean independent
mode coefficients splits the focal intensity into a coherent part
``Ic = |E_nom|^2`` and an incoherent halo ``Is = sum_k Var(eps_k) |G_k|^2``,
with the mean ``Ic + Is``. :func:`pixel_light` gives the whole law of a pixel: its
density and the chance of light above a threshold. Everything here is a plain function
of arrays in 64 bits, usable on live propagations and frozen exports alike.
"""

import jax.numpy as jnp
from hwoutils.leaves import as_complex_leaf, as_float_leaf, is_concrete
from hwoutils.numerics import safe_hypot
from hwoutils.precision import require_float64
from priorities import QuadraticLight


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
        ValueError: If the grid is not in lambda/D, or no pixel lies between known
            angles.
    """
    if grid.unit != "lod":
        raise ValueError(f"expected a grid in lambda/D, got one in {grid.unit!r}")
    require_float64(
        "physicaloptix.stats.dark_zone_mask",
        grid,
        inner_working_angle_lod,
        outer_working_angle_lod,
    )
    radius = grid.radius()
    mask = (radius >= inner_working_angle_lod) & (radius <= outer_working_angle_lod)
    if is_concrete(mask) and not mask.any():
        raise ValueError(
            f"no pixel lies between {inner_working_angle_lod} and "
            f"{outer_working_angle_lod} lambda/D"
        )
    return mask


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


def pixel_light(i_c, gamma, p_kernel, phi_c) -> QuadraticLight:
    """Return the law of the light in a pixel with drifting speckles.

    The field there is a still part and a complex normal one. Its two halves scatter
    by ``(gamma + |P|) / 2`` and ``(gamma - |P|) / 2``, along and across the axis that
    has half the phase of ``P``, so the light is a sum of two squares. With ``P`` of
    zero it is the modified Rician law of Aime and Soummer (2004), and without a still
    part too the exponential one of Goodman (1975)::

        law = pixel_light(i_c, gamma, p, phi_c)
        jnp.exp(law.log_chance_above(i_c + delta * normalization))

    is the chance that the light rises above that of the still field by a contrast
    ``delta``. The density in contrast is ``normalization`` times
    ``jnp.exp(law.log_prob(...))`` there.

    Args:
        i_c: Light of the still field, ``|E_nom|^2``, of any shape.
        gamma: Mean light of the speckles, broadcast with it, as all others.
        p_kernel: Complex pseudo-covariance ``P`` of the field, at most ``gamma``.
        phi_c: Phase of the still field in radians.

    Returns:
        The law of the total light, with one entry for each pixel. Its slopes in
        ``p_kernel`` are not right where that is zero.

    Raises:
        PrecisionError: If float64 is unavailable or an owner has narrower precision.
    """
    require_float64("physicaloptix.stats.pixel_light", i_c, gamma, p_kernel, phi_c)
    i_c, gamma, phi_c = (as_float_leaf(x) for x in (i_c, gamma, phi_c))
    p_kernel = as_complex_leaf(p_kernel)
    length = safe_hypot(p_kernel.real, p_kernel.imag)
    # Rounding must not make a scatter negative where one mode moves the pixel.
    length = jnp.minimum(length, gamma)
    turned = (jnp.exp(2j * phi_c) * p_kernel.conj()).real
    along = turned / jnp.where(length > 0, length, 1.0)
    halves = jnp.array([1.0, -1.0])
    return QuadraticLight(
        *jnp.broadcast_arrays(
            (gamma[..., None] + length[..., None] * halves) / 2,
            jnp.maximum(i_c[..., None] * (1 + along[..., None] * halves) / 2, 0.0),
        )
    )
