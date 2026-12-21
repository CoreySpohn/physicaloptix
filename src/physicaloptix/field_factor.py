"""Contract a factored complex field against real per-pixel intensity weights."""

import math
from collections.abc import Sequence

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_complex_leaf, as_float_leaf
from jaxtyping import Array
from optixstuff import LinearRemainder
from optixstuff.grids import PixelGrid


class FieldFactor(eqx.Module):
    """Field E = e_nom + factor @ a for independent standard normal modes a.

    The nominal field (P,) and factor (P, r) use the field normalization of
    the samples, in units of sqrt(energy / area) for densities or sqrt(energy)
    for per-pixel amplitudes from a linearization (unit area). In this normalization
    the full-plane reference intensity integrates to input_energy. pixel_area
    gives the area per sample, either uniform or in flattened grid order.

    Attributes:
        e_nom: Nominal complex field, shape (pixels,).
        factor: Complex field factor, shape (pixels, modes).
        grid: Optional sampling grid of the pixels.
        input_energy: Scalar energy of the input field.
        pixel_area: Scalar or per-pixel area of each sample.
        remainder: Source error bound in physical command coordinates.
    """

    e_nom: Array = eqx.field(converter=as_complex_leaf)
    factor: Array = eqx.field(converter=as_complex_leaf)
    grid: PixelGrid | None = None
    input_energy: Array = eqx.field(default=1.0, converter=as_float_leaf)
    pixel_area: Array = eqx.field(default=1.0, converter=as_float_leaf)
    remainder: LinearRemainder | None = None

    @classmethod
    def from_linearization(cls, linearization, root, *, band=None):
        """Compose a focal-field Jacobian with a command covariance root.

        Args:
            linearization: Source of the nominal field and physical Jacobian.
            root: Matrix mapping independent latent coefficients to physical
                commands, shape (physical modes, latent modes).
            band: Wavelength index, required for a tabulated linearization.

        Returns:
            The field factor on the flattened focal grid, with the source
            record for the physical displacement given by root @ a.

        Raises:
            ValueError: If the root shape or the band selection is invalid.
        """
        response = linearization.response
        if response.wavelength_law is not None:
            if band is not None:
                raise ValueError("band applies only to a chromatic linearization")
            band = 0
        elif band is None or not 0 <= band < response.e_nom.shape[0]:
            raise ValueError("select a wavelength band of the linearization")
        nominal, derivatives = response.per_pixel()
        e_nom, g = nominal[band], derivatives[band]
        root = as_float_leaf(root)
        if root.ndim != 2 or root.shape[0] != linearization.n_modes:
            raise ValueError("expected root shape (physical modes, latent modes)")
        columns = g.reshape(linearization.n_modes, -1).T
        return cls(
            e_nom.ravel(),
            columns @ root,
            grid=response.grid,
            input_energy=response.input_energy[band],
            pixel_area=1.0,
            remainder=response.remainder,
        )

    def __check_init__(self):
        """Check the pixel and mode axes."""
        if self.factor.ndim != 2 or self.e_nom.shape != self.factor.shape[:1]:
            raise ValueError("expected e_nom (pixels,) and factor (pixels, modes)")
        if self.factor.shape[1] == 0:
            raise ValueError("field factor has rank zero")
        if self.input_energy.ndim:
            raise ValueError("expected scalar input_energy")
        if self.pixel_area.shape not in ((), self.e_nom.shape):
            raise ValueError("expected scalar pixel_area or one area per pixel")


def _real_coefficient(value):
    # Keep a host float32 coefficient identifiable by the tail precision guard.
    if getattr(value, "dtype", None) == np.float32:
        value = jnp.asarray(value)
    return as_float_leaf(value)


class StatisticContraction(eqx.Module):
    """Coefficients of constant + linear.T @ a + a.T @ quadratic @ a.

    The quadratic coefficient is a real symmetric matrix on the mode space.

    Attributes:
        constant: Scalar constant coefficient.
        linear: Linear coefficient, shape (modes,).
        quadratic: Real symmetric quadratic coefficient, shape (modes, modes).
    """

    constant: Array = eqx.field(converter=_real_coefficient)
    linear: Array = eqx.field(converter=_real_coefficient)
    quadratic: Array = eqx.field(converter=_real_coefficient)

    def __check_init__(self):
        """Check that the mode-space coefficients agree in shape."""
        if self.constant.ndim or self.linear.ndim != 1:
            raise ValueError("expected scalar constant and linear (modes,)")
        if not self.linear.size:
            raise ValueError("statistic has rank zero")
        if self.quadratic.shape != (self.linear.size, self.linear.size):
            raise ValueError("expected quadratic (modes, modes)")

    def _scale(self):
        """Return the largest random coefficient, zero for a constant statistic."""
        scale = jnp.maximum(jnp.max(abs(self.linear)), jnp.max(abs(self.quadratic)))
        return jax.lax.stop_gradient(scale)


def contract(field_factor: FieldFactor, weights: Array) -> StatisticContraction:
    """Return coefficients for sum_p weights[p] * I[p] * pixel_area[p] / input_energy.

    I is an intensity density in energy per unit area. With dimensionless
    weights the integrated statistic is a flux fraction. In general the
    statistic has the units of the weights.

    Args:
        field_factor: Field and factor of the linearized speckle model.
        weights: Real weight per pixel.

    Returns:
        The constant, linear and quadratic coefficients of the statistic.
    """
    e, f = field_factor.e_nom, field_factor.factor
    weights = as_float_leaf(weights)
    if weights.shape != e.shape:
        raise ValueError("expected one weight per pixel")
    weights = weights * (field_factor.pixel_area / field_factor.input_energy)
    constant = weights @ (e.real**2 + e.imag**2)
    linear = 2 * (e.conj()[:, None] * f).real.T @ weights
    quadratic = (f.conj().T @ (weights[:, None] * f)).real
    return StatisticContraction(constant, linear, (quadratic + quadratic.T) / 2)


def contract_incoherent(
    field_factors: Sequence[FieldFactor], weights: Array
) -> StatisticContraction:
    """Sum weighted flux fractions for incoherent fields sharing one latent a.

    All fields use the same pixel weights and latent mode ordering. Each
    intensity is integrated with its own pixel areas and input energy.

    Args:
        field_factors: Fields of the incoherent components.
        weights: Real weight per pixel.

    Returns:
        The summed constant, linear and quadratic coefficients.
    """
    if not field_factors:
        raise ValueError("expected at least one field factor")
    total = contract(field_factors[0], weights)
    for field in field_factors[1:]:
        if field.factor.shape[1] != total.linear.size:
            raise ValueError("incoherent fields must share the same latent modes")
        term = contract(field, weights)
        total = StatisticContraction(
            total.constant + term.constant,
            total.linear + term.linear,
            total.quadratic + term.quadratic,
        )
    return total


def quadratic_share(contraction: StatisticContraction) -> Array:
    """Return the dimensionless fraction of variance due to the quadratic term.

    A constant statistic (no linear part and a zero quadratic part) has zero
    variance and no defined share: the result is NaN, and so is its gradient.

    Args:
        contraction: Coefficients of the statistic.

    Returns:
        The quadratic share of the variance, between 0 and 1, or NaN.
    """
    scale = contraction._scale()
    scale = jnp.where(scale == 0, 1.0, scale)
    b, m = contraction.linear / scale, contraction.quadratic / scale
    quadratic = 2 * jnp.sum(m**2)
    variance = b @ b + quadratic
    return quadratic / variance


def cumulants(contraction: StatisticContraction, order: int = 4) -> Array:
    """Return cumulants one through order, including the constant in the mean.

    For order k >= 2 the two terms are proportional to tr(M**k) and
    b.T @ M**(k-2) @ b, where the exponents denote matrix powers.

    Args:
        contraction: Coefficients of the statistic.
        order: Highest cumulant order.

    Returns:
        Cumulants one through order.
    """
    if order < 1:
        raise ValueError("order must be positive")
    b, m = contraction.linear, contraction.quadratic
    values = [contraction.constant + jnp.trace(m)]
    power = m
    vector = b
    for k in range(2, order + 1):
        trace = jnp.sum(power * m)
        scale = 2 ** (k - 2) * math.factorial(k - 1)
        values.append(scale * (2 * trace + k * (b @ vector) / 2))
        if k < order:
            power = power @ m
            vector = m @ vector
    return jnp.stack(values)
