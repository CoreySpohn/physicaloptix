"""Element base contract and the sampled (ingested-array) optic."""

from abc import abstractmethod
from typing import ClassVar, Self

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_complex_leaf, as_float_leaf, as_leaf
from hwoutils.transforms import shift_image
from jaxtyping import Array
from optixstuff.grids import PixelGrid

from physicaloptix.core import Field, PlaneKind, validate_field


class Element(eqx.Module):
    """An optic: a plane-validated ``Field -> Field`` operator.

    Concrete elements declare the plane they act in (``plane``) and validate
    the incoming field against it, so a focal-plane mask dropped in a pupil
    fails loudly instead of silently doing the wrong thing.

    Attributes:
        plane: Plane the element acts in; incoming fields are validated against it.
        pointwise: Structure declaration: the element multiplies the field by a finite
            array, so zeros of the field stay zeros (the planner windows on this).
    """

    plane: eqx.AbstractVar[PlaneKind]
    pointwise: ClassVar[bool] = False

    def __call__(self, field):
        """Apply the element to a field.

        A concrete element returns the field after the element.

        Args:
            field: Field to act on.
        """
        raise NotImplementedError


class AbstractCommandableElement(Element):
    """An optic driven by a real vector of commanded coefficients.

    Attributes:
        command: Real command vector of the element, in the units of its basis
            coefficients.
    """

    command: eqx.AbstractVar[Array]

    @property
    def command_kind(self) -> str | None:
        """Optional basis kind recorded in linearization products."""
        return None

    @abstractmethod
    def with_command(self, command: Array) -> Self:
        """Return this optic with a new command in the same units and layout.

        Args:
            command: Replacement command, with the shape and units of the current
                command.

        Returns:
            A copy of this optic carrying the new command.
        """


def _amplitude_leaf(value):
    """An amplitude as a strong leaf: complex stays complex, real is float."""
    return as_complex_leaf(value) if np.iscomplexobj(value) else as_float_leaf(value)


def optional_float_leaf(value):
    """A float leaf of the active dtype, or None.

    Args:
        value: A real value, or ``None``.

    Returns:
        A strong float array of the active dtype, or ``None``.
    """
    return None if value is None else as_float_leaf(value)


def array_leaf(value):
    """Retain the precision of strong amplitudes and the kind of discrete masks.

    Args:
        value: An amplitude, phasor or discrete mask.

    Returns:
        A strong array: inexact JAX arrays keep their precision, other values
        keep their kind in the active precision.
    """
    if isinstance(value, jax.Array) and jnp.issubdtype(value.dtype, jnp.inexact):
        return _amplitude_leaf(value)
    return as_leaf(value)


def optional_leaf(value):
    """A strong leaf of the value's own kind, or None.

    Args:
        value: An amplitude, phasor or discrete mask, or ``None``.

    Returns:
        The strong array from ``array_leaf``, or ``None``.
    """
    return None if value is None else array_leaf(value)


class SampledOptic(Element):
    """An ingested transmission array, stamped with the grid it was sampled on.

    For measured or design-optimized masks (e.g. an apodizer or Lyot stop
    ingested from a design-survey FITS): hard-edged, applied by pointwise
    multiplication, and refusing any field on a mismatched grid rather than
    resampling behind your back.

    An optional ``shift_px`` translates the transmission rigidly by a
    (possibly fractional, differentiable) number of samples at call time, for
    fitting a stop's position. The shift uses ``hwoutils.transforms.shift_image``
    at ``shift_order`` with zero fill. Order 1 (the default) is bilinear: its
    gradient with respect to the shift has a kink at integer shifts, where the
    left and right slopes differ (autodiff returns one of them), so
    gradient-based fits should not evaluate at an integer shift; order 3 is
    smoother but rings at hard edges. A zero shift
    returns the unshifted transmission exactly.

    Attributes:
        transmission: Transmission array, ``(n, n)`` on ``grid``.
        grid: The grid the transmission was sampled on.
        plane: The plane the optic acts in.
        shift_px: Optional ``(x, y)`` shift in samples, shape ``(2,)``;
            ``+x`` moves the content to larger column index and ``+y`` to
            larger row index. ``None`` (default) applies no shift.
        shift_order: Interpolation order of the shift (static).
        pointwise: True: the element multiplies the field by a finite array.
    """

    transmission: Array = eqx.field(converter=_amplitude_leaf)
    grid: PixelGrid
    plane: PlaneKind = eqx.field(static=True)
    shift_px: Array | None = eqx.field(default=None, converter=optional_float_leaf)
    shift_order: int = eqx.field(static=True, default=1)
    pointwise = True

    def spectral_breaks_nm(self) -> np.ndarray:
        """The fixed spatial transmission has no wavelength breaks.

        Returns:
            Empty array: the transmission is fixed in wavelength.
        """
        return np.empty(0)

    def __check_init__(self):
        """Validate that the transmission matches its stamped grid."""
        npix = self.grid.shape[0]
        if self.transmission.shape != (npix, npix):
            raise ValueError(
                f"transmission shape {self.transmission.shape} does not "
                f"match grid ({npix}, {npix})"
            )
        if self.shift_px is not None and jnp.shape(self.shift_px) != (2,):
            raise ValueError(
                f"shift_px must have shape (2,) as (x, y), got "
                f"{jnp.shape(self.shift_px)}"
            )

    def shifted_transmission(self):
        """The transmission after any shift, the array ``__call__`` multiplies by.

        Returns:
            The transmission, translated by ``shift_px`` when it is set.
        """
        transmission = self.transmission
        if self.shift_px is not None:
            transmission = shift_image(
                transmission,
                self.shift_px[1],
                self.shift_px[0],
                order=self.shift_order,
                cval=jnp.zeros((), dtype=transmission.dtype),
            )
        return transmission

    def support_box(self):
        """Structure declaration: the bounding box of the nonzero transmission.

        Returns:
            ``((row0, row1), (col0, col1))`` half-open, ignoring any shift, or ``None``
            for a traced or all-zero transmission.
        """
        if isinstance(self.transmission, jax.core.Tracer):
            return None
        stop = np.asarray(self.transmission) != 0
        if not stop.any():
            return None
        return tuple(
            (int(hits[0]), int(hits[-1]) + 1)
            for hits in (np.flatnonzero(stop.any(axis=a)) for a in (1, 0))
        )

    def __call__(self, field):
        """Multiply the field by the (shifted) transmission.

        Args:
            field: Field on the grid of the optic, in the optic plane.

        Returns:
            Field with the same grid, plane and spectrum, multiplied by the transmission
            after any shift.
        """
        validate_field(field, plane=self.plane, grid=self.grid, context="SampledOptic")
        transmission = self.shifted_transmission()
        return Field(
            data=field.data * transmission,
            grid=field.grid,
            plane=field.plane,
            spectrum=field.spectrum,
        )
