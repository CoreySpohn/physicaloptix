"""Element base contract and the sampled (ingested-array) optic."""

import dataclasses
from abc import abstractmethod
from functools import cache
from typing import Self

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import (
    as_array_leaf,
    as_complex_leaf,
    as_float_leaf,
    optional,
)
from jaxtyping import Array
from optixstuff.grids import PixelGrid

from physicaloptix.core import Field, LinearStage, PlaneKind, validate_field


class Element(LinearStage):
    """An optic: a plane-validated ``Field -> Field`` operator.

    Concrete elements declare the plane they act in (``plane``) and validate
    the incoming field against it, so a focal-plane mask dropped in a pupil
    fails loudly instead of silently doing the wrong thing.

    Attributes:
        plane: Plane the element acts in; incoming fields are validated against it.
    """

    plane: eqx.AbstractVar[PlaneKind]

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
    """Use hwoutils.leaves.optional(as_float_leaf).

    Args:
        value: Input to the shared converter.

    Returns:
        The converted leaf.
    """
    return optional(as_float_leaf)(value)


def array_leaf(value):
    """Use hwoutils.leaves.as_array_leaf.

    Args:
        value: Input to the shared converter.

    Returns:
        The converted leaf.
    """
    return as_array_leaf(value)


def optional_leaf(value):
    """Use hwoutils.leaves.optional(as_array_leaf).

    Args:
        value: Input to the shared converter.

    Returns:
        The converted leaf.
    """
    return optional(as_array_leaf)(value)


def any_by_rows(fn, x, block=64):
    """``jnp.any(fn(row_index, x))`` evaluated a block of rows at a time.

    A reduction over a large array materializes its elementwise input on CPU; looping
    over row blocks keeps that temporary at one block.

    Args:
        fn: ``fn(rows, block) -> bool array``, with ``rows`` the row indices of the
            block of ``x``.
        x: Two-dimensional array.
        block: Rows per block; the whole array at once when it does not divide the rows.

    Returns:
        Boolean scalar.
    """
    n = x.shape[0]
    rows = jnp.arange(n)
    if n % block:
        return jnp.any(fn(rows, x))
    blocks = (rows.reshape(-1, block), x.reshape(n // block, block, -1))
    return jnp.any(jax.lax.map(lambda b: jnp.any(fn(*b)), blocks))


def stage_label(name):
    """How a guard message refers to a stage: by name when the path supplied it.

    Args:
        name: The stage name, or ``None`` when the caller did not supply one.

    Returns:
        ``"stage 'name'"``, or ``"this stage"`` without a name.
    """
    return "this stage" if name is None else f"stage {name!r}"


@cache
def _frozen_for(name):
    """The identity on a transmission whose derivative raises, naming ``name``."""

    @jax.custom_jvp
    def frozen(transmission):
        return transmission

    @frozen.defjvp
    def frozen_jvp(primals, tangents):
        declare = "<stage name>" if name is None else repr(name)
        raise ValueError(
            "the transmission of a stop whose support fixed a window is frozen by the "
            f"plan; plan with {stage_label(name)} declared free "
            f"(PlanDomain(free=({declare},))) or differentiate the unplanned path"
        )

    return frozen


def _frozen(transmission, name):
    """The transmission of a stop that fixed a window; it does not differentiate."""
    return _frozen_for(name)(transmission)


class SampledOptic(Element):
    """An ingested transmission array, stamped with the grid it was sampled on.

    For measured or design-optimized masks (e.g. an apodizer or Lyot stop
    ingested from a design-survey FITS): hard-edged, applied by pointwise
    multiplication, and refusing any field on a mismatched grid rather than
    resampling behind your back.

    Attributes:
        field_linear: Multiplication by the fixed transmission is linear.
        preserves_spectrum: The stage keeps the incident spectrum.
        transmission: Transmission array, ``(n, n)`` on ``grid``.
        grid: The grid the transmission was sampled on.
        plane: The plane the optic acts in.
        guard: Set by ``prepare`` on a stop with a support box: a float
            scalar that is zero when the box holds. It is added to the output, so the
            check is evaluated before the result is used, and an error mode that
            returns NaN instead of raising poisons the result.
        box: Mode set by ``plan``: the support box a window was derived from, ``None``
            (default) when none was. ``prepare`` raises when the transmission is nonzero
            outside it, and the transmission can no longer be differentiated (its
            window would drop the part of the derivative outside the box).
        pointwise: Declared structure: the stage multiplies sample by sample.
    """

    field_linear = True
    preserves_spectrum = True
    transmission: Array = eqx.field(converter=_amplitude_leaf)
    grid: PixelGrid
    plane: PlaneKind = eqx.field(static=True)
    guard: Array | None = eqx.field(
        default=None, converter=optional(as_float_leaf), kw_only=True
    )
    box: tuple | None = eqx.field(static=True, default=None, kw_only=True)
    pointwise = True

    def _field_linearity_valid(self):
        return self.guard is None or (
            not isinstance(self.guard, jax.core.Tracer)
            and self.guard.shape == ()
            and self.guard.item() == 0
        )

    @property
    def norm_bound(self):
        """Largest amplitude of the transmission."""
        return jnp.max(jnp.abs(self.transmission))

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

    def _guarded(self, data):
        """Add the check scalar of ``prepare`` to ``data``.

        The scalar is zero, or NaN after a failed check under an error mode that does
        not raise.
        """
        if self.guard is None:
            return data
        return data + self.guard.astype(data.real.dtype)

    def support_box(self):
        """Structure declaration: the bounding box of the nonzero transmission.

        Returns:
            ``((row0, row1), (col0, col1))`` half-open, or ``None``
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

    def prepare(self, name=None):
        """Check the support of a windowed stop before propagation.

        Args:
            name: Stage name to include in any support error.

        Returns:
            The optic with a scalar guard consumed by the forward and adjoint.
        """
        if self.box is None:
            return self
        (r0, r1), (c0, c1) = self.box
        transmission = _frozen(self.transmission, name)
        outside = any_by_rows(
            lambda rows, t: (
                (t != 0)
                & ~(
                    ((rows >= r0) & (rows < r1))[:, None]
                    & ((jnp.arange(t.shape[1]) >= c0) & (jnp.arange(t.shape[1]) < c1))[
                        None, :
                    ]
                )
            ),
            transmission,
        )
        guard = eqx.error_if(
            jnp.zeros((), transmission.real.dtype)
            if self.guard is None
            else self.guard,
            outside,
            "the stop is nonzero outside the support box its plan windowed "
            f"on (it changed after planning); plan again with {stage_label(name)} "
            "declared free",
        )
        return dataclasses.replace(self, transmission=transmission, guard=guard)

    def adjoint(self, field, template=None):
        """The weighted adjoint of ``__call__``: multiply by the conjugate transmission.

        Args:
            field: Field on the grid of the optic, in the optic plane.
            template: Unused; the adjoint is direct.

        Returns:
            Field with the same grid, plane and spectrum, multiplied by the conjugate
            of the transmission.
        """
        validate_field(field, plane=self.plane, grid=self.grid, context="SampledOptic")
        return Field(
            data=self._guarded(field.data * jnp.conj(self.transmission)),
            grid=field.grid,
            plane=field.plane,
            spectrum=field.spectrum,
        )

    def __call__(self, field):
        """Multiply the field by the transmission.

        Args:
            field: Field on the grid of the optic, in the optic plane.

        Returns:
            Field with the same grid, plane and spectrum after multiplication.
        """
        validate_field(field, plane=self.plane, grid=self.grid, context="SampledOptic")
        transmission = self.transmission
        return Field(
            data=self._guarded(field.data * transmission),
            grid=field.grid,
            plane=field.plane,
            spectrum=field.spectrum,
        )
