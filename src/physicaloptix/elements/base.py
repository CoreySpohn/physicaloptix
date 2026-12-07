"""Element base contract and the sampled (ingested-array) optic."""

import dataclasses
import math
from abc import abstractmethod
from functools import cache
from typing import Self

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_complex_leaf, as_float_leaf, as_leaf
from hwoutils.transforms import shift_image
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
        field_linear: Multiplication by the fixed shifted transmission is linear.
        preserves_spectrum: The stage keeps the incident spectrum.
        transmission: Transmission array, ``(n, n)`` on ``grid``.
        grid: The grid the transmission was sampled on.
        plane: The plane the optic acts in.
        shift_px: Optional ``(x, y)`` shift in samples, shape ``(2,)``;
            ``+x`` moves the content to larger column index and ``+y`` to
            larger row index. ``None`` (default) applies no shift.
        guard: Set by ``prepare`` on a stop with a support box and no shift: a float
            scalar that is zero when the box holds. It is added to the output, so the
            check is evaluated before the result is used, and an error mode that
            returns NaN instead of raising poisons the result.
        shift_order: Interpolation order of the shift (static).
        box: Mode set by ``plan``: the support box a window was derived from, ``None``
            (default) when none was. ``prepare`` raises when the transmission is nonzero
            outside it, and the transmission can no longer be differentiated (its
            window would drop the part of the derivative outside the box); the shift
            stays differentiable.
        shift_bound_px: Mode set by ``plan``: the largest ``|shift_px|`` the window
            allows, per axis (zero for a stop planned without a shift); ``prepare``
            raises beyond it.
        shift_applied: Set by ``prepare`` when it applied a shift: the transmission is
            then the shifted array, which depends on the shift that produced it, so a
            second ``prepare`` checks it against ``box`` but does not freeze it.
        pointwise: Declared structure: the stage multiplies sample by sample.
    """

    field_linear = True
    preserves_spectrum = True
    transmission: Array = eqx.field(converter=_amplitude_leaf)
    grid: PixelGrid
    plane: PlaneKind = eqx.field(static=True)
    shift_px: Array | None = eqx.field(default=None, converter=optional_float_leaf)
    guard: Array | None = eqx.field(
        default=None, converter=optional_float_leaf, kw_only=True
    )
    shift_order: int = eqx.field(static=True, default=1)
    box: tuple | None = eqx.field(static=True, default=None, kw_only=True)
    shift_bound_px: float | None = eqx.field(static=True, default=None, kw_only=True)
    shift_applied: bool = eqx.field(static=True, default=False, kw_only=True)
    pointwise = True

    def _field_linearity_valid(self):
        return self.guard is None or (
            not isinstance(self.guard, jax.core.Tracer)
            and self.guard.shape == ()
            and self.guard.item() == 0
        )

    @property
    def norm_bound(self):
        """Largest amplitude of the transmission after interpolation of any shift."""
        return jnp.max(jnp.abs(self.shifted_transmission()))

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

    def prepare(self, name=None):
        """The optic ready for repeated calls: guards checked, shift applied once.

        Where a plan fixed a window on this stop (``box``, ``shift_bound_px``) the
        guards run here, inside ``jit`` and under ``grad`` (``eqx.error_if``): the
        transmission must be zero outside ``box`` and the shift within the bound. The
        shifted transmission is computed once, so a fold over many nodes and sources
        interpolates the stop once, and it stays differentiable in ``shift_px``.

        Preparing a prepared stop checks its current leaves again against what the
        window rests on: the stop that came out of the shift records the box grown by
        the shift bound, which the shifted transmission must stay inside, and a zero
        bound, which refuses a further shift.

        Args:
            name: The stage name in its path, so an error names the stage to declare
                free.

        Returns:
            A ``SampledOptic`` with the shifted transmission and ``shift_px=None``.
        """
        transmission, shift, guard = self.transmission, self.shift_px, self.guard
        where = stage_label(name)
        checks = []
        if self.box is not None:
            (r0, r1), (c0, c1) = self.box
            if not self.shift_applied:
                transmission = _frozen(transmission, name)
            checks.append(
                (
                    any_by_rows(
                        lambda rows, t: (
                            (t != 0)
                            & ~(
                                ((rows >= r0) & (rows < r1))[:, None]
                                & (
                                    (jnp.arange(t.shape[1]) >= c0)
                                    & (jnp.arange(t.shape[1]) < c1)
                                )[None, :]
                            )
                        ),
                        transmission,
                    ),
                    f"the stop is nonzero outside the support box its plan windowed "
                    f"on (it changed after planning); plan again with {where} "
                    "declared free",
                )
            )
        if shift is not None and self.shift_bound_px is not None:
            checks.append(
                (
                    jnp.any(jnp.abs(shift) > self.shift_bound_px),
                    f"the stop shift exceeds the bound its plan windowed on "
                    f"({where}); plan again with a larger shift_bound_px",
                )
            )
        for bad, message in checks:
            # Thread the check onto a small float leaf the stop consumes: the shift
            # when there is one, else a scalar guard (neither copies the transmission).
            if shift is not None:
                shift = eqx.error_if(shift, bad, message)
            else:
                guard = eqx.error_if(
                    jnp.zeros((), transmission.real.dtype) if guard is None else guard,
                    bad,
                    message,
                )
        prepared = dataclasses.replace(
            self, transmission=transmission, shift_px=shift, guard=guard
        )
        box, bound = self.box, self.shift_bound_px
        if shift is not None and box is not None and bound is not None:
            # The shift is baked in: the window rests on the box grown by the bound.
            spread = math.ceil(bound)
            sizes = self.grid.shape
            box = tuple(
                (max(lo - spread, 0), min(hi + spread, n))
                for (lo, hi), n in zip(box, sizes, strict=True)
            )
            bound = 0.0
        return dataclasses.replace(
            prepared,
            transmission=prepared.shifted_transmission(),
            shift_px=None,
            box=box,
            shift_bound_px=bound,
            shift_applied=self.shift_applied or shift is not None,
        )

    def adjoint(self, field, template=None):
        """The weighted adjoint of ``__call__``: multiply by the conjugate transmission.

        Args:
            field: Field on the grid of the optic, in the optic plane.
            template: Unused; the adjoint is direct.

        Returns:
            Field with the same grid, plane and spectrum, multiplied by the conjugate
            of the (shifted) transmission.
        """
        validate_field(field, plane=self.plane, grid=self.grid, context="SampledOptic")
        return Field(
            data=self._guarded(field.data * jnp.conj(self.shifted_transmission())),
            grid=field.grid,
            plane=field.plane,
            spectrum=field.spectrum,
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
            data=self._guarded(field.data * transmission),
            grid=field.grid,
            plane=field.plane,
            spectrum=field.spectrum,
        )
