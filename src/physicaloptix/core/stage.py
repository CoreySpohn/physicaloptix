"""The linear-stage contract of the optical train.

Built-in optical operators are linear in the field: ``E_out = L_n ... L_1 E_in``.
Their dependence on optical parameters can be nonlinear. Each concrete operator
declares field linearity and its energy-norm gain for finite-displacement bounds.
A ``LinearStage`` also states:

- the forward map, ``apply`` (the element's ``__call__``, or a propagator's
  ``forward``);
- ``adjoint``: the adjoint under the weighted inner products of the stage grids,
  ``<u, v> = pixel_area * sum(conj(u) * v)``, which is the pairing
  ``Fraunhofer.backward`` documents. The default is the transpose from
  ``jax.linear_transpose`` of ``apply``; a stage overrides it only where a direct
  form is cheaper (transforms, masks, sampled optics), and each override is dot-tested;
- declared structure the planner reads: ``pointwise``, ``support_box``, ``varying_rows``
  and ``separable``.

The adjoints are a tested contract for callers that need ``J^H r`` directly (matrix-free
control, range finding). The path's own derivatives come from ordinary autodiff of the
forward maps.
"""

from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp

from physicaloptix.core.field import Field

__all__ = [
    "LinearStage",
    "adjoint_defect",
    "apply",
    "inner",
    "is_field_linear",
    "prepare",
    "stage_norm_bound",
]


class LinearStage(eqx.Module):
    """A stage that is linear in the field, with its adjoint and declared structure.

    Attributes:
        field_linear: Literal class Boolean declaring linearity in the field at
            fixed optical parameters. Concrete stages opt in explicitly.
        preserves_spectrum: Set this literal class Boolean to True only if the
            stage retains the incident spectrum and each output wavelength
            plane depends solely on the input plane at the same node. A stage
            that mixes or reorders wavelength data must leave it undeclared
            or set it to False, even if it returns the original spectrum.
        norm_bound: Upper bound on the induced norm for fields weighted by the
            square root of their grid cell area. For a spectrum-preserving
            stage the bound must hold at every node individually. A property
            may evaluate it from the current leaves. None means undeclared.
        pointwise: Declared structure: the stage multiplies the field by a finite array,
            so zeros of the field stay zeros.
        separable: Declared structure: the stage is a product of one transform per axis
            (a cacheable, windowable kernel pair).
    """

    field_linear: ClassVar[bool] = False
    preserves_spectrum: ClassVar[bool] = False
    norm_bound: ClassVar[float | None] = None
    pointwise: ClassVar[bool] = False
    separable: ClassVar[bool] = False

    def apply(self, field):
        """The forward map of the stage.

        Args:
            field: The field to act on.

        Returns:
            The field after the stage.
        """
        return self(field)

    def adjoint(self, field, template=None):
        """The adjoint of ``apply`` under the weighted inner products of the grids.

        The default is the transpose by ``jax.linear_transpose``, which costs a trace of
        ``apply`` and needs ``template``; a stage with a direct form overrides this and
        ignores ``template``.

        Args:
            field: A field in the output plane, on the output grid.
            template: A field in the input plane (only its shape, grid and plane
                are used).

        Returns:
            The field in the input plane, on the input grid.
        """
        if template is None:
            raise ValueError(
                f"{type(self).__name__} needs `template` for its default adjoint"
            )
        structure = jax.ShapeDtypeStruct(template.data.shape, template.data.dtype)

        def forward(data):
            return apply(
                self, Field(data, template.grid, template.plane, template.spectrum)
            ).data

        (transposed,) = jax.linear_transpose(forward, structure)(jnp.conj(field.data))
        ratio = field.grid.pixel_area / template.grid.pixel_area
        data = ratio * jnp.conj(transposed)
        return Field(data, template.grid, template.plane, template.spectrum)

    def support_box(self):
        """Declared structure: the box outside which the stage's array is zero.

        Returns:
            ``((row0, row1), (col0, col1))`` half-open, or ``None`` when unknown.
        """
        return None

    def varying_rows(self):
        """Declared structure: the rows of a focal-plane array that vary along x.

        Returns:
            Row indices, or ``None`` when the stage has no constant-row structure.
        """
        return None


def is_field_linear(op):
    """Read the field-linearity declaration from the concrete stage class.

    A subclass can change the forward law, including through a helper used in
    an inherited forward method. Each implementation therefore opts in itself.

    Args:
        op: The stage operator.

    Returns:
        True if the stage explicitly declares a field-linear forward.
    """
    if vars(type(op)).get("field_linear") is not True:
        return False
    valid = getattr(op, "_field_linearity_valid", None)
    return valid is None or valid()


def preserves_spectrum(op):
    """Read the concrete declaration of independent propagation at each node.

    Args:
        op: The stage or path to inspect.

    Returns:
        True when the concrete class explicitly promises to keep the spectral
        metadata and map each input wavelength plane to its own output plane
        without mixing, reordering or relabeling the data.
    """
    return vars(type(op)).get("preserves_spectrum") is True


def stage_norm_bound(op, spectrum=None):
    """Read the concrete stage's energy-norm bound for a field spectrum.

    Args:
        op: The stage operator.
        spectrum: Input field spectrum, or None for a monochromatic field.

    Returns:
        A scalar upper bound, or None for an undeclared gain.
    """
    if not is_field_linear(op) or "norm_bound" not in vars(type(op)):
        return None
    if "norm_bound_at" in vars(type(op)):
        return op.norm_bound_at(spectrum)
    return op.norm_bound


def apply(op, field):
    """The forward map of any stage (``LinearStage.apply``, else ``op(field)``).

    Args:
        op: A stage.
        field: The field to act on.

    Returns:
        The field after the stage.
    """
    return op.apply(field) if isinstance(op, LinearStage) else op(field)


def prepare(op, name=None):
    """The stage ready for repeated calls: its ``prepare`` when it has one, else itself.

    Args:
        op: A stage.
        name: The stage's name in its path, so a guard error can name the stage to
            declare free.

    Returns:
        The prepared stage.
    """
    return op.prepare(name) if hasattr(op, "prepare") else op


def inner(u, v):
    """The weighted inner product ``pixel_area * sum(conj(u) * v)`` of two fields.

    Args:
        u: A field.
        v: A field on the same grid as ``u``.

    Returns:
        The complex scalar ``<u, v>``.
    """
    return u.grid.pixel_area * jnp.sum(jnp.conj(u.data) * v.data)


def adjoint_defect(op, u, v):
    """Normalized failure of ``<v, T u> = <T* v, u>`` for a stage ``T``.

    Args:
        op: A ``LinearStage``.
        u: A field in the input plane of ``op``.
        v: A field in the output plane of ``op``.

    Returns:
        ``|<v, T u> - <T* v, u>| / (|T u| |v|)`` with the weighted norms.
    """
    t_u = apply(op, u)
    t_star_v = op.adjoint(v, template=u)
    gap = jnp.abs(inner(v, t_u) - inner(t_star_v, u))
    norm = jnp.sqrt(jnp.real(inner(t_u, t_u))) * jnp.sqrt(jnp.real(inner(v, v)))
    return gap / norm
