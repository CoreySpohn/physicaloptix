"""The linear-stage contract of the optical train.

Every stage of an ``OpticalPath`` is linear in the field: ``E_out = L_n ... L_1 E_in``.
What is not linear is how the operators depend on their leaves (``exp(i phi)`` in a
phase screen, a shifted stop) and what is done to the output (``|E|^2``). A
``LinearStage`` states three things about itself:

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

__all__ = ["LinearStage", "adjoint_defect", "apply", "inner", "prepare"]


class LinearStage(eqx.Module):
    """A stage that is linear in the field, with its adjoint and declared structure.

    Attributes:
        pointwise: Declared structure: the stage multiplies the field by a finite array,
            so zeros of the field stay zeros.
        separable: Declared structure: the stage is a product of one transform per axis
            (a cacheable, windowable kernel pair).
    """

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
