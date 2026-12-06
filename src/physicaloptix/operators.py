"""The linear-operator contract of the optical train, and the adjoint fold.

Every stage of an ``OpticalPath`` is linear in the field: ``E_out = L_n ... L_1 E_in``.
What is not linear is how the operators depend on their leaves (``exp(i phi)`` in a
phase screen, a shifted stop) and what is done to the output (``|E|^2``). A stage that
declares an ``adjoint`` method states its operator transpose exactly; a stage without
one is transposed by ``jax.linear_transpose`` of its call.

``adjoint(cofield)`` is the adjoint under the weighted inner products of the stage's
grids, ``<u, v> = pixel_area * sum(conj(u) * v)``. That is the pairing
``Fraunhofer.backward`` documents, and it is what makes the continuous transforms and
the pointwise stages agree with each other. ``adjoint_defect`` measures how well a
stage keeps the identity ``<v, T u> = <T* v, u>``.

``fold_adjoint`` applies a path with a custom reverse rule: one forward pass, then one
adjoint pass whose stage cotangents are exact transposes, so no stage is recomputed and
no transform residual is stored. Only the field entering a stage that has a
differentiated leaf is kept. The rule supports reverse mode only: forward mode
(``jvp``, ``linearize``) through ``fold_adjoint`` raises, so a Gauss-Newton product
runs on the plain fold.
"""

import dataclasses
import functools
from typing import Protocol, runtime_checkable

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.custom_derivatives import CustomVJPPrimal

from physicaloptix.core import Field
from physicaloptix.transforms import (
    Fraunhofer,
    Fresnel,
    FullBandFraunhofer,
    WindowedFraunhofer,
)

__all__ = [
    "LinearOperator",
    "adjoint_defect",
    "apply",
    "default_adjoint",
    "fold_adjoint",
    "inner",
]

_PROPAGATORS = (Fraunhofer, Fresnel, FullBandFraunhofer, WindowedFraunhofer)


@runtime_checkable
class LinearOperator(Protocol):
    """A stage that is linear in the field and states its adjoint.

    The forward map is ``__call__`` for an element and ``forward`` for a propagator
    (``apply`` picks the right one).
    """

    def adjoint(self, field: Field) -> Field:
        """The adjoint of the stage under the weighted inner products of its grids.

        Args:
            field: A field in the output plane, on the output grid.

        Returns:
            The field in the input plane, on the input grid.
        """
        ...


def apply(op, field):
    """The forward map of a stage: ``forward`` for a propagator, ``__call__`` otherwise.

    Args:
        op: An element or propagator.
        field: The field to act on.

    Returns:
        The field after the stage.
    """
    if isinstance(op, _PROPAGATORS):
        return op.forward(field)
    return op(field)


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
    """Normalized failure of ``<v, T u> = <T* v, u>`` for a stage ``T`` with an adjoint.

    Args:
        op: A stage with an ``adjoint`` method.
        u: A field in the input plane of ``op``.
        v: A field in the output plane of ``op``.

    Returns:
        ``|<v, T u> - <T* v, u>| / (|T u| |v|)`` with the weighted norms.
    """
    t_u = apply(op, u)
    t_star_v = op.adjoint(v)
    gap = jnp.abs(inner(v, t_u) - inner(t_star_v, u))
    norm = jnp.sqrt(jnp.real(inner(t_u, t_u))) * jnp.sqrt(jnp.real(inner(v, v)))
    return gap / norm


def default_adjoint(op, field_in, cofield):
    """The weighted adjoint of any stage by ``jax.linear_transpose``.

    The reference a hand-written ``adjoint`` is tested against; costs a trace of ``op``.

    Args:
        op: Any stage, linear in the field.
        field_in: A field in the input plane (only its shape, grid and plane are used).
        cofield: A field in the output plane, on the output grid.

    Returns:
        The field in the input plane, on the input grid.
    """

    def forward(data):
        return apply(
            op, Field(data, field_in.grid, field_in.plane, field_in.spectrum)
        ).data

    structure = jax.ShapeDtypeStruct(field_in.data.shape, field_in.data.dtype)
    out_grid = jax.eval_shape(apply, op, field_in).grid
    (transposed,) = jax.linear_transpose(forward, structure)(jnp.conj(cofield.data))
    ratio = out_grid.pixel_area / field_in.grid.pixel_area
    data = ratio * jnp.conj(transposed)
    return Field(data, field_in.grid, field_in.plane, field_in.spectrum)


def _adjoint_step(op, w_out, field_in, field_out):
    """One adjoint step on the conjugated cotangent ``w = conj(ct)``.

    ``jax.vjp`` pulls back with the plain transpose ``T^T``; with ``w = conj(c)`` it
    reads ``w_in = conj(T^T conj(w)) = T^H w``, and ``T^H = r T*`` with ``T*`` the
    weighted adjoint and ``r`` the input over the output cell area. A stage with a
    declared adjoint therefore needs no conjugation at all; any other is transposed
    by JAX.
    """
    if isinstance(op, LinearOperator):
        ratio = field_in.grid.pixel_area / field_out.grid.pixel_area
        cofield = Field(w_out, field_out.grid, field_out.plane, field_out.spectrum)
        return ratio * op.adjoint(cofield).data

    def forward(data):
        return apply(
            op, Field(data, field_in.grid, field_in.plane, field_in.spectrum)
        ).data

    (data,) = jax.linear_transpose(forward, field_in.data)(jnp.conj(w_out))
    return jnp.conj(data)


@jax.tree_util.register_static
@dataclasses.dataclass(frozen=True)
class _Plan:
    """Which stage inputs are kept and whether the input field needs a cotangent.

    Attributes:
        needed: One flag per stage, true when a leaf of the stage is differentiated.
        field_wanted: Whether the input field is differentiated.
    """

    needed: tuple
    field_wanted: bool


def _is_none(x):
    return x is None


def _is_primal(x):
    return isinstance(x, CustomVJPPrimal)


def _wanted(flags):
    return any(bool(leaf) for leaf in jax.tree.leaves(flags))


def _rebuild(static, arrays):
    path_static, grid, plane, _ = static
    path_arrays, data = arrays
    return eqx.combine(path_arrays, path_static), Field(data, grid, plane)


@functools.partial(jax.custom_vjp, nondiff_argnums=(0,))
def _fold(static, arrays):
    path, field = _rebuild(static, arrays)
    for stage in path.stages:
        field = apply(stage.op, field)
    return field.data


def _fold_fwd(static, arrays):
    values = jax.tree.map(lambda p: p.value, arrays, is_leaf=_is_primal)
    flags = jax.tree.map(lambda p: p.perturbed, arrays, is_leaf=_is_primal)
    path, field = _rebuild(static, values)
    needed = tuple(_wanted(stage_flags) for stage_flags in flags[0].stages)
    kept = []
    for stage, wanted in zip(path.stages, needed, strict=True):
        kept.append(field.data if wanted else None)
        field = apply(stage.op, field)
    residual = (values[0], tuple(kept), _Plan(needed, bool(flags[1])))
    return field.data, residual


def _fold_bwd(static, residual, ct):
    path_arrays, kept, flags = residual
    needed, field_wanted = flags.needed, flags.field_wanted
    path = eqx.combine(path_arrays, static[0])
    stages = path.stages
    if isinstance(ct, jax.custom_derivatives.SymbolicZero):
        ct = jnp.zeros(ct.shape, ct.dtype)
    lowest = (
        0
        if field_wanted
        else min((k for k, wanted in enumerate(needed) if wanted), default=len(stages))
    )

    # Shapes, grids and planes of every stage input and output, from a trace.
    def chain(arrays, data):
        traced_path, field = _rebuild(static, (arrays, data))
        fields = [field]
        for stage in traced_path.stages:
            fields.append(apply(stage.op, fields[-1]))
        return fields

    fields = jax.eval_shape(chain, path_arrays, static[3])
    w = jnp.conj(ct)
    stage_grads = [None] * len(stages)
    for k in range(len(stages) - 1, lowest - 1, -1):
        op = stages[k].op
        if needed[k]:
            field_k = Field(
                kept[k], fields[k].grid, fields[k].plane, fields[k].spectrum
            )
            ct_k = Field(jnp.conj(w), fields[k + 1].grid, fields[k + 1].plane, None)
            _, pull = eqx.filter_vjp(lambda o, f=field_k: apply(o, f), op)
            (stage_grads[k],) = pull(ct_k)
        if k > lowest or field_wanted:
            w = _adjoint_step(op, w, fields[k], fields[k + 1])

    flat = []
    for stage, grad in zip(stages, stage_grads, strict=True):
        primal = jax.tree.leaves(stage, is_leaf=_is_none)
        grads = (
            [None] * len(primal)
            if grad is None
            else jax.tree.leaves(grad, is_leaf=_is_none)
        )
        flat.extend(g for p, g in zip(primal, grads, strict=True) if eqx.is_array(p))
    path_grad = jax.tree.unflatten(jax.tree.structure(path_arrays), flat)
    return ((path_grad, jnp.conj(w) if field_wanted else None),)


_fold.defvjp(_fold_fwd, _fold_bwd, symbolic_zeros=True)


def fold_adjoint(path, field):
    """Apply every stage of ``path`` with the adjoint reverse rule.

    The value is the plain fold. Reverse mode costs one forward and one adjoint pass:
    the cotangent of each stage's input comes from the stage's ``adjoint`` (or its
    ``jax.linear_transpose``), the cotangent of a stage's leaves from ``jax.vjp`` of
    that stage on the field entering it. That field is the only residual kept, and only
    for stages whose leaves are differentiated; neither the input field nor any
    intermediate of a transform is stored. Forward mode is not supported.

    Args:
        path: An ``OpticalPath`` already bound to a wavelength.
        field: The input field (monochromatic).

    Returns:
        The field after the last stage.
    """
    path_arrays, path_static = eqx.partition(path, eqx.is_array)
    data_struct = jax.ShapeDtypeStruct(field.data.shape, field.data.dtype)
    static = (path_static, field.grid, field.plane, data_struct)
    data = _fold(static, (path_arrays, field.data))
    out_struct = jax.eval_shape(_apply_chain, path, field)
    return Field(data, out_struct.grid, out_struct.plane, out_struct.spectrum)


def _apply_chain(path, field):
    for stage in path.stages:
        field = apply(stage.op, field)
    return field
