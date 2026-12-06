"""The path fold: one rule for values, gradients and Gauss-Newton products.

``fold`` applies the stages of an ``OpticalPath`` in order. Its derivative is one
``jax.custom_jvp`` rule built from the ``LinearStage`` contract (``core/stage.py``):

- the tangent entering a stage with a differentiated leaf is the ``jax.jvp`` of that
  stage on the field entering it (only that field is kept, and only for such stages);
- the tangent already in flight crosses every later stage with
  ``jax.custom_derivatives.linear_call``, whose transpose is the stage's adjoint, so no
  stage is recomputed on the way back and no transform residual is stored.

Because the rule is a JVP, reverse mode (``jax.grad``, ``jax.vjp``) is one forward pass
plus one adjoint pass, and forward mode (``jax.jvp``, ``jax.linearize``) works, so a
Gauss-Newton product is ``linearize`` followed by ``linear_transpose`` on the same
rule. ``plain_fold`` is the same value by ordinary autodiff, used when intermediate
fields are tapped or saved and as the reference in tests.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from jax._src import core as _core
from jax._src.custom_derivatives import linear_call_p
from jax._src.interpreters import batching as _batching
from jax.custom_derivatives import linear_call

from physicaloptix.core import Field, LinearStage, adjoint_defect, apply, inner
from physicaloptix.core.stage import declares_adjoint

__all__ = [
    "LinearStage",
    "adjoint_defect",
    "apply",
    "fold",
    "inner",
    "plain_fold",
]


def plain_fold(path, field):
    """Apply every stage of ``path`` in order, differentiated by ordinary autodiff.

    Args:
        path: An ``OpticalPath`` already bound to a wavelength.
        field: The input field.

    Returns:
        The field after the last stage.
    """
    for stage in path.stages:
        field = apply(stage.op, field)
    return field


def _batch_linear_call(
    args, dims, *, callee, transpose_thunk, num_callee_consts, num_res
):
    """Batching rule JAX lacks for ``linear_call``: vmap both callees, call again.

    The batched call is a ``linear_call`` whose forward and transpose are the vmapped
    forward and transpose, so forward mode over batched tangents (``jacfwd``, a vmap of
    ``jvp`` over drift modes) and reverse mode over that still use the stage adjoint.
    """
    size = next(x.shape[d] for x, d in zip(args, dims, strict=True) if d is not None)
    args = [
        x if d is None else jnp.moveaxis(x, d, 0)
        for x, d in zip(args, dims, strict=True)
    ]
    axes = [None if d is None else 0 for d in dims]
    n_res = num_callee_consts + num_res
    resid, lin = args[:n_res], args[n_res:]
    lin = [
        x if d is not None else jnp.broadcast_to(x, (size, *x.shape))
        for x, d in zip(lin, dims[n_res:], strict=True)
    ]
    res_axes = axes[:n_res]

    def forward(r, x):
        return jax.vmap(
            lambda rr, xx: _core.eval_jaxpr(callee, (), *rr, *xx), in_axes=(res_axes, 0)
        )(r, x)

    def transpose(r, ct):
        jaxpr, consts = transpose_thunk()
        return jax.vmap(
            lambda rr, cc: _core.eval_jaxpr(
                jaxpr, consts, *rr[num_callee_consts:], *cc
            ),
            in_axes=(res_axes, 0),
        )(r, ct)

    out = linear_call(forward, transpose, list(resid), list(lin))
    return out, [0] * len(out)


_batching.primitive_batchers[linear_call_p] = _batch_linear_call


def _linear(op, state, out, tangent):
    """``op`` applied to a tangent field, linear in it, transposed by the adjoint.

    The leaves of ``op`` are residuals: their own tangents are handled by the caller.
    """
    arrays, static = eqx.partition(op, eqx.is_array)

    def forward(leaves, data):
        stage = eqx.combine(leaves, static)
        return apply(stage, Field(data, state.grid, state.plane, state.spectrum)).data

    def transpose(leaves, cotangent):
        stage = eqx.combine(leaves, static)
        if not declares_adjoint(stage):
            structure = jax.ShapeDtypeStruct(tangent.shape, tangent.dtype)
            (data,) = jax.linear_transpose(lambda d: forward(leaves, d), structure)(
                cotangent
            )
            return data
        # JAX's transpose is T^T c = conj(T^H conj(c)), and T^H = (A_in / A_out) T*.
        cofield = Field(jnp.conj(cotangent), out.grid, out.plane, out.spectrum)
        ratio = state.grid.pixel_area / out.grid.pixel_area
        return jnp.conj(ratio * stage.adjoint(cofield, template=state).data)

    @eqx.filter_custom_jvp
    def crossed(leaves, data):
        return linear_call(forward, transpose, leaves, data)

    @crossed.def_jvp
    def _crossed_jvp(primals, tangents):
        # linear_call cannot be differentiated in its residuals, which higher orders
        # (grad of jvp, jvp of jvp) need: the leaf term uses the stage's own forward.
        leaves, data = primals
        leaves_dot, data_dot = tangents
        out = crossed(leaves, data)
        dot = None if data_dot is None else crossed(leaves, data_dot)
        if any(leaf is not None for leaf in jax.tree.leaves(leaves_dot)):
            _, via_leaves = eqx.filter_jvp(
                lambda leaf: forward(leaf, data), (leaves,), (leaves_dot,)
            )
            dot = via_leaves if dot is None else dot + via_leaves
        return out, jnp.zeros_like(out) if dot is None else dot

    return crossed(arrays, tangent)


@eqx.filter_custom_jvp
def _fold(path, field):
    return plain_fold(path, field)


@_fold.def_jvp
def _fold_jvp(primals, tangents):
    path, field = primals
    path_tangent, field_tangent = tangents
    state = field
    tangent = None if field_tangent is None else field_tangent.data
    for stage, stage_tangent in zip(path.stages, path_tangent.stages, strict=True):
        op, op_tangent = stage.op, stage_tangent.op
        template = jax.eval_shape(apply, op, state)
        injected = None
        if any(leaf is not None for leaf in jax.tree.leaves(op_tangent)):
            data, injected = eqx.filter_jvp(
                lambda o, s=state: apply(o, s).data, (op,), (op_tangent,)
            )
        else:
            data = apply(op, state).data
        out = Field(data, template.grid, template.plane, state.spectrum)
        if tangent is not None:
            crossed = _linear(op, state, out, tangent)
            tangent = crossed if injected is None else crossed + injected
        else:
            tangent = injected
        state = out
    nones = jax.tree.map(lambda _: None, state)
    tangent_field = eqx.tree_at(
        lambda f: f.data,
        nones,
        jnp.zeros_like(state.data) if tangent is None else tangent,
        is_leaf=lambda x: x is None,
    )
    return state, tangent_field


def fold(path, field):
    """Apply every stage of ``path``; the derivative is the one rule above.

    The value is ``plain_fold``. Reverse mode costs one forward and one adjoint pass.
    Forward mode and Gauss-Newton products use the same rule.

    Args:
        path: An ``OpticalPath`` already bound to a wavelength.
        field: The input field (monochromatic).

    Returns:
        The field after the last stage.
    """
    out = _fold(path, field)
    return Field(out.data, out.grid, out.plane, field.spectrum)
