"""Derivatives against differences, with one compiled program for each order."""

import jax
import jax.numpy as jnp
import numpy as np


def _like(rng, x):
    """Draw normal numbers with the shape and the dtype of ``x``."""
    x = jnp.asarray(x) if not hasattr(x, "dtype") else x
    draw = rng.normal(size=x.shape)
    if np.issubdtype(x.dtype, np.complexfloating):
        draw = draw + 1j * rng.normal(size=x.shape)
    return np.asarray(draw, x.dtype)


def _product(a, b):
    """The real part of the inner product of two trees."""
    pairs = zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True)
    return sum(np.vdot(np.asarray(x), np.asarray(y)).real for x, y in pairs)


def check_slopes(
    fn, args, order=1, *, modes=("fwd", "rev"), eps=1e-4, atol=0.0, rtol=0.0
):
    """Compare the slopes of ``fn`` along a drawn direction with central differences.

    It checks what ``jax.test_util.check_grads`` checks. That one calls the function and
    its derivatives one by one and out of compiled code, which costs four programs or
    more for each slope. Here the two ends of the difference and both derivatives are
    one program.

    Args:
        fn: Function of arrays, or of trees of them, that returns a tree of arrays.
        args: Tuple of its arguments.
        order: 1 for the slopes, 2 for the slopes of the slopes too.
        modes: ``"fwd"`` for the forward product, ``"rev"`` for the reverse one.
        eps: Step of the difference along the drawn direction, in absolute units.
        atol: Absolute tolerance.
        rtol: Relative tolerance.

    Returns:
        The value of ``fn`` at ``args``, from the same program.
    """
    rng = np.random.default_rng(0)
    along = jax.tree.map(lambda x: _like(rng, x), args)
    out = jax.eval_shape(fn, *args)
    back = jax.tree.map(lambda x: _like(rng, x), out)

    def slopes(*args):
        value, found = None, {}
        if "fwd" in modes:
            value, found["fwd"] = jax.jvp(fn, args, along)
        if "rev" in modes:
            value, pull = jax.vjp(fn, *args)
            found["rev"] = pull(jax.tree.map(jnp.conj, back))
        return found, value

    @jax.jit
    def run(args):
        def end(step):
            return fn(*jax.tree.map(lambda x, d: x + step * d, args, along))

        return end(eps), end(-eps), slopes(*args)

    up, down, (found, value) = run(args)
    target = jax.tree.map(lambda a, b: np.asarray(a - b) / (2 * eps), up, down)
    tolerances = {"atol": atol, "rtol": rtol}
    if "fwd" in modes:
        jax.tree.map(
            lambda a, b: np.testing.assert_allclose(a, b, **tolerances),
            found["fwd"],
            target,
        )
    if "rev" in modes:
        pulled = _product(along, jax.tree.map(np.conj, found["rev"]))
        np.testing.assert_allclose(pulled, _product(target, back), **tolerances)
    if order > 1:
        again = {"modes": modes, "eps": eps, **tolerances}
        check_slopes(lambda *args: slopes(*args)[0], args, order - 1, **again)
    return value
