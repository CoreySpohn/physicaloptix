"""ModeBasis: the one programmable-state primitive.

A deformable mirror, per-segment piston/tip/tilt, global low-order wavefront
error, and a drift basis are all the same object: a constant mode stack ``B``
and a differentiable coefficient vector, with ``OPD = coeffs . B``. The
wavelength binds late -- the phasor ``exp(1j * 2 pi * opd / lambda)`` is
formed where the basis is applied, not stored here.
"""

from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.provenance import stamp_value
from jax.scipy.sparse.linalg import cg
from jaxtyping import Array


class ModeBasis(eqx.Module):
    """A fixed mode stack with differentiable coefficients.

    Attributes:
        B: Constant mode stack, shape ``(m, y, x)``, in the caller's length
            unit (an OPD basis) or fractional-amplitude unit. Not
            differentiated (see ``physicaloptix.diff_spec``).
        coeffs: The differentiable coefficient vector, shape ``(m,)``.
        kind: What the modes physically are: ``"opd"`` (default) or
            ``"amplitude"``. Consumers that assume a phase response (e.g.
            ``linearize``) check this tag.
        weight_digest: Digest of the pupil weight the modes were made
            tilt-free under, or ``None`` for a basis with no such pairing.
        names: Optional distinct names in the row order of ``B``. When
            permuting the maps, permute the coefficients and names together.
    """

    B: Array
    coeffs: Array
    kind: str = eqx.field(static=True, default="opd")
    weight_digest: str | None = eqx.field(static=True, default=None)
    names: tuple[str, ...] | None = eqx.field(static=True, default=None)

    def __check_init__(self):
        """Validate the mode stack, coefficient shapes, and kind tag."""
        if self.B.ndim != 3:
            raise ValueError(
                f"mode stack B must be 3D (m, y, x), got shape {self.B.shape}"
            )
        if self.coeffs.shape != (self.B.shape[0],):
            raise ValueError(
                f"coeffs has shape {self.coeffs.shape}; expected "
                f"({self.B.shape[0]},) to match the mode stack"
            )
        if self.kind not in ("opd", "amplitude"):
            raise ValueError(f"kind must be 'opd' or 'amplitude', got {self.kind!r}")
        if self.names is not None and (
            not isinstance(self.names, tuple)
            or len(self.names) != self.n_modes
            or not all(isinstance(name, str) and name for name in self.names)
            or len(set(self.names)) != self.n_modes
        ):
            raise ValueError("expected a tuple of distinct names, one per mode")

    def check_weight(self, weight):
        """Refuse a pupil weight other than the one the modes were built on.

        Args:
            weight: The weight map of the pupil the basis is paired with.

        Raises:
            ValueError: The basis carries no weight stamp, or the weight
                differs from the stamped one.
        """
        _check_weight(self.weight_digest, weight, "basis")

    @property
    def n_modes(self):
        """Number of modes in the stack."""
        return self.B.shape[0]

    @property
    def grid_shape(self):
        """Spatial shape of the sampled modes."""
        return self.B.shape[-2:]

    def opd(self):
        """The coefficient-weighted map ``coeffs . B``, shape ``(y, x)``.

        Returns:
            Coefficient-weighted sum of the modes, shape (y, x), in the unit of the mode
            stack.
        """
        return jnp.tensordot(self.coeffs, self.B, axes=1)


def _weight_digest(weight):
    """Provenance stamp of a weight map: dtype, shape and float64 values."""
    host = np.ascontiguousarray(np.asarray(weight, dtype=np.float64))
    return stamp_value(host, label="weight")


def _check_weight(stamped, weight, what):
    """Raise unless ``weight`` carries the stamp ``stamped`` (seam).

    The one weight-digest check of the three basis classes. A missing stamp is refused
    here too.
    """
    if stamped is None:
        raise ValueError(f"this {what} carries no weight stamp to check against")
    if _weight_digest(weight) != stamped:
        raise ValueError(
            f"this {what} was made tilt-free under a different weight "
            "(pupil); rebuild it on the weight it is paired with"
        )


def _piston_tilt_frame(weight, xy_m):
    """Weighted-orthonormal piston, tip and tilt maps, on the full grid.

    Args:
        weight: Nonnegative weight map ``(y, x)``.
        xy_m: Coordinate maps ``(2, y, x)``: ``x`` then ``y``, in metres.

    Returns:
        The weight and the frame ``Q`` of shape ``(3, y, x)`` as float64 host
        arrays, with ``sum(weight * Q_i * Q_j) = delta_ij``. The frame spans
        ``{1, x, y}`` on the whole grid, not only where the weight is nonzero.

    Raises:
        ValueError: The shapes disagree, the weight is negative or not finite,
            or the weight does not constrain all three of piston, tip and tilt.
    """
    w = np.asarray(weight, dtype=np.float64)
    xy = np.asarray(xy_m, dtype=np.float64)
    if w.ndim != 2:
        raise ValueError(f"weight must be 2D (y, x), got shape {w.shape}")
    if xy.shape != (2, *w.shape):
        raise ValueError(
            f"xy_m must have shape (2, {w.shape[0]}, {w.shape[1]}) to match the "
            f"weight, got {xy.shape}"
        )
    if not (np.all(np.isfinite(w)) and np.all(np.isfinite(xy)) and np.all(w >= 0)):
        raise ValueError("weight must be finite and nonnegative, and xy_m finite")
    total = w.sum()
    if total <= 0:
        raise ValueError("weight is zero everywhere")
    xc = (w * xy[0]).sum() / total
    yc = (w * xy[1]).sum() / total
    cols = np.stack([np.ones_like(w), xy[0] - xc, xy[1] - yc])
    norm2 = (w * cols**2).sum(axis=(1, 2))
    if np.any(norm2 <= 0):
        raise ValueError(
            "weight does not constrain piston, tip and tilt independently "
            "(its support is degenerate)"
        )
    cols = cols / np.sqrt(norm2)[:, None, None]
    gram = np.einsum("jyx,kyx,yx->jk", cols, cols, w)
    if np.linalg.cond(gram) > 1e12:
        raise ValueError(
            "weight does not constrain piston, tip and tilt independently "
            "(its support is degenerate)"
        )
    r = np.linalg.cholesky(gram).T
    frame = np.einsum("jk,kyx->jyx", np.linalg.inv(r).T, cols)
    return w, frame


def _remove_frame(maps, weight, frame):
    """Subtract the weighted projection onto a frame, applied twice.

    Works on the host in NumPy or on JAX arrays, matching the input type. The
    second pass removes the roundoff left by the first.
    """
    for _ in range(2):
        coef = (maps[..., None, :, :] * (weight * frame)).sum(axis=(-2, -1))
        maps = maps - (coef[..., :, None, None] * frame).sum(axis=-3)
    return maps


class TiltFreeBasis(eqx.Module):
    """A wavefront basis with piston, tip and tilt removed, and its prior.

    Built by :func:`tilt_free_basis`. The map for coefficients ``c`` is
    ``c @ B``. Its prior covariance is ``B.T @ prior_cov @ B`` on the full grid,
    equal to that of the input basis after projection.

    Attributes:
        B: Retained mode stack, shape ``(k, y, x)``, orthogonal to piston, tip
            and tilt under the weight.
        prior_cov: Prior covariance of the ``k`` retained coefficients.
        retained: Map from the input coefficients to the retained ones,
            shape ``(k, m)``: ``coeffs_retained = retained @ coeffs_in``. The
            identity when no direction was removed.
        weight_digest: Provenance stamp of the weight the basis was built on.
        n_removed: Number of null coefficient directions removed.
        kind: The ``ModeBasis`` kind tag, ``"opd"`` or ``"amplitude"``.
    """

    B: Array
    prior_cov: Array
    retained: Array
    weight_digest: str = eqx.field(static=True)
    n_removed: int = eqx.field(static=True)
    kind: str = eqx.field(static=True, default="opd")

    def check_weight(self, weight):
        """Refuse a weight other than the one the basis was built on.

        Args:
            weight: The weight map of the pupil the basis is paired with.

        Raises:
            ValueError: The weight differs from the stamped one.
        """
        _check_weight(self.weight_digest, weight, "basis")

    def mode_basis(self, coeffs=None):
        """The retained modes as a :class:`ModeBasis`.

        Args:
            coeffs: Retained coefficients, shape ``(k,)``. Zero by default.

        Returns:
            A ``ModeBasis`` on ``B``.
        """
        if coeffs is None:
            coeffs = jnp.zeros(self.B.shape[0], dtype=self.B.dtype)
        return ModeBasis(
            B=self.B,
            coeffs=coeffs,
            kind=self.kind,
            weight_digest=self.weight_digest,
        )


def tilt_free_basis(B, weight, xy_m, prior_cov=None, *, kind="opd"):
    """Remove piston, tip and tilt from a mode stack under a fixed weight.

    Each mode becomes ``B_i - A (A^T W A)^-1 A^T W B_i`` with ``A = [1, x, y]``,
    on the host in float64. The weight is the nominal pupil amplitude of the
    path the basis belongs to, never a fitted stop. Relative tilts between
    segments are retained: only the three global combinations go.

    Coefficient directions whose map vanishes (a basis that contains piston,
    tip or tilt itself, or mixes them) are removed from the coordinates, and
    the prior is transformed so the covariance of the map is unchanged. Rank is
    judged on the illuminated support (weight above zero) only, so a basis
    masked by the aperture loses its piston, tip and tilt even though the
    projection leaves a residual on the dark pixels, where the pairing weight
    is zero and the retained map is not constrained.

    Args:
        B: Mode stack ``(m, y, x)``.
        weight: Nonnegative weight map ``(y, x)``.
        xy_m: Coordinate maps ``(2, y, x)``, ``x`` then ``y``, in metres.
        prior_cov: Prior covariance of the ``m`` coefficients. Identity by
            default.
        kind: Tag carried to the ``ModeBasis``.

    Returns:
        A :class:`TiltFreeBasis`.

    Raises:
        ValueError: Shapes disagree, or the weight cannot constrain piston,
            tip and tilt.
    """
    host = np.asarray(B, dtype=np.float64)
    if host.ndim != 3:
        raise ValueError(f"mode stack B must be 3D (m, y, x), got shape {host.shape}")
    m = host.shape[0]
    w, frame = _piston_tilt_frame(weight, xy_m)
    if host.shape[1:] != w.shape:
        raise ValueError(
            f"mode stack grid {host.shape[1:]} does not match the weight {w.shape}"
        )
    cov = np.eye(m) if prior_cov is None else np.asarray(prior_cov, dtype=np.float64)
    if cov.shape != (m, m):
        raise ValueError(f"prior_cov must have shape ({m}, {m}), got {cov.shape}")
    free = _remove_frame(host, w, frame)
    # Rank is physical only where the pupil is illuminated: the frame spans
    # {1, x, y} on the dark pixels too, so a masked piston leaves a nonzero
    # residual there that must not count as a mode.
    lit = w > 0
    flat = free[:, lit] * np.sqrt(w[lit])
    u, s, _ = np.linalg.svd(flat, full_matrices=False)
    scale = np.linalg.norm(host[:, lit] * np.sqrt(w[lit]))
    tol = max(m, flat.shape[1]) * np.finfo(np.float64).eps * scale
    keep = s > tol
    if keep.all():
        q = np.eye(m)
    else:
        q = u[:, keep]
        free = np.tensordot(q.T, free, axes=1)
        cov = q.T @ cov @ q
    return TiltFreeBasis(
        B=jnp.asarray(free),
        prior_cov=jnp.asarray(cov),
        retained=jnp.asarray(q.T),
        weight_digest=_weight_digest(w),
        n_removed=int(m - q.shape[1]),
        kind=kind,
    )


class TiltFreeColouring(eqx.Module):
    """A coloured full-grid map with piston, tip and tilt removed.

    Built by :func:`tilt_free_colouring`. Call it with the retained white
    coefficients ``w`` (unit prior, flat, length ``n - n_removed``) to get the
    map ``P L H [0; w]``. ``H`` is an orthogonal product of Householder
    reflectors whose first columns are the null input directions, so the
    retained coefficients keep their unit prior, and ``P`` removes piston, tip
    and tilt under the weight. No matrix of the colouring is ever formed.

    Attributes:
        colour: The linear colouring ``white (y, x) -> map (y, x)``.
        reflectors: Unit Householder vectors, shape ``(n_removed, n)``.
        frame: Weighted-orthonormal piston, tip and tilt maps ``(3, y, x)``.
        weight: The weight map ``(y, x)``.
        weight_digest: Provenance stamp of the weight.
        n_removed: Number of null input directions removed (at most three).
    """

    colour: Callable = eqx.field(static=True)
    reflectors: Array
    frame: Array
    weight: Array
    weight_digest: str = eqx.field(static=True)
    n_removed: int = eqx.field(static=True)

    def check_weight(self, weight):
        """Refuse a weight other than the one the map was built on.

        Args:
            weight: The weight map of the pupil the map is paired with.

        Raises:
            ValueError: The weight differs from the stamped one.
        """
        _check_weight(self.weight_digest, weight, "colouring")

    def __call__(self, w):
        """The tilt-free map for retained white coefficients ``w``.

        Args:
            w: Flat coefficients of length ``n - n_removed``.

        Returns:
            The map, shape ``(y, x)``.
        """
        k = self.n_removed
        x = jnp.concatenate([jnp.zeros(k, dtype=w.dtype), w])
        for i in range(k - 1, -1, -1):
            v = self.reflectors[i]
            x = x - 2.0 * v * jnp.dot(v, x)
        out = self.colour(x.reshape(self.weight.shape))
        return _remove_frame(out, self.weight, self.frame)


def tilt_free_colouring(colour, weight, xy_m, *, rtol=None, null_tol=None, maxiter=500):
    """Remove piston, tip and tilt from a coloured full-grid map, matrix-free.

    The map is ``L w`` with unit-prior white ``w`` and ``L`` a linear operator
    that is only applied, never formed. Projecting piston, tip and tilt out
    leaves at most three white directions with no effect (those with
    ``L w`` in ``span{1, x, y}``). They are found by least squares with
    conjugate gradients on ``L^T L`` (``L^T`` by transposition) and removed
    with Householder reflectors, so the remaining coordinates keep the unit
    prior and the induced prior covariance equals that of ``P L w``. The
    colouring must be injective on white maps; a null input of its own would
    be counted among the removed directions.

    Args:
        colour: Linear function from a white map ``(y, x)`` to a map ``(y, x)``.
        weight: Nonnegative weight map ``(y, x)``.
        xy_m: Coordinate maps ``(2, y, x)``, ``x`` then ``y``, in metres.
        rtol: Conjugate-gradient relative tolerance. Default: 1e3 machine
            epsilon of the working precision.
        null_tol: A least-squares solution counts as a null direction when its
            relative residual is below this. Default: the square root of the
            machine epsilon. A direction missed here stays as a coordinate
            with a negligible effect on the map, never an orthogonality error.
        maxiter: Conjugate-gradient iteration cap per direction.

    Returns:
        A :class:`TiltFreeColouring`.

    Raises:
        ValueError: Shapes disagree, or the weight cannot constrain piston,
            tip and tilt.
    """
    w, frame = _piston_tilt_frame(weight, xy_m)
    shape = w.shape
    n = w.size
    dtype = jnp.asarray(0.0).dtype
    eps = float(jnp.finfo(dtype).eps)
    rtol = 1e3 * eps if rtol is None else rtol
    null_tol = np.sqrt(eps) if null_tol is None else null_tol
    zeros = jnp.zeros(shape, dtype=dtype)
    adjoint = jax.linear_transpose(colour, zeros)

    def normal(u):
        return adjoint(colour(u))[0]

    targets = np.asarray(frame, dtype=np.float64).reshape(3, -1)
    sols, resids = [], []
    for a in np.asarray(frame):
        target = jnp.asarray(a, dtype=dtype)
        sol, _ = cg(normal, adjoint(target)[0], tol=rtol, maxiter=maxiter)
        sols.append(np.asarray(sol, dtype=np.float64).ravel())
        resids.append(np.asarray(colour(sol) - target, dtype=np.float64).ravel())
    # A combination ``v`` of the three least-squares solutions is a null
    # direction when its residual vanishes: ``L (S v) = T v`` lies in the span.
    _, s_res, vt = np.linalg.svd(np.stack(resids, axis=1), full_matrices=False)
    s_res = np.concatenate([s_res, np.zeros(3 - len(s_res))])
    scale = np.linalg.svd(targets, compute_uv=False)[0]
    null = s_res <= null_tol * scale
    found = [np.asarray(sols).T @ vt[i] for i in range(3) if null[i]]
    vectors = []
    if found:
        u, s, _ = np.linalg.svd(np.stack(found, axis=1), full_matrices=False)
        cols = u[:, s > n * np.finfo(np.float64).eps * s[0]]
        r = cols.copy()
        for j in range(cols.shape[1]):
            x = r[:, j].copy()
            x[:j] = 0.0
            alpha = -np.copysign(np.linalg.norm(x), x[j])
            v = x
            v[j] -= alpha
            v /= np.linalg.norm(v)
            r -= 2.0 * np.outer(v, v @ r)
            vectors.append(v)
    refl = np.stack(vectors) if vectors else np.zeros((0, n))
    return TiltFreeColouring(
        colour=colour,
        reflectors=jnp.asarray(refl, dtype=dtype),
        frame=jnp.asarray(frame, dtype=dtype),
        weight=jnp.asarray(w, dtype=dtype),
        weight_digest=_weight_digest(w),
        n_removed=len(vectors),
    )
