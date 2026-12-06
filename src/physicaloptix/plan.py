"""The planner: exact rewrites of an ``OpticalPath``, chosen from declared structure.

The unplanned path is the definition: the Babinet mask form, an MFT kernel built at
every call, a science sum over the whole pupil, a stop shift interpolated at every
node and source. ``OpticalPath.plan`` rewrites it into forms that evaluate the same
sums with less work, from structure the elements declare:

- ``prune_mask_rows``: ``FocalPlaneMask.varying_rows`` (rows constant along x).
- ``cache_kernels``: an achromatic ``Fraunhofer`` has one fixed separable kernel.
- ``window_mft``: ``SampledOptic.support_box`` and ``pointwise`` (the field is zero
  outside the product of the stops in front of the MFT).
- ``hoist_shifts``: a shifted ``SampledOptic`` has one shifted transmission.

Each rewrite is a function in ``REWRITES``; every entry is tested against the
unplanned stage by a generated test. A plan is forward and value only. It freezes
structure (row sets, windows, shifted stops), so ``PlannedPath.check`` raises when a
concrete leaf no longer satisfies what was frozen. A traced leaf cannot be checked,
and a changed shift needs a new plan.
"""

import dataclasses
import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.precision import complex_of, like, precision_of
from jaxtyping import Array

from physicaloptix.core import ChromaticTable, Field, PlaneKind, validate_field
from physicaloptix.core.grid import grid_axis
from physicaloptix.elements import FocalPlaneMask, SampledOptic
from physicaloptix.path import OpticalPath, Stage
from physicaloptix.transforms import Fraunhofer
from physicaloptix.transforms.cmft import cmft_fwd_kernels, kernel_fwd
from physicaloptix.transforms.fullband import ramps

__all__ = ["REWRITES", "PlannedPath", "PrunedFocalMask", "WindowedFraunhofer", "plan"]


class PrunedFocalMask(FocalPlaneMask):
    """``B[M F E]`` on the full band with the x passes only on the varying rows.

    Equals the Babinet form of the mask it was made from to round-off. Forward only.

    Attributes:
        rows: Indices of the mask rows that vary along x.
    """

    rows: Array = eqx.field(kw_only=True)

    def check(self):
        """Raise when a concrete transmission has a varying row the plan omits.

        Raises:
            ValueError: A row outside the plan varies along x.
        """
        traced = isinstance(self.transmission, jax.core.Tracer) or isinstance(
            self.rows, jax.core.Tracer
        )
        missing = (
            np.empty(0)
            if traced
            else np.setdiff1d(self.varying_rows(), np.asarray(self.rows))
        )
        if missing.size:
            raise ValueError(
                f"rows {missing[:5].tolist()} of the transmission vary along x but are "
                "not in the plan (the transmission changed after planning); plan again"
            )

    def __call__(self, field):
        """The field at the Lyot plane.

        Args:
            field: Monochromatic pupil field on the pupil grid of the mask.

        Returns:
            The field in the ``plane_out`` plane on the same grid.
        """
        self._check_mono(field)
        t = self.transform
        validate_field(
            field, plane=t.plane_in, grid=t.grid_in, context="PrunedFocalMask"
        )
        n, n_full = field.data.shape[-1], self.transmission.shape[-1]
        pre = jnp.asarray(ramps(n, n_full)[0], dtype=field.data.dtype)
        values = like(self.transmission, field.data)
        tall = jnp.fft.fft(field.data * pre[:, None] * pre[None, :], n=n_full, axis=0)
        z = values[:, :1] * tall
        if self.rows.shape[0]:
            x_pass = jnp.fft.fft(tall[self.rows], n=n_full, axis=1)
            x_pass = jnp.fft.ifft(x_pass * values[self.rows], axis=1)[:, :n]
            z = z.at[self.rows].set(
                x_pass, unique_indices=True, indices_are_sorted=True
            )
        out = jnp.fft.ifft(z, axis=0)[:n]
        return Field(
            data=jnp.conj(pre)[:, None] * jnp.conj(pre)[None, :] * out,
            grid=field.grid,
            plane=self.plane_out,
            spectrum=field.spectrum,
        )


class WindowedFraunhofer(eqx.Module):
    """An achromatic ``Fraunhofer`` forward with cached kernels and a pupil window.

    The sum runs over the rows and columns of ``window`` only, which is exact when the
    field is zero outside it; content outside is dropped. The full window is the
    cached transform alone. Forward only: the restricted sum is the adjoint of no
    ``backward``.

    Attributes:
        transform: The ``Fraunhofer`` whose grids, planes and precision are used.
        window: ``((row0, row1), (col0, col1))`` half-open pupil window.
        plane_in: Plane of the incoming field.
        plane_out: Plane of the returned field.
        kernel_y: Forward row kernel over the window rows.
        kernel_x: Forward column kernel over the window columns.
    """

    transform: Fraunhofer
    window: tuple = eqx.field(static=True)
    plane_in: PlaneKind = eqx.field(static=True)
    plane_out: PlaneKind = eqx.field(static=True)
    kernel_y: Array
    kernel_x: Array

    def __init__(self, transform, window, dtype):
        """Build the kernels for a window of the pupil grid.

        Args:
            transform: An achromatic ``Fraunhofer``.
            window: ``((row0, row1), (col0, col1))``, inside the pupil grid.
            dtype: Complex dtype of the kernels.
        """
        x, u = grid_axis(transform.grid_in), grid_axis(transform.grid_out)
        rows, cols = (tuple(int(v) for v in axis) for axis in window)
        self.transform, self.window = transform, (rows, cols)
        self.plane_in, self.plane_out = transform.plane_in, transform.plane_out
        self.kernel_y = jnp.asarray(kernel_fwd(x[slice(*rows)], u).astype(dtype))
        self.kernel_x = (
            self.kernel_y
            if rows == cols
            else jnp.asarray(kernel_fwd(x[slice(*cols)], u).astype(dtype))
        )

    def spectral_breaks_nm(self) -> np.ndarray:
        """Fourier propagation varies smoothly with wavelength.

        Returns:
            Empty array.
        """
        return np.empty(0)

    def __call__(self, field):
        """Propagate ``plane_in`` to ``plane_out`` summing over the window.

        Args:
            field: Field in ``plane_in`` on the pupil grid.

        Returns:
            The field in ``plane_out`` on the focal grid.
        """
        t = self.transform
        validate_field(
            field, plane=t.plane_in, grid=t.grid_in, context="WindowedFraunhofer"
        )
        (r0, r1), (c0, c1) = self.window
        x = grid_axis(t.grid_in)
        data = cmft_fwd_kernels(
            field.data[..., r0:r1, c0:c1],
            self.kernel_y,
            self.kernel_x,
            x[1] - x[0],
            t.matmul_precision,
        )
        return Field(
            data=data, grid=t.grid_out, plane=t.plane_out, spectrum=field.spectrum
        )


def _ops(op):
    """The ops of a stage: the entries of a table, else the op itself."""
    return op.ops if isinstance(op, ChromaticTable) else (op,)


def _each(op, fn):
    """``fn`` applied to every op of a stage; the same object when none changed."""
    new = tuple(fn(o) for o in _ops(op))
    if all(a is b for a, b in zip(new, _ops(op), strict=True)):
        return op
    return (
        dataclasses.replace(op, ops=new) if isinstance(op, ChromaticTable) else new[0]
    )


def _map(stages, fn):
    return [Stage(s.name, _each(s.op, fn)) for s in stages]


def _support(stages, i, bound):
    """The pupil box outside which the field in front of ``stages[i]`` is zero.

    The intersection of the boxes of the sampled optics reached walking back over
    pointwise stages, a shifted one grown by ``ceil(bound)``; a shifted stop is left out
    without a bound (or beyond bilinear interpolation). ``None`` when a box is
    unknown (a
    traced stop); empty when ``lo >= hi``.
    """
    shape = _ops(stages[i].op)[0].transform.grid_in.shape
    window = ((0, shape[0]), (0, shape[1]))
    for stage in reversed(stages[:i]):
        optics = _ops(stage.op)
        if not getattr(optics[0], "pointwise", False):
            break
        shifted = getattr(optics[0], "shift_px", None) is not None
        if not isinstance(optics[0], SampledOptic) or (
            shifted and (bound is None or optics[0].shift_order != 1)
        ):
            continue
        boxes = [o.support_box() for o in optics]
        if None in boxes:
            return None
        spread = math.ceil(bound) if shifted else 0
        window = tuple(
            (
                max(w[0], min(b[a][0] for b in boxes) - spread),
                min(w[1], max(b[a][1] for b in boxes) + spread),
            )
            for a, w in enumerate(window)
        )
    return window


REWRITES = {}


def _rewrite(fn):
    """Register ``fn(stages, bound) -> stages`` under its name."""
    REWRITES[fn.__name__] = fn
    return fn


@_rewrite
def prune_mask_rows(stages, bound):
    """Mask stages on the full-band FFT run their x passes on the varying rows only.

    Args:
        stages: The ``Stage`` list so far.
        bound: Largest stop shift in pupil samples, or None.

    Returns:
        The ``Stage`` list after the rewrite.
    """

    def prune(op):
        rows = op.varying_rows() if type(op) is FocalPlaneMask else None
        if rows is None:
            return op
        fields = (op.transform, op.transmission, op.plane_in, op.plane_out)
        return PrunedFocalMask(*fields, rows=jnp.asarray(rows, dtype=jnp.int32))

    return _map(stages, prune)


@_rewrite
def cache_kernels(stages, bound):
    """Achromatic MFTs build their kernels once, in the precision of the path.

    Args:
        stages: The ``Stage`` list so far.
        bound: Largest stop shift in pupil samples, or None.

    Returns:
        The ``Stage`` list after the rewrite.
    """
    dtype = complex_of(precision_of(tuple(stages)))

    def cache(op):
        if not isinstance(op, Fraunhofer) or op.reference_wavelength_nm is not None:
            return op
        return WindowedFraunhofer(op, tuple((0, n) for n in op.grid_in.shape), dtype)

    return _map(stages, cache)


@_rewrite
def window_mft(stages, bound):
    """An MFT behind stops sums over the box those stops allow (grown by ``bound``).

    Args:
        stages: The ``Stage`` list so far.
        bound: Largest stop shift in pupil samples, or None.

    Returns:
        The ``Stage`` list after the rewrite.
    """
    out = list(stages)
    for i, stage in enumerate(stages):
        if isinstance(_ops(stage.op)[0], WindowedFraunhofer):
            window = _support(stages, i, bound)
            if window is not None and all(lo < hi for lo, hi in window):
                out[i] = Stage(
                    stage.name,
                    _each(
                        stage.op,
                        lambda op, w=window: WindowedFraunhofer(
                            op.transform, w, op.kernel_y.dtype
                        ),
                    ),
                )
    return out


@_rewrite
def hoist_shifts(stages, bound):
    """A shifted stop is interpolated once instead of at every node and source.

    Args:
        stages: The ``Stage`` list so far.
        bound: Largest stop shift in pupil samples, or None.

    Returns:
        The ``Stage`` list after the rewrite.
    """

    def hoist(op):
        if not isinstance(op, SampledOptic) or op.shift_px is None:
            return op
        if bound is not None and not isinstance(op.shift_px, jax.core.Tracer):
            if np.abs(np.asarray(op.shift_px)).max() > bound:
                raise ValueError(
                    f"shift {np.asarray(op.shift_px)} exceeds shift_bound_px"
                )
        return dataclasses.replace(
            op, transmission=op.shifted_transmission(), shift_px=None
        )

    return _map(stages, hoist)


class PlannedPath(OpticalPath):
    """An ``OpticalPath`` after ``plan``: forward and value only, with stamps to check.

    Attributes:
        applied: Names of the rewrites that changed at least one stage.
    """

    applied: tuple = eqx.field(static=True, default=())

    def check(self):
        """Raise when a concrete leaf no longer satisfies what the plan froze.

        Raises:
            ValueError: A mask row outside the plan varies along x, a stop acquired a
                shift, or the support of the stops in front of a windowed MFT leaves
                its window.
        """
        for i, stage in enumerate(self.stages):
            for op in _ops(stage.op):
                if getattr(op, "shift_px", None) is not None:
                    raise ValueError(
                        f"stop '{stage.name}' has a shift_px set after planning"
                    )
                if hasattr(op, "check"):
                    op.check()
                if isinstance(op, WindowedFraunhofer):
                    box = _support(self.stages, i, 0)
                    if box is not None and any(
                        lo < hi and (lo < w[0] or hi > w[1])
                        for (lo, hi), w in zip(box, op.window, strict=True)
                    ):
                        raise ValueError(
                            f"the support {box} in front of '{stage.name}' "
                            f"leaves its window {op.window} (changed after planning); "
                            "plan again"
                        )


def plan(path, *, shift_bound_px=None):
    """Apply every registered rewrite whose declared structure the path has.

    Args:
        path: The ``OpticalPath`` (the definition; it is not modified).
        shift_bound_px: Largest shift, in pupil samples along each axis, a shifted
            sampled stop will take; without it a shifted stop is not windowed.
            The shift is a leaf of the unplanned path and is applied here, so a new
            shift needs a new plan (inside ``jit``, plan after setting it).

    Returns:
        A ``PlannedPath`` with the same stage names.

    Raises:
        ValueError: A concrete stop shift exceeds ``shift_bound_px``.
    """
    stages, applied = list(path.stages), []
    for name, rewrite in REWRITES.items():
        new = rewrite(stages, shift_bound_px)
        if any(a.op is not b.op for a, b in zip(new, stages, strict=True)):
            applied.append(name)
        stages = new
    return PlannedPath(stages=tuple(stages), applied=tuple(applied))
