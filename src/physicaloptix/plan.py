"""The planner: exact rewrites of an ``OpticalPath``, chosen from declared structure.

The unplanned path is the definition: the Babinet mask form, an MFT kernel built at
every call, a science sum over the whole pupil. ``plan`` returns a plain
``OpticalPath`` whose stages evaluate the same sums with less work. A rewrite is a mode
of a stage, set from structure the stages declare (``core/stage.py``):

- ``prune_mask_rows``: ``varying_rows`` sets each focal-plane mask's ``row_plan``
  unless its stage is declared free (``PlanDomain.free``). For a parametric mask, the
  per-node plan includes the mode support and holds across coefficient values.
- ``cache_kernels``: an achromatic ``Fraunhofer`` is separable with one fixed kernel
  pair, so it becomes a ``WindowedFraunhofer`` on the whole pupil.
- ``window_mft``: ``SampledOptic.support_box`` and ``pointwise`` (the field is zero
  outside the product of the stops in front of the MFT) narrow that window, and the
  stops record the box the window rests on. A stop declared free
  is left out of the walk. A stage that is a ``ChromaticTable`` takes part only when
  every node qualifies.

Replanning clears stale boxes and mask row plans. A traced stop keeps the
full window. Declare a stage free to fit its transmission.
"""

import dataclasses

from hwoutils.precision import precision_of

from physicaloptix.core import ChromaticTable
from physicaloptix.elements import FocalPlaneMask, ParametricFocalMask, SampledOptic
from physicaloptix.path import Stage
from physicaloptix.transforms import Fraunhofer, WindowedFraunhofer

__all__ = ["REWRITES", "PlanDomain", "plan"]


@dataclasses.dataclass(frozen=True)
class PlanDomain:
    """What a plan may assume about how the path will be called.

    Attributes:
        free: Names of the stages whose structure leaves will be fitted (a mask or stop
            transmission), converted to a tuple. A free mask keeps its Babinet form (no
            row plan) and a free stop stays out of the window, so both give the
            unplanned value and gradient for any value of the leaf.
    """

    free: tuple[str, ...] = ()

    def __post_init__(self):
        """Make free stage names immutable."""
        if isinstance(self.free, str):
            raise ValueError(
                f"free is a sequence of stage names, not a string: {self.free!r}"
            )
        object.__setattr__(self, "free", tuple(self.free))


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


def _support(stages, i, free=()):
    """Intersect fixed stop supports, taking the union over each node table."""
    shape = _ops(stages[i].op)[0].grid_in.shape
    window = ((0, shape[0]), (0, shape[1]))
    stops = []
    for k in range(i - 1, -1, -1):
        optics = _ops(stages[k].op)
        if not all(getattr(o, "pointwise", False) for o in optics):
            break
        if stages[k].name in free or not all(
            isinstance(o, SampledOptic) for o in optics
        ):
            continue
        boxes = [o.support_box() for o in optics]
        if None in boxes:
            return None
        box = tuple(
            (min(b[a][0] for b in boxes), max(b[a][1] for b in boxes)) for a in (0, 1)
        )
        window = tuple(
            (max(w[0], lo), min(w[1], hi))
            for w, (lo, hi) in zip(window, box, strict=True)
        )
        stops.append((k, box))
    if any(lo >= hi for lo, hi in window):
        return None
    return window, stops


REWRITES = {}


def _rewrite(fn):
    """Register ``fn(stages, domain) -> stages`` under its name."""
    REWRITES[fn.__name__] = fn
    return fn


@_rewrite
def prune_mask_rows(stages, domain):
    """Mask stages on the full-band FFT run their x passes on the varying rows only.

    Args:
        stages: The ``Stage`` list so far.
        domain: The ``PlanDomain``.

    Returns:
        The ``Stage`` list after the rewrite.
    """

    def with_rows(op, rows):
        return FocalPlaneMask(
            op.transform, op.transmission, op.plane_in, op.plane_out, row_plan=rows
        )

    def prune(op):
        rows = op.varying_rows() if isinstance(op, FocalPlaneMask) else None
        return op if rows is None else with_rows(op, rows)

    def clear(op):
        if not isinstance(op, FocalPlaneMask) or op.row_plan is None:
            return op
        return with_rows(op, None)

    def rewrite(op, free):
        if not isinstance(op, ParametricFocalMask):
            return _each(op, clear if free else prune)
        rows = None if free else op.varying_rows()
        if rows is None:
            design = _each(op.design, clear)
            return op if design is op.design else dataclasses.replace(op, design=design)
        masks = tuple(
            with_rows(mask, indices)
            for mask, indices in zip(op.design.ops, rows, strict=True)
        )
        design = ChromaticTable(masks, op.design.wavelengths_nm)
        return dataclasses.replace(op, design=design)

    return [
        Stage(stage.name, rewrite(stage.op, stage.name in domain.free))
        for stage in stages
    ]


@_rewrite
def cache_kernels(stages, domain):
    """Achromatic MFTs build their kernels once, in the precision of the path.

    Args:
        stages: The ``Stage`` list so far.
        domain: The ``PlanDomain``.

    Returns:
        The ``Stage`` list after the rewrite.
    """
    dtype = precision_of(tuple(stages))

    def cache(op):
        if not (isinstance(op, Fraunhofer) and op.separable):
            return op
        if op.reference_wavelength_nm is not None:
            return op
        return WindowedFraunhofer(op, None, dtype)

    return _map(stages, cache)


def _unfreeze(op):
    """Clear the support box inherited from a previous plan."""
    if isinstance(op, SampledOptic) and op.box is not None:
        return dataclasses.replace(op, box=None)
    return op


@_rewrite
def window_mft(stages, domain):
    """Limit an MFT to the joint support of fixed pupil stops.

    Args:
        stages: The ``Stage`` list so far.
        domain: The ``PlanDomain``.

    Returns:
        The ``Stage`` list after the rewrite.
    """
    out = [Stage(stage.name, _each(stage.op, _unfreeze)) for stage in stages]
    for i, stage in enumerate(out):
        ops = _ops(stage.op)
        if not all(isinstance(op, WindowedFraunhofer) for op in ops):
            continue
        found = _support(out, i, domain.free)
        shape = ops[0].grid_in.shape
        window, stops = found or (tuple((0, n) for n in shape), [])
        out[i] = Stage(
            stage.name,
            _each(
                stage.op,
                lambda op, w=window: (
                    op
                    if op.window == w
                    else WindowedFraunhofer(op, w, op.kernel_y.real.dtype)
                ),
            ),
        )
        for k, box in stops:

            def freeze(op, box=box):
                return dataclasses.replace(op, box=box)

            out[k] = Stage(out[k].name, _each(out[k].op, freeze))
    return out


def plan(path, domain=None):
    """Apply every registered rewrite whose declared structure the path has.

    Args:
        path: The ``OpticalPath`` (the definition; it is not modified).
        domain: A ``PlanDomain``; ``None`` is the default.

    Returns:
        An ``OpticalPath`` with the same stage names, rewritten.

    Raises:
        ValueError: A free stage name is absent from the path.
    """
    domain = PlanDomain() if domain is None else domain
    unknown = [
        name for name in domain.free if name not in {s.name for s in path.stages}
    ]
    if unknown:
        raise ValueError(
            f"PlanDomain.free names unknown stage(s) {unknown}; stages are "
            f"{[s.name for s in path.stages]}"
        )
    stages = list(path.stages)
    for rewrite in REWRITES.values():
        stages = rewrite(stages, domain)
    return dataclasses.replace(path, stages=tuple(stages))
