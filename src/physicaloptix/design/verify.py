"""Independent continuum estimates from one- and two-axis sampling ladders."""

import dataclasses
import math
from itertools import chain, pairwise

from physicaloptix.design._failure import MISSING, ORDERS_DISAGREE, Failure
from physicaloptix.design.camera import DEFAULT_POLICY, ImageStatistic
from physicaloptix.design.drawings import DiscOcculter
from physicaloptix.design.judgment import (
    check_charge,
    interaction_charge,
    judge,
    refinement_error,
)
from physicaloptix.design.measure import (
    check_plan,
    common_gate,
    evaluate,
    reach_gate,
)
from physicaloptix.design.prescription import MASK_AXIS, PUPIL_AXIS, SamplingPlan
from physicaloptix.design.problem import ThroughputFloor
from physicaloptix.design.record import Verdict, VerifyRecord

_RULE = "continuum-refinement-v2"
# A non-dyadic shift separates the check from the shared lattice phase
# of the dyadic levels. One extra pixel contains the shifted boundary.
_CHECK_OFFSET_PX = (0.37, 0.21)
_CHECK_GUARD_PX = 1


def _derive(base, names, levels):
    """Generate all plan roles by exact dyadic coarsening of the base.

    Args:
        base: Finest plan.
        names: Ordered active axes.
        levels: Number of samples along each axis.

    Returns:
        Named axes, paired corners and the shifted check.

    Raises:
        ValueError: Unsupported axes, invalid sampling or inexact doubling.
    """
    check_plan(base)
    if names not in ((PUPIL_AXIS,), (PUPIL_AXIS, MASK_AXIS)):
        raise ValueError("expected one pupil axis and at most one mask axis")
    if not isinstance(levels, int) or levels < 3:
        raise ValueError("need at least three levels per axis")
    if levels > int(base.n_pupil).bit_length() or base.n_pupil % 2 ** (levels - 1):
        raise ValueError("pupil samples must be divisible by the coarsening factor")
    factors = tuple(2**i for i in reversed(range(levels)))
    pupils = tuple(
        dataclasses.replace(base, n_pupil=base.n_pupil // f) for f in factors
    )
    axes = ((PUPIL_AXIS, pupils),)
    corners = ()
    if MASK_AXIS in names:
        densities = tuple(base.mask_samples_per_lod / f for f in factors[:-1])
        densities = (*densities, base.mask_samples_per_lod)
        if densities[0] <= 0 or any(b != 2 * a for a, b in pairwise(densities)):
            raise ValueError("mask levels must be positive exact doublings")
        masks = tuple(
            dataclasses.replace(base, mask_samples_per_lod=d) for d in densities
        )
        axes += ((MASK_AXIS, masks),)
        corner = dataclasses.replace(pupils[-2], mask_samples_per_lod=densities[-2])
        corners = ((names, corner),)
    x_px, y_px = base.pupil_offset_px
    check = dataclasses.replace(
        base,
        pupil_offset_px=(x_px + _CHECK_OFFSET_PX[0], y_px + _CHECK_OFFSET_PX[1]),
        pupil_guard_px=base.pupil_guard_px + _CHECK_GUARD_PX,
    )
    return axes, corners, check


@dataclasses.dataclass(frozen=True)
class Ladder:
    """One axis per active sampling parameter and a separate phase check.

    Attributes:
        base: Finest plan shared by all axes.
        axes: Pairs of axis name and plans, coarse to fine.
        corners: Pairs of axis names with their jointly coarsened plan.
        check: Shifted base with an extra guard pixel.
    """

    base: SamplingPlan
    axes: tuple[tuple[str, tuple[SamplingPlan, ...]], ...]
    corners: tuple[tuple[tuple[str, str], SamplingPlan], ...]
    check: SamplingPlan

    def __post_init__(self):
        """Refuse any departure from the standard plan graph.

        Raises:
            ValueError: An axis, corner or check is missing or inconsistent.
        """
        names = tuple(name for name, _ in self.axes)
        levels = len(self.axes[0][1]) if self.axes else 0
        if (self.axes, self.corners, self.check) != _derive(self.base, names, levels):
            raise ValueError("axes, corners and check must match the standard ladder")
        for plan in self.plans():
            check_plan(plan)

    @classmethod
    def standard(cls, prescription, base, *, levels=3) -> "Ladder":
        """Derive and validate a ladder without drawing any large pupils.

        Args:
            prescription: Optics defining the active sampling axes.
            base: Finest sampling plan.
            levels: Number of levels, including the base.

        Returns:
            Standard ladder for this prescription.

        Raises:
            ValueError: Invalid sampling, repeated operators or unsupported axes.
        """
        names = prescription.numerical_axes()
        ladder = cls(base, *_derive(base, names, levels))
        if MASK_AXIS in names:
            for _, drawing in prescription.stages:
                if type(drawing) is DiscOcculter and drawing.radius_lod > 0:
                    sizes = tuple(
                        drawing.grid_size(plan.mask_samples_per_lod)
                        for plan in dict(ladder.axes)[MASK_AXIS]
                    )
                    if sizes[0] <= 0 or any(a >= b for a, b in pairwise(sizes)):
                        raise ValueError(
                            "mask grid sizes must be positive and distinct"
                        )
        return ladder

    def plans(self) -> tuple[SamplingPlan, ...]:
        """List each distinct plan once in comparison order.

        Returns:
            Axis plans, corners and check, keeping the first occurrence.
        """
        plans = [plan for _, row in self.axes for plan in row]
        plans.extend(plan for _, plan in self.corners)
        plans.append(self.check)
        return tuple(dict.fromkeys(plans))


def requirement_verdict(
    requirement, axes, corners, check, *, problem_stamp, policy=DEFAULT_POLICY
) -> Verdict:
    """Combine one requirement's measured intervals without propagating optics.

    Each role contains an ImageStatistic or a Failure. The base is
    the last reading of each axis. Only the last three levels estimate the
    tail, but every level must be measurable.

    Args:
        requirement: A cap or floor.
        axes: Pairs of axis name and readings in coarse-to-fine order.
        corners: Pairs of axis names with their joint reading.
        check: Offset reading.
        problem_stamp: Identity of the full problem.
        policy: Camera settings used on this ladder.

    Returns:
        A decision with the named linear error budget or the first failure.
    """
    rows = dict(axes)
    base = axes[0][1][-1]
    readings = tuple(chain(*rows.values(), (v for _, v in corners), (check,)))
    flags = [] if policy == DEFAULT_POLICY else ["non_default_policy"]
    if any(
        isinstance(s, ImageStatistic) and s.camera.width_target_missed for s in readings
    ):
        flags.append("width_target_missed")
    common = dict(
        requirement=requirement.name,
        bound="floor" if isinstance(requirement, ThroughputFloor) else "cap",
        limit=requirement.limit,
        allowance=requirement.allowance,
        base=base.interval if isinstance(base, ImageStatistic) else None,
        witness_lod=base.witness_lod if isinstance(base, ImageStatistic) else None,
        problem_stamp=problem_stamp,
    )
    failures = [
        s or Failure(MISSING, {}) for s in readings if not isinstance(s, ImageStatistic)
    ]
    if failures:
        if any(f.token == ORDERS_DISAGREE for f in failures):
            flags.append(ORDERS_DISAGREE)
        return Verdict(
            **common,
            status="unknown",
            reason=failures[0].token,
            detail=failures[0].detail,
            evidence="none",
            continuum=None,
            error=None,
            uncertainty=None,
            error_terms=(),
            flags=tuple(flags),
        )

    estimates = tuple(
        refinement_error(
            tuple(s.midpoint for s in row), tuple(s.width for s in row), axis=name
        )
        for name, row in axes
    )
    terms = [(estimate.axis, estimate.error) for estimate in estimates]
    for (first, second), corner in corners:
        group = (base, rows[first][-2], rows[second][-2], corner)
        mixed = interaction_charge(
            *(s.midpoint for s in group), widths=tuple(s.width for s in group)
        )
        terms.append((f"interaction:{first}:{second}", mixed))
        if mixed:
            flags.append("interaction_charged")
    offset = check_charge(base.midpoint, check.midpoint, (base.width, check.width))
    terms.append(("check", offset))
    if offset:
        flags.append("check_charged")
    error = math.fsum(value for _, value in terms)
    decision = judge(
        base.interval,
        error,
        terms,
        bound=common["bound"],
        limit=requirement.limit,
        allowance=requirement.allowance,
    )
    return Verdict(
        **common,
        status=decision.status,
        evidence="refinement",
        reason=decision.reason,
        continuum=decision.continuum,
        error=error,
        error_terms=tuple(terms),
        uncertainty=decision.uncertainty,
        flags=tuple(flags),
        axis_errors=estimates,
    )


def _comparisons(ladder, measurements):
    """Validate the actual operators and identify each comparison by stamp.

    Args:
        ladder: Standard graph of sampling roles.
        measurements: Mapping from distinct plan to its replay.

    Returns:
        Named sequences of plan stamps, including mixed and offset comparisons.

    Raises:
        ValueError: Successive realized operators repeat.
    """
    edges = []
    middle = {}
    base = measurements[ladder.base].plan_stamp
    for name, plans in ladder.axes:
        row = [measurements[p] for p in plans]
        key = "pupil" if name == PUPIL_AXIS else "masks"
        for a, b in pairwise(row):
            if (
                a.realized
                and b.realized
                and dict(a.realized)[key] == dict(b.realized)[key]
            ):
                raise ValueError(f"repeated realized operator on {name}")
        edges.append((name, tuple(m.plan_stamp for m in row)))
        middle[name] = row[-2].plan_stamp
    for (first, second), plan in ladder.corners:
        group = (base, middle[first], middle[second], measurements[plan].plan_stamp)
        edges.append((f"interaction:{first}:{second}", group))
    edges.append(("check", (base, measurements[ladder.check].plan_stamp)))
    return tuple(edges)


def verify(prescription, problem, ladder, *, policy=DEFAULT_POLICY) -> VerifyRecord:
    """Judge a frozen design by independent refinement of its active axes.

    A pass or fail assumes resolved optics, uniform field arithmetic within
    the pad, halving errors and a mixed difference covered by the corner.
    Slow contraction and phase sensitivity carry empirical charges. Finite
    refinement cannot exclude a later jump or a bias shared by all plans.

    Args:
        prescription: Frozen optical drawings.
        problem: Requirements to judge.
        ladder: Standard sampling graph for those optics.
        policy: Numerical camera policy used on every plan.

    Returns:
        All measurements and one independent verdict per requirement.

    Raises:
        hwoutils.PrecisionError: Double precision is unavailable.
        ValueError: Malformed ladder, prescription or sampling.
    """
    levels = len(ladder.axes[0][1])
    if ladder != Ladder.standard(prescription, ladder.base, levels=levels):
        raise ValueError("ladder axes must match the prescription")
    measurements = {
        plan: evaluate(prescription, problem, plan, policy=policy)
        for plan in ladder.plans()
    }
    edges = _comparisons(ladder, measurements)
    problem_stamp = problem.stamp()
    n_min = ladder.axes[0][1][0].n_pupil
    mask_min = min(plan.mask_samples_per_lod for plan in measurements)
    common = common_gate(prescription, n_min, mask_min)
    by_plan = {}
    for plan, measurement in measurements.items():
        results = dict(measurement.statistics)
        results.update(
            (name, Failure(reason, dict(detail)))
            for name, reason, detail in measurement.failures
        )
        by_plan[plan] = results
    verdicts = []
    for requirement in problem.requirements:
        readings = {p: results[requirement.name] for p, results in by_plan.items()}
        failure = common or reach_gate(requirement, n_min)
        if failure:
            # Keep any valid base measurement for diagnostics. The coarsest
            # level is indispensable even on a history longer than three.
            readings[ladder.axes[0][1][0]] = failure
        axes = tuple(
            (name, tuple(readings[p] for p in plans)) for name, plans in ladder.axes
        )
        corners = tuple((pair, readings[p]) for pair, p in ladder.corners)
        verdicts.append(
            requirement_verdict(
                requirement,
                axes,
                corners,
                readings[ladder.check],
                problem_stamp=problem_stamp,
                policy=policy,
            )
        )
    return VerifyRecord(
        prescription_stamp=prescription.stamp(),
        problem_stamp=problem_stamp,
        rule=_RULE,
        policy=policy,
        ladder=ladder,
        comparison_edges=edges,
        measurements=tuple(measurements.values()),
        verdicts=tuple(verdicts),
    )
