"""Host-side records of measurements, solves and verifications."""

import dataclasses
from types import MappingProxyType
from typing import TYPE_CHECKING

from physicaloptix.design.camera import CameraPolicy, ImageStatistic
from physicaloptix.design.judgment import AxisError, Interval

if TYPE_CHECKING:
    from physicaloptix.design.verify import Ladder


@dataclasses.dataclass(frozen=True)
class Measurement:
    """One replay per source at a single sampling.

    Attributes:
        prescription_stamp: Identity of the optics and drawing rule.
        plan_stamp: Identity of the requested sampling.
        camera_stamp: Identity of the numerical camera policy.
        realized: Actual pupil shape and named mask shapes in pixels.
        statistics: Requirement names and results in problem order.
        failures: Name, reason and numeric diagnostics for each absent result.
        entrance_peak: Unocculted peak, absent when no replay succeeded.
        entering_energy_diam2: Power through the entrance, if available.
    """

    prescription_stamp: str
    plan_stamp: str
    camera_stamp: str
    realized: tuple
    statistics: tuple[tuple[str, ImageStatistic | None], ...]
    failures: tuple[tuple[str, str, MappingProxyType], ...]
    entrance_peak: float | None
    entering_energy_diam2: float | None

    def __post_init__(self):
        """Keep a private read-only copy of each failure's deciding numbers."""
        failures = tuple(
            (name, reason, MappingProxyType(dict(detail)))
            for name, reason, detail in self.failures
        )
        object.__setattr__(self, "failures", failures)


@dataclasses.dataclass(frozen=True)
class SolveRecord:
    """What a solve did. It states no pass: only ``verify`` judges a design.

    Attributes:
        outcome: ``"met_on_fit_states"`` (every fitted pixel bound holds and a
            fresh propagation reproduces it), ``"infeasible"`` (the solver
            proved the discrete problem has no solution),
            ``"solver_failure"``, or ``"fit_not_reproduced"`` (the solver
            reported success but the fresh propagation exceeds a limit).
        problem: The fitted problem. Its regions may be wider than those of
            the requirements the design is later verified against.
        problem_digest: Identity of the fitted problem.
        start_digest: Identity of the prescription given to the solve.
        solved_digest: Identity of the returned prescription.
        plan: The sampling plan the problem was discretized on.
        objective: Name of the maximized quantity.
        objective_value: Its value at the solution.
        constraint_reduction: How each cap became linear constraints.
        bound_form: ``"real_pair"`` or ``"inscribed_square"``.
        margin: Factor applied to the field bound.
        imaginary_fraction: Norm of the imaginary part of the field Jacobian
            over the norm of its real part, at the constrained pixels.
        n_coefficients: Number of free coefficients.
        n_constraints: Number of inequality rows.
        scaled_row_excess: Largest row value minus one, rows scaled so each
            bound is one.
        duality_gap: Absolute primal minus dual objective, in the units of
            ``objective_value``.
        forward_peak: Requirement name to the largest normalized intensity at
            the constrained pixels from a fresh draw and propagation.
        solver: Solver name and version.
        solver_message: The solver's termination message.
        seconds: Wall time of the Jacobian and of the solver call.
    """

    outcome: str
    problem: object
    problem_digest: str
    start_digest: str
    solved_digest: str
    plan: object
    objective: str
    objective_value: float
    constraint_reduction: dict
    bound_form: str
    margin: float
    imaginary_fraction: float
    n_coefficients: int
    n_constraints: int
    scaled_row_excess: float
    duality_gap: float
    forward_peak: dict
    solver: str
    solver_message: str
    seconds: dict


@dataclasses.dataclass(frozen=True)
class Verdict:
    """Decision for one requirement on a fixed design.

    Attributes:
        requirement: Unique name in the problem.
        status: pass, fail, unresolved or unknown.
        evidence: refinement for measurable cases, otherwise none.
        reason: Explanation or first failure token.
        bound: cap or floor.
        limit: Required upper or lower limit.
        allowance: Uncertainty budget for a pass.
        base: Interval at the finest plan, if measured.
        continuum: Base interval widened by the total error, if available.
        error: Sum of the refinement charges, if available.
        error_terms: Named contributions to the sum.
        uncertainty: Error plus base width, rounded up.
        witness_lod: Base maximum witness in lambda/D, if applicable.
        flags: Charge and camera diagnostics.
        problem_stamp: Identity of the full verified problem.
        axis_errors: Branch, signed changes and widths of each axis estimate.
    """

    requirement: str
    status: str
    evidence: str
    reason: str
    bound: str
    limit: float
    allowance: float
    base: Interval | None
    continuum: Interval | None
    error: float | None
    error_terms: tuple[tuple[str, float], ...]
    uncertainty: float | None
    witness_lod: tuple[float, float] | None
    flags: tuple[str, ...]
    problem_stamp: str
    axis_errors: tuple[AxisError, ...] = ()


@dataclasses.dataclass(frozen=True)
class VerifyRecord:
    """Independent judgments and all the measurements used to make them.

    Attributes:
        prescription_stamp: Identity of the frozen prescription.
        problem_stamp: Identity of the requirements and free stage.
        rule: Verification rule token.
        policy: Numerical camera policy.
        ladder: Validated sampling plans.
        comparison_edges: Named comparisons with their ordered plan stamps.
        measurements: One measurement per plan in ladder order.
        verdicts: Decisions in problem order.
    """

    prescription_stamp: str
    problem_stamp: str
    rule: str
    policy: CameraPolicy
    ladder: "Ladder"
    comparison_edges: tuple
    measurements: tuple[Measurement, ...]
    verdicts: tuple[Verdict, ...]

    def statuses(self):
        """Requirement name to status.

        Returns:
            The mapping.
        """
        return {v.requirement: v.status for v in self.verdicts}
