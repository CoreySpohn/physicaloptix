"""Host-side records of measurements, solves and verifications."""

import dataclasses


@dataclasses.dataclass(frozen=True)
class Measurement:
    """Requirement values of one prescription at one sampling plan.

    Attributes:
        prescription_digest: Identity of the measured design.
        drawn_digest: Hash of the arrays drawn for this plan.
        plan: The sampling plan.
        rule: Name of the measurement rule.
        values: Requirement name to measured value; None when the requirement
            cannot be measured on this plan (no image pixel in its region).
        telescope_peak: On-axis peak intensity of the entrance aperture alone,
            the normalization of every leakage value.
    """

    prescription_digest: str
    drawn_digest: str
    plan: object
    rule: str
    values: dict
    telescope_peak: float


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
class Bracket:
    """A closed-form bracket on the continuous maximum of leakage in a region.

    The bracket is on the maximum over every sky position of the region, not
    over image pixel centers, so it can only decide a maximum cap.

    Attributes:
        requirement: Name of the maximum cap it bounds.
        region: The region the bracket covers; must equal the cap's region.
        prescription_digest: Identity of the design it was derived for.
        lower: Value the statistic is at least.
        upper: Value the statistic is at most.
        basis: How the bracket was derived, including its arithmetic.
    """

    requirement: str
    region: object
    prescription_digest: str
    lower: float
    upper: float
    basis: str


@dataclasses.dataclass(frozen=True)
class RequirementVerdict:
    """The judgment of one requirement.

    Attributes:
        requirement: Requirement name.
        status: ``"pass"``, ``"fail"``, ``"unresolved"`` or ``"unknown"``.
        evidence: ``"replayed"`` (same states on other discretizations),
            ``"guaranteed"`` (closed-form bracket) or ``"none"``.
        reason: Why the status was assigned.
        value: Value at the finest refinement plan, or None.
        error: Measured numerical error of ``value``, or None: the larger of
            the geometric-tail estimate of the refinement sequence (never less
            than its last difference) and the variant differences.
        limit: The requirement limit.
        allowance: The requirement allowance.
        converging: Whether the last refinement difference is at most three
            quarters of the one before it; None with fewer than three plans.
        beyond_accuracy: True when the ladder does not resolve this value to
            within the allowance.
        refinement_values: Value at each refinement plan, in order.
        refinement_differences: Absolute successive differences.
        variant_differences: Absolute difference of each variant plan from
            the finest refinement plan.
        bracket: The closed-form bracket used, or None.
    """

    requirement: str
    status: str
    evidence: str
    reason: str
    value: float | None
    error: float | None
    limit: float
    allowance: float
    converging: bool | None
    beyond_accuracy: bool
    refinement_values: tuple
    refinement_differences: tuple
    variant_differences: tuple
    bracket: Bracket | None


@dataclasses.dataclass(frozen=True)
class VerifyRecord:
    """An independent judgment of a frozen prescription.

    Attributes:
        prescription_digest: Identity of the judged design.
        problem_digest: Identity of the problem.
        rule: Name of the measurement rule.
        refinement: Measurement at each refinement plan, in order.
        variants: Measurement at each variant plan.
        verdicts: One verdict per requirement, in problem order.
        fit_replay: For a supplied solve record, requirement name to
            ``(value recorded by the solve, value replayed here)`` at the
            solve plan; None without a record.
    """

    prescription_digest: str
    problem_digest: str
    rule: str
    refinement: tuple
    variants: tuple
    verdicts: tuple
    fit_replay: dict | None

    def statuses(self):
        """Requirement name to status.

        Returns:
            The mapping.
        """
        return {v.requirement: v.status for v in self.verdicts}
