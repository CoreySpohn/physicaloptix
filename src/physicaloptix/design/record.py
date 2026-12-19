"""Host-side records of measurements, solves and verifications."""

import dataclasses
import math
from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np

from physicaloptix.design.camera import CameraPolicy, ImageStatistic
from physicaloptix.design.judgment import AxisError, Interval
from physicaloptix.design.prescription import SamplingPlan
from physicaloptix.design.problem import Problem, readonly_array

if TYPE_CHECKING:
    from physicaloptix.design.verify import Ladder


def _plain(value):
    """Convert evidence to JSON values, including absent or nonfinite data.

    Args:
        value: A record field or an element of a collection.

    Returns:
        Plain data with intervals as endpoint pairs and nonfinite numbers as null.
    """
    if isinstance(value, Interval):
        return [_plain(value.lower), _plain(value.upper)]
    if isinstance(value, (Measurement, Verdict, VerifyRecord, SolveRecord)):
        return value.as_dict()
    if dataclasses.is_dataclass(value):
        return _record_dict(value)
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [_plain(item) for item in value]
    if isinstance(value, np.ndarray | np.generic):
        return _plain(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _record_dict(record) -> dict[str, object]:
    """Serialize a dataclass without deep-copying immutable mapping proxies.

    Args:
        record: Record or nested configuration.

    Returns:
        Field names and their plain JSON values.
    """
    return {f.name: _plain(getattr(record, f.name)) for f in dataclasses.fields(record)}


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
    realized: tuple[
        tuple[str, tuple[int, int] | tuple[tuple[str, tuple[int, int]], ...]], ...
    ]
    statistics: tuple[tuple[str, ImageStatistic | None], ...]
    failures: tuple[tuple[str, str, Mapping[str, float]], ...]
    entrance_peak: float | None
    entering_energy_diam2: float | None

    def __post_init__(self):
        """Keep a private read-only copy of each failure's deciding numbers."""
        failures = tuple(
            (name, reason, MappingProxyType(dict(detail)))
            for name, reason, detail in self.failures
        )
        object.__setattr__(self, "failures", failures)

    def as_dict(self) -> dict[str, object]:
        """Export the measurements and failure diagnostics.

        Returns:
            JSON-compatible data with intervals represented by endpoint pairs.
        """
        return _record_dict(self)


@dataclasses.dataclass(frozen=True, eq=False)
class SolveRecord:
    """One fit on a single plan. Only verification judges the requirements.

    Attributes:
        outcome: ``met_on_fit_model`` for feasible stored coefficients and
            enclosed cap maxima within the fit bounds, ``fit_not_reproduced``
            otherwise, or ``solver_failure`` without a usable solution.
            Throughput floors never enter this decision.
        problem: Original requirements and free stage.
        problem_stamp: Identity of the problem.
        start_stamp: Identity of the input prescription.
        solved_stamp: Identity of the returned prescription.
        plan: Sampling of the pupil and focal masks.
        field_margin: Multiplier on each cap's field radius.
        margin_basis: Origin of that multiplier.
        node_pitch_lod: Lattice pitch and maximum boundary gap.
        witness_tolerance: Fractional intensity slack for the maximum.
        max_rounds: Limit on solver calls.
        rounds: Actual number of attempts.
        round_status: ``converged`` if the fit is reproduced, ``exhausted``
            at the round limit, or ``stalled`` if no feasible progress is made.
        witness_nodes: Added (x, y) positions in lambda/D by cap, in solve order.
        fit_model_interval: Last enclosed maximum by cap, including mean surrogates.
        fit_bound: Upper limit for each enclosed maximum, including witness slack.
        fit_throughput: Core throughput intervals by floor, None if unmeasurable.
        floor_failures: Measurement failure reasons by floor.
        objective: Name of the maximized quantity.
        objective_value: Value at the stored coefficients, absent on solver failure.
        constraint_reduction: Treatment of each named requirement.
        polygon_m: Number of pairs of opposite sides of the inscribed polygon.
        inscribed_radius_factor: Ratio of polygon apothem to field radius.
        n_coefficients: Number of free coefficients.
        n_nodes: Number of fitted sky positions per cap, including witnesses.
        n_constraints: Number of signed inequality rows, excluding the box.
        raw_vector: Last solver vector before conversion, absent on failure.
        coefficient_bounds: Minimum and maximum stored coefficients.
        scaled_row_excess: Largest absolute scaled row value minus one.
        feasibility_tolerance: Allowed excess in unit row and coefficient bounds.
        duality_gap: Absolute stored objective minus dual value, diagnostic only.
        forward_peak: Largest replayed intensity among each cap's nodes.
        field_residual: Maximum complex discrepancy between replay and prediction.
        field_tolerance: Absolute normalized field tolerance for that discrepancy.
        solver: Solver name and version.
        solver_message: Last termination message.
        seconds: Cumulative wall times for response construction and solves.
    """

    outcome: str
    problem: Problem
    problem_stamp: str
    start_stamp: str
    solved_stamp: str
    plan: SamplingPlan
    field_margin: float
    margin_basis: str
    node_pitch_lod: float
    witness_tolerance: float
    max_rounds: int
    rounds: int
    round_status: str
    witness_nodes: tuple[tuple[str, tuple[tuple[float, float], ...]], ...]
    fit_model_interval: tuple[tuple[str, Interval], ...]
    fit_bound: tuple[tuple[str, float], ...]
    fit_throughput: tuple[tuple[str, Interval | None], ...]
    floor_failures: tuple[tuple[str, str], ...]
    objective: str
    objective_value: float | None
    constraint_reduction: tuple[tuple[str, str], ...]
    polygon_m: int
    inscribed_radius_factor: float
    n_coefficients: int
    n_nodes: tuple[tuple[str, int], ...]
    n_constraints: int
    raw_vector: np.ndarray | None
    coefficient_bounds: tuple[float, float] | None
    scaled_row_excess: float | None
    feasibility_tolerance: float
    duality_gap: float | None
    forward_peak: tuple[tuple[str, float], ...]
    field_residual: float | None
    field_tolerance: float | None
    solver: str
    solver_message: str
    seconds: tuple[tuple[str, float], ...]

    def __post_init__(self):
        """Freeze the diagnostics independently of the solver's work arrays."""
        if self.raw_vector is not None:
            raw = readonly_array(self.raw_vector, np.float64)
            object.__setattr__(self, "raw_vector", raw)

    def as_dict(self) -> dict[str, object]:
        """Export the fit settings, solution and diagnostics.

        Returns:
            JSON-compatible data with intervals represented by endpoint pairs.
        """
        return _record_dict(self)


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
        detail: Deciding numbers for the first failed measurement, if any.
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
    detail: Mapping[str, float] = dataclasses.field(default_factory=dict)

    def __post_init__(self):
        """Preserve the numbers even if the caller changes its diagnostics."""
        object.__setattr__(self, "detail", MappingProxyType(dict(self.detail)))

    def as_dict(self) -> dict[str, object]:
        """Export the status, error terms and failure details.

        Returns:
            JSON-compatible data with intervals represented by endpoint pairs.
        """
        return _record_dict(self)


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
    comparison_edges: tuple[tuple[str, tuple[str, ...]], ...]
    measurements: tuple[Measurement, ...]
    verdicts: tuple[Verdict, ...]

    def statuses(self):
        """Requirement name to status.

        Returns:
            The mapping.
        """
        return {v.requirement: v.status for v in self.verdicts}

    def as_dict(self) -> dict[str, object]:
        """Export the ladder, measurements and verdicts.

        Returns:
            JSON-compatible data with intervals represented by endpoint pairs.
        """
        return _record_dict(self)
