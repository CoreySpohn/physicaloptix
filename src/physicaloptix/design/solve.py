"""Fit one pupil drawing by linear constraints on complex field samples.

Each solve uses one pupil and mask sampling. A peak enclosure on the same
model supplies additional constraint positions. Only independent refinement
of the frozen prescription can judge the requirements.
"""

import dataclasses
import math
import time

import numpy as np
from hwoutils.precision import require_float64

import physicaloptix.design._host_lp as host_lp
from physicaloptix.design._failure import MeasurementError
from physicaloptix.design._fit import (
    fit_nodes,
    mode_pupils,
    point_sum,
    polygon_rows,
)
from physicaloptix.design.camera import DEFAULT_POLICY
from physicaloptix.design.drawings import AbstractFreeDrawing
from physicaloptix.design.measure import (
    check_plan,
    common_gate,
    evaluate,
    measure_requirement,
    reach_gate,
)
from physicaloptix.design.prescription import SamplingPlan
from physicaloptix.design.problem import (
    LeakageCap,
    Problem,
    ThroughputFloor,
    check_allowance,
)
from physicaloptix.design.pupil import final_pupil
from physicaloptix.design.record import SolveRecord

OBJECTIVE = (
    "summed stopped amplitude sum(entrance * apodizer * pupil stops), as a "
    "fraction of its value at unit coefficients"
)


@dataclasses.dataclass(frozen=True, kw_only=True)
class FitPolicy:
    """Specify one discrete design program and its peak search.

    Attributes:
        plan: Sampling of the pupil and focal masks.
        field_margin: Fraction of the root intensity limit allowed per node.
        margin_basis: Description of the field error estimate or chosen reserve.
        node_pitch_lod: Lattice pitch and maximum boundary gap in lambda/D.
        witness_tolerance: Fractional intensity slack for accepting a peak.
        max_rounds: Maximum number of linear programs including the first.
    """

    plan: SamplingPlan
    field_margin: float
    margin_basis: str
    node_pitch_lod: float = 0.25
    witness_tolerance: float = 0.02
    max_rounds: int = 6

    def __post_init__(self):
        """Validate the sampling and bounds before constructing any rows.

        Raises:
            ValueError: Invalid sampling, margin, basis or search budget.
        """
        check_plan(self.plan)
        if self.plan.n_raster < 2:
            raise ValueError("the Fourier sum needs at least two pupil samples")
        if not 0 < self.field_margin <= 1:
            raise ValueError("field_margin must lie in (0, 1]")
        if not isinstance(self.margin_basis, str) or not self.margin_basis.strip():
            raise ValueError("describe the margin_basis")
        if not 0 < self.node_pitch_lod < math.inf:
            raise ValueError("node_pitch_lod must be finite and positive")
        if not 0 <= self.witness_tolerance < math.inf:
            raise ValueError("witness_tolerance must be finite and nonnegative")
        if type(self.max_rounds) is not int or self.max_rounds < 1:
            raise ValueError("max_rounds must be a positive integer")


def field_margin(limit, allowance, field_error, witness_tolerance=0.02) -> float:
    """Reserve both a field error and the slack of a peak search.

    At the accepted peak, adding the estimated field error in phase must
    leave at least the allowance below the intensity limit. Use an estimate
    for this aperture, region, normalization and fit plan, for example from
    a refinement study of a frozen prescription.

    Args:
        limit: Positive normalized intensity limit.
        allowance: Intensity reserved for verification.
        field_error: Absolute error estimate in normalized complex amplitude.
        witness_tolerance: Fractional intensity slack allowed above the node cap.

    Returns:
        Multiplier of the square root of the limit for the node field bound.

    Raises:
        ValueError: Invalid budget or no positive field radius remains.
    """
    check_allowance(limit, allowance)
    if not 0 <= field_error < math.inf or not 0 <= witness_tolerance < math.inf:
        raise ValueError("expect finite nonnegative field error and tolerance")
    remaining = math.sqrt(1 - allowance / limit) - field_error / math.sqrt(limit)
    margin = remaining / math.sqrt(1 + witness_tolerance)
    if margin <= 0:
        raise ValueError("field budget leaves no positive margin")
    return float(margin)


def _requirements(problem, plan):
    """Separate fitted maxima from independently measured floors.

    Args:
        problem: Original named requirements.
        plan: Sampling used for the fit.

    Returns:
        Maximum constraints, floors and a description of each reduction.

    Raises:
        ValueError: Unknown requirement, missing cap or unreachable region.
    """
    caps, floors, reduction = [], [], {}
    for requirement in problem.requirements:
        if isinstance(requirement, LeakageCap):
            if reach_gate(requirement, plan.n_pupil):
                raise ValueError(f"fit plan does not cover region {requirement.name!r}")
            caps.append(dataclasses.replace(requirement, statistic="max"))
            reduction[requirement.name] = (
                "maximum constraint (stricter surrogate for mean)"
                if requirement.statistic == "mean"
                else "maximum constraint"
            )
        elif isinstance(requirement, ThroughputFloor):
            floors.append(requirement)
            reduction[requirement.name] = "verification-only throughput floor"
        else:
            raise ValueError(f"unsupported requirement {requirement.name!r}")
    if not caps:
        raise ValueError("a solve needs a leakage cap")
    return caps, floors, reduction


def _new_witness(nodes_lod, witness_lod):
    """Distinguish a new point from rounding of an existing chart boundary.

    Args:
        nodes_lod: Existing (x, y) positions.
        witness_lod: Candidate peak position.

    Returns:
        True unless a node agrees to eight roundings at the coordinate scale.
    """
    scale_lod = np.maximum(1.0, np.maximum(abs(nodes_lod), np.abs(witness_lod)))
    same = abs(nodes_lod - witness_lod) <= 8 * np.finfo(np.float64).eps * scale_lod
    return not np.any(np.all(same, axis=1))


def _peaks(pupil, caps, nodes, bounds):
    """Enclose all fitted maxima from one propagation, sharing common boxes.

    Args:
        pupil: Replayed star at the stored coefficients.
        caps: Maximum constraints, including surrogates for means.
        nodes: Current sky positions by cap.
        bounds: Intensity targets including the peak tolerance.

    Returns:
        Intervals and distinct violating witnesses keyed by cap.

    Raises:
        MeasurementError: A required maximum could not be enclosed.
    """
    intervals, additions, boxes = {}, {}, {}
    for cap in caps:
        name = cap.name
        peak = measure_requirement(cap, pupil, boxes, DEFAULT_POLICY)
        if peak.interval.upper <= bounds[name]:
            intervals[name] = peak.interval
            continue
        if (
            peak.interval.lower <= bounds[name]
            and not _new_witness(nodes[name], peak.witness_lod)
            and peak.camera.padded_length < max(DEFAULT_POLICY.padded_lengths)
        ):
            # No new row can improve this witness. Spend the remaining
            # padding and harmonic budget on the same pair of interpolants.
            tight = dataclasses.replace(
                DEFAULT_POLICY,
                padded_lengths=(max(DEFAULT_POLICY.padded_lengths),),
                retained_degrees=(max(DEFAULT_POLICY.retained_degrees),),
            )
            peak = measure_requirement(cap, pupil, boxes, tight)
        intervals[name] = peak.interval
        if peak.interval.upper > bounds[name] and _new_witness(
            nodes[name], peak.witness_lod
        ):
            additions[name] = peak.witness_lod
    return intervals, additions


def _replay_nodes(pupil, nodes, responses, coeffs):
    """Compare the stored drawing's complex field with its mode expansion.

    Args:
        pupil: Fresh final pupil.
        nodes: Positions per cap.
        responses: Complex node-by-mode matrices per cap.
        coeffs: Stored coefficients.

    Returns:
        Replayed node peaks, worst complex residual and its tolerance.
    """
    amplitude = math.sqrt(pupil.entrance_peak)
    peaks, residual = {}, 0.0
    for name, positions in nodes.items():
        values = point_sum(pupil.field[None], pupil.axis_diam, positions, amplitude)
        field = values[:, 0]
        peaks[name] = float(np.max(abs(field)) ** 2)
        residual = max(residual, float(np.max(abs(field - responses[name] @ coeffs))))
    # Normalize to incident amplitude even in a deep cancellation. Allow
    # complex products and reductions on both routes through the optics.
    mass = np.sum(abs(pupil.field)) * pupil.pitch_diam**2 / amplitude
    operations = 64 * (len(pupil.axis_diam) + len(coeffs))
    tolerance = operations * np.finfo(np.float64).eps * max(1.0, mass)
    return peaks, residual, float(tolerance)


def solve(prescription, problem, policy, *, polygon_m=4, chunk_size=64):
    """Fit a linear apodizer on its caps' closed sky regions.

    Every node gets a regular inscribed polygon with twice ``polygon_m``
    sides. Its absolute rows are scaled to unit bound. After each solve
    the stored coefficients must reproduce the linear program and a fresh
    propagation must enclose each region maximum below its fit bound.
    Floors are measured separately and do not change the program.

    Args:
        prescription: Prescription whose first stage is the free pupil drawing.
        problem: Named leakage caps, optional throughput floors and free stage.
        policy: Sampling, field reserve and peak search settings.
        polygon_m: Number of opposite side pairs, at least two.
        chunk_size: Maximum modes per propagation batch.

    Returns:
        Updated prescription and a SolveRecord. Solver failure returns the
        input prescription without a primal solution.

    Raises:
        hwoutils.PrecisionError: Double precision is required.
        ValueError: Invalid fit inputs or degenerate optics.
        MeasurementError: The fit plan cannot enclose a required cap.
    """
    require_float64("design solve")
    if type(polygon_m) is not int or polygon_m < 2:
        raise ValueError("polygon_m must be an integer of at least two")
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    plan = policy.plan
    caps, floors, reduction = _requirements(problem, plan)
    if not prescription.stages or prescription.stages[0][0] != problem.free_stage:
        raise ValueError("the free stage must be the first stage of the prescription")
    free = prescription.stages[0][1]
    if not isinstance(free, AbstractFreeDrawing):
        raise ValueError("the free stage must be linear in a coefficient vector")
    if not free.coeffs.size:
        raise ValueError("empty objective weight vector")
    failure = common_gate(prescription, plan.n_pupil, plan.mask_samples_per_lod)
    if failure:
        raise MeasurementError(*failure)
    radii = {cap.name: policy.field_margin * math.sqrt(cap.limit) for cap in caps}
    bounds = {
        cap.name: (1 + policy.witness_tolerance) * policy.field_margin**2 * cap.limit
        for cap in caps
    }
    if not all(0 < value < math.inf for value in bounds.values()):
        raise ValueError("fit bounds must be finite and positive")
    started = time.perf_counter()
    fields, axis_diam, amplitude, weights = mode_pupils(
        prescription, problem.free_stage, plan, chunk_size
    )
    nodes = {cap.name: fit_nodes(cap.region, policy.node_pitch_lod) for cap in caps}
    responses = {
        name: point_sum(fields, axis_diam, points, amplitude)
        for name, points in nodes.items()
    }
    seconds = {"jacobian": time.perf_counter() - started, "solver": 0.0}
    witnesses = {name: () for name in nodes}
    tolerance = max(
        host_lp.FEASIBILITY_TOLERANCE, 8 * len(weights) * np.finfo(np.float64).eps
    )
    previous_excess = math.inf
    round_status = "stalled"
    outcome = "fit_not_reproduced"
    for rounds in range(1, policy.max_rounds + 1):
        blocks = [
            polygon_rows(matrix, radii[name], polygon_m)
            for name, matrix in responses.items()
        ]
        rows = blocks[0] if len(blocks) == 1 else np.concatenate(blocks)
        started = time.perf_counter()
        lp = host_lp.solve_box_lp(-weights, rows)
        seconds["solver"] += time.perf_counter() - started
        if lp.status != "optimal":
            outcome = "solver_failure"
            solved = prescription
            objective = gap = excess = coefficient_bounds = residual = field_tol = None
            peaks, intervals = {}, {}
            break

        solved = prescription.with_coeffs(problem.free_stage, np.clip(lp.x, 0.0, 1.0))
        coeffs = np.asarray(solved.stage(problem.free_stage).coeffs)
        objective = float(weights @ coeffs)
        gap = abs(-objective - lp.dual_objective)
        coefficient_bounds = (float(np.min(coeffs)), float(np.max(coeffs)))
        excess = float(np.max(abs(rows @ coeffs)) - 1)
        pupil = final_pupil(solved, plan)
        peaks, residual, field_tol = _replay_nodes(pupil, nodes, responses, coeffs)
        intervals, additions = _peaks(pupil, caps, nodes, bounds)
        if not (
            coefficient_bounds[0] >= -tolerance
            and coefficient_bounds[1] <= 1 + tolerance
            and excess <= tolerance
            and residual <= field_tol
        ):
            break
        if all(intervals[name].upper <= bound for name, bound in bounds.items()):
            round_status = "converged"
            outcome = "met_on_fit_model"
            break
        # Compare unlike caps as fractions of their own intensity budgets.
        peak_excess = max(
            intervals[name].upper / bound - 1 for name, bound in bounds.items()
        )
        if not additions or peak_excess >= previous_excess:
            break
        previous_excess = peak_excess
        if rounds == policy.max_rounds:
            round_status = "exhausted"
            break

        started = time.perf_counter()
        for name, witness_lod in additions.items():
            witnesses[name] += (witness_lod,)
            position = np.asarray([witness_lod])
            row = point_sum(fields, axis_diam, position, amplitude)
            nodes[name] = np.concatenate((nodes[name], position))
            responses[name] = np.concatenate((responses[name], row))
        seconds["jacobian"] += time.perf_counter() - started

    throughputs, failures = {}, {}
    if floors and lp.status == "optimal":
        measured = evaluate(solved, Problem(tuple(floors)), plan)
        throughputs = {
            name: stat.interval if stat is not None else None
            for name, stat in measured.statistics
        }
        failures = {name: reason for name, reason, _ in measured.failures}
    record = SolveRecord(
        outcome=outcome,
        problem=problem,
        problem_stamp=problem.stamp(),
        start_stamp=prescription.stamp(),
        solved_stamp=solved.stamp(),
        plan=plan,
        field_margin=policy.field_margin,
        margin_basis=policy.margin_basis,
        node_pitch_lod=policy.node_pitch_lod,
        witness_tolerance=policy.witness_tolerance,
        max_rounds=policy.max_rounds,
        rounds=rounds,
        round_status=round_status,
        witness_nodes=tuple(witnesses.items()),
        fit_model_interval=tuple(intervals.items()),
        fit_bound=tuple(bounds.items()),
        fit_throughput=tuple(throughputs.items()),
        floor_failures=tuple(failures.items()),
        objective=OBJECTIVE,
        objective_value=objective,
        constraint_reduction=tuple(reduction.items()),
        polygon_m=polygon_m,
        inscribed_radius_factor=math.cos(math.pi / (2 * polygon_m)),
        n_coefficients=len(weights),
        n_nodes=tuple((name, len(points)) for name, points in nodes.items()),
        n_constraints=2 * len(rows),
        raw_vector=lp.x,
        coefficient_bounds=coefficient_bounds,
        scaled_row_excess=excess,
        feasibility_tolerance=tolerance,
        duality_gap=gap,
        forward_peak=tuple(peaks.items()),
        field_residual=residual,
        field_tolerance=field_tol,
        solver=host_lp.SOLVER_NAME,
        solver_message=lp.message,
        seconds=tuple(seconds.items()),
    )
    return solved, record
