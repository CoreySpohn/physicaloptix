"""One fixed-stop linear program for the coefficients of a free pupil stage.

The on-axis image field is linear in the coefficients of a pupil-plane
apodizer, so its exact Jacobian comes from ``linearize`` with an amplitude
basis on the path without the apodizer. The program maximizes a linear
stand-in for throughput under per-pixel bounds on that field. Its solution
is the best point of this discrete problem only: the stand-in objective at
the solve sampling, with the listed constraint pixels. Whether the design
meets its requirements is a separate question that ``verify`` answers.
"""

import dataclasses
import time

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.precision import require_float64
from hwoutils.provenance import stamp_tree

from physicaloptix.design.drawings import AbstractFreeDrawing, CentroidStop
from physicaloptix.design.problem import LeakageCap, ThroughputFloor
from physicaloptix.design.pupil import entrance_peak
from physicaloptix.design.record import SolveRecord
from physicaloptix.elements import ModeBasis, SampledOptic
from physicaloptix.linearize import linearize

# The real-pair bound is allowed only when the imaginary part of the field
# Jacobian is below this fraction of its real part.
REAL_PAIR_IMAGINARY_FRACTION = 1e-9  # tol: algorithm, ratio of Jacobian norms

# Relative excess over a limit, at the fitted pixels of a fresh propagation,
# above which the fit is reported as not reproduced.
FORWARD_EXCESS_FRACTION = 1e-6  # tol: algorithm, 1 ppm of the intensity limit

OBJECTIVE = (
    "summed stopped amplitude sum(entrance * apodizer * pupil stops), as a "
    "fraction of its value at unit coefficients"
)


@eqx.filter_jit
def _propagate(path, field):
    """Apply the camera path at the fitting sampling.

    Args:
        path: Optical path including its camera.
        field: Incident pupil field.

    Returns:
        Complex image samples.
    """
    return path.propagate(field)[0].data


def image_axes(image_grid):
    """Host pixel-center coordinates of a square image grid, in lambda/D.

    Args:
        image_grid: The image grid.

    Returns:
        ``(x, y)`` of shapes (1, n) and (n, 1).
    """
    axis = np.asarray(image_grid.coordinates().x[0])
    return axis[None, :], axis[:, None]


def normalized_field(drawn, frame):
    """On-axis complex image field over the root of the entrance-aperture peak.

    Args:
        drawn: The drawn prescription.
        frame: Frame defining lambda/D.

    Returns:
        Complex host array of shape (n, n); its squared modulus is the
        normalized intensity.
    """
    peak = entrance_peak(drawn, frame)
    return np.asarray(_propagate(drawn.path, drawn.entrance)) / np.sqrt(peak)


def _field_jacobian(prescription, free_stage, plan, chunk_size):
    """Image-field Jacobian of the free coefficients, over sqrt(entrance peak).

    Args:
        prescription: Design with a free pupil stage.
        free_stage: Name of that stage.
        plan: Sampling of the pupil, focal mask and image.
        chunk_size: Modes per propagation batch.

    Returns:
        Normalized Jacobian, pupil mode stack and path drawn without the free stage.

    Raises:
        hwoutils.PrecisionError: The entrance field is not float64.
    """
    x, y, pitch = plan.pupil_axes()
    free = prescription.stage(free_stage)
    modes = free.modes(x, y, pitch)
    core = prescription.draw(plan, omit=(free_stage,))
    require_float64("design solve", core.entrance.data)
    basis = ModeBasis(
        B=jnp.asarray(modes), coeffs=jnp.zeros(modes.shape[0]), kind="amplitude"
    )
    lin = linearize(
        core.path,
        core.entrance,
        basis,
        wavelength_nm=prescription.wavelength_nm,
        chunk_size=chunk_size,
    )
    peak = entrance_peak(core, prescription.frame())
    return np.asarray(lin.G).reshape(modes.shape[0], -1) / np.sqrt(peak), modes, core


def solve(
    problem,
    prescription,
    plan,
    *,
    bound_form="auto",
    margin=1.0,
    chunk_size=64,
):
    """Solve the free stage's coefficients on one sampling plan.

    Args:
        problem: Requirements and the name of the free stage. Every leakage
            cap becomes per-pixel field bounds; at least one throughput floor
            is required, because an opaque mask meets any cap.
        prescription: The design; its free stage must be the first stage and
            a pupil drawing linear in its coefficients.
        plan: Sampling plan the problem is discretized on.
        bound_form: ``"real_pair"`` (``|Re E| <= margin sqrt(C)``),
            ``"inscribed_square"`` (``|Re E|`` and ``|Im E|`` each
            ``<= margin sqrt(C / 2)``) or ``"auto"``, which uses the real
            pair only when the Jacobian's imaginary part is negligible.
        margin: Factor in (0, 1] applied to the field bound.
        chunk_size: Modes per propagation batch of the Jacobian.

    Returns:
        ``(prescription, record)``: the design with solved coefficients (the
        input design when the solver did not return a solution) and the
        solve record.

    Raises:
        hwoutils.PrecisionError: Not running in float64.
        ValueError: The problem or prescription cannot be posed as this program.
    """
    # The solver module is imported on use so that the design types stay
    # importable without touching the host solver.
    from physicaloptix.design import _host_lp

    require_float64("design solve")
    caps = [r for r in problem.requirements if isinstance(r, LeakageCap)]
    floors = [r for r in problem.requirements if isinstance(r, ThroughputFloor)]
    if not caps or not floors:
        raise ValueError("a solve needs a leakage cap and a throughput floor")
    if not 0 < margin <= 1:
        raise ValueError(f"margin must be in (0, 1], got {margin}")
    if bound_form not in ("auto", "real_pair", "inscribed_square"):
        raise ValueError(f"unknown bound_form {bound_form!r}")
    names = [name for name, _ in prescription.stages]
    if problem.free_stage is None or names[:1] != [problem.free_stage]:
        raise ValueError("the free stage must be the first stage of the prescription")
    free = prescription.stage(problem.free_stage)
    if not isinstance(free, AbstractFreeDrawing):
        raise ValueError("the free stage must be linear in a coefficient vector")

    frame = prescription.frame()
    started = time.perf_counter()
    jacobian, modes, core = _field_jacobian(
        prescription, problem.free_stage, plan, chunk_size
    )
    jacobian_seconds = time.perf_counter() - started

    image_x, image_y = image_axes(core.image_grid)
    masks = {cap.name: cap.region.contains(image_x, image_y) for cap in caps}
    for name, mask in masks.items():
        if not mask.any():
            raise ValueError(f"cap {name!r} has no image pixel on this plan")
    union = np.any(list(masks.values()), axis=0).ravel()
    real_norm = np.linalg.norm(jacobian[:, union].real)
    imaginary_fraction = float(np.linalg.norm(jacobian[:, union].imag) / real_norm)
    if bound_form == "auto":
        bound_form = (
            "real_pair"
            if imaginary_fraction < REAL_PAIR_IMAGINARY_FRACTION
            else "inscribed_square"
        )
    elif bound_form == "real_pair" and not (
        imaginary_fraction < REAL_PAIR_IMAGINARY_FRACTION
    ):
        raise ValueError(
            f"real_pair needs a real Jacobian; imaginary fraction {imaginary_fraction}"
        )

    rows, reduction = [], {}
    for cap in caps:
        pixels = jacobian[:, masks[cap.name].ravel()].T
        if bound_form == "real_pair":
            bound = margin * np.sqrt(cap.limit)
            rows.append(pixels.real / bound)
        else:
            bound = margin * np.sqrt(cap.limit / 2)
            rows.extend([pixels.real / bound, pixels.imag / bound])
        reduction[cap.name] = (
            f"{bound_form} field bound {bound:.6e} at {pixels.shape[0]} pixels"
            + (
                " (per-pixel bound, sufficient for the mean)"
                * (cap.statistic == "mean")
            )
        )
    rows = np.concatenate(rows)

    # The objective uses geometric overlap. The Jacobian uses the full stop.
    stops = np.asarray(core.entrance.data.real)
    for stage in core.path.stages:
        if isinstance(stage.op, CentroidStop):
            stops = stops * np.asarray(stage.op.coverage)
        elif isinstance(stage.op, SampledOptic):
            stops = stops * np.asarray(stage.op.transmission)
    weights = (modes * stops[None]).sum(axis=(1, 2))
    weights = weights / np.abs(weights).sum()

    started = time.perf_counter()
    lp = _host_lp.solve_box_lp(-weights, rows)
    solver_seconds = time.perf_counter() - started

    solved = prescription
    forward_peak = {}
    outcome = {"infeasible": "infeasible", "failure": "solver_failure"}.get(lp.status)
    if lp.status == "optimal":
        solved = prescription.with_coeffs(problem.free_stage, lp.x)
        field = normalized_field(solved.draw(plan), frame)
        image = np.abs(field) ** 2
        forward_peak = {cap.name: float(image[masks[cap.name]].max()) for cap in caps}
        reproduced = all(
            forward_peak[cap.name] <= cap.limit * (1 + FORWARD_EXCESS_FRACTION)
            for cap in caps
        )
        outcome = "met_on_fit_states" if reproduced else "fit_not_reproduced"

    record = SolveRecord(
        outcome=outcome,
        problem=problem,
        problem_digest=stamp_tree(dataclasses.astuple(problem), label="problem"),
        start_digest=prescription.digest(),
        solved_digest=solved.digest(),
        plan=plan,
        objective=OBJECTIVE,
        objective_value=-lp.objective,
        constraint_reduction=reduction,
        bound_form=bound_form,
        margin=margin,
        imaginary_fraction=imaginary_fraction,
        n_coefficients=int(modes.shape[0]),
        n_constraints=int(2 * rows.shape[0]),
        scaled_row_excess=lp.row_excess,
        duality_gap=lp.duality_gap,
        forward_peak=forward_peak,
        solver=_host_lp.SOLVER_NAME,
        solver_message=lp.message,
        seconds={"jacobian": jacobian_seconds, "solver": solver_seconds},
    )
    return solved, record
