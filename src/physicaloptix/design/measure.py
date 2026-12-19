"""Measure closed sky regions directly from the final pupil of one plan."""

import dataclasses
import math

import numpy as np
from hwoutils.precision import require_float64
from hwoutils.provenance import stamp_tree

from physicaloptix.design.camera import CameraPolicy, build_interpolants, probe_residual
from physicaloptix.design.integrate import core_throughput, region_mean
from physicaloptix.design.maximum import region_maximum
from physicaloptix.design.problem import AnnulusRegion, LeakageCap, ThroughputFloor
from physicaloptix.design.pupil import (
    _image_samples,
    entrance_peak,
    final_pupil,
    region_reach_gate,
    resolution_gate,
    source_reach_gate,
    terminal_support_gate,
    unsupported_path_gate,
)
from physicaloptix.design.record import Measurement

_DEFAULT_POLICY = CameraPolicy()
FAR_RANGE_LOD = (14.0, 16.0)


def normalized_image(drawn, frame, image_grid):
    """Display a picture on a pixel grid. This is not a measurement.

    Args:
        drawn: The drawn prescription.
        frame: Frame defining lambda/D.
        image_grid: Centered square of display positions in that frame.

    Returns:
        ``(image, peak)``: host array of shape (n, n) and the peak used.

    Raises:
        ValueError: Invalid grid or entrance normalization.
        hwoutils.PrecisionError: Double precision is required.
    """
    require_float64("normalized image", drawn.entrance.data)
    peak = entrance_peak(drawn, frame)
    if not 0 < peak < math.inf:
        raise ValueError("entrance peak must be finite and positive")
    pupil, _ = drawn.path.propagate(drawn.entrance)
    field = np.asarray(_image_samples(pupil.data, pupil.grid, image_grid, frame))
    return np.abs(field) ** 2 / peak, peak


def half_far_crossing(separations_lod, throughputs, far_range_lod=FAR_RANGE_LOD):
    """Smallest separation where throughput reaches half its far mean.

    Args:
        separations_lod: Increasing separations in lambda/D.
        throughputs: Core throughput at each separation.
        far_range_lod: Closed separation interval defining the far mean.

    Returns:
        ``(separation, far_mean)``; the separation is linearly interpolated
        between the bracketing samples and is NaN when the curve never
        reaches half the far mean.
    """
    seps = np.asarray(separations_lod)
    thr = np.asarray(throughputs)
    far = thr[(seps >= far_range_lod[0]) & (seps <= far_range_lod[1])].mean()
    above = np.flatnonzero(thr >= 0.5 * far)
    if above.size == 0:
        return float("nan"), float(far)
    i = above[0]
    if i == 0:
        return float(seps[0]), float(far)
    slope = (thr[i] - thr[i - 1]) / (seps[i] - seps[i - 1])
    return float(seps[i - 1] + (0.5 * far - thr[i - 1]) / slope), float(far)


def _check_plan(plan):
    """Reject malformed sampling before applying any measurability gate.

    Args:
        plan: Sampling for a single replay.

    Raises:
        ValueError: Nonpositive or nonfinite sampling, invalid guard or offset.
    """
    for count in (plan.n_pupil, plan.pupil_guard_px):
        if isinstance(count, bool) or not isinstance(count, int | np.integer):
            raise ValueError("sample counts and guard must be integers")
    if plan.n_pupil <= 0 or plan.pupil_guard_px < 0:
        raise ValueError("positive sample counts and nonnegative guard required")
    if not 0 < plan.mask_samples_per_lod < math.inf:
        raise ValueError("mask sampling must be finite and positive")
    offset = plan.pupil_offset_px
    if (
        not isinstance(offset, tuple)
        or len(offset) != 2
        or not all(map(math.isfinite, offset))
    ):
        raise ValueError("expected two finite pupil offsets")


def _gate(prescription, n_min, mask_samples_per_lod):
    """Check conditions shared by all sources.

    Args:
        prescription: Frozen optics.
        n_min: Coarsest samples per pupil diameter.
        mask_samples_per_lod: Coarsest focal samples per lambda/D.

    Returns:
        The first failure and its deciding numbers, or None.
    """
    return (
        unsupported_path_gate(prescription)
        or terminal_support_gate(prescription)
        or resolution_gate(prescription, n_min, mask_samples_per_lod)
    )


def _reach(requirement, n_min):
    """Check the entire region or core against the coarsest pupil period.

    Args:
        requirement: One cap or floor.
        n_min: Coarsest samples per pupil diameter.

    Returns:
        A failure and its deciding numbers, or None.
    """
    if isinstance(requirement, LeakageCap):
        return region_reach_gate(requirement.region, n_min)
    return source_reach_gate(
        (requirement.separation_lod, 0.0), requirement.core_radius_lod, n_min
    )


def _probe_points(region, witness_lod):
    """Place probes on both boundaries and at the peak witness.

    Args:
        region: Rectangle, ring or core disc.
        witness_lod: Primary peak coordinates when measuring a maximum.

    Returns:
        Distinct sky positions in lambda/D.
    """
    left, right, bottom, top = region.bounding_box_lod()
    if isinstance(region, AnnulusRegion):
        x, y = region.center_x_lod, region.center_y_lod
        points = [(x, y)]
        for r in (region.inner_lod, region.outer_lod):
            points.extend(((x - r, y), (x + r, y), (x, y - r), (x, y + r)))
    else:
        xs = (left, (left + right) / 2, right)
        ys = (bottom, (bottom + top) / 2, top)
        points = [(x, y) for x in xs for y in ys]
    if witness_lod is not None:
        points.append(witness_lod)
    return tuple(dict.fromkeys(points))


def _checked_statistic(requirement, region, pair, pupil, normalization, policy):
    """Measure, probe the primary field and require overlapping orders.

    Args:
        requirement: Cap or floor being measured.
        region: Measurement domain, including the disc for a floor.
        pair: Primary and higher-order interpolants.
        pupil: Source replay before the camera.
        normalization: Divisor of the complex field.
        policy: Maximum search settings.

    Returns:
        Statistic and no failure, or no statistic and a failure.
    """
    if isinstance(requirement, ThroughputFloor):
        result = core_throughput(
            pair, requirement.separation_lod, requirement.core_radius_lod
        )
    elif requirement.statistic == "mean":
        result = region_mean(pair, region)
    else:
        result = region_maximum(
            pair, region, allowance=requirement.allowance, policy=policy
        )

    points = _probe_points(region, result.witness_lod)
    residual = probe_residual(pupil, pair[0], points, normalization)
    camera = dataclasses.replace(
        result.camera, probe_residual_field=residual, probe_points=points
    )
    budget = camera.pad_field / 10 + camera.remainder_field
    if not all(map(math.isfinite, (result.midpoint, result.width, residual, budget))):
        return None, ("nonfinite", {"midpoint": result.midpoint, "residual": residual})
    if residual > budget:
        return None, ("probe_exceeded", {"residual": residual, "budget": budget})
    first, second = result.interval, camera.second_interval
    if first.lower > second.upper or second.lower > first.upper:
        return None, (
            "orders_disagree",
            {
                "lower": first.lower,
                "upper": first.upper,
                "second_lower": second.lower,
                "second_upper": second.upper,
            },
        )
    return dataclasses.replace(result, camera=camera), None


def _replay(prescription, plan, source_lod):
    """Separate replay failures from malformed optics or sampling.

    Args:
        prescription: Frozen optics.
        plan: Requested sampling.
        source_lod: Source coordinates in lambda/D.

    Returns:
        Pupil and no failure, or no pupil and a failure.

    Raises:
        ValueError: Invalid prescription or plan.
    """
    try:
        return final_pupil(prescription, plan, source_lod=source_lod), None
    except ValueError as exc:
        if len(exc.args) == 2 and exc.args[0] in (
            "invalid_normalization",
            "terminal_support",
            "unsupported_vortex",
        ):
            return None, exc.args
        if str(exc) == "pupil field and axis must be finite":
            return None, ("nonfinite", {"n_pupil": plan.n_pupil})
        raise


def _measure(requirement, pupil, boxes, policy):
    """Share each leakage interpolation across statistics on the same box.

    Args:
        requirement: One measurable cap or floor.
        pupil: Replay of its source.
        boxes: Interpolants or order failures for this source.
        policy: Interpolation and maximum budgets.

    Returns:
        Statistic and no failure, or no statistic and a failure.

    Raises:
        ValueError: Invalid geometry or settings.
        RuntimeError: Unexpected camera failure.
    """
    if isinstance(requirement, LeakageCap):
        region = requirement.region
        normalization = math.sqrt(pupil.entrance_peak)
    else:
        region = AnnulusRegion(
            0.0, requirement.core_radius_lod, requirement.separation_lod
        )
        normalization = math.sqrt(pupil.entering_energy_diam2)
    box = region.bounding_box_lod()
    if (box[1] - box[0]) / 2 <= 0 or (box[3] - box[2]) / 2 <= 0:
        return None, ("collapsed_box", {"x_lod": box[0], "y_lod": box[2]})
    try:
        if box not in boxes:
            boxes[box] = build_interpolants(pupil, box, normalization, policy)
        if boxes[box] is None:
            return None, ("order_exhausted", {"max_order": policy.max_order})
        return _checked_statistic(
            requirement, region, boxes[box], pupil, normalization, policy
        )
    except RuntimeError as exc:
        message = str(exc)
        if message == f"interpolation order exhausted at {policy.max_order}":
            boxes[box] = None
            return None, ("order_exhausted", {"max_order": policy.max_order})
        if message == "retained degree schedule exhausted":
            return None, ("degree_exhausted", {"count": len(policy.retained_degrees)})
        if message == "padded length schedule exhausted without a valid bound":
            return None, ("padding_exhausted", {"count": len(policy.padded_lengths)})
        if message == "cannot represent a witness inside the annulus":
            return None, ("no_witness", {"outer_lod": region.outer_lod})
        raise
    except ValueError as exc:
        if str(exc) in (
            "field coefficients must be finite",
            "field bounds must be finite and nonnegative",
            "normalized pupil mass must be finite",
            "nonfinite field on the padded grid",
            "interval endpoints must be finite",
            "nonfinite probe residual",
            "quadrature needs finite vectors",
        ):
            return None, ("nonfinite", {"normalization": normalization})
        if str(exc) in (
            "area weights must be positive",
            "weights do not integrate the region area",
        ):
            return None, ("invalid_weights", {"area_lod2": region.area_lod2()})
        raise


def evaluate(prescription, problem, plan, *, policy=_DEFAULT_POLICY) -> Measurement:
    """Measure every requirement on a single plan without assigning a status.

    Args:
        prescription: Frozen optical drawings.
        problem: Named caps and floors.
        plan: Sampling of the pupil and masks.
        policy: Interpolation and maximum budgets.

    Returns:
        Per-requirement statistics or failures and the realized sampling.

    Raises:
        hwoutils.PrecisionError: Double precision is unavailable.
        ValueError: The prescription or sampling plan is malformed.
    """
    require_float64("design evaluation")
    _check_plan(plan)
    common = _gate(prescription, plan.n_pupil, plan.mask_samples_per_lod)
    star = None
    boxes = {}
    statistics, failures = [], []
    peak = energy_diam2 = None
    realized = ()
    for requirement in problem.requirements:
        failure = common or _reach(requirement, plan.n_pupil)
        statistic = None
        if failure is None:
            if isinstance(requirement, LeakageCap):
                if star is None:
                    star = _replay(prescription, plan, (0.0, 0.0))
                pupil, failure = star
                cache = boxes
            else:
                pupil, failure = _replay(
                    prescription, plan, (requirement.separation_lod, 0.0)
                )
                cache = {}
            if pupil is not None:
                peak = pupil.entrance_peak
                energy_diam2 = pupil.entering_energy_diam2
                realized = (("pupil", pupil.field.shape), ("masks", pupil.mask_shapes))
                statistic, failure = _measure(requirement, pupil, cache, policy)
        statistics.append((requirement.name, statistic))
        if failure is not None:
            failures.append((requirement.name, *failure))
    return Measurement(
        prescription_stamp=prescription.digest(),
        plan_stamp=stamp_tree(dataclasses.astuple(plan), label="plan"),
        camera_stamp=stamp_tree(dataclasses.astuple(policy), label="camera"),
        realized=realized,
        statistics=tuple(statistics),
        failures=tuple(failures),
        entrance_peak=peak,
        entering_energy_diam2=energy_diam2,
    )
