"""Area integrals of normalized image intensity and their field error bounds."""

import math

import numpy as np
from hwoutils.precision import require_float64

from physicaloptix.design.camera import (
    CameraRecord,
    ImageStatistic,
    evaluate_interpolant,
)
from physicaloptix.design.judgment import Interval
from physicaloptix.design.problem import AnnulusRegion


def _integral_interval(interpolant, region, *, mean) -> Interval:
    """Enclose the squared L2 norm using the uniform field error.

    Args:
        interpolant: Normalized complex field polynomial on a sky box.
        region: Rectangle, annulus or disc inside the box.
        mean: Divide the area measure by the region area.

    Returns:
        Bounds on the intensity integral in the chosen measure.

    Raises:
        ValueError: The region exceeds the box or the rule or bounds are invalid.
    """
    if interpolant.l1_mass == 0:
        return Interval(0.0, 0.0)

    left_lod, right_lod, bottom_lod, top_lod = interpolant.box_lod
    x_min_lod, x_max_lod, y_min_lod, y_max_lod = region.bounding_box_lod()
    if not (
        left_lod <= x_min_lod < x_max_lod <= right_lod
        and bottom_lod <= y_min_lod < y_max_lod <= top_lod
    ):
        raise ValueError("region extends outside the interpolation box")

    rule = region.mean_rule(interpolant.order - 1)
    field = evaluate_interpolant(interpolant, rule.x_lod, rule.y_lod)
    integral = float(rule.weights_lod2 @ np.abs(field) ** 2)
    area_lod2 = region.area_lod2()
    norm = math.sqrt(integral / area_lod2 if mean else integral)
    # Minkowski bounds the change in the norm before squaring.
    error = interpolant.remainder_field + interpolant.pad_field
    if not mean:
        error *= math.sqrt(area_lod2)
    return Interval(max(0.0, norm - error) ** 2, (norm + error) ** 2)


def _statistic(interpolants, region, *, mean) -> ImageStatistic:
    """Record the primary integral and an independent check at the second order.

    Args:
        interpolants: Primary and check polynomials from build_interpolants.
        region: Region covered by both interpolants.
        mean: Use unit mass for a mean or plain area for a core.

    Returns:
        Primary statistic with both orders recorded and probes pending.

    Raises:
        PrecisionError: Double precision is unavailable.
        ValueError: Either integral lacks a valid bound.
    """
    require_float64("image integration")
    primary, check = interpolants
    interval = _integral_interval(primary, region, mean=mean)
    camera = CameraRecord(
        order=primary.order,
        order_check=check.order,
        remainder_field=primary.remainder_field,
        pad_field=primary.pad_field,
        retained_degree=None,
        dropped_field=None,
        padded_length=None,
        probe_residual_field=None,
        probe_points=(),
        second_interval=_integral_interval(check, region, mean=mean),
        second_witness=None,
    )
    return ImageStatistic(interval, interval.midpoint, interval.width, None, camera)


def region_mean(interpolants, region) -> ImageStatistic:
    """Average normalized intensity over a sky region.

    Args:
        interpolants: Primary and check fields normalized by the square root
            of the entrance peak intensity.
        region: Rectangle or annulus covered by both fields.

    Returns:
        Mean intensity interval and camera diagnostics.

    Raises:
        PrecisionError: Double precision is unavailable.
        ValueError: The region exceeds either box or an integral is invalid.
    """
    return _statistic(interpolants, region, mean=True)


def core_throughput(interpolants, separation_lod, core_radius_lod) -> ImageStatistic:
    """Integrate normalized source intensity over its circular core.

    Args:
        interpolants: Primary and check fields of the tilted source normalized
            by the square root of the entering energy.
        separation_lod: Source position along the x axis in lambda/D.
        core_radius_lod: Positive photometric radius in lambda/D.

    Returns:
        Fraction of entering energy in the core and camera diagnostics.

    Raises:
        PrecisionError: Double precision is unavailable.
        ValueError: Invalid disc, insufficient box coverage or invalid integral.
    """
    disc = AnnulusRegion(0.0, core_radius_lod, center_x_lod=separation_lod)
    return _statistic(interpolants, disc, mean=False)
