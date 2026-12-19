"""Enclose peak image intensity over a closed rectangle or annulus."""

import dataclasses
import math

import numpy as np
from hwoutils.precision import require_float64

from physicaloptix.design._failure import (
    DEGREE_EXHAUSTED,
    NO_WITNESS,
    NONFINITE,
    PADDING_EXHAUSTED,
    MeasurementError,
)
from physicaloptix.design.camera import (
    MAX_DEGREE,
    MAX_LENGTH,
    CameraRecord,
    ImageStatistic,
    box_geometry,
    evaluate_interpolant,
)
from physicaloptix.design.judgment import Interval
from physicaloptix.design.problem import AnnulusRegion

_STRIP_ROWS = 128


@dataclasses.dataclass(frozen=True)
class Peak:
    """Maximum and search diagnostics for one interpolation order.

    Attributes:
        interval: Bounds on peak intensity.
        witness_lod: Sky position attaining at least the lower bound.
        retained_degree: Harmonic cutoff, or None for a blocked pupil.
        dropped_field: Omitted coefficient mass, or None without a transform.
        padded_length: Samples per period, or None without a transform.
    """

    interval: Interval
    witness_lod: tuple[float, float]
    retained_degree: int | None = None
    dropped_field: float | None = None
    padded_length: int | None = None


def _retain(interpolant, region, degrees, target):
    """Recover the complex field spectrum and bound its discarded tail.

    Args:
        interpolant: Tensor polynomial of the normalized field.
        region: Sky region supplying two periodic chart coordinates.
        degrees: Candidate harmonic cutoffs.
        target: Desired absolute field error from truncation.

    Returns:
        Centered square of retained coefficients and omitted absolute sum.

    Raises:
        MeasurementError: No supported cutoff is available.
    """
    chart = region.maximum_chart(interpolant.order - 1)
    candidates = sorted({min(k, chart.degree) for k in degrees if 0 <= k <= MAX_DEGREE})
    if not candidates:
        raise MeasurementError(DEGREE_EXHAUSTED, {"count": len(degrees)})
    samples = evaluate_interpolant(interpolant, chart.x_lod, chart.y_lod)
    spectrum = np.fft.fftshift(np.fft.fft2(samples, norm="forward"))
    # The grid has an extra Nyquist bin on each axis. Even at full degree
    # its numerical residual belongs to the omitted sum. Summing the tail
    # directly avoids cancellation against the retained field.
    center = chart.degree + 1
    modes = np.abs(np.arange(-center, center))
    magnitudes = np.abs(spectrum)
    for degree in candidates:
        outside = modes > degree
        dropped = float(np.sum(magnitudes, where=outside[:, None] | outside))
        if dropped <= target:
            break
    window = slice(center - degree, center + degree + 1)
    return spectrum[window, window].copy(), dropped


def grid_maximum(coefficients, length):
    """Evaluate a centered Fourier series in strips, keeping one witness.

    Treating modes -k through k as 0 through 2k multiplies the series by
    exp(i k (t + phi)). Its magnitude is unchanged, so both inverse FFTs
    can pad on the right without moving negative frequencies.

    Args:
        coefficients: Retained complex amplitudes in increasing mode order.
        length: Samples per period along either parameter.

    Returns:
        Largest field magnitude, row and column on the padded grid.

    Raises:
        hwoutils.PrecisionError: The field requires double precision.
        MeasurementError: Nonfinite field magnitude.
    """
    require_float64("padded maximum", coefficients)
    if coefficients.size == 1:
        value = float(abs(coefficients[0, 0]))
        if not math.isfinite(value):
            raise MeasurementError(NONFINITE, {"padded_length": length})
        return value, 0, 0
    columns = np.fft.ifft(coefficients, n=length, axis=0, norm="forward")
    height = min(_STRIP_ROWS, max(1, length // 2))
    strip = np.empty((height, length), dtype=np.complex128)
    amplitudes = np.empty((height, length), dtype=np.float64)
    maximum = -1.0
    for start in range(0, length, height):
        rows = columns[start : start + height]
        values = strip[: len(rows)]
        np.fft.ifft(rows, n=length, axis=1, norm="forward", out=values)
        magnitude = np.abs(values, out=amplitudes[: len(rows)])
        index = magnitude.argmax()
        value = float(magnitude.flat[index])
        if not math.isfinite(value):
            raise MeasurementError(NONFINITE, {"padded_length": length})
        if value > maximum:
            maximum = value
            row, column = divmod(int(index), length)
            best_row = start + row
            best_column = column
    return maximum, best_row, best_column


def _witness_lod(region, row, column, length):
    """Map one padded index through the chart without building a sky grid.

    Args:
        region: Rectangle or annulus used to recover the spectrum.
        row: Vertical or radial phase index.
        column: Horizontal or azimuthal phase index.
        length: Samples per period.

    Returns:
        Horizontal and vertical sky coordinates in lambda/D.

    Raises:
        MeasurementError: Rounding cannot place the witness in a thin annulus.
    """
    fraction = (1 + math.cos(math.tau * row / length)) / 2
    phase_rad = math.tau * column / length
    if isinstance(region, AnnulusRegion):
        inner_lod, outer_lod = region.inner_lod, region.outer_lod
        cx_lod, cy_lod = region.center_x_lod, region.center_y_lod
        radius_lod = inner_lod + (outer_lod - inner_lod) * fraction
        cosine, sine = math.cos(phase_rad), math.sin(phase_rad)
        x_lod = cx_lod + radius_lod * cosine
        y_lod = cy_lod + radius_lod * sine
        distance_lod = math.hypot(x_lod - cx_lod, y_lod - cy_lod)
        if not inner_lod <= distance_lod <= outer_lod:
            # Translation can round a boundary point outside the ring.
            # Round toward its interior at the scale of the sky coordinates.
            scale_lod = max(abs(cx_lod), abs(cy_lod), outer_lod)
            step_lod = min(4 * math.ulp(scale_lod), (outer_lod - inner_lod) / 2)
            if distance_lod < inner_lod:
                radius_lod = inner_lod + step_lod
            else:
                radius_lod = outer_lod - step_lod
            x_lod = cx_lod + radius_lod * cosine
            y_lod = cy_lod + radius_lod * sine
            if not inner_lod <= math.hypot(x_lod - cx_lod, y_lod - cy_lod) <= outer_lod:
                raise MeasurementError(NO_WITNESS, {"outer_lod": outer_lod})
        return float(x_lod), float(y_lod)
    left, right, bottom, top = region.bounding_box_lod()
    horizontal = (1 + math.cos(phase_rad)) / 2
    x_lod = right if column == 0 else left + (right - left) * horizontal
    y_lod = top if row == 0 else bottom + (top - bottom) * fraction
    return float(x_lod), float(y_lod)


def enclose_peak(
    interpolant, region, *, allowance, policy, retained_degree=None, padded_length=None
) -> Peak:
    """Search one order until the intensity interval meets the width budget.

    Args:
        interpolant: Complex field polynomial with its own error estimates.
        region: Closed search region inside the interpolation box.
        allowance: Positive intensity uncertainty budget.
        policy: Harmonic and padding schedules and width divisor.
        retained_degree: Optional single cutoff in place of the schedule.
        padded_length: Optional single length in place of the schedule.

    Returns:
        First sufficiently narrow enclosure, or the last valid one.

    Raises:
        ValueError: Invalid geometry, field or interval.
        MeasurementError: No supported cutoff, valid padded grid or in-region witness.
    """
    box_lod = region.bounding_box_lod()
    center_lod, _ = box_geometry(box_lod)
    left, right, bottom, top = interpolant.box_lod
    if not (
        left <= box_lod[0]
        and right >= box_lod[1]
        and bottom <= box_lod[2]
        and top >= box_lod[3]
    ):
        raise ValueError("region extends outside the interpolation box")
    if interpolant.l1_mass == 0:
        if isinstance(region, AnnulusRegion):
            center_lod = (region.center_x_lod, region.center_y_lod)
        return Peak(Interval(0.0, 0.0), center_lod)

    degrees = policy.retained_degrees if retained_degree is None else (retained_degree,)
    lengths = policy.padded_lengths if padded_length is None else (padded_length,)
    coefficients, dropped = _retain(
        interpolant, region, degrees, interpolant.pad_field / 10
    )
    degree = coefficients.shape[0] // 2
    error = interpolant.remainder_field + interpolant.pad_field
    peak = None
    for length in lengths:
        if not 2 * degree < length <= MAX_LENGTH:
            continue
        # Linear interpolation costs (2 pi k / N)^2 / 8 per axis times
        # the unknown supremum. Move that term to the left before adding
        # the two uniform field errors.
        eta = (math.pi * degree / length) ** 2
        if eta >= 1:
            continue
        maximum, row, column = grid_maximum(coefficients, length)
        lower = max(0.0, maximum - dropped - error)
        upper = maximum / (1 - eta) + dropped + error
        interval = Interval(lower * lower, upper * upper)
        witness_lod = _witness_lod(region, row, column, length)
        peak = Peak(interval, witness_lod, degree, dropped, length)
        if interval.width <= allowance / policy.width_divisor:
            break
    if peak is None:
        raise MeasurementError(PADDING_EXHAUSTED, {"count": len(lengths)})
    return peak


def region_maximum(interpolants, region, *, allowance, policy) -> ImageStatistic:
    """Bound peak normalized intensity and locate a witness in lambda/D.

    The lower endpoint bounds the model intensity at the primary witness
    from below. The upper endpoint covers the whole closed region. The
    second order has its own search and is recorded for a later check.

    Args:
        interpolants: Primary and check fields from ``build_interpolants``.
        region: Rectangle or annulus covered by both interpolation boxes.
        allowance: Positive uncertainty budget in normalized intensity.
        policy: Camera policy controlling truncation and padded sampling.

    Returns:
        Primary interval, witness and diagnostics including the check interval.

    Raises:
        PrecisionError: Double precision is unavailable.
        ValueError: Invalid allowance, geometry, field or interval.
        MeasurementError: No valid enclosure or representable witness.
    """
    primary, check = interpolants
    require_float64("region maximum", primary.coefficients, check.coefficients)
    if not 0 < allowance < math.inf:
        raise ValueError("allowance must be finite and positive")
    peak = enclose_peak(primary, region, allowance=allowance, policy=policy)
    second = enclose_peak(check, region, allowance=allowance, policy=policy)
    camera = CameraRecord(
        order=primary.order,
        order_check=check.order,
        remainder_field=primary.remainder_field,
        pad_field=primary.pad_field,
        retained_degree=peak.retained_degree,
        dropped_field=peak.dropped_field,
        padded_length=peak.padded_length,
        probe_residual_field=None,
        probe_points=(),
        second_interval=second.interval,
        second_witness=second.witness_lod,
        width_target_missed=(
            max(peak.interval.width, second.interval.width)
            > allowance / policy.width_divisor
        ),
    )
    return ImageStatistic(peak.interval, peak.witness_lod, camera)
