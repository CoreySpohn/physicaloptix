"""Complex image interpolation of a sampled pupil on a closed sky box."""

import dataclasses
import math

import numpy as np
from hwoutils import PrecisionError
from hwoutils.precision import require_float64
from numpy.polynomial.chebyshev import chebvander
from scipy.fft import dctn

from physicaloptix.design.judgment import Interval
from physicaloptix.design.problem import RectangleRegion, _readonly_array
from physicaloptix.transforms import cmft_fwd

_FIELD_PAD = 1e-10  # tol: algorithm, empirical floor for normalized field arithmetic
_BATCH_SIZE = 4096  # Limit the size of the two Chebyshev basis matrices.


@dataclasses.dataclass(frozen=True)
class FinalPupil:
    """Square complex raster immediately before image formation.

    Attributes:
        field: Complex amplitudes indexed by row then column.
        axis_diam: Common kernel axis in pupil diameters, including guards.
        pitch_diam: Pixel pitch in pupil diameters.
        support_radius_diam: Largest absolute coordinate on nonzero support.
        entrance_peak: Peak intensity of the entrance aperture alone.
        entering_energy_diam2: Incident power through the entrance opening.
        mask_shapes: Names and actual raster shapes of sampled focal masks.
    """

    field: np.ndarray
    axis_diam: np.ndarray
    pitch_diam: float
    support_radius_diam: float
    entrance_peak: float
    entering_energy_diam2: float
    mask_shapes: tuple[tuple[str, tuple[int, int]], ...] = ()

    def __post_init__(self):
        """Validate the raster before taking an immutable host copy.

        Raises:
            PrecisionError: Double precision is unavailable or the raster is narrow.
            ValueError: Invalid geometry, field or entrance normalization.
        """
        require_float64("final pupil", self.field, self.axis_diam)
        field = np.asarray(self.field)
        axis = np.asarray(self.axis_diam)
        if field.dtype not in (np.float64, np.complex128) or axis.dtype != np.float64:
            raise PrecisionError("final pupil requires float64 or complex128 data")
        if axis.ndim != 1 or not axis.size or field.shape != (axis.size, axis.size):
            raise ValueError("expected a square field matching the pupil axis")
        if axis.size == 1 and axis[0] != 0:
            raise ValueError("a single pupil sample must be centered")
        if not np.all(np.isfinite(field)) or not np.all(np.isfinite(axis)):
            raise ValueError("pupil field and axis must be finite")
        if not 0 < self.pitch_diam < math.inf:
            raise ValueError("pitch must be finite and positive")
        if not 0 <= self.support_radius_diam < math.inf:
            raise ValueError("support radius must be finite and nonnegative")
        occupied = np.any(field, axis=0) | np.any(field, axis=1)
        if np.any(abs(axis[occupied]) > self.support_radius_diam):
            raise ValueError("support radius excludes nonzero samples")
        if not 0 < self.entrance_peak < math.inf or not (
            0 < self.entering_energy_diam2 < math.inf
        ):
            raise ValueError("entrance peak and energy must be finite and positive")
        object.__setattr__(self, "field", _readonly_array(field, np.complex128))
        object.__setattr__(self, "axis_diam", _readonly_array(axis, np.float64))


@dataclasses.dataclass(frozen=True)
class CameraPolicy:
    """Numerical budgets and schedules for a normalized image field.

    Attributes:
        field_pad: Absolute field pad at unit mass.
        order_offset: Additional nodes per axis for the independent order check.
        max_order: Largest primary order to try.
        remainder_divisor: Divide the scaled pad by this to set the target.
        retained_degrees: Candidate retained harmonic degrees for a maximum.
        padded_lengths: Candidate transform lengths for a maximum.
        width_divisor: Divide the allowance by this to set the width target.
    """

    field_pad: float = _FIELD_PAD
    order_offset: int = 7
    max_order: int = 400
    remainder_divisor: float = 10.0
    retained_degrees: tuple[int, ...] = (32, 48, 64, 96, 128)
    padded_lengths: tuple[int, ...] = (2048, 4096, 8192)
    width_divisor: float = 16.0

    def __post_init__(self):
        """Check the order search and freeze the schedules.

        Raises:
            ValueError: Invalid pad, divisor, cap or offset.
        """
        for value in (self.field_pad, self.remainder_divisor, self.width_divisor):
            if not 0 < value < math.inf:
                raise ValueError("field pad and divisors must be finite and positive")
        for count in (self.order_offset, self.max_order):
            if not isinstance(count, int) or count < 1:
                raise ValueError("order offset and cap must be positive integers")
        object.__setattr__(self, "retained_degrees", tuple(self.retained_degrees))
        object.__setattr__(self, "padded_lengths", tuple(self.padded_lengths))


@dataclasses.dataclass(frozen=True)
class ImageInterpolant:
    """Tensor Chebyshev representation of a normalized complex field.

    Attributes:
        coefficients: Complex coefficients indexed by x degree then y degree.
        box_lod: Minimum and maximum x then minimum and maximum y in lambda/D.
        order: Nodes per coordinate, one more than the polynomial degree.
        remainder_field: Uniform interpolation remainder in exact arithmetic.
        pad_field: Empirical field arithmetic allowance.
        l1_mass: Sum of absolute normalized pupil contributions.
    """

    coefficients: np.ndarray
    box_lod: tuple[float, float, float, float]
    order: int
    remainder_field: float
    pad_field: float
    l1_mass: float

    def __post_init__(self):
        """Copy coefficients and check the dimensions and bounds.

        Raises:
            ValueError: Invalid box, coefficients or error estimates.
        """
        box = RectangleRegion(*self.box_lod)
        coefficients = _readonly_array(self.coefficients, np.complex128)
        if self.order < 1 or coefficients.shape != (self.order, self.order):
            raise ValueError("coefficient shape must match the order")
        if not np.all(np.isfinite(coefficients)):
            raise ValueError("field coefficients must be finite")
        for value in (self.remainder_field, self.pad_field, self.l1_mass):
            if not 0 <= value < math.inf:
                raise ValueError("field bounds must be finite and nonnegative")
        object.__setattr__(self, "box_lod", box.bounding_box_lod())
        object.__setattr__(self, "coefficients", coefficients)


@dataclasses.dataclass(frozen=True)
class CameraRecord:
    """Numerical evidence for one image statistic.

    Attributes:
        order: Primary interpolation order.
        order_check: Second interpolation order.
        remainder_field: Primary field remainder.
        pad_field: Scaled arithmetic pad.
        retained_degree: Harmonic cutoff for a maximum, otherwise None.
        dropped_field: Omitted field amplitude bound, if applicable.
        padded_length: Transform length for a maximum, if applicable.
        probe_residual_field: Largest absolute complex probe discrepancy, or
            None until the caller holding the raster has probed.
        probe_points: Probe positions in lambda/D, empty until probed.
        second_interval: Interval obtained with the check order.
        second_witness: Check-order witness position, if applicable.
        width_target_missed: Either peak search ended above the width target.
    """

    order: int
    order_check: int
    remainder_field: float
    pad_field: float
    retained_degree: int | None
    dropped_field: float | None
    padded_length: int | None
    probe_residual_field: float | None
    probe_points: tuple[tuple[float, float], ...]
    second_interval: Interval
    second_witness: tuple[float, float] | None
    width_target_missed: bool = False

    def __post_init__(self):
        """Preserve probe and witness coordinates independently of the caller."""
        object.__setattr__(self, "probe_points", tuple(map(tuple, self.probe_points)))
        if self.second_witness is not None:
            object.__setattr__(self, "second_witness", tuple(self.second_witness))


@dataclasses.dataclass(frozen=True)
class ImageStatistic:
    """One primary interval and its camera diagnostics.

    Attributes:
        interval: Enclosure at the primary order.
        midpoint: Center of that interval.
        width: Length of that interval.
        witness_lod: Witness sky position for a maximum, otherwise None.
        camera: Interpolation and measurement diagnostics.
    """

    interval: Interval
    midpoint: float
    width: float
    witness_lod: tuple[float, float] | None
    camera: CameraRecord

    def __post_init__(self):
        """Retain an immutable witness position."""
        if self.witness_lod is not None:
            object.__setattr__(self, "witness_lod", tuple(self.witness_lod))


def _remainder_field(order, support_radius_diam, half_widths_lod, l1_mass):
    """Bound the tensor interpolation remainder along the cheaper axis order.

    The scalar bound is twice the mass times (pi X H)^m / m!. Of the
    two axis remainders, the smaller pays the factor 2m - 1 for applying
    the other interpolation operator. Combine them before exponentiation.

    Args:
        order: Number of Chebyshev roots per coordinate.
        support_radius_diam: Maximum absolute pupil coordinate.
        half_widths_lod: Positive box half widths.
        l1_mass: Sum of absolute normalized pupil contributions.

    Returns:
        Uniform field error bound, or infinity if too large to represent.
    """
    if support_radius_diam == 0 or l1_mass == 0:
        return 0.0
    small, large = sorted(half_widths_lod)
    log_scale = math.log(math.pi) + math.log(support_radius_diam) + math.log(large)
    log_large = (
        math.log(2) + math.log(l1_mass) + order * log_scale - math.lgamma(order + 1)
    )
    ratio = math.exp(order * (math.log(small) - math.log(large)))
    try:
        return math.exp(log_large + math.log1p((2 * order - 1) * ratio))
    except OverflowError:
        return math.inf


def _box_geometry(box_lod):
    """Extract centers and half widths of a positive-area box.

    Args:
        box_lod: Minimum and maximum x, then minimum and maximum y.

    Returns:
        Two pairs, centers then half widths, in x, y order.

    Raises:
        ValueError: Nonfinite or collapsed box.
    """
    if len(box_lod) != 4:
        raise ValueError("expected four box bounds")
    left, right, bottom, top = RectangleRegion(*box_lod).bounding_box_lod()
    half = ((right - left) / 2, (top - bottom) / 2)
    if not all(0 < h < math.inf for h in half):
        raise ValueError("box half widths must be finite and positive")
    return (left + half[0], bottom + half[1]), half


def _coefficients(pupil, centers_lod, half_widths_lod, normalization, order):
    """Sample the camera and transform Chebyshev root values to coefficients.

    Args:
        pupil: Final raster with its kernel coordinates.
        centers_lod: Horizontal and vertical box centers.
        half_widths_lod: Horizontal and vertical half widths.
        normalization: Positive field divisor.
        order: Number of roots per axis.

    Returns:
        Chebyshev coefficients in x, y order.
    """
    roots = np.cos((np.arange(order) + 0.5) * math.pi / order)
    x_lod = centers_lod[0] + half_widths_lod[0] * roots
    y_lod = centers_lod[1] + half_widths_lod[1] * roots
    samples = cmft_fwd(pupil.field, pupil.axis_diam, y_lod, x_lod)
    # The forward-normalized DCT gives averages. Each nonconstant mode
    # has mean square 1/2, and the camera returns rows (y) first.
    coefficients = dctn(np.asarray(samples).T / normalization, type=2, norm="forward")
    coefficients[1:, :] *= 2
    coefficients[:, 1:] *= 2
    return coefficients


def build_interpolants(
    pupil, box_lod, normalization, policy
) -> tuple[ImageInterpolant, ImageInterpolant]:
    """Build the first admissible field polynomial and its higher-order check.

    Args:
        pupil: Final pupil on the camera's kernel axis.
        box_lod: Minimum and maximum x, then minimum and maximum y.
        normalization: Positive divisor of the complex field.
        policy: Field pad and order search parameters.

    Returns:
        Primary and check interpolants, each with its own remainder.

    Raises:
        PrecisionError: The pupil requires double precision.
        ValueError: Invalid geometry, normalization or nonfinite field.
        RuntimeError: No primary order meets the target within the cap.
    """
    require_float64("camera interpolation", pupil.field)
    if not 0 < normalization < math.inf:
        raise ValueError("field normalization must be finite and positive")
    centers, half = _box_geometry(box_lod)
    radius = float(pupil.support_radius_diam)
    absolute_sum = float(np.abs(pupil.field).sum())
    mass = absolute_sum * pupil.pitch_diam**2 / normalization
    if not math.isfinite(mass):
        raise ValueError("normalized pupil mass must be finite")
    if mass == 0 and absolute_sum > 0:
        raise ValueError("normalized pupil mass underflowed")
    pad = policy.field_pad * max(1, mass)
    if mass == 0:
        # A completely blocked path has no arithmetic or interpolation error.
        order, pad, remainder = 1, 0.0, 0.0
    else:
        threshold = 1 + math.pi * radius * max(half)
        start = math.floor(min(threshold, policy.max_order)) + 1
        for order in range(start, policy.max_order + 1):
            remainder = _remainder_field(order, radius, half, mass)
            if remainder <= pad / policy.remainder_divisor:
                break
        else:
            raise RuntimeError(f"interpolation order exhausted at {policy.max_order}")

    pair = []
    check = order + policy.order_offset
    for count, bound in (
        (order, remainder),
        (check, _remainder_field(check, radius, half, mass)),
    ):
        if mass == 0 or pupil.field.size == 1:
            coefficients = np.zeros((count, count), dtype=np.complex128)
            if mass:
                coefficients[0, 0] = (
                    pupil.field[0, 0] * pupil.pitch_diam**2 / normalization
                )
        else:
            coefficients = _coefficients(pupil, centers, half, normalization, count)
        pair.append(ImageInterpolant(coefficients, box_lod, count, bound, pad, mass))
    return pair[0], pair[1]


def evaluate_interpolant(interpolant, x_lod, y_lod):
    """Evaluate the normalized complex polynomial at paired sky coordinates.

    Args:
        interpolant: Field polynomial in its enclosing box.
        x_lod: Scalar or array of horizontal positions in lambda/D.
        y_lod: Vertical positions broadcastable with x_lod.

    Returns:
        Complex values of the broadcast shape. The remainder applies only
        inside the box.
    """
    centers, half = _box_geometry(interpolant.box_lod)
    x, y = np.broadcast_arrays(
        np.asarray(x_lod, dtype=np.float64), np.asarray(y_lod, dtype=np.float64)
    )
    result = np.empty(x.size, dtype=np.complex128)
    degree = interpolant.order - 1
    for start in range(0, x.size, _BATCH_SIZE):
        batch = slice(start, start + _BATCH_SIZE)
        tx = chebvander((x.flat[batch] - centers[0]) / half[0], degree)
        ty = chebvander((y.flat[batch] - centers[1]) / half[1], degree)
        result[batch] = np.einsum("ij,ij->i", tx @ interpolant.coefficients, ty)
    return result.reshape(x.shape)


def probe_residual(pupil, interpolant, points_lod, normalization) -> float:
    """Compare a field polynomial with independent point sums.

    Reconstruct the centered kernel coordinates from integer indices and
    pitch, including any guard pixels. A drawing offset has already changed
    the raster values. Accumulate real and imaginary parts independently.

    Args:
        pupil: Final raster and pixel pitch.
        interpolant: Polynomial to check.
        points_lod: Nonempty sequence of (x, y) sky positions.
        normalization: Positive field divisor.

    Returns:
        Maximum absolute complex residual over the supplied points.

    Raises:
        PrecisionError: The pupil requires double precision.
        ValueError: Invalid normalization, points or nonfinite residual.
    """
    require_float64("camera probes", pupil.field)
    if not 0 < normalization < math.inf:
        raise ValueError("field normalization must be finite and positive")
    points = np.asarray(points_lod, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not points.size:
        raise ValueError("expected at least one (x, y) probe")
    if not np.all(np.isfinite(points)):
        raise ValueError("probe positions must be finite")
    n = pupil.field.shape[0]
    axis = (np.arange(n) - (n - 1) / 2) * pupil.pitch_diam
    values = evaluate_interpolant(interpolant, *points.T)
    worst = 0.0
    for (x, y), value in zip(points, values, strict=True):
        phase = -math.tau * (x * axis + y * axis[:, None])
        terms = pupil.field * np.exp(1j * phase)
        total = complex(math.fsum(terms.real.flat), math.fsum(terms.imag.flat))
        direct = total * pupil.pitch_diam**2 / normalization
        residual = float(abs(direct - value))
        if not math.isfinite(residual):
            raise ValueError("nonfinite probe residual")
        worst = max(worst, residual)
    return worst
