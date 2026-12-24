"""Complex image interpolation of a sampled pupil on a closed sky box."""

import dataclasses
import math

import jax
import numpy as np
from hwoutils import PrecisionError
from hwoutils.precision import require_float64
from numpy.polynomial.chebyshev import chebvander
from scipy.fft import dctn

from physicaloptix.design._failure import NONFINITE, ORDER_EXHAUSTED, MeasurementError
from physicaloptix.design.judgment import Interval
from physicaloptix.design.problem import RectangleRegion, readonly_array
from physicaloptix.transforms import cmft_fwd

# Each order and raster shape needs a different transform. Compile the whole
# transform once per shape instead of dispatching every kernel operation.
camera_transform = jax.jit(cmft_fwd)

_FIELD_PAD = 1e-10  # tol: algorithm, empirical floor for normalized field arithmetic
MAX_DEGREE = 128
MAX_LENGTH = 8192
_BATCH_SIZE = 4096  # Limit the size of the two Chebyshev basis matrices.


@dataclasses.dataclass(frozen=True, eq=False)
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
            ValueError: Invalid geometry or entrance normalization.
            MeasurementError: The field or axis contains nonfinite samples.
        """
        require_float64("final pupil", self.field, self.axis_diam)
        field = np.asarray(self.field)
        axis = np.asarray(self.axis_diam)
        if field.dtype not in (np.float64, np.complex128) or axis.dtype != np.float64:
            raise PrecisionError("final pupil requires float64 or complex128 data")
        if axis.ndim != 1 or not axis.size or field.shape != (axis.size, axis.size):
            raise ValueError("expected a square field matching the pupil axis")
        if not np.all(np.isfinite(field)) or not np.all(np.isfinite(axis)):
            raise MeasurementError(NONFINITE, {"n_raster": axis.size})
        if axis.size == 1 and axis[0] != 0:
            raise ValueError("a single pupil sample must be centered")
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
        object.__setattr__(self, "field", readonly_array(field, np.complex128))
        object.__setattr__(self, "axis_diam", readonly_array(axis, np.float64))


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
    retained_degrees: tuple[int, ...] = (32, 48, 64, 96, MAX_DEGREE)
    padded_lengths: tuple[int, ...] = (2048, 4096, MAX_LENGTH)
    width_divisor: float = 16.0

    def __post_init__(self):
        """Check the order search and freeze the schedules.

        Raises:
            ValueError: Invalid pad, divisor, cap, offset or maximum schedule.
        """
        for value in (self.field_pad, self.remainder_divisor, self.width_divisor):
            if not 0 < value < math.inf:
                raise ValueError("field pad and divisors must be finite and positive")
        if type(self.order_offset) is not int or self.order_offset < 3:
            raise ValueError("order offset must be an integer of at least 3")
        if type(self.max_order) is not int or self.max_order < 1:
            raise ValueError("order cap must be a positive integer")
        for name, minimum, maximum in (
            ("retained_degrees", 0, MAX_DEGREE),
            ("padded_lengths", 1, MAX_LENGTH),
        ):
            schedule = tuple(getattr(self, name))
            if any(
                isinstance(k, bool)
                or not isinstance(k, int | np.integer)
                or not minimum <= k <= maximum
                for k in schedule
            ):
                raise ValueError(
                    f"{name} must contain integers in [{minimum}, {maximum}]"
                )
            object.__setattr__(self, name, tuple(map(int, schedule)))


DEFAULT_POLICY = CameraPolicy()


@dataclasses.dataclass(frozen=True, eq=False)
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
            ValueError: Invalid box, coefficient shape or negative bound.
            MeasurementError: Nonfinite coefficients or invalid error estimates.
        """
        box = RectangleRegion(*self.box_lod)
        coefficients = readonly_array(self.coefficients, np.complex128)
        if self.order < 1 or coefficients.shape != (self.order, self.order):
            raise ValueError("coefficient shape must match the order")
        if not np.all(np.isfinite(coefficients)):
            raise MeasurementError(NONFINITE, {"order": self.order})
        for value in (self.remainder_field, self.pad_field, self.l1_mass):
            if not math.isfinite(value):
                raise MeasurementError(NONFINITE, {"order": self.order, "bound": value})
            if value < 0:
                raise ValueError("field bounds must be nonnegative")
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
        witness_lod: Witness sky position for a maximum, otherwise None.
        camera: Interpolation and measurement diagnostics.
    """

    interval: Interval
    witness_lod: tuple[float, float] | None
    camera: CameraRecord

    def __post_init__(self):
        """Retain an immutable witness position."""
        if self.witness_lod is not None:
            object.__setattr__(self, "witness_lod", tuple(self.witness_lod))

    @property
    def midpoint(self) -> float:
        """Center of the primary interval.

        Returns:
            Midpoint used for refinement.
        """
        return self.interval.midpoint

    @property
    def width(self) -> float:
        """Length of the primary interval.

        Returns:
            Uncertainty from the two endpoints.
        """
        return self.interval.width


def remainder_field(order, support_radius_diam, half_widths_lod, l1_mass):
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


def box_geometry(box_lod):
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
    samples = camera_transform(pupil.field, pupil.axis_diam, y_lod, x_lod)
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
        ValueError: Invalid geometry, normalization or underflowed mass.
        MeasurementError: Nonfinite mass or exhausted order search.
    """
    require_float64("camera interpolation", pupil.field)
    if not 0 < normalization < math.inf:
        raise ValueError("field normalization must be finite and positive")
    centers, half = box_geometry(box_lod)
    radius = float(pupil.support_radius_diam)
    absolute_sum = float(np.abs(pupil.field).sum())
    mass = absolute_sum * pupil.pitch_diam**2 / normalization
    if not math.isfinite(mass):
        raise MeasurementError(NONFINITE, {"normalization": normalization})
    if mass == 0 and absolute_sum > 0:
        raise ValueError("normalized pupil mass underflowed")
    pad = policy.field_pad * max(1, mass)
    if mass == 0:
        # A completely blocked path has no arithmetic or interpolation error.
        order, pad, remainder = 1, 0.0, 0.0
    else:
        threshold = 1 + math.pi * radius * max(half)
        start = 1 if radius == 0 else math.floor(min(threshold, policy.max_order)) + 1
        for order in range(start, policy.max_order + 1):
            remainder = remainder_field(order, radius, half, mass)
            if remainder <= pad / policy.remainder_divisor:
                break
        else:
            raise MeasurementError(ORDER_EXHAUSTED, {"max_order": policy.max_order})

    pair = []
    check = order + policy.order_offset
    for count, bound in (
        (order, remainder),
        (check, remainder_field(check, radius, half, mass)),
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


def region_samples(interpolant, region, samples):
    """Evaluate the field on an area rule or a periodic maximum chart.

    Args:
        interpolant: Field polynomial in its enclosing box.
        region: Region that generated the samples.
        samples: Flat quadrature rule or two-dimensional chart.

    Returns:
        Complex field in the same layout as the sample coordinates.
    """
    x, y = samples.x_lod, samples.y_lod
    if not isinstance(region, RectangleRegion):
        return evaluate_interpolant(interpolant, x, y)

    # Both rectangle grids have x along columns. The area rule flattens
    # its order-by-order mesh to match the weights.
    width = interpolant.order if x.ndim == 1 else x.shape[1]
    (cx, cy), (hx, hy) = box_geometry(interpolant.box_lod)
    degree = interpolant.order - 1
    tx = chebvander((x.flat[:width] - cx) / hx, degree)
    ty = chebvander((y.flat[::width] - cy) / hy, degree)
    field = (tx @ interpolant.coefficients) @ ty.T
    return field.T.reshape(x.shape)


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
    centers, half = box_geometry(interpolant.box_lod)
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
        ValueError: Invalid normalization or points.
        MeasurementError: A probe residual is nonfinite.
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
            raise MeasurementError(NONFINITE, {"x_lod": x, "y_lod": y})
        worst = max(worst, residual)
    return worst
