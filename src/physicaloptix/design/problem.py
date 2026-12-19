"""What a design must achieve: regions, requirements and the problem.

Regions are functions of sky angle in lambda/D. They live here provisionally;
a shared region type belongs with the grid library.
"""

import dataclasses
import math

import numpy as np
from hwoutils.provenance import stamp_tree
from scipy.special import roots_legendre

from physicaloptix.design._failure import INVALID_WEIGHTS, NONFINITE, MeasurementError

# Largest allowance, as a fraction of the limit, a requirement may declare.
MAX_ALLOWANCE_FRACTION = 0.1

_AREA_RTOL = 1e-12  # tol: algorithm, relative error allowed in total sky area


def readonly_array(values, dtype):
    """Take a private host copy of numerical data.

    Args:
        values: Array-like input.
        dtype: Host precision.

    Returns:
        A read-only array.
    """
    array = np.array(values, dtype=dtype, copy=True)
    array.setflags(write=False)
    return array


@dataclasses.dataclass(frozen=True, eq=False)
class QuadratureRule:
    """Paired sky positions and plain area weights, all one-dimensional.

    Attributes:
        x_lod: Horizontal positions in lambda/D.
        y_lod: Vertical positions in lambda/D.
        weights_lod2: Positive areas in squared lambda/D.
    """

    x_lod: np.ndarray
    y_lod: np.ndarray
    weights_lod2: np.ndarray

    def __post_init__(self):
        """Freeze coordinates and positive area weights.

        Raises:
            ValueError: Invalid vector shape or number of weights.
            MeasurementError: Nonfinite data or nonpositive area weights.
        """
        for name in ("x_lod", "y_lod", "weights_lod2"):
            array = readonly_array(getattr(self, name), np.float64)
            if array.ndim != 1:
                raise ValueError("quadrature needs vectors")
            if not np.all(np.isfinite(array)):
                raise MeasurementError(NONFINITE, {"size": array.size})
            object.__setattr__(self, name, array)
        if not (self.x_lod.shape == self.y_lod.shape == self.weights_lod2.shape):
            raise ValueError("one area weight required per point")
        if not self.weights_lod2.size or np.any(self.weights_lod2 <= 0):
            raise MeasurementError(
                INVALID_WEIGHTS,
                {
                    "count": self.weights_lod2.size,
                    "positive": int(np.sum(self.weights_lod2 > 0)),
                },
            )


@dataclasses.dataclass(frozen=True, eq=False)
class MaximumChart:
    """Sky positions on two uniform full periods starting at phase zero.

    Each parameter has trigonometric degree at most ``degree``. Rows
    advance the first parameter, columns the second. Neither endpoint
    at a full turn is repeated.

    Attributes:
        x_lod: Grid of horizontal positions in lambda/D.
        y_lod: Grid of vertical positions in lambda/D.
        degree: Maximum field harmonic in each parameter.
    """

    x_lod: np.ndarray
    y_lod: np.ndarray
    degree: int

    def __post_init__(self):
        """Store independent immutable grids.

        Raises:
            ValueError: Invalid degree or shape.
            MeasurementError: Nonfinite coordinates.
        """
        size = 2 * (_check_degree(self.degree) + 1)
        for name in ("x_lod", "y_lod"):
            grid = readonly_array(getattr(self, name), np.float64)
            if grid.shape != (size, size):
                raise ValueError("invalid chart grid")
            if not np.all(np.isfinite(grid)):
                raise MeasurementError(NONFINITE, {"degree": self.degree})
            object.__setattr__(self, name, grid)


def _check_degree(degree):
    """Check a polynomial order before generating nodes.

    Args:
        degree: Degree per coordinate.

    Returns:
        A nonnegative integer.

    Raises:
        ValueError: Invalid degree.
    """
    if not isinstance(degree, int | np.integer) or degree < 0:
        raise ValueError("degree must be a nonnegative integer")
    return int(degree)


def _gauss_lod(order, low_lod, high_lod):
    """Map a Gauss-Legendre rule to a sky interval.

    Args:
        order: Number of nodes.
        low_lod: Left endpoint.
        high_lod: Right endpoint.

    Returns:
        Nodes and length weights in lambda/D.
    """
    nodes, weights = roots_legendre(order)
    half_lod = (high_lod - low_lod) / 2
    return low_lod + half_lod * (nodes + 1), half_lod * weights


def _area_rule(x_lod, y_lod, weights_lod2, area_lod2):
    """Flatten a product rule and check its integral of unity.

    Args:
        x_lod: Grid of horizontal positions.
        y_lod: Grid of vertical positions.
        weights_lod2: Product weights in squared lambda/D.
        area_lod2: Geometric area.

    Returns:
        The paired nodes and area weights.

    Raises:
        MeasurementError: Invalid rule or incorrect total area.
    """
    rule = QuadratureRule(x_lod.ravel(), y_lod.ravel(), weights_lod2.ravel())
    total = math.fsum(rule.weights_lod2)
    if not math.isclose(total, area_lod2, rel_tol=_AREA_RTOL, abs_tol=0):
        raise MeasurementError(
            INVALID_WEIGHTS, {"area_lod2": area_lod2, "total_lod2": total}
        )
    return rule


@dataclasses.dataclass(frozen=True)
class RectangleRegion:
    """Closed, axis-aligned sky rectangle in lambda/D.

    Attributes:
        x_min_lod: Left edge.
        x_max_lod: Right edge.
        y_min_lod: Lower edge.
        y_max_lod: Upper edge.
    """

    x_min_lod: float
    x_max_lod: float
    y_min_lod: float
    y_max_lod: float

    def __post_init__(self):
        """Check both coordinate ranges.

        Raises:
            ValueError: Nonfinite, collapsed or reversed bounds.
        """
        if not all(map(math.isfinite, self.bounding_box_lod())) or not (
            self.x_min_lod < self.x_max_lod and self.y_min_lod < self.y_max_lod
        ):
            raise ValueError("rectangle bounds must be finite and strictly ordered")

    def contains(self, x_lod, y_lod):
        """Test membership including the edges.

        Args:
            x_lod: Host x positions in lambda/D.
            y_lod: Host y positions in lambda/D.

        Returns:
            Boolean host array.
        """
        return (
            (self.x_min_lod <= x_lod)
            & (x_lod <= self.x_max_lod)
            & (self.y_min_lod <= y_lod)
            & (y_lod <= self.y_max_lod)
        )

    def bounding_box_lod(self) -> tuple[float, float, float, float]:
        """Enclosing rectangle in lambda/D.

        Returns:
            Minimum and maximum x, then minimum and maximum y.
        """
        return self.x_min_lod, self.x_max_lod, self.y_min_lod, self.y_max_lod

    def area_lod2(self) -> float:
        """Geometric area.

        Returns:
            Area in squared lambda/D.
        """
        return (self.x_max_lod - self.x_min_lod) * (self.y_max_lod - self.y_min_lod)

    def mean_rule(self, degree: int) -> QuadratureRule:
        """Integrate intensity of degree up to twice the field degree.

        Args:
            degree: Field polynomial degree per coordinate.

        Returns:
            Tensor Gauss rule with plain area weights.

        Raises:
            ValueError: Invalid degree or quadrature.
        """
        order = _check_degree(degree) + 1
        x, wx = _gauss_lod(order, self.x_min_lod, self.x_max_lod)
        y, wy = _gauss_lod(order, self.y_min_lod, self.y_max_lod)
        return _area_rule(*np.meshgrid(x, y), np.outer(wy, wx), self.area_lod2())

    def maximum_chart(self, degree: int) -> MaximumChart:
        """Map the row and column phases to y and x by cosines.

        Args:
            degree: Field polynomial degree per coordinate.

        Returns:
            Full-period samples for recovering the field spectrum.

        Raises:
            ValueError: Invalid degree or grid.
        """
        degree = _check_degree(degree)
        phase = np.linspace(0, math.tau, 2 * (degree + 1), endpoint=False)
        fraction = (1 + np.cos(phase)) / 2
        x = self.x_min_lod + (self.x_max_lod - self.x_min_lod) * fraction
        y = self.y_min_lod + (self.y_max_lod - self.y_min_lod) * fraction
        return MaximumChart(*np.meshgrid(x, y), degree)


@dataclasses.dataclass(frozen=True)
class AnnulusRegion:
    """Closed annulus in lambda/D, or a disc when the inner radius is zero.

    Attributes:
        inner_lod: Inner radius.
        outer_lod: Outer radius.
        center_x_lod: Horizontal displacement of the center.
        center_y_lod: Vertical displacement of the center.
    """

    inner_lod: float
    outer_lod: float
    center_x_lod: float = 0.0
    center_y_lod: float = 0.0

    def __post_init__(self):
        """Check the center and radii.

        Raises:
            ValueError: Nonfinite coordinates or invalid radii.
        """
        if not 0 <= self.inner_lod < self.outer_lod < math.inf:
            raise ValueError("radii must be finite with 0 <= inner < outer")
        if not math.isfinite(self.center_x_lod) or not math.isfinite(self.center_y_lod):
            raise ValueError("annulus center must be finite")

    def contains(self, x_lod, y_lod):
        """Test membership including both circles.

        Args:
            x_lod: Host x positions in lambda/D.
            y_lod: Host y positions in lambda/D.

        Returns:
            Boolean host array.
        """
        r = np.hypot(x_lod - self.center_x_lod, y_lod - self.center_y_lod)
        return (r >= self.inner_lod) & (r <= self.outer_lod)

    def bounding_box_lod(self) -> tuple[float, float, float, float]:
        """Enclosing square in lambda/D.

        Returns:
            Minimum and maximum x, then minimum and maximum y.
        """
        return (
            self.center_x_lod - self.outer_lod,
            self.center_x_lod + self.outer_lod,
            self.center_y_lod - self.outer_lod,
            self.center_y_lod + self.outer_lod,
        )

    def area_lod2(self) -> float:
        """Compute area without subtracting nearly equal squares.

        Returns:
            Area in squared lambda/D.
        """
        return (
            math.pi
            * (self.outer_lod - self.inner_lod)
            * (self.outer_lod + self.inner_lod)
        )

    def _polar_grid(self, radii_lod, angles_rad):
        """Translate a polar product grid to the region center.

        Args:
            radii_lod: Radius per row.
            angles_rad: Polar angle per column.

        Returns:
            Arrays of x and y sky positions.
        """
        return (
            self.center_x_lod + np.outer(radii_lod, np.cos(angles_rad)),
            self.center_y_lod + np.outer(radii_lod, np.sin(angles_rad)),
        )

    def mean_rule(self, degree: int) -> QuadratureRule:
        """Integrate intensity with Gauss radii and a full angular period.

        Args:
            degree: Field polynomial degree per Cartesian coordinate.

        Returns:
            Plain area weights including the radial Jacobian once.

        Raises:
            ValueError: Invalid degree or quadrature.
        """
        polar_degree = 2 * _check_degree(degree)
        radii, weights = _gauss_lod(polar_degree + 1, self.inner_lod, self.outer_lod)
        count = 2 * polar_degree + 1
        angles = np.linspace(0, math.tau, count, endpoint=False)
        area = np.outer(weights * radii, np.full(count, math.tau / count))
        return _area_rule(*self._polar_grid(radii, angles), area, self.area_lod2())

    def maximum_chart(self, degree: int) -> MaximumChart:
        """Use cosine radius along rows and polar angle along columns.

        Args:
            degree: Field polynomial degree per Cartesian coordinate.

        Returns:
            Full-period samples with twice the Cartesian degree per parameter.

        Raises:
            ValueError: Invalid degree or grid.
        """
        polar_degree = 2 * _check_degree(degree)
        phase = np.linspace(0, math.tau, 2 * (polar_degree + 1), endpoint=False)
        half_lod = (self.outer_lod - self.inner_lod) / 2
        radii = self.inner_lod + half_lod * (1 + np.cos(phase))
        return MaximumChart(*self._polar_grid(radii, phase), polar_degree)


def check_allowance(limit, allowance):
    """Check the numerical budget against a positive requirement.

    Args:
        limit: Cap or floor.
        allowance: Maximum uncertainty for a pass.

    Raises:
        ValueError: The limit or allowance is invalid.
    """
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError("limit must be finite and positive")
    if not 0 < allowance <= MAX_ALLOWANCE_FRACTION * limit:
        raise ValueError(
            f"allowance {allowance} must lie in (0, {MAX_ALLOWANCE_FRACTION} * limit]"
        )


@dataclasses.dataclass(frozen=True)
class LeakageCap:
    """An upper limit on on-axis starlight in a region.

    Intensity is normalized by the on-axis peak of the entrance aperture alone.

    Attributes:
        name: Requirement name, unique within a problem.
        statistic: ``"mean"`` or ``"max"``.
        region: Region of the sky.
        limit: Upper limit on the statistic.
        allowance: Largest numerical error under which the limit may be called
            met, in the same units, at most a tenth of the limit.
    """

    name: str
    statistic: str
    region: RectangleRegion | AnnulusRegion
    limit: float
    allowance: float

    def __post_init__(self):
        """Validate the statistic and allowance.

        Raises:
            ValueError: Unknown statistic, invalid limit or invalid allowance.
        """
        if self.statistic not in ("mean", "max"):
            raise ValueError(f"statistic must be 'mean' or 'max': {self.statistic!r}")
        check_allowance(self.limit, self.allowance)


@dataclasses.dataclass(frozen=True)
class ThroughputFloor:
    """A lower limit on core throughput of a point source on the +x axis.

    Attributes:
        name: Requirement name, unique within a problem.
        separation_lod: Source separation in lambda/D.
        minimum: Lower limit on the core throughput.
        allowance: Largest numerical error under which the limit may be called
            met, at most a tenth of the minimum.
        core_radius_lod: Radius of the core aperture in lambda/D.
    """

    name: str
    separation_lod: float
    minimum: float
    allowance: float
    core_radius_lod: float = 0.7

    def __post_init__(self):
        """Check the source, aperture and throughput budget.

        Raises:
            ValueError: Invalid geometry, minimum or allowance.
        """
        if not math.isfinite(self.separation_lod):
            raise ValueError("source separation must be finite")
        if not 0 < self.core_radius_lod < math.inf:
            raise ValueError("core radius must be finite and positive")
        if not 0 < self.minimum <= 1:
            raise ValueError("minimum must lie in (0, 1]")
        check_allowance(self.minimum, self.allowance)

    @property
    def limit(self):
        """The limit, under the name shared with caps.

        Returns:
            Minimum acceptable throughput.
        """
        return self.minimum


@dataclasses.dataclass(frozen=True)
class Problem:
    """Requirements on a design and the stage a solve may change.

    Attributes:
        requirements: Leakage caps and throughput floors.
        free_stage: Name of the prescription stage whose coefficients a solve
            sets, or None for a problem that is only measured.
    """

    requirements: tuple[LeakageCap | ThroughputFloor, ...]
    free_stage: str | None = None

    def __post_init__(self):
        """Check names and retain an immutable sequence.

        Raises:
            ValueError: Unsupported type, duplicate name or multiple free stages.
        """
        if self.free_stage is not None and not isinstance(self.free_stage, str):
            raise ValueError("free_stage must be a single stage name")
        object.__setattr__(self, "requirements", tuple(self.requirements))
        for requirement in self.requirements:
            if type(requirement) not in (LeakageCap, ThroughputFloor):
                raise ValueError("unsupported requirement type")
            if type(requirement) is LeakageCap and type(requirement.region) not in (
                RectangleRegion,
                AnnulusRegion,
            ):
                raise ValueError("unsupported region type")
        names = [r.name for r in self.requirements]
        if len(set(names)) != len(names):
            raise ValueError(f"requirement names must be unique: {names}")

    def stamp(self) -> str:
        """Identify requirements including the geometry of their regions.

        Returns:
            Typed tree stamp with named fields. An annulus and a rectangle
            can have the same four numbers in the same positional order.
        """
        return stamp_tree(dataclasses.asdict(self), label="problem")
