"""Scalar refinement charges and outward comparisons for measurable requirements."""

import dataclasses
import math
from fractions import Fraction

from physicaloptix.design._failure import NONFINITE, MeasurementError
from physicaloptix.design.problem import check_allowance


@dataclasses.dataclass(frozen=True)
class Interval:
    """Closed interval of finite values, including a possible point.

    Attributes:
        lower: Least included value.
        upper: Greatest included value.
    """

    lower: float
    upper: float

    def __post_init__(self):
        """Check the endpoints.

        Raises:
            MeasurementError: An endpoint is nonfinite.
            ValueError: The interval is reversed.
        """
        if not math.isfinite(self.lower) or not math.isfinite(self.upper):
            raise MeasurementError(
                NONFINITE, {"lower": self.lower, "upper": self.upper}
            )
        if self.lower > self.upper:
            raise ValueError("lower endpoint exceeds upper endpoint")

    @property
    def midpoint(self) -> float:
        """Center of the interval.

        Returns:
            Average of the endpoints, avoiding overflow for large values.
        """
        total = self.lower + self.upper
        if math.isfinite(total):
            return total / 2
        return self.lower / 2 + self.upper / 2

    @property
    def width(self) -> float:
        """Length of the interval.

        Returns:
            Difference between the endpoints.
        """
        return self.upper - self.lower


@dataclasses.dataclass(frozen=True)
class AxisError:
    """Refinement charge for the last three levels of one sampling axis.

    Attributes:
        axis: Name of the refined parameter.
        signed_changes: Successive midpoint changes, coarse to fine.
        widths: Three plan widths in the same order.
        branch: Contracting, slow or not_contracting.
        tail: Estimated remaining change for point readings.
        error: Tail plus the contribution of the first two widths.
    """

    axis: str
    signed_changes: tuple[float, float]
    widths: tuple[float, float, float]
    branch: str
    tail: float
    error: float


def refinement_error(values, widths, *, axis, persistence=8) -> AxisError:
    """Estimate the distance from the finest reading to the continuum.

    If the absolute error halves at each step, half the first change
    bounds the remaining error. Slower contraction adds an empirical
    geometric tail capped at a fixed number of last changes.

    Args:
        values: Midpoints of at least three levels, coarse to fine.
        widths: Nonnegative interval widths in matching order.
        axis: Name of the sampling parameter.
        persistence: Positive horizon in last changes.

    Returns:
        The charge and diagnostics for the last three levels.

    Raises:
        ValueError: Missing levels, mismatched lengths or invalid inputs.
    """
    if len(values) < 3 or len(widths) != len(values):
        raise ValueError("need at least three values and matching widths")
    if not all(math.isfinite(value) for value in values):
        raise ValueError("midpoints must be finite")
    if not all(math.isfinite(w) and w >= 0 for w in widths):
        raise ValueError("widths must be finite and nonnegative")
    if not math.isfinite(persistence) or persistence <= 0:
        raise ValueError("persistence must be finite and positive")

    first, middle, last = map(float, values[-3:])
    w1, w2, w3 = map(float, widths[-3:])
    changes = (middle - first, last - middle)
    previous, recent = map(abs, changes)
    if recent <= previous / 2:
        branch = "contracting"
        tail = previous / 2
    elif recent < previous:
        branch = "slow"
        tail = recent * min(persistence, recent / (previous - recent))
    else:
        branch = "not_contracting"
        tail = persistence * recent
    error = tail + (w1 + w2) / 4
    return AxisError(axis, changes, (w1, w2, w3), branch, tail, error)


def interaction_charge(base, first, second, corner, widths) -> float:
    """Charge the absolute mixed difference including endpoint uncertainty.

    Args:
        base: Fine midpoint.
        first: Midpoint with just the first axis coarsened.
        second: Midpoint with just the second axis coarsened.
        corner: Midpoint with both axes coarsened.
        widths: Four corresponding interval widths.

    Returns:
        The largest absolute mixed difference over the intervals.

    Raises:
        ValueError: The widths are invalid or inputs are nonfinite.
    """
    return _difference_charge((base, -first, -second, corner), widths)


def check_charge(base, check, widths) -> float:
    """Charge the displacement of the offset check separately.

    Args:
        base: Fine midpoint.
        check: Midpoint at the shifted sampling.
        widths: Both interval widths.

    Returns:
        Largest absolute difference over the intervals.

    Raises:
        ValueError: The widths are invalid or inputs are nonfinite.
    """
    return _difference_charge((check, -base), widths)


def _difference_charge(terms, widths):
    """Include both endpoints of each term in an absolute difference.

    Args:
        terms: Signed midpoints.
        widths: One width per midpoint.

    Returns:
        Absolute change plus the sum of the half widths.

    Raises:
        ValueError: Terms are nonfinite or widths invalid.
    """
    if not all(map(math.isfinite, terms)):
        raise ValueError("midpoints must be finite")
    if len(widths) != len(terms) or not all(
        math.isfinite(w) and w >= 0 for w in widths
    ):
        raise ValueError("expected one finite nonnegative width per term")
    exact = abs(sum(map(Fraction, terms))) + sum(map(Fraction, widths), Fraction()) / 2
    rounded = float(exact)
    return math.nextafter(rounded, math.inf) if rounded < exact else rounded


@dataclasses.dataclass(frozen=True)
class Judgment:
    """Decision for one measurable requirement.

    Attributes:
        status: ``pass``, ``fail`` or ``unresolved``.
        continuum: Base interval widened outward by the refinement charge.
        uncertainty: Charge plus the base width, rounded up.
        reason: Short explanation, naming the largest term when unresolved.
    """

    status: str
    continuum: Interval
    uncertainty: float
    reason: str


def _outward(value, direction):
    """Round a sum of exact binary fractions toward the requested infinity.

    Args:
        value: Exact endpoint or uncertainty.
        direction: Positive or negative infinity.

    Returns:
        Nearest enclosing float, preserving exact equality.
    """
    rounded = float(value)
    if (direction > 0 and rounded < value) or (direction < 0 and rounded > value):
        return math.nextafter(rounded, direction)
    return rounded


def judge(base, error, error_terms, *, bound, limit, allowance) -> Judgment:
    """Compare a widened interval to a cap or floor.

    Args:
        base: Interval at the finest sampling.
        error: Total refinement charge.
        error_terms: Pairs of name and charge for explaining an unresolved case.
        bound: "cap" or "floor".
        limit: Positive requirement threshold.
        allowance: Largest uncertainty permitting a pass.

    Returns:
        Decision, outward-rounded continuum interval, uncertainty and reason.

    Raises:
        ValueError: Invalid bound, requirement or charge.
    """
    check_allowance(limit, allowance)
    if bound not in ("cap", "floor"):
        raise ValueError("bound must be 'cap' or 'floor'")
    if not math.isfinite(error) or error < 0:
        raise ValueError("error must be finite and nonnegative")
    if not all(math.isfinite(term) and term >= 0 for _, term in error_terms):
        raise ValueError("error terms must be finite and nonnegative")

    # Form the width before rounding so that a lost low bit cannot buy a pass.
    lo, hi, charge = (Fraction(float(x)) for x in (base.lower, base.upper, error))
    lower = max(0.0, _outward(lo - charge, -math.inf))
    upper = _outward(hi + charge, math.inf)
    continuum = Interval(lower, upper)
    uncertainty = _outward(hi - lo + charge, math.inf)
    met = upper <= limit if bound == "cap" else lower >= limit
    violated = lower > limit if bound == "cap" else upper < limit
    if violated:
        status, reason = "fail", f"entire interval violates the {bound}"
    elif met and uncertainty <= allowance:
        status, reason = "pass", f"{bound} met within allowance"
    else:
        status = "unresolved"
        terms = (*error_terms, ("base width", base.width))
        largest = max(terms, key=lambda pair: pair[1])[0]
        cause = "uncertainty exceeds allowance" if met else "interval touches limit"
        reason = f"{cause}, largest term is {largest}"
    return Judgment(status, continuum, uncertainty, reason)
