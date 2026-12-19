"""Exact scalar controls for refinement charges and requirement decisions."""

import math

import ineedvalidation as vv
import numpy as np
import pytest

from physicaloptix.design._failure import MeasurementError
from physicaloptix.design.judgment import (
    Interval,
    check_charge,
    interaction_charge,
    judge,
    refinement_error,
)

ZERO_WIDTHS = (0, 0, 0)


@vv.case("design-status-rule", "code-verification", basis="exact-algebra")
def test_interval_endpoints():
    """Fails if a reversed or nonfinite interval can be used as evidence."""
    with pytest.raises(ValueError, match="lower"):
        Interval(1, 0)
    for ends in ((math.nan, 1), (0, math.inf), (-math.inf, 1)):
        with pytest.raises(MeasurementError) as invalid:
            Interval(*ends)
        assert invalid.value.token == "nonfinite"
    point = Interval(1e308, 1e308)
    assert point.midpoint == 1e308
    assert point.width == 0
    assert Interval(-1, 2).midpoint == 0.5


@vv.case("design-status-rule", "code-verification", basis="exact-algebra")
def test_refinement_inputs():
    """Fails if discarded levels escape validation or persistence can vanish."""
    for values, widths in (
        ((1, 2), (0, 0)),
        ((1, 2, 3), (0, 0)),
        ((math.inf, 1, 2, 3), (0, 0, 0, 0)),
        ((1, 2, 3), (0, -1, 0)),
        ((1, 2, 3), (math.nan, 0, 0)),
    ):
        with pytest.raises(ValueError):
            refinement_error(values, widths, axis="pupil")
    for horizon in (0, -1, math.nan, math.inf):
        with pytest.raises(ValueError):
            refinement_error(
                ZERO_WIDTHS, ZERO_WIDTHS, axis="pupil", persistence=horizon
            )


@vv.case("design-status-rule", "code-verification", basis="exact-algebra")
def test_power_laws_and_interval_widths():
    """Fails if the newest gap is used alone or the base width is charged twice.

    First-order errors at two doublings give the exact remaining error.
    A tripling then doubling gives twice the remaining error (one rounding
    operation allowed for the first subtraction). Quadratic decay gives six.
    """
    first = refinement_error((3, 2, 1.5), ZERO_WIDTHS, axis="pupil")
    assert first.branch == "contracting"
    assert first.error == first.tail == 0.5
    uneven = refinement_error((1, 1 / 3, 1 / 6), ZERO_WIDTHS, axis="pupil")
    np.testing.assert_array_max_ulp(uneven.error, 1 / 3, maxulp=1)
    assert uneven.error > 1 / 6
    second = refinement_error((17, 5, 2), ZERO_WIDTHS, axis="mask")
    assert second.error == 6
    wide = refinement_error((99, 17, 5, 6), (8, 1, 2, 4), axis="mask")
    assert wide.axis == "mask"
    assert wide.signed_changes == (-12, 1)
    assert wide.widths == (1, 2, 4)
    assert wide.tail == 6
    assert wide.error == 6.75


@vv.case("design-status-rule", "code-verification", basis="exact-algebra")
def test_persistence_transitions():
    """Fails if a branch jumps at a tie or the slow tail evades its cap.

    Use adjacent floats at both branch joins. The steepest uncapped slope
    at the first join is about three, so four ULPs cover the one-step change.
    """
    for recent, branch, tail in (
        (1, "contracting", 1),
        (1.5, "slow", 4.5),
        (1.875, "slow", 15),
        (2, "not_contracting", 16),
        (3, "not_contracting", 24),
    ):
        result = refinement_error((2, 0, recent), ZERO_WIDTHS, axis="pupil")
        assert result.branch == branch
        assert result.error == tail
    for join, expected in ((1.0, 1.0), (2.0, 16.0)):
        for toward in (0.0, math.inf):
            adjacent = math.nextafter(join, toward)
            near = refinement_error((2, 0, adjacent), ZERO_WIDTHS, axis="pupil")
            np.testing.assert_array_max_ulp(near.tail, expected, maxulp=4)
    flat = refinement_error((7, 7, 7), ZERO_WIDTHS, axis="pupil")
    assert (flat.branch, flat.error) == ("contracting", 0)
    jump = refinement_error((7, 7, 8), ZERO_WIDTHS, axis="pupil", persistence=3)
    assert (jump.branch, jump.error) == ("not_contracting", 3)


@vv.case("design-status-rule", "code-verification", basis="floating-point")
def test_slow_reversing_and_flat_sequences():
    """Fails if reversals cancel or a flat last step erases the earlier jump.

    Allow 32 ULPs for cancellation in differences of decimal midpoints
    and the ratio of successive gaps.
    """
    for values, branch, tail in (
        ((5e-11, 6e-11, 6.7e-11), "slow", 49e-11 / 30),
        ((0.11, 0.085, 0.091), "contracting", 0.0125),
        ((0.01, 0.02, 0.02), "contracting", 0.005),
        ((0.01, 0.95, 0.94), "contracting", 0.47),
    ):
        result = refinement_error(values, ZERO_WIDTHS, axis="pupil")
        assert result.branch == branch
        np.testing.assert_array_max_ulp(result.tail, tail, maxulp=32)
    flat = _decision(Interval(0.02, 0.02), 0.005, limit=0.1, allowance=0.01)
    assert flat.status == "pass"


@vv.case("design-status-rule", "code-verification", basis="floating-point")
def test_jump_in_either_gap_prevents_a_pass():
    """Fails if a sharp return below the cap masks a large interior excursion.

    The decimal jump and its half allow one ULP for subtraction.
    """
    low, high, last = 7.6e-11, 2.4e-8, 8e-11
    np.testing.assert_array_max_ulp(high - low, 2.3924e-8, maxulp=1)
    earlier = refinement_error((low, high, high), ZERO_WIDTHS, axis="pupil")
    np.testing.assert_array_max_ulp(earlier.tail, 1.1962e-8, maxulp=1)
    later = refinement_error((low, low, high), ZERO_WIDTHS, axis="pupil")
    assert later.tail >= 2.392e-8
    reversal = refinement_error((low, high, last), ZERO_WIDTHS, axis="pupil")
    assert reversal.tail >= 1.196e-8
    verdict = _decision(
        Interval(last, last), reversal.error, limit=1e-10, allowance=1e-11
    )
    assert verdict.status == "unresolved"
    assert verdict.continuum.lower == 0


@vv.case("design-status-rule", "code-verification", basis="exact-algebra")
def test_mixed_differences_and_check():
    """Fails if additive changes interact or an offset is absorbed by an axis.

    Cross terms scaled by two doublings, two squared doublings and a
    tripling with a doubling yield multipliers one, nine and two.
    """
    widths = (0, 0, 0, 0)
    assert interaction_charge(1, 3, 5, 7, widths) == 0
    assert interaction_charge(1, 2, 2, 4, widths) == 1
    assert interaction_charge(1, 4, 4, 16, widths) == 9
    assert interaction_charge(1, 3, 2, 6, widths) == 2
    assert interaction_charge(1, 2, 2, 4, (1, 2, 4, 8)) == 8.5
    offset = check_charge(1, 1.25, (0.125, 0.375))
    assert offset == 0.5
    base = Interval(1.5, 1.5)
    assert _decision(base, 0.25).status == "fail"
    widened = judge(
        base,
        0.25 + offset,
        (("pupil", 0.25), ("offset", offset)),
        bound="cap",
        limit=1,
        allowance=0.1,
    )
    assert widened.status == "unresolved"
    assert "offset" in widened.reason
    assert widened.continuum == Interval(0.75, 2.25)


def _decision(base, error, *, bound="cap", limit=1.0, allowance=1 / 16):
    """Judge a single-axis reading.

    Args:
        base: Finest interval.
        error: Pupil charge.
        bound: Cap or floor.
        limit: Threshold.
        allowance: Budget.

    Returns:
        The scalar judgment.

    Raises:
        ValueError: Invalid requirement or charge.
    """
    return judge(
        base, error, (("pupil", error),), bound=bound, limit=limit, allowance=allowance
    )


@vv.case("design-status-rule", "code-verification", basis="exact-algebra")
def test_cap_and_floor_boundaries():
    """Fails if a strict violation needs a budget or exact equality cannot pass.

    All inputs are in units of 1/32. Reflect each cap about one for a floor.
    """
    for lo, hi, error, expected in (
        (30, 31, 1, "pass"),
        (32, 32, 0, "pass"),
        (33, 34, 1, "unresolved"),
        (36, 40, 3, "fail"),
        (31, 33, 0, "unresolved"),
        (20, 23, 0, "unresolved"),
    ):
        for bound, a, b in (("cap", lo, hi), ("floor", 64 - hi, 64 - lo)):
            decision = _decision(Interval(a / 32, b / 32), error / 32, bound=bound)
            assert decision.status == expected
            assert decision.uncertainty == (hi - lo + error) / 32
            assert decision.continuum == Interval((a - error) / 32, (b + error) / 32)
            if hi - lo > error and expected == "unresolved":
                assert "base width" in decision.reason


@vv.case("design-status-rule", "code-verification", basis="exact-algebra")
def test_outward_arithmetic():
    """Fails if a sub-ULP excess rounds into equality at a limit or allowance."""
    for bound in ("cap", "floor"):
        decision = _decision(Interval(1, 1), 2**-54, bound=bound)
        assert decision.status == "unresolved"
        assert decision.continuum.upper == math.nextafter(1, math.inf)
        assert decision.continuum.lower == math.nextafter(1, 0)
    budget = _decision(Interval(0, 1 / 16), 2**-58)
    assert budget.uncertainty == math.nextafter(1 / 16, math.inf)
    assert budget.status == "unresolved"
    assert _decision(Interval(0, 0), 0, limit=0.7, allowance=0.1 * 0.7).status == "pass"
    for allowance in (0, -1, 0.07, math.nan, math.inf):
        with pytest.raises(ValueError, match="allowance"):
            _decision(Interval(0, 0), 0, limit=0.7, allowance=allowance)
