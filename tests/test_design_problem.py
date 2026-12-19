"""Polynomial and geometry controls for sky regions and requirements."""

import math

import ineedvalidation as vv
import numpy as np
import pytest
from hwoutils.testing import ulps
from numpy.polynomial.chebyshev import chebval2d
from numpy.polynomial.legendre import leggauss

from physicaloptix.design._failure import MeasurementError
from physicaloptix.design.problem import (
    AnnulusRegion,
    LeakageCap,
    MaximumChart,
    Problem,
    QuadratureRule,
    RectangleRegion,
    ThroughputFloor,
)

DEGREE = 5
RECTANGLE = RectangleRegion(-2, 1, 1, 3)
REGIONS = (
    (RECTANGLE, (-2, 1, 1, 3), 6.0),
    (AnnulusRegion(1, 2), (-2, 2, -2, 2), 3 * math.pi),
    (AnnulusRegion(0, 2), (-2, 2, -2, 2), 4 * math.pi),
    (AnnulusRegion(1, 2, 3, -1), (1, 5, -3, 1), 3 * math.pi),
)


def _polynomial(x_lod, y_lod, box_lod, coefficients):
    """Evaluate in coordinates scaled to the enclosing box.

    Args:
        x_lod: Horizontal positions.
        y_lod: Vertical positions.
        box_lod: Expected bounds in lambda/D.
        coefficients: Complex tensor coefficients, x index first.

    Returns:
        Complex field at the paired positions.
    """
    left, right, bottom, top = box_lod
    x = (2 * x_lod - right - left) / (right - left)
    y = (2 * y_lod - top - bottom) / (top - bottom)
    return chebval2d(x, y, coefficients)


def _reference_integral(region, box_lod, coefficients):
    """Integrate with doubled orders and a shifted angular origin.

    Args:
        region: Rectangle or circular region.
        box_lod: Expected bounding rectangle.
        coefficients: Complex tensor coefficients.

    Returns:
        Area integral of intensity using independent Legendre nodes.
    """
    if isinstance(region, RectangleRegion):
        nodes, weights = leggauss(2 * (DEGREE + 1))
        x, y = np.meshgrid(nodes, nodes)
        power = abs(chebval2d(x, y, coefficients)) ** 2
        return 1.5 * (weights @ power @ weights)

    nodes, weights = leggauss(2 * (2 * DEGREE + 1))
    half = (region.outer_lod - region.inner_lod) / 2
    radii = (region.outer_lod + region.inner_lod) / 2 + half * nodes
    count = 2 * (4 * DEGREE + 1)
    angles = math.tau * (np.arange(count) + 0.5) / count
    z = radii[:, None] * np.exp(1j * angles) + complex(
        region.center_x_lod, region.center_y_lod
    )
    power = abs(_polynomial(z.real, z.imag, box_lod, coefficients)) ** 2
    return math.tau * half * (weights @ (radii * power.mean(axis=1)))


@pytest.mark.float64_only(reason="double precision area and polynomial residuals")
@vv.case("design-requirement-controls", "code-verification", basis="floating-point")
def test_exact_intensity_integrals():
    """Fails if the radial Jacobian, angular order or area normalization is wrong.

    The area contract is relative 1e-12. Allow 128 rounding operations at
    integral scale for two tensor recurrences, node mapping and summation.
    """
    rng = np.random.default_rng(0)
    for region, box, area in REGIONS:
        assert region.bounding_box_lod() == box
        assert region.area_lod2() == area
        rule = region.mean_rule(DEGREE)
        if isinstance(region, RectangleRegion):
            assert rule.weights_lod2.size == 36
        else:
            assert rule.weights_lod2.size == 11 * 21
        assert np.all(rule.weights_lod2 > 0)
        assert rule.weights_lod2.sum() == pytest.approx(area, rel=1e-12, abs=0)
        assert np.all(region.contains(rule.x_lod, rule.y_lod))
        real, imag = rng.normal(size=(2, DEGREE + 1, DEGREE + 1))
        coefficients = real + 1j * imag
        field = _polynomial(rule.x_lod, rule.y_lod, box, coefficients)
        value = rule.weights_lod2 @ (abs(field) ** 2)
        reference = _reference_integral(region, box, coefficients)
        assert abs(value - reference) <= ulps(128, reference)


@pytest.mark.float64_only(reason="double precision Fourier and boundary residuals")
@vv.case("design-requirement-controls", "code-verification", basis="floating-point")
def test_closed_periodic_charts():
    """Fails if a chart misses a boundary, repeats an endpoint or aliases modes.

    Four rounding operations at outer radius cover sine, cosine, translation
    and hypot. Allow 64 at field peak for recurrence and Fourier summation.
    Oversampling exposes modes beyond the native grid's Nyquist frequency.
    """
    rng = np.random.default_rng(0)
    for region, box, _ in REGIONS:
        chart = region.maximum_chart(DEGREE)
        rectangular = isinstance(region, RectangleRegion)
        degree = DEGREE if rectangular else 2 * DEGREE
        assert chart.degree == degree
        size = 2 * (degree + 1)
        assert chart.x_lod.shape == (size, size)
        assert not np.array_equal(chart.x_lod[:, 0], chart.x_lod[:, -1])
        if rectangular:
            assert np.all(chart.x_lod[:, 0] == box[1])
            assert np.all(chart.x_lod[:, size // 2] == box[0])
            assert np.all(chart.y_lod[0] == box[3])
            assert np.all(chart.y_lod[size // 2] == box[2])
        else:
            radii = np.hypot(
                chart.x_lod - region.center_x_lod, chart.y_lod - region.center_y_lod
            )
            for row, radius in ((0, region.outer_lod), (size // 2, region.inner_lod)):
                error = np.max(abs(radii[row] - radius))
                assert error <= ulps(4, float(region.outer_lod))
            assert chart.x_lod[0, 0] == box[1]
            assert chart.x_lod[0, size // 2] == box[0]

        real, imag = rng.normal(size=(2, DEGREE + 1, DEGREE + 1))
        for grid in (chart, region.maximum_chart(2 * DEGREE + 1)):
            field = _polynomial(grid.x_lod, grid.y_lod, box, real + 1j * imag)
            spectrum = abs(np.fft.fft2(field, norm="forward"))
            modes = abs(np.fft.fftfreq(len(field), d=1 / len(field)))
            outside = modes > degree
            tolerance = ulps(64, np.max(abs(field)))
            assert spectrum[outside, :].max() <= tolerance
            assert spectrum[:, outside].max() <= tolerance
            assert spectrum[degree, :].max() > tolerance
            assert spectrum[:, degree].max() > tolerance


@vv.case("design-requirement-controls", "code-verification", basis="exact-algebra")
def test_thin_ring_and_disc_center():
    """Fails if thin-ring area loses bits or disc membership ignores its center.

    Use an exactly representable radial gap and a factored analytic area.
    """
    gap = 2**-27
    ring = AnnulusRegion(1, 1 + gap)
    assert ring.area_lod2() == math.pi * gap * (2 + gap)
    assert ring.mean_rule(0).weights_lod2.sum() == pytest.approx(
        ring.area_lod2(), rel=1e-12, abs=0
    )
    assert AnnulusRegion(0, 1, 4, -3).contains(4, -3)
    assert not AnnulusRegion(1, 2, 4, -3).contains(4, -3)


@vv.case("design-requirement-controls", "code-verification", basis="exact-algebra")
def test_rules_own_their_arrays():
    """Fails if a caller can mutate the position or area behind a frozen rule."""
    data = np.ones(4)
    rule = QuadratureRule(data, data, data)
    chart = MaximumChart(data.reshape(2, 2), data.reshape(2, 2), 0)
    data.fill(2)
    for array in (rule.x_lod, rule.y_lod, rule.weights_lod2, chart.x_lod, chart.y_lod):
        assert np.all(array == 1)
        assert not array.flags.writeable
    with pytest.raises(MeasurementError) as invalid:
        QuadratureRule([1], [2], [0])
    assert invalid.value.token == "invalid_weights"


@vv.case("design-requirement-controls", "code-verification", basis="exact-algebra")
def test_invalid_geometry():
    """Fails if a region can collapse, reverse or contain a nonfinite parameter."""
    for bounds in (
        (0, 0, 0, 1),
        (0, 1, 2, 1),
        (-math.inf, 1, 0, 1),
        (0, 1, 0, math.nan),
    ):
        with pytest.raises(ValueError):
            RectangleRegion(*bounds)
    for args in (
        (-1, 2),
        (1, 1),
        (2, 1),
        (0, math.inf),
        (0, 1, math.nan),
        (0, 1, 0, math.inf),
    ):
        with pytest.raises(ValueError):
            AnnulusRegion(*args)
    for region in (RECTANGLE, AnnulusRegion(0, 1)):
        with pytest.raises(ValueError):
            region.mean_rule(-1)
        with pytest.raises(ValueError):
            region.maximum_chart(1.5)


@vv.case("design-requirement-controls", "code-verification", basis="exact-algebra")
def test_requirement_contract():
    """Fails if a budget exceeds one tenth, a floor exceeds unity or names collide."""
    cap = LeakageCap("flux", "mean", RECTANGLE, 0.7, 0.1 * 0.7)
    floor = ThroughputFloor("flux", 2, 1, 0.1)
    with pytest.raises(ValueError, match="unique"):
        Problem((cap, floor))
    with pytest.raises(ValueError, match="free_stage"):
        Problem((cap,), ("a", "b"))
    with pytest.raises(ValueError, match="statistic"):
        LeakageCap("loss", "median", RECTANGLE, 1, 0.1)
    for value in (0, -1, math.inf, math.nan):
        with pytest.raises(ValueError):
            LeakageCap("loss", "max", RECTANGLE, value, 0.1)
        with pytest.raises(ValueError):
            ThroughputFloor("core", 2, value, 0.1)
        with pytest.raises(ValueError):
            ThroughputFloor("core", 2, 1, 0.1, core_radius_lod=value)
    with pytest.raises(ValueError):
        ThroughputFloor("core", 2, math.nextafter(1, 2), 0.1)
    with pytest.raises(ValueError):
        ThroughputFloor("core", math.inf, 1, 0.1)
    for budget in (0, -1, 0.07, math.nan, math.inf):
        with pytest.raises(ValueError, match="allowance"):
            LeakageCap("loss", "max", RECTANGLE, 0.7, budget)
        with pytest.raises(ValueError, match="allowance"):
            ThroughputFloor("core", 2, 0.7, budget)


@vv.case("design-requirement-controls", "code-verification", basis="mutation")
def test_problem_refuses_subclass_semantics():
    """Fails if an inherited type can redefine a requirement or its domain."""
    cap = LeakageCap("star", "mean", RECTANGLE, 0.1, 0.01)
    floor = ThroughputFloor("core", 2.0, 0.5, 0.05)
    for base in (cap, floor, RECTANGLE, AnnulusRegion(0.5, 1.0)):
        subclass = type("Variant", (type(base),), {})
        variant = subclass(**vars(base))
        if isinstance(base, RectangleRegion | AnnulusRegion):
            variant = LeakageCap("star", "mean", variant, 0.1, 0.01)
        with pytest.raises(ValueError, match="unsupported"):
            Problem((variant,))
