"""Independent continuous peaks, pupil point sums and peak error controls."""

import dataclasses
import math
import tracemalloc

import ineedvalidation as vv
import numpy as np
import pytest
from hwoutils import PrecisionError
from hwoutils.testing import ulps
from numpy.polynomial.chebyshev import chebinterpolate
from scipy.optimize import minimize_scalar
from test_design_camera import synthetic_pupil

from physicaloptix.design._failure import MeasurementError
from physicaloptix.design.camera import (
    CameraPolicy,
    ImageInterpolant,
    build_interpolants,
)
from physicaloptix.design.judgment import Interval
from physicaloptix.design.maximum import enclose_peak, grid_maximum, region_maximum
from physicaloptix.design.problem import AnnulusRegion, RectangleRegion

POLICY = CameraPolicy()
SQUARE = RectangleRegion(-1.0, 1.0, -1.0, 1.0)


def _band_peak(region, field):
    """Maximize a slit intensity on axis, checking both endpoints explicitly.

    The unit-height vertical factor is largest at zero for both the integral
    and the discrete sum. Each band spans at most one interior peak.

    Args:
        region: Rectangle straddling the horizontal axis.
        field: Scalar on-axis amplitude as a function of x in lambda/D.

    Returns:
        Maximum intensity and its horizontal position.
    """
    edges = (region.x_min_lod, region.x_max_lod)
    optimum = minimize_scalar(
        lambda x: -(abs(field(x)) ** 2),
        bounds=edges,
        method="bounded",
        options={"xatol": 0.0},
    )
    assert optimum.success
    return max((abs(field(x)) ** 2, x) for x in (*edges, optimum.x))


def _continuous_pair(region, field, mass):
    """Interpolate a separable continuous slit field directly from its formula.

    Args:
        region: Rectangle centered vertically on the optical axis.
        field: Horizontal field factor as a function of x in lambda/D.
        mass: Integral of the absolute pupil transmission.

    Returns:
        Two Chebyshev tensors with a unit-square support remainder.
    """
    left, right, _, height = region.bounding_box_lod()
    half_width = (right - left) / 2
    pair = []
    for order in (17, 24):
        horizontal = chebinterpolate(
            lambda t: field(left + half_width * (1 + t)), order - 1
        )
        vertical = chebinterpolate(lambda t: np.sinc(height * t), order - 1)
        # Each axis has support radius 1/2. Bound both remainders using
        # the larger half width and include the interpolation norm 2m - 1.
        scale = math.pi * max(half_width, height) / 2
        remainder = 4 * order * mass * scale**order / math.factorial(order)
        pair.append(
            ImageInterpolant(
                np.outer(horizontal, vertical),
                region.bounding_box_lod(),
                order,
                remainder,
                POLICY.field_pad,
                mass,
            )
        )
    return tuple(pair)


def _check_peak(result, reference):
    """Check both orders independently against the same known peak.

    Args:
        result: Image statistic returned by the maximum search.
        reference: Supremum of the field intensity on the closed region.
    """
    for interval in (result.interval, result.camera.second_interval):
        assert interval.lower <= reference <= interval.upper


@pytest.mark.float64_only(reason="continuous and sampled double precision peaks")
@vv.case("airy-fraunhofer", "code-verification", basis="exact-algebra")
@pytest.mark.parametrize(
    "region,cap,allowance",
    [
        (RectangleRegion(1.36, 1.52, -0.14, 0.14), 0.0468, 0.0045),
        (RectangleRegion(1.97, 2.8, -0.15, 0.15), 0.0002, 0.00002),
    ],
)
def test_square_band(region, cap, allowance):
    """Fails if a band is clipped or the finite square uses the continuum peak.

    At y = 0 the discrete amplitude is the normalized Dirichlet kernel.
    Its modulus and first two derivatives are bounded by 1, pi and pi^2,
    so the intensity curvature is at most 4 pi^2. The nearest horizontal
    sample misses a stationary peak by at most half a phase step times
    the half width. Allow two field error budgets from model to lower end.

    Args:
        region: Band enclosing a sidelobe.
        cap: Intensity threshold exceeded by that lobe.
        allowance: Declared intensity budget.
    """
    n = 128
    pupil = synthetic_pupil(np.ones((n, n), dtype=np.complex128), 1 / n)
    pair = build_interpolants(pupil, region.bounding_box_lod(), 1, POLICY)
    result = region_maximum(pair, region, allowance=allowance, policy=POLICY)
    model, _ = _band_peak(region, lambda x: np.sinc(x) / np.sinc(x / n))
    _check_peak(result, model)
    assert result.interval.lower > cap
    assert result.width <= allowance / POLICY.width_divisor
    camera = result.camera
    assert camera.retained_degree == pair[0].order - 1 < 32
    half_width_lod = (region.x_max_lod - region.x_min_lod) / 2
    distance = half_width_lod * math.pi / camera.padded_length
    error = camera.remainder_field + camera.pad_field + camera.dropped_field
    loss = 2 * math.pi**2 * distance**2 + 4 * math.sqrt(model) * error
    assert model - result.interval.lower <= loss

    continuum, _ = _band_peak(region, np.sinc)
    analytic = _continuous_pair(region, np.sinc, 1.0)
    continuous = region_maximum(
        analytic,
        region,
        allowance=allowance,
        policy=CameraPolicy(padded_lengths=(2048,)),
    )
    _check_peak(continuous, continuum)
    assert continuous.interval.lower > cap
    assert continuum < result.interval.lower
    if region.x_max_lod > 2.5:
        assert cap < np.sinc(2.5) ** 2 < continuum


@pytest.mark.float64_only(reason="deep slit minima and normalized field pad")
@vv.case("airy-fraunhofer", "code-verification", basis="exact-algebra")
@pytest.mark.parametrize(
    "edges_lod,width_diam,centers_diam,amplitude",
    [
        ((6.125, 6.35), 0.15777881109699934, (0.0,), 0.004435453785600126),
        ((8.0, 8.25), 1 / 64, (-3.5 / 8.125, 3.5 / 8.125), 0.0003428473502921277),
    ],
)
def test_slit_peaks(edges_lod, width_diam, centers_diam, amplitude):
    """Fails if the search misses a slit peak at a boundary or between nodes.

    Compare the slit integral and the independently maximized finite sum
    on their own fields. The cap is 1e-10 and the allowance is one tenth
    of it. At short padding the lower bound must resolve the violation.
    With adaptive padding the primary width must also meet the target.

    Args:
        edges_lod: Horizontal band edges.
        width_diam: Width of each transmitting slit.
        centers_diam: Slit positions across the pupil.
        amplitude: Uniform transmission inside the slits.
    """
    region = RectangleRegion(*edges_lod, -0.125, 0.125)
    short = CameraPolicy(padded_lengths=(128,))
    mass = amplitude * width_diam * len(centers_diam)

    def field(x_lod):
        """Evaluate the real field of a centered slit or a symmetric pair.

        Args:
            x_lod: Horizontal position on the image axis.

        Returns:
            Normalized field at zero vertical angle.
        """
        return (
            mass
            * np.sinc(width_diam * x_lod)
            * np.cos(math.tau * centers_diam[0] * x_lod)
        )

    analytic = _continuous_pair(region, field, mass)
    result = region_maximum(analytic, region, allowance=1e-11, policy=short)
    peak, location_lod = _band_peak(region, field)
    _check_peak(result, peak)
    assert result.interval.lower > 1e-10
    refined = region_maximum(analytic, region, allowance=1e-11, policy=POLICY)
    _check_peak(refined, peak)
    assert refined.width <= 1e-11 / POLICY.width_divisor
    if len(centers_diam) == 1:
        assert result.witness_lod[0] == location_lod == edges_lod[0]
        assert field(6.25) ** 2 < 1e-10
    else:
        assert max(field(x) ** 2 for x in edges_lod) < 1e-10
        assert 1e-10 < field(8.125) ** 2 < peak
        assert field(refined.witness_lod[0]) ** 2 > field(8.125) ** 2

    n = 128
    edges = np.linspace(-0.5, 0.5, n + 1)
    row = np.zeros(n)
    for center in centers_diam:
        left = np.maximum(edges[:-1], center - width_diam / 2)
        right = np.minimum(edges[1:], center + width_diam / 2)
        row += amplitude * n * np.maximum(0, right - left)
    pupil = synthetic_pupil(np.tile(row, (n, 1)), 1 / n)
    pair = build_interpolants(pupil, region.bounding_box_lod(), 1, POLICY)
    raster = region_maximum(pair, region, allowance=1e-11, policy=POLICY)
    axis = (edges[1:] + edges[:-1]) / 2
    model, _ = _band_peak(region, lambda x: row @ np.exp(-2j * math.pi * x * axis) / n)
    _check_peak(raster, model)
    assert raster.interval.lower > 1e-10
    assert raster.width <= 1e-11 / POLICY.width_divisor


def _direct_intensity(field, x_lod, y_lod):
    """Sum pupil pixels at paired sky positions with unit entrance peak.

    Args:
        field: Square complex raster covering one pupil diameter.
        x_lod: Horizontal coordinates.
        y_lod: Corresponding vertical coordinates.

    Returns:
        Model intensities from a separate finite sum.
    """
    n = field.shape[0]
    axis_diam = (np.arange(n) + 0.5) / n - 0.5
    phase = x_lod[:, None, None] * axis_diam + y_lod[:, None, None] * axis_diam[:, None]
    values = np.mean(field * np.exp(-2j * math.pi * phase), axis=(1, 2))
    return abs(values) ** 2


@pytest.mark.float64_only(reason="point sums and field residuals in complex128")
@vv.case("airy-fraunhofer", "code-verification", basis="exact-algebra")
@pytest.mark.parametrize("n", [16, 31, 48])
def test_random_regions(n):
    """Fails if a complex field peak or either witness escapes its enclosure.

    Use 256 random sky samples and both witnesses per region. Limit the
    radial reach to less than four lambda/D, valid even at 16 samples.

    Args:
        n: Small, odd or large raster size.
    """
    rng = np.random.default_rng(0)
    real, imag = rng.normal(size=(2, n, n))
    field = real + 1j * imag
    pupil = synthetic_pupil(field, 1 / n)
    policy = CameraPolicy(padded_lengths=(512,))
    cx, cy = rng.uniform(-1, 1, size=2)
    hx, hy = rng.uniform(0.4, 1.5, size=2)
    rectangle = RectangleRegion(cx - hx, cx + hx, cy - hy, cy + hy)
    inner = 0.0 if n == 31 else rng.uniform(0.1, 1.0)
    outer = rng.uniform(1.25, 2.25)
    ring = AnnulusRegion(inner, outer, cx, cy)
    radii = rng.uniform(inner, outer, size=256)
    radii[:2] = inner, outer
    angles = rng.uniform(0, math.tau, size=256)
    for region, x, y in (
        (
            rectangle,
            cx + hx * rng.uniform(-1, 1, 256),
            cy + hy * rng.uniform(-1, 1, 256),
        ),
        (ring, cx + radii * np.cos(angles), cy + radii * np.sin(angles)),
    ):
        pair = build_interpolants(pupil, region.bounding_box_lod(), 1, policy)
        result = region_maximum(pair, region, allowance=0.01, policy=policy)
        witnesses = (result.witness_lod, result.camera.second_witness)
        wx, wy = np.asarray(witnesses).T
        if region is rectangle:
            assert np.all((cx - hx <= wx) & (wx <= cx + hx))
            assert np.all((cy - hy <= wy) & (wy <= cy + hy))
        else:
            distance = np.hypot(wx - cx, wy - cy)
            assert np.all((inner <= distance) & (distance <= outer))
        values = _direct_intensity(field, np.r_[wx, x], np.r_[wy, y])
        for i, interval in enumerate((result.interval, result.camera.second_interval)):
            assert np.all(values <= interval.upper)
            assert values[i] >= interval.lower


@pytest.mark.float64_only(reason="double precision boundary witnesses")
@vv.case("airy-fraunhofer", "code-verification", basis="floating-point")
def test_closed_boundaries():
    """Fails if an edge, a corner or either bounding circle is omitted.

    The triangle inequality is saturated at the origin of the open square.
    Allow four roundings at unit box scale for the cardinal angle mapping.
    """
    pupil = synthetic_pupil(np.ones((16, 16)), 1 / 16)
    policy = CameraPolicy(padded_lengths=(256,))
    for region in (
        RectangleRegion(0, 1, -0.5, 0.5),
        RectangleRegion(-1, 0, 0, 1),
        AnnulusRegion(0.25, 0.5, 0, -0.25),
        AnnulusRegion(0.25, 0.5, -0.5, 0),
    ):
        pair = build_interpolants(pupil, region.bounding_box_lod(), 1, policy)
        result = region_maximum(pair, region, allowance=0.1, policy=policy)
        _check_peak(result, 1.0)
        for witness in (result.witness_lod, result.camera.second_witness):
            assert math.hypot(*witness) <= ulps(4, 1.0)


def _polynomial(degree, terms):
    """Make a sparse complex field on the Chebyshev square.

    Args:
        degree: Highest representable degree along either axis.
        terms: Mapping from (x degree, y degree) to field amplitude.

    Returns:
        Field polynomial with no interpolation error.
    """
    coefficients = np.zeros((degree + 1, degree + 1), dtype=np.complex128)
    for index, value in terms.items():
        coefficients[index] = value
    return ImageInterpolant(
        coefficients,
        SQUARE.bounding_box_lod(),
        degree + 1,
        0.0,
        POLICY.field_pad,
        float(np.sum(abs(coefficients))),
    )


@pytest.mark.float64_only(reason="rounding of a translated inner circle")
@vv.case("airy-fraunhofer", "code-verification", basis="exact-algebra")
def test_translated_inner_witness():
    """Fails if adding the center rounds the witness into the hole.

    The field 1 - (x - 0.45)^2 - y^2 peaks on the inner circle at
    (0.4, 0). Subtracting 0.5 from the rounded coordinate loses a bit.
    On a one-ULP ring translated by 16, neither radial endpoint is
    representable along the positive x axis.
    """
    ring = AnnulusRegion(0.1, 0.5, 0.5, 0.0)
    terms = {(0, 0): -(0.45**2), (1, 0): 0.9, (2, 0): -0.5, (0, 2): -0.5}
    field = _polynomial(2, terms)
    peak = enclose_peak(field, ring, allowance=0.1, policy=POLICY, padded_length=256)
    x, y = peak.witness_lod
    assert 0.1 <= math.hypot(x - 0.5, y) <= 0.5
    witness = (1 - (x - 0.45) ** 2 - y**2) ** 2
    assert peak.interval.lower <= witness <= (1 - 0.05**2) ** 2 <= peak.interval.upper

    thin = AnnulusRegion(math.nextafter(0.1, 0), 0.1, 16.0)
    constant = dataclasses.replace(
        _polynomial(0, {(0, 0): 1}), box_lod=thin.bounding_box_lod()
    )
    with pytest.raises(MeasurementError) as missing:
        region_maximum((constant, constant), thin, allowance=0.1, policy=POLICY)
    assert missing.value.token == "no_witness"
    assert missing.value.detail == {"outer_lod": 0.1}


@pytest.mark.float64_only(reason="field errors at a peak between grid samples")
@vv.case("airy-fraunhofer", "code-verification", basis="mutation")
def test_between_samples():
    """Fails if the grid maximum is used as a continuous upper bound.

    Write u = T2(x), v = T2(y). The field uv - (u + v)/16 reaches 9/8
    at the origin. On 18 phases each mode ranges from -cos(pi/9) to 1.
    The bilinear extrema are at the corners of that range. Even replacing
    1/(1-eta) by its linear term 1+eta must exclude the true peak.
    """
    field = _polynomial(2, {(2, 2): 1, (2, 0): -1 / 16, (0, 2): -1 / 16})
    peak = enclose_peak(field, SQUARE, allowance=0.1, policy=POLICY, padded_length=18)
    x, y = peak.witness_lod
    u, v = 2 * x**2 - 1, 2 * y**2 - 1
    witness = (u * v - (u + v) / 16) ** 2
    reference = (9 / 8) ** 2
    assert peak.interval.lower <= witness < reference <= peak.interval.upper
    closest = math.cos(math.pi / 9)
    grid = closest**2 + closest / 8
    error = peak.dropped_field + field.pad_field
    eta = (math.pi / 9) ** 2
    assert (grid + error) ** 2 < (grid * (1 + eta) + error) ** 2 < reference


@pytest.mark.float64_only(reason="discarded complex field harmonics")
@vv.case("airy-fraunhofer", "code-verification", basis="mutation")
def test_omitted_mode():
    """Fails if truncation omits any of the four signed product modes.

    The discarded term is i T3(x) T2(y) / 8. Its four coefficients
    align at (1, 1) and add to or subtract from the retained maximum. Allow 64
    roundings at unit scale for the basis and the two length-eight FFTs.
    """
    for sign in (-1, 1):
        terms = {(0, 0): 1j, (1, 0): 0.25j, (0, 1): 0.25j, (3, 2): sign * 0.125j}
        field = _polynomial(3, terms)
        peak = enclose_peak(
            field,
            SQUARE,
            allowance=0.1,
            policy=POLICY,
            retained_degree=1,
            padded_length=32,
        )
        assert abs(peak.dropped_field - 0.125) <= ulps(64, 1.0)
        assert peak.witness_lod == (1, 1)
        reference = (1.5 + sign / 8) ** 2
        assert peak.interval.lower <= reference <= peak.interval.upper
        if sign > 0:
            uncharged = math.sqrt(peak.interval.upper) - peak.dropped_field
            assert uncharged**2 < reference
        else:
            uncharged = math.sqrt(peak.interval.lower) + peak.dropped_field
            assert uncharged**2 > reference


@pytest.mark.float64_only(reason="arithmetic perturbation smaller than a float32 ulp")
@vv.case("airy-fraunhofer", "code-verification", basis="mutation")
def test_injected_field_error():
    """Fails if a uniform perturbation is left out of either field bound.

    Use a constant field so the between-sample correction is exactly zero.
    Each sign of a three-quarter pad error must exclude unity without the pad.
    """
    for sign in (-1, 1):
        measured = 1 + sign * 0.75 * POLICY.field_pad
        field = _polynomial(0, {(0, 0): measured})
        peak = enclose_peak(
            field, SQUARE, allowance=0.1, policy=POLICY, padded_length=8
        )
        assert peak.interval.lower <= 1 <= peak.interval.upper
        unpadded = dataclasses.replace(field, pad_field=0.0)
        wrong = enclose_peak(
            unpadded, SQUARE, allowance=0.1, policy=POLICY, padded_length=8
        )
        assert not wrong.interval.lower <= 1 <= wrong.interval.upper


@pytest.mark.float64_only(reason="separate estimates of double precision field error")
@vv.case("design-requirement-controls", "code-verification", basis="exact-algebra")
def test_independent_orders():
    """Fails if orders share a remainder, a witness or a combined interval.

    The primary is 1 + x/2 with uniform error 1/8, the check is 3 - y
    with error 1/4. Both extremes of each error are attainable by adding
    constants. Even with these errors the two enclosures are disjoint.
    """
    primary = dataclasses.replace(
        _polynomial(1, {(0, 0): 1, (1, 0): 0.5}), remainder_field=0.125
    )
    check = dataclasses.replace(
        _polynomial(8, {(0, 0): 3, (0, 1): -1}), remainder_field=0.25
    )
    policy = CameraPolicy(padded_lengths=(256,))
    result = region_maximum((primary, check), SQUARE, allowance=0.1, policy=policy)
    camera = result.camera
    assert (camera.order, camera.order_check) == (2, 9)
    assert camera.probe_residual_field is None and camera.probe_points == ()
    assert result.witness_lod[0] == 1 and camera.second_witness[1] == -1
    assert result.interval.lower <= (11 / 8) ** 2
    assert (13 / 8) ** 2 <= result.interval.upper < camera.second_interval.lower
    assert camera.second_interval.lower <= (15 / 4) ** 2
    assert (17 / 4) ** 2 <= camera.second_interval.upper
    assert result.width == result.interval.width
    assert result.midpoint == result.interval.midpoint


@pytest.mark.float64_only(reason="complex128 estimates of small harmonic tails")
@vv.case("airy-fraunhofer", "code-verification", basis="floating-point")
def test_degree_schedule():
    """Fails if a small tail forces full degree or an expensive tail vanishes.

    T40 lies between two cutoffs. A T60 term of half the target amplitude
    may be omitted, while T130 must be charged even at the last cutoff.
    Allow one rounding per chart sample at unit scale for accumulated
    evaluation and transform noise in the absolute tail.
    """
    for degree, terms, expected, tail in (
        (41, {(40, 0): 1}, 41, 0.0),
        (60, {(40, 0): 1, (0, 60): 5e-12}, 48, 5e-12),
        (130, {(0, 0): 1, (130, 0): 0.25}, 128, 0.25),
    ):
        field = _polynomial(degree, terms)
        peak = enclose_peak(
            field, SQUARE, allowance=0.1, policy=POLICY, padded_length=512
        )
        assert peak.retained_degree == expected
        assert peak.dropped_field > 0
        assert abs(peak.dropped_field - tail) <= ulps((2 * degree + 2) ** 2, 1.0)
        reference = sum(terms.values()) ** 2
        assert peak.interval.lower <= reference <= peak.interval.upper


@pytest.mark.float64_only(reason="width selection for double precision enclosures")
@vv.case("design-requirement-controls", "code-verification", basis="exact-algebra")
def test_padding_schedule():
    """Fails if an invalid grid is used or the width rule discards a valid bound.

    At degree two, four samples alias and six give eta above one.
    For T2 at unit peak, 32 and 64 samples bracket a width target of
    0.025. A target below the field pad exhausts every valid length.
    """
    field = _polynomial(2, {(2, 0): 1})
    policy = CameraPolicy(padded_lengths=(4, 6, 32, 64, 128), width_divisor=4)
    narrow = enclose_peak(field, SQUARE, allowance=0.1, policy=policy)
    assert narrow.padded_length == 64
    assert narrow.interval.width <= 0.025
    wide = enclose_peak(field, SQUARE, allowance=1e-12, policy=policy)
    assert wide.padded_length == 128
    assert wide.interval.lower <= 1 <= wide.interval.upper
    assert wide.interval.width > 1e-12 / policy.width_divisor
    for lengths in ((), (4,), (6,)):
        with pytest.raises(MeasurementError) as exhausted:
            invalid = CameraPolicy(padded_lengths=lengths)
            enclose_peak(field, SQUARE, allowance=1, policy=invalid)
        assert exhausted.value.token == "padding_exhausted"
    with pytest.raises(MeasurementError) as exhausted:
        enclose_peak(
            field, SQUARE, allowance=1, policy=CameraPolicy(retained_degrees=())
        )
    assert exhausted.value.token == "degree_exhausted"


@pytest.mark.float64_only(reason="blocked double precision pupil")
@vv.case("design-requirement-controls", "code-verification", basis="exact-algebra")
def test_blocked_pupil_and_boxes():
    """Fails if a blocked path needs a grid or admits invalid geometry."""
    pupil = synthetic_pupil(np.zeros((16, 16)), 1 / 16)
    policy = CameraPolicy(retained_degrees=(), padded_lengths=())
    for region in (RectangleRegion(0, 1, -1, 0), AnnulusRegion(0.25, 0.5, 0.5, -0.5)):
        pair = build_interpolants(pupil, region.bounding_box_lod(), 1, policy)
        result = region_maximum(pair, region, allowance=0.1, policy=policy)
        assert result.interval == result.camera.second_interval == Interval(0, 0)
        assert result.witness_lod == result.camera.second_witness == (0.5, -0.5)
        assert result.camera.retained_degree is result.camera.padded_length is None
        assert result.camera.dropped_field is None
        with pytest.raises(ValueError, match="outside"):
            region_maximum(pair, SQUARE, allowance=0.1, policy=policy)
    for box in ((), (1, 1, 0, 1), (0, 1, 1, 0)):
        with pytest.raises(ValueError):
            build_interpolants(pupil, box, 1, policy)


@pytest.mark.float32_only(reason="maximum bounds require double precision")
@vv.case("design-requirement-controls", "code-verification", basis="exact-algebra")
def test_maximum_refuses_single_precision():
    """Fails if hand-built fields bypass the double precision requirement."""
    field = _polynomial(1, {(0, 0): 1})
    with pytest.raises(PrecisionError):
        region_maximum((field, field), SQUARE, allowance=1, policy=POLICY)


@pytest.mark.float64_only(reason="complex128 peak allocation at the supported limit")
@vv.case("airy-fraunhofer", "code-verification", basis="floating-point")
def test_strip_memory(record_property):
    """Fails if padding materializes a full grid or loses the last strip.

    The storage budget is 150 decimal MB above the input. All modes align
    only at the specified row and column. Allow eight roundings per FFT
    stage on both axes plus one per harmonic for the phase arguments.

    Args:
        record_property: Store the traced allocation in the test report.
    """
    length, degree = 8192, 128
    row, column = length - 1, 257
    modes = np.arange(-degree, degree + 1)
    phase = (row * modes[:, None] + column * modes) % length
    coefficients = np.exp(-2j * math.pi * phase / length) / phase.size
    tracemalloc.start()
    try:
        maximum, i, j = grid_maximum(coefficients, length)
        _, allocated = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    record_property("peak_bytes", allocated)
    assert allocated < 150_000_000
    assert (i, j) == (row, column)
    assert abs(maximum - 1) <= ulps(16 * 13 + degree, 1.0)
