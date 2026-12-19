"""Integrated image intensity on synthetic pupils with known Fourier sums."""

import dataclasses
import math
from unittest.mock import patch

import ineedvalidation as vv
import numpy as np
import pytest
from design_oracles import raster_integral, square_mean
from hwoutils import PrecisionError
from hwoutils.testing import ulps
from optixstuff.grids import PixelGrid
from scipy.special import j0, j1

from physicaloptix.core.grid import grid_axis
from physicaloptix.design.camera import (
    CameraPolicy,
    FinalPupil,
    ImageInterpolant,
    build_interpolants,
)
from physicaloptix.design.drawings import circular_outline
from physicaloptix.design.integrate import core_throughput, region_mean
from physicaloptix.design.judgment import Interval
from physicaloptix.design.problem import AnnulusRegion, RectangleRegion
from physicaloptix.elements.stop_renderer import outline_coverage

POLICY = CameraPolicy()
RECTANGLE = RectangleRegion(1.97, 2.8, -0.15, 0.15)
RING = AnnulusRegion(0.45, 1.25, 0.625, -0.375)
DISC = AnnulusRegion(0.0, 0.625, 2.0)


def _pupil(field, energy_diam2=1.0):
    """Place a synthetic exit field behind a binary entrance opening.

    Args:
        field: Square array sampled across one pupil diameter.
        energy_diam2: Area of the uniformly illuminated entrance.

    Returns:
        Final pupil with entrance normalization independent of the exit field.
    """
    n = field.shape[0]
    axis_diam = grid_axis(PixelGrid.pupil(n))
    return FinalPupil(
        field, axis_diam, 1 / n, axis_diam[-1], energy_diam2**2, energy_diam2
    )


def _circle(n, separation_lod):
    """Apply the source phase at the pixel centers of a gray-edge circle.

    Args:
        n: Samples across the pupil diameter.
        separation_lod: Source offset along the x axis in lambda/D.

    Returns:
        Unit-diameter circular pupil with exact fractional pixel coverage.
    """
    grid = PixelGrid.pupil(n)
    coverage = outline_coverage(circular_outline(0.5), grid, pupil_diameter_m=1.0)
    tilt = np.exp(1j * math.tau * separation_lod * grid_axis(grid))
    return _pupil(coverage * tilt, coverage.mean())


def _core(pupil, separation_lod):
    """Measure a source with a 0.7 lambda/D aperture.

    Args:
        pupil: Exit raster including the source phase.
        separation_lod: Center of the aperture on the x axis in lambda/D.

    Returns:
        Core statistic normalized to the power at the entrance.
    """
    box_lod = AnnulusRegion(0.0, 0.7, separation_lod).bounding_box_lod()
    pair = build_interpolants(
        pupil, box_lod, math.sqrt(pupil.entering_energy_diam2), POLICY
    )
    return core_throughput(pair, separation_lod, 0.7)


def _assert_contains(statistic, reference):
    """Check both orders against the same independent value.

    Args:
        statistic: Integral and its camera diagnostics.
        reference: Model value from a separate integration route.

    Raises:
        AssertionError: An order excludes the reference.
    """
    for interval in (statistic.interval, statistic.camera.second_interval):
        assert interval.lower <= reference <= interval.upper


def _assert_raster_integral(statistic, pupil, region, *, mean):
    """Allow eight roundings per FFT stage at the uncanceled sum scale.

    Args:
        statistic: Mean or core from the camera.
        pupil: Samples before image formation.
        region: Domain used in the Fourier transform of the indicator.
        mean: Whether to compare an average instead of a core integral.

    Raises:
        AssertionError: Wrong scale, midpoint or interval.
    """
    reference, scale = raster_integral(pupil, region, mean=mean)
    depth = int(math.log2(2 * pupil.field.shape[0]))
    assert abs(statistic.midpoint - reference) <= ulps(8 * depth, scale)
    _assert_contains(statistic, reference)


@pytest.mark.float64_only(reason="adaptive reference at 1e-13 absolute accuracy")
@vv.case("airy-fraunhofer", "code-verification", basis="exact-algebra")
@pytest.mark.parametrize("region", [RECTANGLE, RING], ids=["rectangle", "annulus"])
def test_square_mean(region):
    """Fails if the finite raster factor or the area normalization is lost.

    The absolute 1e-13 budget is the adaptive quadrature target for the
    squared finite geometric sum, in units of the entrance peak.

    Args:
        region: Nonunit area with either straight or curved boundaries.
    """
    pupil = _pupil(np.ones((64, 64)))
    pair = build_interpolants(pupil, region.bounding_box_lod(), 1.0, POLICY)
    statistic = region_mean(pair, region)
    reference = square_mean(64, region)
    assert abs(statistic.midpoint - reference) <= 1e-13
    _assert_contains(statistic, reference)


@pytest.mark.float64_only(reason="cancellation in the complex autocorrelation sum")
@vv.case("airy-fraunhofer", "code-verification", basis="floating-point")
def test_complex_raster_integrals():
    """Fails if a translation changes sign or area weights are applied twice.

    Allow 8 log2(2n) roundings at the absolute lag sum scale for the FFTs.
    A weak perturbation of a square near a pair of nulls exercises severe
    cancellation. The same translated disc serves as a mean and a core.
    """
    real, imag = np.random.default_rng(0).normal(size=(2, 64, 64))
    field = real + 1j * imag
    pupil = _pupil(field)
    for region in (RECTANGLE, RING, DISC):
        pair = build_interpolants(pupil, region.bounding_box_lod(), 1.0, POLICY)
        _assert_raster_integral(region_mean(pair, region), pupil, region, mean=True)
        if region is DISC:
            core = core_throughput(pair, DISC.center_x_lod, DISC.outer_lod)
            _assert_raster_integral(core, pupil, DISC, mean=False)

    dark = RectangleRegion(4.585, 5.415, -3.15, -2.85)
    perturbed = _pupil(1 + 0.05 * field)
    pair = build_interpolants(perturbed, dark.bounding_box_lod(), 1.0, POLICY)
    _assert_raster_integral(region_mean(pair, dark), perturbed, dark, mean=True)


@pytest.mark.float64_only(reason="resolve the finite pupil and its interpolation error")
@vv.case("airy-fraunhofer", "solution-verification", refined_parameter="n_pupil")
def test_circular_core_convergence():
    """Fails if the core misses the source or retains a fixed raster bias.

    Pixel averaging gives second-order smearing. Allow a factor of 3 to 5
    reduction per doubling around the expected 4. Measured absolute errors
    at 64, 128 and 256 are 9.09e-5, 2.37e-5 and 6.11e-6, all below 0.5/n**2.
    Only the finite sum belongs in each interval, with 8 log2(2n) roundings
    at the absolute lag sum scale for its FFTs.
    """
    argument = 0.7 * math.pi
    continuum = 1 - j0(argument) ** 2 - j1(argument) ** 2
    for separation_lod in (0.0, 2.0, 8.0, 12.0):
        disc = AnnulusRegion(0.0, 0.7, separation_lod)
        errors = []
        for n in (64, 128, 256):
            pupil = _circle(n, separation_lod)
            core = _core(pupil, separation_lod)
            _assert_raster_integral(core, pupil, disc, mean=False)
            error = abs(core.midpoint - continuum)
            assert error < 0.5 / n**2
            errors.append(error)
        assert 3 < errors[0] / errors[1] < 5
        assert 3 < errors[1] / errors[2] < 5


@pytest.mark.float64_only(reason="resolve attenuator scaling at double precision")
@vv.case("airy-fraunhofer", "code-verification", basis="mutation")
def test_attenuation_preserves_entrance_energy():
    """Fails if an attenuator changes the divisor or power uses squared coverage.

    A uniform field multiplier scales the independent core by its square.
    Allow 8 log2(2n) roundings at the absolute lag sum scale. The incorrect
    power integral raises the attenuated core from 0.47998 to 0.48236,
    reversing the comparison to a floor of 0.481.
    """
    amplitude = 0.8411108518335346
    pupil = _circle(128, 8.0)
    reference, scale = raster_integral(pupil, AnnulusRegion(0, 0.7, 8.0), mean=False)
    attenuated = dataclasses.replace(pupil, field=amplitude * pupil.field)
    core = _core(attenuated, 8.0)
    expected = amplitude**2 * reference
    assert abs(core.midpoint - expected) <= ulps(64, amplitude**2 * scale)
    _assert_contains(core, expected)
    wrong = dataclasses.replace(
        attenuated, entering_energy_diam2=np.mean(np.abs(pupil.field) ** 2)
    )
    assert core.interval.upper < 0.481 < _core(wrong, 8.0).interval.lower


@pytest.mark.float64_only(reason="double precision field error intervals")
@vv.case("airy-fraunhofer", "code-verification", basis="mutation")
def test_separate_order_bounds():
    """Fails if orders are pooled, field errors omitted or throughput capped.

    A constant unit field with uniform error 1/4 has extremal amplitudes
    3/4 and 5/4. Inject a disjoint check field proportional to T_8(x).
    Its mean square on the unit disc before scaling is 1/2 by orthogonality
    of cos(16 t) to sin(t)**2 under x = cos(t). The scaled RMS of 1/16
    lies below its error of 3/16. Allow 16 ULPs for quadrature, roots and
    squaring on the translated disc.
    """
    pupil = _pupil(np.array([[1j]]))
    primary, check = build_interpolants(
        pupil, DISC.bounding_box_lod(), 1.0, CameraPolicy(field_pad=3 / 16)
    )
    primary = dataclasses.replace(primary, remainder_field=1 / 16)
    coefficients = np.zeros_like(check.coefficients)
    coefficients[-1, 0] = math.sqrt(2) / 16
    check = dataclasses.replace(
        check,
        coefficients=coefficients,
        pad_field=1 / 16,
        remainder_field=1 / 8,
    )
    pair = primary, check
    for statistic, mass in (
        (region_mean(pair, DISC), 1.0),
        (core_throughput(pair, 2.0, 0.625), math.pi * 0.625**2),
    ):
        interval, camera = statistic.interval, statistic.camera
        np.testing.assert_array_max_ulp(
            [interval.lower, interval.upper, camera.second_interval.upper],
            np.array([9, 25, 1]) * (mass / 16),
            maxulp=16,
        )
        assert camera.second_interval.lower == 0
        assert statistic.midpoint == interval.midpoint
        assert statistic.width == interval.width
        assert statistic.witness_lod is None
        assert (camera.order, camera.order_check) == (primary.order, check.order)
        assert camera.remainder_field == 1 / 16
        assert camera.pad_field == 3 / 16
        assert camera.retained_degree is camera.dropped_field is None
        assert camera.padded_length is camera.second_witness is None
        assert camera.probe_residual_field is None
        assert camera.probe_points == ()


@pytest.mark.float64_only(reason="blocked pupil still requires double precision")
@vv.case("airy-fraunhofer", "code-verification", basis="exact-algebra")
def test_blocked_pupil():
    """Fails if a blocked path pays a pad or needs quadrature at either order."""
    pupil = _pupil(np.zeros((1, 1)))
    pair = build_interpolants(pupil, DISC.bounding_box_lod(), 1.0, POLICY)
    with patch.object(AnnulusRegion, "mean_rule", side_effect=AssertionError):
        for result in (region_mean(pair, DISC), core_throughput(pair, 2.0, 0.625)):
            assert result.interval == result.camera.second_interval == Interval(0, 0)
            assert result.midpoint == result.width == 0


@pytest.mark.float64_only(reason="field bounds are local to double precision boxes")
@vv.case("design-requirement-controls", "code-verification", basis="mutation")
def test_extrapolation_refused():
    """Fails if either order can certify a region outside its field bound."""
    pupil = _pupil(np.ones((1, 1)))
    primary, check = build_interpolants(pupil, DISC.bounding_box_lod(), 1.0, POLICY)
    shifted = dataclasses.replace(check, box_lod=RECTANGLE.bounding_box_lod())
    with pytest.raises(ValueError, match="box"):
        region_mean((primary, shifted), DISC)
    with pytest.raises(ValueError, match="box"):
        core_throughput((shifted, primary), 2.0, 0.625)


@pytest.mark.float32_only(reason="image integration requires double precision")
@vv.case("design-requirement-controls", "code-verification", basis="exact-algebra")
def test_integration_refuses_single_precision_lane():
    """Fails if a stored pair bypasses the double precision requirement."""
    box_lod = DISC.bounding_box_lod()
    pair = tuple(
        ImageInterpolant(np.eye(n, dtype=np.complex128), box_lod, n, 0, 0, 1)
        for n in (1, 8)
    )
    with pytest.raises(PrecisionError):
        region_mean(pair, DISC)
    with pytest.raises(PrecisionError):
        core_throughput(pair, 2.0, 0.625)
