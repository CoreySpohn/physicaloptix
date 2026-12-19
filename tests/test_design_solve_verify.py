"""Solve and verify: the linear program, the status rule and the sampling ladder.

The fixtures have known answers: a stripe apodizer whose leakage along one
image axis has an exact slit integral, a clear-aperture apodized Lyot design
with a reference optimum, and a frozen obscured-aperture design that
crosses a leakage threshold between two pupil samplings.
"""

import dataclasses
from pathlib import Path

import ineedvalidation as vv
import numpy as np
import pytest
from design_oracles import cut_intensity_bounds, raster_integral
from hwoutils.testing import ulps

from physicaloptix.design import (
    AnnulusRegion,
    DiscOcculter,
    Ladder,
    LatticeApodizer,
    LeakageCap,
    Prescription,
    Problem,
    RectangleRegion,
    SamplingPlan,
    StripApodizer,
    ThroughputFloor,
    circular_outline,
    evaluate,
    final_pupil,
    half_far_crossing,
    normalized_image,
    solve,
    square_outline,
    verify,
)
from physicaloptix.design.solve import image_axes

pytestmark = pytest.mark.float64_only(reason="design functions require float64")

HOLE = AnnulusRegion(6.0, 15.0)
OBSCURED_COEFFS = Path(__file__).parent / "data" / "obscured_lattice_apodizer.npz"


def _stripe_case(limit, image_step_lod, n_image, margin):
    """Solve the square-pupil strip design and bound its continuous peak.

    Args:
        limit: Upper limit on the normalized cut intensity.
        image_step_lod: Spacing of the constraint samples in lambda/D.
        n_image: Image samples per side.
        margin: Fraction of the field limit allowed at each sample.

    Returns:
        Solved design, requirements, plan, solve record and slit bounds.
    """
    design = Prescription(
        square_outline(3.0),
        (("strips", StripApodizer(np.ones(16))),),
        500.0,
        6.0,
        "inscribed",
    )
    cut = RectangleRegion(4.0, 10.0, -image_step_lod / 4, image_step_lod / 4)
    problem = Problem(
        (
            LeakageCap("cut_max", "max", cut, limit, limit / 10),
            ThroughputFloor("core", 12.0, 0.05, 0.005),
        ),
        "strips",
    )
    plan = SamplingPlan(128, n_image=n_image, image_step_lod=image_step_lod)
    solved, record = solve(problem, design, plan, margin=margin)
    coeffs = np.asarray(solved.stage("strips").coeffs)
    return (
        solved,
        problem,
        plan,
        record,
        cut_intensity_bounds(coeffs, 4.0, 10.0, 0.0005),
    )


@pytest.mark.parametrize(
    ("step_lod", "n_image", "margin", "expected"),
    [(0.25, 81, 1.0, "fail"), (1 / 16, 321, 0.95, "pass")],
)
@vv.case("design-stripe-bound", "code-verification", basis="exact-algebra")
def test_stripe_solve_between_constraint_pixels(step_lod, n_image, margin, expected):
    """Fails if a fitted grid peak decides a continuous maximum.

    The slit integral and curvature correction independently enclose the
    continuous peak. Retain the fit regression values to their reported
    precision (two parts per million absolute in transmission squared,
    one part in ten thousand relative in the peak). The solver's scaled
    row tolerance is one part per million.

    Args:
        step_lod: Pitch of the fitted grid.
        n_image: Image samples per side.
        margin: Multiplier of the field constraint.
        expected: Status implied by the independent slit bounds.
    """
    solved, problem, plan, record, bounds = _stripe_case(
        1e-8, step_lod, n_image, margin
    )
    assert record.outcome == "met_on_fit_states"
    limit = problem.requirements[0].limit
    assert record.forward_peak["cut_max"] == pytest.approx(
        limit * margin**2, rel=1e-6, abs=0
    )
    lower, upper = bounds
    if margin == 1.0:
        coeffs = np.asarray(solved.stage("strips").coeffs)
        assert coeffs.mean() ** 2 == pytest.approx(0.409434, abs=2e-6)
        assert lower == pytest.approx(1.5570e-8, rel=1e-4, abs=0)
        assert limit < lower
    else:
        assert upper == pytest.approx(9.1411e-9, rel=1e-4, abs=0)
        assert upper < limit

    ladder = Ladder.standard(solved, dataclasses.replace(plan, n_pupil=256))
    result = verify(solved, problem, ladder)
    assert result.statuses() == {"cut_max": expected, "core": "pass"}
    peak = result.verdicts[0]
    assert peak.evidence == "refinement"
    assert peak.continuum.lower <= lower <= upper <= peak.continuum.upper
    assert result.problem_stamp == record.problem_digest
    with pytest.raises(TypeError, match="brackets"):
        verify(solved, problem, ladder, brackets=(bounds,))
    with pytest.raises(TypeError, match="fit_record"):
        verify(solved, problem, ladder, fit_record=record)


@vv.case("design-stripe-bound", "code-verification", basis="exact-algebra")
def test_strip_oracle_contains_direct_quadrature_and_crossing_is_linear():
    """The closed-form bracket contains the peak found by direct quadrature.

    Fails if the slit integral, its curvature bound or the linear crossing
    rule is wrong. The reference is a midpoint quadrature of
    integral T(x) cos(2 pi u x) dx on 8000 pupil points (relative error
    (2 pi u h)^2 / 24 < 3e-6 for u <= 10), evaluated on a mesh twice as fine
    as the oracle's. Its peak must lie inside the bounds, which must stay
    tight to the interpolation term. The crossing of a straight throughput
    line through (2, 0.1) and (4, 0.3) with far mean 0.4 is at 3. Allow four
    ulps for averaging and interpolation.
    A 1e-5 intensity margin covers twice the field error, with a one
    percent ceiling on the relative curvature correction.
    """
    coeffs = np.linspace(1.0, 0.1, 16) ** 2
    lower, upper = cut_intensity_bounds(coeffs, 4.0, 10.0, 0.002)
    x = (np.arange(8000) + 0.5) / 8000 - 0.5
    transmission = coeffs[np.minimum((32 * np.abs(x)).astype(int), 15)]
    u = np.linspace(4.0, 10.0, 6001)
    peak = 0.0
    for batch in np.array_split(u, 24):
        field = np.cos(2 * np.pi * batch[:, None] * x) @ transmission / len(x)
        peak = max(peak, np.max(field**2))
    assert lower <= peak * (1 + 1e-5)
    assert peak * (1 - 1e-5) <= upper
    assert upper / lower < 1.01
    with pytest.raises(ValueError, match="non-negative"):
        cut_intensity_bounds(-coeffs, 4.0, 10.0, 0.002)

    seps = np.array([2.0, 4.0, 14.0, 15.0, 16.0])
    crossing, far = half_far_crossing(seps, np.array([0.1, 0.3, 0.4, 0.4, 0.4]))
    np.testing.assert_array_max_ulp((crossing, far), (3.0, 0.4), maxulp=4)


def _clear_lyot(n_lattice):
    """Build the clear circular pupil and the fixed Lyot train.

    Args:
        n_lattice: Nodes per side of the apodizer.

    Returns:
        A prescription with unit coefficients.
    """
    aperture = circular_outline(3.0)
    apodizer = LatticeApodizer.from_aperture(aperture, 6.0, n_lattice, "d4", 128)
    return Prescription(
        aperture,
        (
            ("apodizer", apodizer),
            ("occulter", DiscOcculter(5.0)),
            ("lyot", circular_outline(2.76)),
        ),
        500.0,
        6.0,
    )


@pytest.mark.medium(reason="one 250-coefficient linear program with 38000 rows")
@vv.case("design-fixed-stop-program", "code-verification", basis="literature")
def test_clear_aperture_program_reproduces_reference_optimum():
    """The fixed-stop program reaches the reference optimum, and never a pass.

    Fails if the objective, the field Jacobian or the bound scaling is wrong:
    the reference solution of this program (128 pupil samples, 48-node d4
    lattice, 5 lambda/D disc, 0.46 Lyot radius, 1e-10 cap split evenly
    between the real and imaginary parts) has a hole maximum of half
    the cap to the solver's one ppm feasibility tolerance. Reflection symmetry
    leaves only roundoff in the imaginary part (one part in a trillion).
    Require a dual gap below one billionth of unit throughput and reproduce
    the constrained peak to one part per billion, well inside feasibility.
    Use an independent autocorrelation integral for the 8 lambda/D core
    and retain its regression value to the nearest 0.001.
    Neither the solve nor a single-plan measurement carries a verdict.
    """
    problem = Problem(
        (
            LeakageCap("hole_max", "max", HOLE, 1e-10, 1e-11),
            ThroughputFloor("core", 8.0, 0.2, 0.02),
        ),
        "apodizer",
    )
    plan = SamplingPlan(128)
    design = _clear_lyot(48)
    solved, record = solve(problem, design, plan, bound_form="inscribed_square")
    assert record.outcome == "met_on_fit_states"
    assert record.imaginary_fraction < 1e-12
    assert record.forward_peak["hole_max"] == pytest.approx(5e-11, rel=1e-6, abs=0)
    assert record.duality_gap < 1e-9
    assert not hasattr(record, "status")
    assert record.start_digest == design.digest() != record.solved_digest

    replay = evaluate(solved, Problem(problem.requirements[1:]), plan)
    assert not hasattr(replay, "status")
    assert replay.prescription_stamp == record.solved_digest
    pupil = final_pupil(solved, plan, source_lod=(8.0, 0.0))
    reference, _ = raster_integral(pupil, AnnulusRegion(0, 0.7, 8.0), mean=False)
    core = dict(replay.statistics)["core"].interval
    assert core.lower <= reference <= core.upper
    assert reference == pytest.approx(0.483, abs=5e-4)
    drawn = solved.draw(plan)
    picture, _ = normalized_image(drawn, solved.frame())
    mask = HOLE.contains(*image_axes(drawn.image_grid))
    assert picture[mask].max() == pytest.approx(
        record.forward_peak["hole_max"], rel=1e-9, abs=0
    )

    with pytest.raises(ValueError, match="throughput floor"):
        solve(Problem(problem.requirements[:1], "apodizer"), design, plan)


@pytest.mark.medium(reason="seven replay plans up to 256 pupil samples")
@vv.case(
    "design-sampling-ladder",
    "solution-verification",
    refined_parameter="pupil samples across the diameter",
)
def test_obscured_design_is_not_passed_beyond_its_solve_sampling():
    """One sampled value below a cap cannot establish a pass.

    Fails if the ladder passes the 2e-8 cap met at 128 samples but exceeded
    at 256. The 1e-10 cap is exceeded by more than the estimated error.
    Both errors exceed their allowances. The autocorrelation integral tests
    the measured values on each side of the crossing, with eight roundings
    per FFT stage at the absolute lag-sum scale. Retain both means as
    regression snapshots to the original one part in a thousand.
    """
    saved = np.load(OBSCURED_COEFFS)
    apodizer = LatticeApodizer(
        saved["coeffs"], 48, "d4", tuple(bool(k) for k in saved["keep"])
    )
    aperture = circular_outline(3.0, 0.36, 0.12)
    current = LatticeApodizer.from_aperture(aperture, 6.0, 48, "d4", 128)
    # These three orbits overlap the pupil but carry no saved coefficient.
    expected = list(apodizer.keep)
    for index in (36, 56, 94):
        assert not expected[index]
        expected[index] = True
    assert current.keep == tuple(expected)
    design = Prescription(
        aperture,
        (
            ("apodizer", apodizer),
            ("occulter", DiscOcculter(5.0)),
            ("lyot", circular_outline(2.76, 0.6, 0.24)),
        ),
        500.0,
        6.0,
    )
    problem = Problem(
        (
            LeakageCap("hole_mean", "mean", HOLE, 1e-10, 1e-11),
            LeakageCap("crossing", "mean", HOLE, 2e-8, 2e-9),
            ThroughputFloor("core", 8.0, 0.2, 0.02),
        )
    )
    ladder = Ladder.standard(design, SamplingPlan(256, mask_samples_per_lod=16.0))
    record = verify(design, problem, ladder)
    strict, crossing, core = record.verdicts
    assert core.status == "pass"
    assert strict.status == "fail"
    assert crossing.status == "unresolved"
    assert strict.continuum == crossing.continuum
    assert strict.continuum.lower > strict.limit
    for verdict in (strict, crossing):
        assert verdict.uncertainty > verdict.allowance
        assert verdict.evidence == "refinement"
    measurements = dict(zip(ladder.plans(), record.measurements, strict=True))
    for n, snapshot in ((128, 1.84135429e-8), (256, 2.27759601e-8)):
        plan = SamplingPlan(n, mask_samples_per_lod=8.0 if n == 128 else 16.0)
        reference, scale = raster_integral(final_pupil(design, plan), HOLE, mean=True)
        stat = dict(measurements[plan].statistics)["hole_mean"]
        assert abs(stat.midpoint - reference) <= ulps(8 * int(np.log2(2 * n)), scale)
        assert stat.interval.lower <= reference <= stat.interval.upper
        assert stat.midpoint == pytest.approx(snapshot, rel=1e-3, abs=0)
        if n == 128:
            assert stat.interval.upper < crossing.limit
        else:
            assert stat.interval.lower > crossing.limit
