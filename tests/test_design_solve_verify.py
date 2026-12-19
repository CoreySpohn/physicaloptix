"""Solve and verify: the linear program, the status rule and the sampling ladder.

The fixtures have known answers: a stripe apodizer whose leakage along one
image axis has an exact slit integral, a clear-aperture apodized Lyot design
with a reference optimum, and a frozen obscured-aperture design that is
crosses a leakage threshold between two pupil samplings.
"""

import dataclasses
from pathlib import Path

import ineedvalidation as vv
import numpy as np
import pytest

from physicaloptix.design import (
    AnnulusRegion,
    BandRegion,
    Bracket,
    DiscOcculter,
    Ladder,
    LatticeApodizer,
    LeakageCap,
    Prescription,
    Problem,
    SamplingPlan,
    StripApodizer,
    ThroughputFloor,
    circular_outline,
    evaluate,
    half_far_crossing,
    solve,
    square_outline,
    verify,
)
from physicaloptix.design.verify import _judge

pytestmark = pytest.mark.float64_only(reason="design functions require float64")

HOLE = AnnulusRegion(6.0, 15.0)
OBSCURED_COEFFS = Path(__file__).parent / "data" / "obscured_lattice_apodizer.npz"
BRACKET_BASIS = (
    "exact slit integral on a 0.0005 lambda/D mesh plus the linear-interpolation "
    "bound, double precision without directed rounding"
)


def _stripe_case(limit, image_step_lod, n_image, margin):
    """Solve the square-pupil strip design and bound its continuous peak.

    Args:
        limit: Upper limit on the normalized cut intensity.
        image_step_lod: Spacing of the constraint samples in lambda/D.
        n_image: Image samples per side.
        margin: Fraction of the field limit allowed at each sample.

    Returns:
        Solved design, requirements, plan, solve record and continuous bracket.
    """
    design = Prescription(
        square_outline(3.0),
        (("strips", StripApodizer(np.ones(16))),),
        500.0,
        6.0,
        "inscribed",
    )
    cut = BandRegion(4.0, 10.0, image_step_lod / 4)
    problem = Problem(
        (
            LeakageCap("cut_max", "max", cut, limit, limit / 10),
            ThroughputFloor("core", 12.0, 0.05, 0.005),
        ),
        "strips",
    )
    plan = SamplingPlan(128, n_image=n_image, image_step_lod=image_step_lod)
    solved, record = solve(problem, design, plan, margin=margin)
    lower, upper = solved.stage("strips").cut_intensity_bounds(4.0, 10.0, 0.0005)
    bracket = Bracket("cut_max", cut, solved.digest(), lower, upper, BRACKET_BASIS)
    return solved, problem, plan, record, bracket


@pytest.mark.medium(reason="two linear programs and eight replay plans")
@vv.case("design-stripe-bound", "code-verification", basis="exact-algebra")
def test_stripe_coarse_solve_fails_and_fine_solve_passes():
    """A cap met only at the constraint pixels is a fail; a margined fine fit passes.

    Fails if a solve that meets its bound on the fitted pixels can be called
    a pass: constrained every 0.25 lambda/D at 1e-8, the exact field between
    the pixels reaches 1.557e-8. Constrained every 1/16 lambda/D with a five
    percent field margin, the closed-form upper bound is 9.141e-9. Both
    reference values come from the exact slit integral evaluated in the
    test's own bracket; the squared mean transmission 0.40943 of the coarse
    solution is the reference optimum of this program.
    """
    solved, problem, plan, record, bracket = _stripe_case(1e-8, 0.25, 81, 1.0)
    assert record.outcome == "met_on_fit_states"
    assert record.forward_peak["cut_max"] == pytest.approx(1e-8, rel=1e-6)
    coeffs = np.asarray(solved.stage("strips").coeffs)
    assert coeffs.mean() ** 2 == pytest.approx(0.409434, abs=2e-6)
    assert bracket.lower == pytest.approx(1.5570e-8, rel=1e-4)

    single = Ladder((plan,))
    judged = verify(solved, problem, single, brackets=(bracket,)).verdicts[0]
    assert (judged.status, judged.evidence) == ("fail", "guaranteed")

    refinement = tuple(dataclasses.replace(plan, n_pupil=n) for n in (128, 256, 512))
    same_pitch = verify(solved, problem, Ladder(refinement)).verdicts[0]
    assert same_pitch.status == "unresolved"
    assert "finer image pitch" in same_pitch.reason
    finer = dataclasses.replace(refinement[-1], n_image=161, image_step_lod=0.125)
    replayed = verify(solved, problem, Ladder(refinement, (finer,))).verdicts[0]
    assert replayed.status in ("fail", "unresolved")
    assert replayed.beyond_accuracy

    solved, problem, plan, record, bracket = _stripe_case(1e-8, 1 / 16, 321, 0.95)
    assert record.outcome == "met_on_fit_states"
    assert bracket.upper == pytest.approx(9.1411e-9, rel=1e-4)
    judged = verify(solved, problem, Ladder((plan,)), brackets=(bracket,)).verdicts[0]
    assert (judged.status, judged.evidence) == ("pass", "guaranteed")
    assert judged.refinement_values[0] <= bracket.upper

    for stale in (
        dataclasses.replace(bracket, prescription_digest="0" * 64),
        dataclasses.replace(bracket, region=BandRegion(4.0, 9.0, 0.01)),
        dataclasses.replace(bracket, requirement="core"),
    ):
        with pytest.raises(ValueError, match="does not belong"):
            verify(solved, problem, Ladder((plan,)), brackets=(stale,))
    low = dataclasses.replace(bracket, upper=bracket.lower / 2, lower=0.0)
    contradicted = verify(solved, problem, Ladder((plan,)), brackets=(low,))
    assert contradicted.verdicts[0].status == "unresolved"


@vv.case("design-stripe-bound", "code-verification", basis="exact-algebra")
def test_stripe_bracket_contains_direct_quadrature_and_crossing_is_linear():
    """The closed-form bracket contains the peak found by direct quadrature.

    Fails if the slit integral, its curvature bound or the legacy crossing
    rule is wrong. The reference is a midpoint quadrature of
    integral T(x) cos(2 pi u x) dx on 8000 pupil points (relative error
    (2 pi u h)^2 / 24 < 3e-6 for u <= 10), evaluated on a mesh twice as fine
    as the bracket's; its peak must lie inside the bracket, and the bracket must be
    tight to the interpolation term. The crossing of a straight throughput
    line through (2, 0.1) and (4, 0.3) with far mean 0.4 is at 3.
    """
    coeffs = np.linspace(1.0, 0.1, 16) ** 2
    strips = StripApodizer(coeffs)
    lower, upper = strips.cut_intensity_bounds(4.0, 10.0, 0.002)
    x = (np.arange(8000) + 0.5) / 8000 - 0.5
    transmission = coeffs[np.minimum((32 * np.abs(x)).astype(int), 15)]
    u = np.linspace(4.0, 10.0, 6001)
    field = (transmission * np.cos(2 * np.pi * u[:, None] * x)).mean(axis=1)
    peak = np.max(field**2)
    assert lower <= peak * (1 + 1e-5)
    assert peak * (1 - 1e-5) <= upper
    assert upper / lower < 1.01
    with pytest.raises(ValueError, match="non-negative"):
        StripApodizer(-coeffs).cut_intensity_bounds(4.0, 10.0, 0.002)

    seps = np.array([2.0, 4.0, 14.0, 15.0, 16.0])
    crossing, far = half_far_crossing(seps, np.array([0.1, 0.3, 0.4, 0.4, 0.4]))
    assert (crossing, far) == pytest.approx((3.0, 0.4), rel=1e-12)


@vv.case("design-status-rule", "code-verification", basis="exact-algebra")
@pytest.mark.parametrize(
    ("values", "variants", "finer", "status", "beyond"),
    [
        ((4.0e-11, 5.0e-11, 5.2e-11), (5.3e-11,), True, "pass", False),
        ((4.0e-11, 5.0e-11, 5.2e-11), (5.3e-11,), False, "unresolved", False),
        ((4.0e-11, 5.0e-11, 9.0e-11), (), True, "unresolved", True),
        ((4.0e-11, 5.0e-11, 5.6e-11), (), True, "pass", False),
        ((4.0e-11, 5.0e-11, 5.8e-11), (), True, "unresolved", True),
        ((4.0e-11, 6.0e-11, 7.3e-11), (), True, "unresolved", True),
        ((7.6e-11, 2.37e-8, 2.38e-8), (), True, "fail", True),
        ((9.0e-11, 9.8e-11, 9.95e-11), (), True, "unresolved", False),
        ((5.0e-11, 5.2e-11), (), True, "unknown", True),
        ((4.0e-11, None, 5.2e-11), (), True, "unknown", True),
        ((4.0e-11, 5.0e-11, 5.2e-11), (float("nan"),), True, "unknown", True),
        ((4.0e-11, 5.0e-11, 5.2e-11), (3.0e-10,), True, "fail", True),
    ],
)
def test_status_rule(values, variants, finer, status, beyond):
    """The status follows the measured error, not the last value alone.

    Fails if a maximum passes without a finer image pitch, if a first-order
    ladder (differences 1e-11 then 6e-12, tail 9e-12) is refused, if a ladder
    contracting slower than three quarters passes, if a slow tail larger than
    the allowance (ratio 0.65, tail 2.4e-11) passes, if a variant
    replay above the limit is not a fail of a maximum, if a ladder whose
    last step grew passes, if a violation larger than the error is not a
    fail, if a value within the error of its limit resolves, or if fewer than
    three plans, an unmeasurable plan or a non-finite variant yields any
    judgment. Limit 1e-10 and
    allowance 1e-11 throughout; the expected statuses follow from the rule by
    hand arithmetic on the listed values.
    """
    cap = LeakageCap("hole_max", "max", HOLE, 1e-10, 1e-11)
    verdict = _judge(cap, values, variants, finer, None)
    assert verdict.status == status
    assert verdict.beyond_accuracy == beyond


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
    between the real and imaginary parts) has core throughput 0.478 at
    8 lambda/D and a hole maximum of half the cap. A solve record carries no
    verdict, and a single-plan replay stays unknown.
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
    assert record.forward_peak["hole_max"] == pytest.approx(5e-11, rel=1e-6)
    assert record.duality_gap < 1e-9
    assert not hasattr(record, "status")
    assert record.start_digest == design.digest() != record.solved_digest

    replay = verify(solved, problem, Ladder((plan,)), fit_record=record)
    assert replay.problem_digest == record.problem_digest
    assert replay.statuses() == {"hole_max": "unknown", "core": "unknown"}
    assert replay.refinement[0].values["core"] == pytest.approx(0.478, abs=5e-4)
    recorded, replayed = replay.fit_replay["hole_max"]
    assert replayed == pytest.approx(recorded, rel=1e-9)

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
    Both errors exceed their allowances. The frozen means are the average
    image intensity in the annulus divided by the entrance peak, with a
    relative regression tolerance of 0.001 at each sampling.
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
    at_solve = evaluate(design, problem, SamplingPlan(128))
    assert at_solve.values["hole_mean"] == pytest.approx(1.843868e-8, rel=1e-3, abs=0)

    ladder = Ladder.doubling(SamplingPlan(64, mask_samples_per_lod=4.0))
    strict, crossing, _ = verify(design, problem, ladder).verdicts
    assert strict.refinement_values[1] == at_solve.values["hole_mean"]
    assert strict.refinement_values[2] == pytest.approx(2.284111e-8, rel=1e-3, abs=0)
    assert strict.status == "fail"
    _, at_128, at_256 = crossing.refinement_values
    assert at_128 < crossing.limit < at_256
    assert crossing.status == "unresolved"
    for verdict in (strict, crossing):
        assert verdict.beyond_accuracy
        assert verdict.evidence == "replayed"
