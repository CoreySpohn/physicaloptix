"""Solve and verify: the linear program, the status rule and the sampling ladder.

The fixtures have known answers: a stripe apodizer whose leakage along one
image axis has an exact slit integral, a clear-aperture apodized Lyot design
with a reference optimum, and a frozen obscured-aperture design that
crosses a leakage threshold between two pupil samplings.
"""

import dataclasses
import json
from pathlib import Path

import ineedvalidation as vv
import numpy as np
import pytest
from design_oracles import cut_intensity_bounds, raster_integral
from hwoutils.testing import ulps

from physicaloptix.design import (
    AnnulusRegion,
    DiscOcculter,
    FitPolicy,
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
    field_margin,
    half_far_crossing,
    solve,
    square_outline,
    verify,
)
from physicaloptix.design._fit import fit_nodes
from physicaloptix.design.pupil import final_pupil

pytestmark = pytest.mark.float64_only(reason="design functions require float64")

HOLE = AnnulusRegion(6.0, 15.0)
OBSCURED_COEFFS = Path(__file__).parent / "data" / "obscured_lattice_apodizer.npz"


@pytest.mark.parametrize(
    ("pitch_lod", "margin", "budget", "rounds", "objective", "slit_peak", "expected"),
    [
        (0.25, 1.0, 1, 1, 0.6382759640, 1.24690e-8, "fail"),
        (0.25, 1.0, 6, 4, 0.6375807398, 8.89157e-9, "pass"),
        (1 / 16, 0.95, 6, 1, 0.6366545517, 7.90435e-9, "pass"),
    ],
)
@vv.case("design-stripe-bound", "code-verification", basis="exact-algebra")
def test_stripe_solve_between_nodes(
    pitch_lod, margin, budget, rounds, objective, slit_peak, expected
):
    """Fails if a fitted row hides a larger peak or a witness is only logged.

    A mirrored pupil has a real cosine sum. Its vertical factor peaks at
    zero. Sample that line every 0.0001 lambda/D independently of the
    solver and use the slit integral to check the continuum decision.
    Allow one ppm for LP optimality and the active polygon side, and one
    part in ten thousand for the slit peak snapshot, as small changes
    in the coefficients affect a deep null. Allow two roundings for
    scaling the target intensity. The octagon has squared
    apothem (2 + sqrt(2)) / 4 for a unit circumradius.

    Args:
        pitch_lod: Pitch in lambda/D.
        margin: Fraction of the nominal field limit.
        budget: Maximum solves, including a deliberately exhausted run.
        rounds: Expected number of solves.
        objective: Regression snapshot of the mean transmission.
        slit_peak: Regression snapshot of the lower slit bound.
        expected: Status implied by the independent slit bounds.
    """
    design = Prescription(
        square_outline(3.0),
        (("strips", StripApodizer(np.ones(16))),),
        500.0,
        6.0,
        "inscribed",
    )
    cut = RectangleRegion(4.0, 10.0, -pitch_lod / 4, pitch_lod / 4)
    problem = Problem(
        (
            LeakageCap("cut_max", "max", cut, 1e-8, 1e-9),
            ThroughputFloor("core", 12.0, 0.05, 0.005),
        ),
        "strips",
    )
    plan = SamplingPlan(128)
    policy = FitPolicy(
        plan=plan,
        field_margin=margin,
        margin_basis="fixed reserve for a square pupil",
        node_pitch_lod=pitch_lod,
        max_rounds=budget,
    )
    solved, record = solve(design, problem, policy)
    coeffs = np.asarray(solved.stage("strips").coeffs)
    assert coeffs.mean() == pytest.approx(objective, rel=1e-6, abs=0)
    assert record.rounds == rounds
    witnesses = dict(record.witness_nodes)["cut_max"]
    assert len(set(witnesses)) == len(witnesses) == rounds - 1
    assert dict(record.n_nodes)["cut_max"] == 3 * (6 / pitch_lod + 1) + len(witnesses)
    side_squared = (2 + np.sqrt(2)) / 4 * margin**2 * 1e-8
    assert dict(record.forward_peak)["cut_max"] == pytest.approx(
        side_squared, rel=1e-6, abs=0
    )
    # Each strip covers exactly four whole columns on each side of the pupil.
    row = np.repeat(coeffs, 4)
    x_diam = (np.arange(64) + 0.5) / 128
    u_lod = np.linspace(4.0, 10.0, 60001)
    direct = np.cos(2 * np.pi * np.outer(u_lod, x_diam)) @ row / 64
    maximum = np.max(direct**2)
    for x_lod, y_lod in witnesses:
        assert cut.contains(x_lod, y_lod)
        value = np.cos(2 * np.pi * x_lod * x_diam) @ row / 64
        assert value**2 <= side_squared * (1 + 1e-6)

    interval = dict(record.fit_model_interval)["cut_max"]
    assert interval.lower <= maximum <= interval.upper
    target = 1.02 * margin**2 * 1e-8
    np.testing.assert_array_max_ulp(dict(record.fit_bound)["cut_max"], target, maxulp=2)
    bounds = cut_intensity_bounds(coeffs, 4.0, 10.0, 0.0005)
    lower, upper = bounds
    assert lower == pytest.approx(slit_peak, rel=1e-4, abs=0)
    if budget == 1:
        assert record.round_status == "exhausted"
        assert record.outcome == "fit_not_reproduced"
        assert min(lower, maximum, interval.lower) > target
    else:
        assert record.round_status == "converged"
        assert record.outcome == "met_on_fit_model"
        assert max(maximum, interval.upper) <= target
        assert upper < 1e-8

    ladder = Ladder.standard(solved, dataclasses.replace(plan, n_pupil=256))
    result = verify(solved, problem, ladder)
    assert result.statuses() == {"cut_max": expected, "core": "pass"}
    peak = result.verdicts[0]
    assert peak.evidence == "refinement"
    assert peak.continuum.lower <= lower <= upper <= peak.continuum.upper
    assert result.problem_stamp == record.problem_stamp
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


def _clear_lyot(n_lattice, *, n_pupil=128, radius_lod=5.0):
    """Build the clear circular pupil and the fixed Lyot train.

    Args:
        n_lattice: Nodes per side of the apodizer.
        n_pupil: Pupil sampling for the active orbits.
        radius_lod: Spot radius in lambda/D.

    Returns:
        A prescription with unit coefficients.
    """
    aperture = circular_outline(3.0)
    apodizer = LatticeApodizer.from_aperture(aperture, 6.0, n_lattice, "d4", n_pupil)
    return Prescription(
        aperture,
        (
            ("apodizer", apodizer),
            ("occulter", DiscOcculter(radius_lod)),
            ("lyot", circular_outline(2.76)),
        ),
        500.0,
        6.0,
    )


@vv.case("design-fixed-stop-program", "code-verification", basis="exact-algebra")
def test_clear_aperture_program_reproduces_reference_optimum():
    """Fails if the proxy optimum, field scale or stored design is wrong.

    A square inscribed in a field disc spends half the intensity on
    each component. Compare a separate finite sum on the constrained
    positions to the active side and the on-axis replay. Allow one ppm
    of solver variation in the peak and objective and one part per
    billion in the dual gap. The field replay comparison uses
    64 roundings per pupil sample at unit incident field. Check the
    integrated core independently and retain its nearest 0.001.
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
    policy = FitPolicy(
        plan=plan,
        field_margin=1.0,
        margin_basis="equal intensity budget per component",
        node_pitch_lod=0.375,
    )
    solved, record = solve(design, problem, policy, polygon_m=2)
    assert record.outcome == "met_on_fit_model"
    assert record.objective_value == pytest.approx(0.9504522350, rel=1e-6, abs=0)
    assert record.duality_gap < 1e-9
    assert record.scaled_row_excess <= record.feasibility_tolerance
    assert not hasattr(record, "status")
    assert record.start_stamp == design.stamp() != record.solved_stamp

    # Use distinct phase factors per paired position and a separate
    # contraction of the two pupil axes.
    pupil = final_pupil(solved, plan)
    nodes = fit_nodes(HOLE, policy.node_pitch_lod)
    assert record.n_constraints == 4 * len(nodes)
    axis_diam = (np.arange(128) - 63.5) / 128
    x, y = nodes.T
    kx = np.exp(-2j * np.pi * np.outer(x, axis_diam))
    ky = np.exp(-2j * np.pi * np.outer(y, axis_diam))
    field = np.sum((ky @ pupil.field) * kx, axis=1) / (128**2 * np.pi / 4)
    assert np.max(abs(field.imag)) <= ulps(64 * plan.n_pupil, 1.0)
    peak = np.max(abs(field))
    assert peak**2 == pytest.approx(5e-11, rel=1e-6, abs=0)
    assert abs(peak - np.sqrt(dict(record.forward_peak)["hole_max"])) <= ulps(
        64 * plan.n_pupil, 1.0
    )
    replay = evaluate(solved, Problem(problem.requirements[1:]), plan)
    assert not hasattr(replay, "status")
    assert replay.prescription_stamp == record.solved_stamp
    pupil = final_pupil(solved, plan, source_lod=(8.0, 0.0))
    reference, _ = raster_integral(pupil, AnnulusRegion(0, 0.7, 8.0), mean=False)
    for core in (
        dict(replay.statistics)["core"].interval,
        dict(record.fit_throughput)["core"],
    ):
        assert core.lower <= reference <= core.upper
    assert reference == pytest.approx(0.483, abs=5e-4)


@vv.case(
    "design-sampling-ladder",
    "solution-verification",
    refined_parameter="pupil and mask sampling",
)
def test_small_lyot_fit_and_verification():
    """Fails if a solved Lyot train loses its cap or core on refinement.

    Regression snapshots allow one part in ten thousand for solver
    variation in the peak, its refinement charge and the core.
    Fails if nested records lose the measured intervals in JSON. Check
    the actual core against a separate autocorrelation integral and the
    base peak witness against a direct complex sum. The margin reserves
    seven percent of the field radius as an illustrative estimate.
    """
    cap = LeakageCap("hole_max", "max", AnnulusRegion(2.0, 4.0), 1e-5, 1e-6)
    problem = Problem((cap, ThroughputFloor("core", 6.0, 0.2, 0.02)), "apodizer")
    design = _clear_lyot(8, n_pupil=32, radius_lod=1.5)
    policy = FitPolicy(
        plan=SamplingPlan(32),
        field_margin=field_margin(cap.limit, cap.allowance, 0.07 * np.sqrt(cap.limit)),
        margin_basis="seven percent estimated field error",
    )
    solved, fit = solve(design, problem, policy)
    assert (fit.outcome, fit.round_status, fit.rounds) == (
        "met_on_fit_model",
        "converged",
        1,
    )
    assert dict(fit.fit_model_interval)[cap.name].upper <= dict(fit.fit_bound)[cap.name]
    base = SamplingPlan(128, mask_samples_per_lod=16.0)
    result = verify(solved, problem, Ladder.standard(solved, base))
    assert result.statuses() == {"hole_max": "pass", "core": "fail"}
    peak, floor = result.verdicts
    records = [fit, result, peak, result.measurements[0]]
    payload = [record.as_dict() for record in records]
    exported = json.loads(json.dumps(payload, allow_nan=False))
    assert exported == payload
    fitted, verified, decision, measured = exported
    assert fitted["raw_vector"] == fit.raw_vector.tolist()
    assert fitted["fit_throughput"] == [
        ["core", list(dataclasses.astuple(dict(fit.fit_throughput)["core"]))]
    ]
    assert verified["measurements"][0] == measured
    assert verified["verdicts"][0] == decision
    assert decision["base"] == [peak.base.lower, peak.base.upper]
    assert verified["ladder"]["base"]["n_pupil"] == 128
    assert measured["statistics"][0][1]["camera"]["second_interval"] == list(
        dataclasses.astuple(
            result.measurements[0].statistics[0][1].camera.second_interval
        )
    )
    assert peak.base.upper == pytest.approx(7.465569e-6, rel=1e-4, abs=0)
    assert peak.error == pytest.approx(8.9739241e-7, rel=1e-4, abs=0)
    assert floor.base.lower == pytest.approx(0.197163295, rel=1e-4, abs=0)
    star = final_pupil(solved, base)
    x_lod, y_lod = peak.witness_lod
    x_diam = (np.arange(128) - 63.5) / 128
    phase = x_lod * x_diam + y_lod * x_diam[:, None]
    witness = np.mean(star.field * np.exp(-2j * np.pi * phase)) / (np.pi / 4)
    assert peak.base.lower <= abs(witness) ** 2 <= peak.base.upper
    planet = final_pupil(solved, base, source_lod=(6.0, 0.0))
    core, _ = raster_integral(planet, AnnulusRegion(0, 0.7, 6.0), mean=False)
    assert floor.base.lower <= core <= floor.base.upper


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
