"""Check the sky constraints and the separation of fitting from verification.

All optical fixtures use one 16 by 16 pupil. One free strip suffices except
for the two-coordinate clipping test. All numerical references use the
unit square or a prescribed linear transmission.
"""

import dataclasses
import math
from types import SimpleNamespace
from unittest.mock import patch

import ineedvalidation as vv
import numpy as np
import pytest
from design_oracles import raster_integral
from hwoutils import PrecisionError
from hwoutils.testing import ulps
from optixstuff import Outline
from optixstuff.placement import Segment

import physicaloptix.design._host_lp as host_lp
from physicaloptix.design import (
    AnnulusRegion,
    FitPolicy,
    LatticeApodizer,
    LeakageCap,
    Prescription,
    Problem,
    RectangleRegion,
    SamplingPlan,
    StripApodizer,
    ThroughputFloor,
    field_margin,
    solve,
    square_outline,
)
from physicaloptix.design._fit import fit_nodes, polygon_rows
from physicaloptix.design.pupil import final_pupil

PLAN = SamplingPlan(16)
POLICY = FitPolicy(plan=PLAN, field_margin=0.5, margin_basis="half the field radius")
DC = LeakageCap("dc", "max", RectangleRegion(-0.1, 0.1, -0.1, 0.1), 0.25, 0.025)


def _square(*, strips=1, fixed=None, entrance=None):
    """Make a square pupil with free strips and optional fixed transmission.

    Args:
        strips: Number of mirrored pairs.
        fixed: Additional pupil drawing.
        entrance: Alternative entrance outline in meters.

    Returns:
        A unit diameter prescription.
    """
    stages = (("free", StripApodizer(np.ones(strips))),)
    if fixed is not None:
        stages += (("fixed", fixed),)
    if entrance is None:
        entrance = square_outline(0.5)
    return Prescription(entrance, stages, 500.0, 1.0)


@vv.case("design-fixed-stop-program", "code-verification", basis="exact-algebra")
def test_field_budget_and_policy():
    """Fails if accepting the witness peak spends the intensity reserve.

    For a root limit of ten, adding 0.7 in phase at the tolerated
    maximum must leave intensity 90. Allow eight roundings across the
    square roots, scaling and final square.
    """
    margin = field_margin(100.0, 10.0, 0.7)
    assert round(margin, 5) == 0.87003
    worst = (math.sqrt(102.0) * margin + 0.7) ** 2
    np.testing.assert_array_max_ulp(worst, 90.0, maxulp=8)
    for error in (math.sqrt(0.9), 1.0, math.inf, -1.0):
        with pytest.raises(ValueError):
            field_margin(1.0, 0.1, error)
    for change in (
        {"field_margin": 0.0},
        {"node_pitch_lod": math.nan},
        {"witness_tolerance": -1.0},
        {"max_rounds": 0},
        {"plan": SamplingPlan(0)},
        {"margin_basis": ""},
    ):
        with pytest.raises(ValueError):
            dataclasses.replace(POLICY, **change)


@vv.case("design-fixed-stop-program", "code-verification", basis="exact-algebra")
def test_closed_region_nodes():
    """Fails if a lattice, edge, corner or circular seam is uncovered.

    The fixtures avoid integer pitch multiples on the edges and circles.
    Eight roundings at the largest coordinate cover the norm, translation
    and inward rounding needed to keep boundary samples in the region.
    """
    pitch_lod = 0.25
    box = RectangleRegion(0.12, 0.93, -0.73, 0.14)
    points = fit_nodes(box, pitch_lod)
    assert np.all(box.contains(*points.T))
    pairs = set(map(tuple, points))
    assert len(points) == len(pairs)
    for x in (0.25, 0.5, 0.75):
        for y in (-0.5, -0.25, 0.0):
            assert (x, y) in pairs
    for x in (0.12, 0.93):
        assert (x, -0.73) in pairs and (x, 0.14) in pairs
        edge = points[points[:, 0] == x, 1]
        assert np.max(np.diff(np.sort(edge))) <= pitch_lod
    for y in (-0.73, 0.14):
        edge = points[points[:, 1] == y, 0]
        assert np.max(np.diff(np.sort(edge))) <= pitch_lod

    for inner_lod in (0.0, 0.41):
        ring = AnnulusRegion(inner_lod, 1.07, 2.1, -0.37)
        nodes = fit_nodes(ring, pitch_lod)
        assert np.all(ring.contains(*nodes.T))
        assert (2.75, -0.5) in set(map(tuple, nodes))
        dx, dy = nodes.T - np.array([[2.1], [-0.37]])
        for radius_lod in (inner_lod, 1.07):
            if radius_lod == 0:
                assert np.count_nonzero((dx == 0) & (dy == 0)) == 1
                continue
            boundary = abs(np.hypot(dx, dy) - radius_lod) <= ulps(8, 3.17)
            angles = np.sort(np.arctan2(dy[boundary], dx[boundary]))
            assert len(angles) > 1
            gaps = np.diff(angles, append=angles[0] + math.tau)
            assert max(gaps) * radius_lod <= pitch_lod


@vv.case("design-fixed-stop-program", "code-verification", basis="exact-algebra")
def test_inscribed_octagon():
    """Fails if a polygon corner lies outside the allowed field disc.

    The octagon has a vertex at pi/8, and a unit vector at pi/4
    violates the diagonal side despite satisfying both axial bounds.
    Allow eight roundings for trigonometry and two-term dot products.
    """
    rows = polygon_rows(np.array([[1.0, 1.0j]]), 1.0, 4)
    vertex = (math.cos(math.pi / 8), math.sin(math.pi / 8))
    np.testing.assert_array_max_ulp(np.max(abs(rows @ vertex)), 1.0, maxulp=8)
    assert np.max(abs(rows @ np.full(2, math.sqrt(0.5)))) > 1


@pytest.mark.float64_only(reason="near-null response in complex128")
@vv.case("design-fixed-stop-program", "code-verification", basis="mutation")
def test_weak_imaginary_sidelobe_beside_bright_center():
    """Fails if a bright real center hides the imaginary part of a null.

    A linear horizontal ramp with slope 1e-9 has a purely imaginary
    first harmonic of magnitude slope / (2 n sin(pi/n)), by differentiating
    the geometric series at its first zero. Allow ten ppm for cancellation
    of unit amplitudes down to 1.6e-10. At this depth the camera pad alone
    prevents confirmation of the fit, even for feasible node values.
    """
    ramp = LatticeApodizer([1 - 1e-9, 1.0] * 2, 2, "none", (True,) * 4)
    side = RectangleRegion(1 - 1e-12, 1 + 1e-12, -0.001, 0.001)
    caps = (
        dataclasses.replace(DC, limit=9.0, allowance=0.9),
        LeakageCap("side", "max", side, 4e-20, 4e-21),
    )
    solved, record = solve(
        _square(fixed=ramp),
        Problem(caps, "free"),
        dataclasses.replace(POLICY, max_rounds=1),
    )
    harmonic = 1e-9 / (32 * np.sin(np.pi / 16))
    coefficient = float(solved.stage("free").coeffs[0])
    assert coefficient * harmonic == pytest.approx(
        1e-10 * math.cos(math.pi / 8), rel=1e-5, abs=0
    )
    assert dict(record.forward_peak)["side"] <= 1e-20
    assert record.outcome == "fit_not_reproduced"
    assert (
        dict(record.fit_model_interval)["side"].upper > dict(record.fit_bound)["side"]
    )


@pytest.mark.float64_only(reason="peak enclosure at a constrained node")
@vv.case("design-fixed-stop-program", "code-verification", basis="exact-algebra")
def test_existing_witness_can_converge_with_tighter_padding():
    """Fails if the peak search stalls before tightening an existing DC node.

    A uniform square peaks at its transmission squared. With 256 sides,
    the squared apothem leaves about 0.00015 of slack. At harmonic degree
    18, padding to 2048 charges over 0.0015 in intensity, while 8192
    costs less than 0.0001. A tighter enclosure can confirm the fit
    without an additional program or another propagated pupil.
    """
    box = RectangleRegion(-1.0, 1.0, -1.0, 1.0)
    cap = LeakageCap("dc", "max", box, 4.0, 0.4)
    policy = dataclasses.replace(POLICY, witness_tolerance=0.0)
    _, fit = solve(_square(), Problem((cap,), "free"), policy, polygon_m=128)
    interval = dict(fit.fit_model_interval)["dc"]
    assert interval.lower <= math.cos(math.pi / 256) ** 2 <= interval.upper <= 1
    assert fit.outcome == "met_on_fit_model"
    assert (fit.rounds, fit.round_status) == (1, "converged")
    assert dict(fit.witness_nodes)["dc"] == ()


@pytest.mark.float64_only(reason="field pad comparable to the target amplitude")
@vv.case("design-fixed-stop-program", "code-verification", basis="mutation")
def test_peak_slack_at_an_existing_node_stalls():
    """Fails if re-adding DC spends all rounds or a loose enclosure is accepted.

    The square pupil peaks at DC, already on the lattice. The octagon's
    apothem is below the target but adding the absolute camera pad to it
    takes the upper bound over the target even at maximum padding.
    """
    cap = dataclasses.replace(DC, limit=4e-18, allowance=4e-19)
    _, fit = solve(_square(), Problem((cap,), "free"), POLICY)
    assert dict(fit.forward_peak)["dc"] < dict(fit.fit_bound)["dc"]
    assert dict(fit.fit_bound)["dc"] < dict(fit.fit_model_interval)["dc"].upper
    assert fit.outcome == "fit_not_reproduced"
    assert (fit.rounds, fit.round_status, dict(fit.witness_nodes)["dc"]) == (
        1,
        "stalled",
        (),
    )


@pytest.mark.float64_only(reason="core integral and LP diagnostics")
@vv.case("design-fixed-stop-program", "code-verification", basis="exact-algebra")
def test_floor_is_measured_separately_from_mean_surrogate():
    """Fails if a floor affects the fit or a mean is reported as a fitted mean.

    A uniform screen peaks at the origin. The inscribed square permits
    0.25 / sqrt(2) there. Allow eight roundings for the square side and
    scalar division. The autocorrelation integral checks the displaced core.
    """
    design = _square()
    mean = dataclasses.replace(DC, statistic="mean")
    floor = ThroughputFloor("core", 1.0, 0.8, 0.08)
    far = ThroughputFloor("far", 5.0, 0.8, 0.08)
    for requirements in ((mean,), (mean, floor, far)):
        solved, record = solve(
            design, Problem(requirements, "free"), POLICY, polygon_m=2
        )
        assert record.outcome == "met_on_fit_model"
        assert record.round_status == "converged"
        assert record.polygon_m == 2
        np.testing.assert_array_max_ulp(
            record.inscribed_radius_factor, math.sqrt(0.5), maxulp=2
        )
        assert "stricter" in dict(record.constraint_reduction)["dc"]
        assert "maximum" in dict(record.constraint_reduction)["dc"]
        np.testing.assert_array_max_ulp(
            record.objective_value, math.sqrt(1 / 32), maxulp=8
        )
        interval = dict(record.fit_model_interval)["dc"]
        assert interval.lower <= 1 / 32 <= interval.upper
    assert "verification-only" in dict(record.constraint_reduction)["core"]
    assert dict(record.fit_throughput)["far"] is None
    assert dict(record.floor_failures)["far"] == "source_reach"
    pupil = final_pupil(solved, PLAN, source_lod=(1.0, 0.0))
    reference, _ = raster_integral(pupil, AnnulusRegion(0, 0.7, 1.0), mean=False)
    measured = dict(record.fit_throughput)["core"]
    assert measured.lower <= reference <= measured.upper < floor.minimum
    with pytest.raises(ValueError, match="unsupported requirement"):
        solve(design, Problem((DC, SimpleNamespace(name="other")), "free"), POLICY)
    with pytest.raises(ValueError, match="cover region"):
        distant = dataclasses.replace(DC, region=AnnulusRegion(3, 5))
        solve(design, Problem((distant,), "free"), POLICY)


@pytest.mark.float64_only(reason="deep limits and double precision LP scaling")
@vv.case("design-fixed-stop-program", "code-verification", basis="mutation")
def test_invalid_scale_and_impossible_infeasibility():
    """Fails if a model error or a false infeasibility is accepted.

    The origin satisfies every finite signed row with unit right hand
    side. The tiny DC limit would create a coefficient larger than 1e16.
    """
    design = _square()
    tiny = dataclasses.replace(DC, limit=1e-34, allowance=1e-36)
    with patch.object(host_lp, "linprog") as dispatch:
        _, record = solve(design, Problem((tiny,), "free"), POLICY)
        assert record.outcome == "solver_failure"
        assert record.raw_vector is record.objective_value is None
        assert "model error" in record.solver_message
        for bad in (np.nan, np.inf):
            failure = host_lp.solve_box_lp(np.array([-1.0]), np.array([[bad]]))
            assert failure.status == "failure"
        dispatch.assert_not_called()
        for message in ("HiGHS Status 2: Model error", "infeasible"):
            dispatch.return_value = SimpleNamespace(status=2, message=message)
            returned, record = solve(design, Problem((DC,), "free"), POLICY)
            assert returned is design
            assert record.outcome == "solver_failure"
            assert message in record.solver_message


@pytest.mark.float64_only(reason="a 5e-11 clipping displacement")
@vv.case("design-fixed-stop-program", "code-verification", basis="mutation")
def test_stored_primal_after_clipping():
    """Fails if the unconverted vector supplies any reported primal value.

    At DC the two half-area modes give the scaled row [2, 1e6].
    The raw negative entry cancels 5e-5 of excess. The stored point
    meets the circular bound but violates the inscribed square. Allow
    sixteen roundings at unit row scale for normalization and subtraction.

    Also fails if a point within the solver's own scaling error of a unit
    row is refused: an excess of 5e-10 is above the tolerance handed to
    the solver and below the accepted row excess.
    """
    design = _square(strips=2, fixed=StripApodizer([2e-6, 1.0]))
    cap = dataclasses.replace(DC, limit=2e-12, allowance=2e-13)
    raw = np.array([0.500025, -5e-11])
    result = host_lp.HostLP("optimal", "injected", raw, -0.25)
    with patch.object(host_lp, "solve_box_lp", return_value=result):
        solved, record = solve(design, Problem((cap,), "free"), POLICY, polygon_m=2)
    raw[:] = 0
    np.testing.assert_array_equal(record.raw_vector, [0.500025, -5e-11])
    np.testing.assert_array_equal(solved.stage("free").coeffs, [0.500025, 0.0])
    assert record.coefficient_bounds == (0.0, 0.500025)
    assert abs(record.scaled_row_excess - 5e-5) <= ulps(16, 1.0)
    expected = 0.500025 / 500001
    np.testing.assert_array_max_ulp(record.objective_value, expected, maxulp=16)
    np.testing.assert_array_max_ulp(record.duality_gap, 0.25 - expected, maxulp=16)
    assert dict(record.fit_model_interval)["dc"].upper < dict(record.fit_bound)["dc"]
    assert record.scaled_row_excess > record.feasibility_tolerance
    assert record.outcome == "fit_not_reproduced"
    assert record.round_status == "stalled"
    noisy = host_lp.HostLP(
        "optimal", "injected", np.array([0.5 * (1 + 5e-10), 0.0]), -0.25
    )
    with patch.object(host_lp, "solve_box_lp", return_value=noisy):
        _, accepted = solve(design, Problem((cap,), "free"), POLICY, polygon_m=2)
    assert host_lp.FEASIBILITY_TOLERANCE < accepted.scaled_row_excess
    assert accepted.scaled_row_excess < accepted.feasibility_tolerance
    assert accepted.outcome == "met_on_fit_model"


@pytest.mark.float64_only(reason="double precision pupil modes and objective")
@vv.case("design-fixed-stop-program", "code-verification", basis="mutation")
def test_degenerate_optics_are_identified_before_dispatch():
    """Fails if an undefined normalization or a signed mode reaches the LP.

    Two identical squares with opposite orientations cancel exactly.
    The zero and signed stacks isolate the objective and mode checks
    from the response of a downstream stop.
    """
    corners = [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)]
    forward = [Segment(corners[i - 1], p) for i, p in enumerate(corners)]
    backward = [Segment(p, corners[i - 1]) for i, p in enumerate(corners)][::-1]
    empty = Outline.from_loops([forward, backward], unit="m", frame="pupil")
    problem = Problem((DC,), "free")
    with patch.object(host_lp, "linprog") as dispatch, np.errstate(all="raise"):
        with pytest.raises(ValueError, match=r"empty.*entrance"):
            solve(_square(entrance=empty), problem, POLICY)
        with pytest.raises(ValueError, match="empty objective"):
            solve(_square(strips=0), problem, POLICY)
        with pytest.raises(ValueError, match="opaque downstream stop"):
            solve(_square(fixed=StripApodizer([0.0])), problem, POLICY)
        modes = np.zeros((1, 16, 16))
        with patch.object(StripApodizer, "modes", return_value=modes):
            with pytest.raises(ValueError, match="objective weight"):
                solve(_square(), problem, POLICY)
            modes.fill(1)
            modes[0, 0, 0] = -1.0
            with pytest.raises(ValueError, match="nonnegative"):
                solve(_square(), problem, POLICY)
        for value in (0j, complex(1.0, math.nan)):
            response = SimpleNamespace(G=np.full((1, 1, 16, 16), value))
            with patch(
                "physicaloptix.design._fit.linearize",
                return_value=SimpleNamespace(response=response),
            ):
                with pytest.raises(
                    ValueError, match="zero or nonfinite field response"
                ):
                    solve(_square(), problem, POLICY)
        dispatch.assert_not_called()


@pytest.mark.float32_only(reason="fitting requires double precision")
@vv.case("design-fixed-stop-program", "code-verification", basis="mutation")
def test_fit_requires_double_precision():
    """Fails if a narrow field is widened after losing optical precision."""
    with pytest.raises(PrecisionError):
        solve(_square(), Problem((DC,), "free"), POLICY)
