"""Independent continuum references and failure controls for sampled designs."""

import dataclasses
import math
from fractions import Fraction
from itertools import product
from unittest.mock import patch

import ineedvalidation as vv
import numpy as np
import pytest
from design_oracles import square_mean
from hwoutils.provenance import stamp_tree
from hwoutils.testing import ulps
from optixstuff import Outline
from optixstuff.placement import Segment
from scipy.optimize import brentq
from scipy.special import eval_chebyt, j0, j1, roots_legendre

from physicaloptix.design import (
    AbstractFocalDrawing,
    AnnulusRegion,
    CameraPolicy,
    CameraRecord,
    DiscOcculter,
    ImageStatistic,
    Interval,
    Ladder,
    LeakageCap,
    Prescription,
    Problem,
    RectangleRegion,
    SamplingPlan,
    StripApodizer,
    ThroughputFloor,
    circular_outline,
    evaluate,
    square_outline,
    verify,
)
from physicaloptix.design._failure import Failure, MeasurementError
from physicaloptix.design.camera import build_interpolants
from physicaloptix.design.integrate import region_mean
from physicaloptix.design.pupil import replay_pupil
from physicaloptix.design.verify import requirement_verdict

BAND = RectangleRegion(1.36, 1.52, -0.14, 0.14)
MEAN = RectangleRegion(0.601, 1.501, -1.501, 1.501)
AXES = ("n_pupil", "mask_samples_per_lod")
MEASURE = "physicaloptix.design.measure."


def _square(amplitude=None):
    """Make an open square with an optional uniform attenuator.

    Args:
        amplitude: Real field multiplier downstream of the entrance.

    Returns:
        Unit square in diameter coordinates.
    """
    stages = () if amplitude is None else (("strip", StripApodizer([amplitude])),)
    return Prescription(square_outline(0.5), stages, 500.0, 1.0)


def _lyot():
    """Build a concentric train with three hard boundaries.

    Returns:
        Circular entrance, opaque disc and smaller circular stop.
    """
    stages = (("spot", DiscOcculter(1.5)), ("stop", circular_outline(0.4)))
    return Prescription(circular_outline(0.5), stages, 500.0, 1.0)


@vv.case("design-sampling-ladder", "code-verification", basis="exact-algebra")
def test_standard_roles_and_active_axes():
    """Fails if an axis changes another, the corner is omitted or a base repeats.

    Only construct the large plan graph. No optical raster is allocated.
    """
    design = _lyot()
    base = SamplingPlan(2048, 128.0, pupil_offset_px=(0.5, -0.25), pupil_guard_px=2)
    ladder = Ladder.standard(design, base)
    pupils = tuple(dataclasses.replace(base, n_pupil=n) for n in (512, 1024, 2048))
    masks = tuple(
        dataclasses.replace(base, mask_samples_per_lod=d) for d in (32.0, 64.0, 128.0)
    )
    corner = dataclasses.replace(base, n_pupil=1024, mask_samples_per_lod=64.0)
    check = dataclasses.replace(
        base, pupil_offset_px=(0.87, -0.25 + 0.21), pupil_guard_px=3
    )
    assert ladder == Ladder(
        base, ((AXES[0], pupils), (AXES[1], masks)), ((AXES, corner),), check
    )
    assert len(ladder.plans()) == len(set(ladder.plans())) == 7
    assert set(ladder.plans()) == {*pupils, *masks, corner, check}
    single = Ladder.standard(_square(), base, levels=4)
    assert single.plans() == (dataclasses.replace(base, n_pupil=256), *pupils, check)
    assert single.corners == ()
    with pytest.raises(ValueError, match="axes"):
        verify(design, Problem(()), single)
    for names in ((), ("n_pupil", "n_pupil"), (*AXES, "wavelength")):
        with patch.object(Prescription, "numerical_axes", return_value=names):
            with pytest.raises(ValueError, match="axis"):
                Ladder.standard(design, base)


@vv.case("design-sampling-ladder", "code-verification", basis="mutation")
def test_reject_invalid_graph_and_repeated_operators():
    """Fails if repeated, inexact or irrelevant changes count as refinement."""
    design = _lyot()
    base = SamplingPlan(128, 16.0)
    for levels in (0, 2, 3.5):
        with pytest.raises(ValueError, match="levels"):
            Ladder.standard(design, base, levels=levels)
    for plan in (
        SamplingPlan(126),
        SamplingPlan(0),
        SamplingPlan(128, math.inf),
        SamplingPlan(128, 0.0),
        SamplingPlan(128, math.ulp(0.0)),
        SamplingPlan(128, pupil_guard_px=-1),
        SamplingPlan(128, pupil_offset_px=(math.nan, 0.0)),
    ):
        with pytest.raises(ValueError):
            Ladder.standard(design, plan)
    # Window half sizes 0.6 and 1.2 both round to one sample.
    with pytest.raises(ValueError, match="distinct"):
        Ladder.standard(design, SamplingPlan(128, 0.8))
    ladder = Ladder.standard(design, base)
    pupil, mask = ladder.axes
    coarse, middle, _ = pupil[1]
    for row in (
        (base, base, base),
        (middle, coarse, base),
        (coarse, SamplingPlan(63, 16.0), base),
        (coarse, middle, dataclasses.replace(base, pupil_guard_px=1)),
    ):
        with pytest.raises(ValueError, match="standard"):
            dataclasses.replace(ladder, axes=((AXES[0], row), mask))
    with pytest.raises(ValueError, match="axis"):
        dataclasses.replace(ladder, axes=(pupil, pupil))
    for corners in ((), ((AXES, middle),)):
        with pytest.raises(ValueError, match="standard"):
            dataclasses.replace(ladder, corners=corners)
    for check in (
        dataclasses.replace(ladder.check, pupil_guard_px=0),
        dataclasses.replace(ladder.check, pupil_offset_px=(1.0, 0.0)),
    ):
        with pytest.raises(ValueError, match="standard"):
            dataclasses.replace(ladder, check=check)


@vv.case("design-identity", "code-verification", basis="mutation")
def test_problem_stamp_distinguishes_region_geometry():
    """Fails if a ring and box with the same four numbers share an identity."""
    values = (1.0, 2.0, 3.0, 4.0)
    cap = LeakageCap("hole", "mean", RectangleRegion(*values), 0.1, 0.01)
    ring = dataclasses.replace(cap, region=AnnulusRegion(*values))
    assert Problem((cap,)).stamp() != Problem((ring,)).stamp()


def _reading(lower, upper=None):
    """Build a synthetic camera reading with identical order enclosures.

    Args:
        lower: Lower endpoint or point value.
        upper: Optional upper endpoint.

    Returns:
        Statistic with exact zero camera residual.
    """
    interval = Interval(lower, lower if upper is None else upper)
    camera = CameraRecord(1, 8, 0.0, 0.0, None, None, None, 0.0, (), interval, None)
    return ImageStatistic(interval, None, camera)


@vv.case("design-status-rule", "code-verification", basis="exact-algebra")
def test_corner_multipliers_and_sum():
    """Fails if a mixed error is missed, charged twice or added in quadrature.

    Use unit residual at the fine corner. Reciprocal first powers leave one
    unit, second powers nine, and coarsening factors three and two leave two.
    The unequal factors exercise only the arithmetic on synthetic readings.
    """
    cap = LeakageCap("peak", "max", BAND, 100.0, 10.0)
    for p, q, corner, expected in (
        (2, 2, 3, 0),
        (2, 2, 4, 1),
        (4, 4, 16, 9),
        (3, 2, 6, 2),
    ):
        axes = (
            (AXES[0], tuple(map(_reading, (p**2, p, 1)))),
            (AXES[1], tuple(map(_reading, (q**2, q, 1)))),
        )
        result = requirement_verdict(
            cap,
            axes,
            ((AXES, _reading(corner)),),
            _reading(1),
            problem_stamp="synthetic",
        )
        terms = dict(result.error_terms)
        assert terms["interaction:n_pupil:mask_samples_per_lod"] == expected
        assert ("interaction_charged" in result.flags) == bool(expected)
        assert "check_charged" not in result.flags
        assert result.error == (p**2 - p + q**2 - q) / 2 + expected
    # Every one of the four half widths contributes even on a flat ladder.
    reading = _reading(1, 3)
    axes = tuple((name, (reading,) * 3) for name in AXES)
    result = requirement_verdict(
        cap, axes, ((AXES, reading),), reading, problem_stamp="synthetic"
    )
    assert tuple(dict(result.error_terms).values()) == (1, 1, 4, 2)
    assert result.error == 8 and result.uncertainty == 10
    assert result.status == "pass"


@vv.case("design-status-rule", "code-verification", basis="exact-algebra")
def test_phase_charge_and_missing_roles():
    """Fails if a high offset vetoes a cap or obscures an earlier failure."""
    cap = LeakageCap("peak", "max", BAND, 10.0, 1.0)
    readings = (_reading(10, 12), _reading(8.5, 9.5), _reading(7.75, 8.25))
    axes = (("n_pupil", readings),)
    result = requirement_verdict(
        cap, axes, (), _reading(11.5, 12.5), problem_stamp="synthetic"
    )
    assert result.status == "unresolved" and "check" in result.reason
    assert result.error_terms == (("n_pupil", 1.75), ("check", 4.75))
    assert result.error == 6.5 and result.uncertainty == 7
    assert result.flags == ("check_charged",)
    assert result.axis_errors[0].signed_changes == (-2, -1)
    assert result.axis_errors[0].widths == (2, 1, 0.5)
    assert result.axis_errors[0].branch == "contracting"
    high = (("n_pupil", (_reading(20),) * 3),)
    assert (
        requirement_verdict(
            cap, high, (), _reading(22), problem_stamp="synthetic"
        ).status
        == "fail"
    )
    bad = (("n_pupil", (Failure("order_exhausted", {"max_order": 3}), *readings[1:])),)
    for row, corner, check, reason in (
        (bad, (), Failure("orders_disagree", {}), "order_exhausted"),
        (
            axes,
            ((AXES, Failure("probe_exceeded", {})),),
            readings[-1],
            "probe_exceeded",
        ),
        (axes, (), Failure("nonfinite", {}), "nonfinite"),
        (axes, (), None, "missing"),
    ):
        unknown = requirement_verdict(
            cap, row, corner, check, problem_stamp="synthetic"
        )
        assert (unknown.status, unknown.evidence, unknown.reason) == (
            "unknown",
            "none",
            reason,
        )
        assert unknown.continuum is unknown.error is unknown.uncertainty is None
        assert unknown.problem_stamp == "synthetic"
        if row is bad:
            assert unknown.detail == {"max_order": 3}


@vv.case("design-status-rule", "code-verification", basis="mutation")
def test_between_node_peak_charges_every_interval():
    """Fails if only grid intensities enter the refinement differences.

    A separable degree-96 field has a known off-grid witness. Scale the
    grid peak to each plan's intensity and enclose using the second
    derivative interpolation bound on both axes. Comparing only point
    readings would lose enough width to pass the cap.
    """
    n = 4096

    def field(t):
        """Evaluate one factor of the field.

        Args:
            t: Chart angle in radians.

        Returns:
            Real field factor.
        """
        return np.sin(t) ** 2 * eval_chebyt(
            94, 0.995 * (np.cos(t) + np.sin(math.pi / n))
        )

    grid = np.max(abs(field(math.tau * np.arange(n) / n)))
    witness = abs(field(math.pi / 2 + math.pi / n))
    cap = LeakageCap("peak", "max", BAND, 1.0102, 0.1)
    ratio = (1 - (math.pi * 96 / n) ** 2) ** -2
    assert 0.92 * ratio + 0.08 < cap.limit < (witness / grid) ** 4 <= ratio
    row = tuple(_reading(g, g * ratio) for g in (0.68, 0.84, 0.92))
    result = requirement_verdict(
        cap, (("n_pupil", row),), (), row[-1], problem_stamp="synthetic"
    )
    assert result.status == "unresolved"
    assert result.continuum.upper >= (witness / grid) ** 4
    assert result.error > 0.08 and result.uncertainty > cap.allowance


@pytest.mark.float64_only(reason="continuous leakage and source replay")
@vv.case("design-requirement-controls", "code-verification", basis="mutation")
def test_shared_replays_and_probes():
    """Fails if a source is translated, a box is rebuilt or a witness goes unchecked.

    Use one square and one concentric ring with the same bounding box.
    A small valid transform misses the width target without invalidating
    an enclosure.
    """
    square = RectangleRegion(-1.0, 1.0, -1.0, 1.0)
    ring = AnnulusRegion(0.5, 1.0)
    problem = Problem(
        (
            LeakageCap("mean", "mean", square, 1.5, 0.1),
            LeakageCap("peak", "max", ring, 1.5, 0.1),
            LeakageCap("other", "mean", BAND, 0.1, 0.01),
            ThroughputFloor("near", 0.0, 0.5, 0.05),
            ThroughputFloor("far", 2.0, 0.5, 0.05),
        )
    )
    plan = SamplingPlan(64)
    design = _square()
    policy = CameraPolicy(padded_lengths=(512,), width_divisor=1000.0)
    with (
        patch.object(Prescription, "draw", wraps=design.draw) as draw,
        patch(MEASURE + "replay_pupil", wraps=replay_pupil) as replays,
        patch(MEASURE + "build_interpolants", wraps=build_interpolants) as boxes,
    ):
        measurement = evaluate(design, problem, plan, policy=policy)
    draw.assert_called_once_with(plan)
    assert [call.kwargs["source_lod"] for call in replays.call_args_list] == [
        (0, 0),
        (0, 0),
        (2, 0),
    ]
    assert boxes.call_count == 4
    assert not measurement.failures
    assert measurement.entrance_peak == measurement.entering_energy_diam2 == 1
    same = evaluate(design, Problem(problem.requirements[:1]), plan, policy=policy)
    assert same.statistics == measurement.statistics[:1]
    assert measurement.prescription_stamp == design.stamp()
    assert measurement.plan_stamp == stamp_tree(dataclasses.astuple(plan))
    assert measurement.camera_stamp == stamp_tree(dataclasses.astuple(policy))
    results = dict(measurement.statistics)
    assert set(results["mean"].camera.probe_points) == set(
        product((-1, 0, 1), repeat=2)
    )
    peak = results["peak"]
    assert peak.witness_lod in peak.camera.probe_points
    for r in (0.5, 1.0):
        assert {(r, 0), (-r, 0), (0, r), (0, -r)} <= set(peak.camera.probe_points)
    assert (2.7, 0) in results["far"].camera.probe_points
    for value in results.values():
        camera = value.camera
        assert (
            camera.probe_residual_field
            <= camera.pad_field / 10 + camera.remainder_field
        )
    assert peak.width > 0.1 / policy.width_divisor
    decision = requirement_verdict(
        problem.requirements[1],
        (("n_pupil", (peak,) * 3),),
        (),
        peak,
        problem_stamp=problem.stamp(),
        policy=policy,
    )
    assert "width_target_missed" in decision.flags
    assert "non_default_policy" in decision.flags
    assert decision.status == "pass"


@pytest.mark.float64_only(reason="real camera failures on a double precision pupil")
@vv.case("design-requirement-controls", "code-verification", basis="mutation")
def test_scoped_camera_failures_and_exceptions():
    """Fails if schedule failure erases other results or hides unexpected errors."""
    design, plan = _square(), SamplingPlan(64)
    problem = Problem(
        (
            LeakageCap("small", "mean", BAND, 0.1, 0.01),
            LeakageCap("peak", "max", BAND, 0.1, 0.01),
            LeakageCap("wide", "mean", MEAN, 0.1, 0.01),
        )
    )
    for policy, expected in (
        (
            CameraPolicy(max_order=12, padded_lengths=(2,)),
            {"peak": "padding_exhausted", "wide": "order_exhausted"},
        ),
        (CameraPolicy(retained_degrees=()), {"peak": "degree_exhausted"}),
    ):
        measurement = evaluate(design, problem, plan, policy=policy)
        assert {name: code for name, code, _ in measurement.failures} == expected
        absent = {name for name, stat in measurement.statistics if stat is None}
        assert absent == set(expected)
        assert all(detail for _, _, detail in measurement.failures)
    one = Problem(problem.requirements[:1])
    camera = dict(evaluate(design, one, plan).statistics)["small"].camera
    over = 1.01 * (camera.pad_field / 10 + camera.remainder_field)
    for value, reason in ((over, "probe_exceeded"), (math.nan, "nonfinite")):
        with patch(MEASURE + "probe_residual", return_value=value):
            measurement = evaluate(design, one, plan)
        assert measurement.statistics == (("small", None),)
        assert measurement.failures[0][:2] == ("small", reason)
        if math.isnan(value):
            assert measurement.as_dict()["failures"][0][2]["residual"] is None
    detail = {"entrance_peak": 0.0, "entering_energy_diam2": 0.0}
    mixed = Problem(
        (
            *one.requirements,
            ThroughputFloor("far", 40.0, 0.5, 0.05),
            ThroughputFloor("near", 2.0, 0.5, 0.05),
        )
    )
    with patch(
        MEASURE + "prepare_pupil",
        side_effect=MeasurementError("invalid_normalization", detail),
    ) as prepare:
        evaluate(design, Problem((mixed.requirements[1],)), plan)
        prepare.assert_not_called()
        failed = evaluate(design, mixed, plan)
    prepare.assert_called_once_with(design, plan)
    assert [(name, code) for name, code, _ in failed.failures] == [
        ("small", "invalid_normalization"),
        ("far", "source_reach"),
        ("near", "invalid_normalization"),
    ]
    failure = failed.failures[0]
    detail["entrance_peak"] = 1.0
    assert failure[1] == "invalid_normalization" and failure[2]["entrance_peak"] == 0
    for function, error in (
        ("prepare_pupil", ValueError),
        ("replay_pupil", ValueError),
        ("build_interpolants", RuntimeError),
    ):
        with patch(MEASURE + function, side_effect=error("unexpected")):
            with pytest.raises(error, match="unexpected"):
                evaluate(design, one, plan)
    shifted = dataclasses.replace(plan, pupil_offset_px=(0.5, 0.0))
    clipped = evaluate(design, one, shifted)
    assert clipped.failures[0][:2] == ("small", "pupil_clipped")
    assert clipped.failures[0][2]["n_raster"] == 64
    for function, error in (
        ("replay_pupil", ValueError("invalid_normalization", detail)),
        ("build_interpolants", ValueError("field coefficients must be finite")),
    ):
        with patch(MEASURE + function, side_effect=error):
            with pytest.raises(ValueError) as malformed:
                evaluate(design, one, plan)
        assert malformed.value is error


@pytest.mark.float64_only(reason="distinguish independent order intervals")
@vv.case("design-requirement-controls", "code-verification", basis="mutation")
def test_disjoint_orders_cannot_decide():
    """Fails if the second order replaces the first or expands it into a hull."""

    def change_check(pair, region):
        """Move only the second order of one region outside the first.

        Args:
            pair: Two field polynomials.
            region: Sky box under test.

        Returns:
            Statistic with a wide or disjoint check interval.
        """
        statistic = region_mean(pair, region)
        interval = Interval(2, 3) if region == BAND else Interval(0, 3)
        camera = dataclasses.replace(statistic.camera, second_interval=interval)
        return dataclasses.replace(statistic, camera=camera)

    design = _square()
    problem = Problem(
        (
            LeakageCap("disjoint", "mean", BAND, 0.1, 0.01),
            LeakageCap("overlap", "mean", MEAN, 0.02, 0.001),
        )
    )
    with patch(MEASURE + "region_mean", side_effect=change_check):
        record = verify(
            design,
            problem,
            Ladder.standard(design, SamplingPlan(128)),
            policy=CameraPolicy(width_divisor=8.0),
        )
    assert all("non_default_policy" in v.flags for v in record.verdicts)
    bad, good = record.verdicts
    assert (bad.status, bad.evidence, bad.reason) == (
        "unknown",
        "none",
        "orders_disagree",
    )
    assert "orders_disagree" in bad.flags
    assert bad.detail["second_lower"] == 2
    assert bad.detail["second_upper"] == 3
    assert good.status == "pass" and good.base.upper < good.limit
    for measurement in record.measurements:
        assert dict(measurement.statistics)["disjoint"] is None
        assert measurement.failures[0][:2] == ("disjoint", "orders_disagree")


@pytest.mark.float64_only(reason="double precision sky integration")
@vv.case("design-sampling-ladder", "solution-verification", refined_parameter="n_pupil")
def test_coarsest_reach_is_scoped_to_each_requirement():
    """Fails if the base admits a distant core or one failure vetoes a valid mean.

    The far corner exceeds eight despite each coordinate fitting separately.
    """
    problem = Problem(
        (
            LeakageCap("mean", "mean", MEAN, 0.02, 0.0008),
            ThroughputFloor("source", 12.0, 0.7, 0.06),
            LeakageCap(
                "corner", "mean", RectangleRegion(5.0, 6.0, 5.0, 6.0), 0.1, 0.01
            ),
        )
    )
    design = _square()
    small = SamplingPlan(128)
    record = verify(design, problem, Ladder.standard(design, small))
    assert record.statuses() == {
        "mean": "pass",
        "source": "unknown",
        "corner": "unknown",
    }
    assert [v.reason for v in record.verdicts[1:]] == ["source_reach", "region_reach"]
    issues = record.measurements[0].failures
    assert issues[0][2] == {"reach_lod": 12.7, "limit_lod": 8}
    assert issues[1][2] == {"reach_lod": math.hypot(6, 6), "limit_lod": 8}
    assert record.verdicts[1].detail == issues[0][2]
    assert record.as_dict()["verdicts"][1]["detail"] == {
        "reach_lod": 12.7,
        "limit_lod": 8,
    }
    assert not record.measurements[1].failures
    assert (
        record.verdicts[1].base
        == dict(record.measurements[2].statistics)["source"].interval
    )
    larger = dataclasses.replace(small, n_pupil=256)
    record = verify(
        design, Problem(problem.requirements[1:2]), Ladder.standard(design, larger)
    )
    source = record.verdicts[0]
    assert source.status == "pass"
    assert source.continuum.lower <= _square_core() <= source.continuum.upper


@pytest.mark.float64_only(reason="subpixel openings and small leakage levels")
@vv.case("design-stripe-bound", "code-verification", basis="mutation")
def test_unresolved_slits_and_terminal_mask():
    """Fails if invisible slits or a computational stop produce a decision.

    A width of 1/2048 spans two mirrored-strip bins. The weak central
    opening switches the continuum intensity to the other side of the cap.
    """
    region = RectangleRegion(4 - 1e-5, 4 + 1e-5, -1e-5, 1e-5)
    cap = LeakageCap("peak", "max", region, 1e-10, 1e-11)
    for central in (0.0, 0.05):
        coeffs = np.zeros(2048)
        coeffs[0] = central
        positions = (8.25 / 128, 24.125 / 128)
        for center in positions:
            index = round(center * 4096)
            coeffs[index - 1 : index + 1] = 1.0
        width = 1 / 2048
        field = (
            width
            * np.sinc(width * 4)
            * (2 * sum(math.cos(8 * math.pi * x) for x in positions) + central)
        )
        assert (field**2 > cap.limit) == (central == 0)
        design = Prescription(
            square_outline(0.5), (("slits", StripApodizer(coeffs)),), 500.0, 1.0
        )
        ladder = Ladder.standard(design, SamplingPlan(128))
        record = verify(design, Problem((cap,)), ladder)
        verdict = record.verdicts[0]
        assert (verdict.status, verdict.evidence, verdict.reason) == (
            "unknown",
            "none",
            "pupil_resolution",
        )
        assert all(m.statistics == (("peak", None),) for m in record.measurements)

    cap = LeakageCap(
        "mean", "mean", RectangleRegion(-0.001, 0.001, -0.001, 0.001), 0.1, 0.01
    )
    design = Prescription(
        square_outline(0.5), (("spot", DiscOcculter(0.02)),), 500.0, 1.0
    )
    ladder = Ladder.standard(design, SamplingPlan(128, 256.0))
    record = verify(design, Problem((cap,)), ladder)
    verdict = record.verdicts[0]
    assert (verdict.status, verdict.reason) == ("unknown", "terminal_support")
    assert all(m.failures[0][2]["last_focal_index"] == 0 for m in record.measurements)


@pytest.mark.float64_only(reason="two-axis mask replay and realized sampling")
@vv.case("design-requirement-controls", "code-verification", basis="mutation")
def test_mask_resolution_and_actual_shapes():
    """Fails if a resolved base hides a coarse spot or a repeated realized mask."""
    stages = (("spot", DiscOcculter(0.1)), ("stop", circular_outline(0.4)))
    design = Prescription(circular_outline(0.5), stages, 500.0, 1.0)
    problem = Problem((LeakageCap("leak", "mean", BAND, 0.1, 0.01),))
    ladder = Ladder.standard(design, SamplingPlan(128, 16.0))
    record = verify(design, problem, ladder)
    result = record.verdicts[0]
    assert result.status == "unknown" and result.reason == "mask_resolution"
    assert result.base is not None
    measurements = dict(zip(ladder.plans(), record.measurements, strict=True))
    coarse, middle, fine = dict(ladder.axes)[AXES[1]]
    assert measurements[coarse].failures[0][2]["mask_samples_per_lod"] == 4
    assert not measurements[middle].failures
    measurements[middle] = dataclasses.replace(
        measurements[middle], realized=measurements[fine].realized
    )
    with patch(
        "physicaloptix.design.verify.evaluate", side_effect=measurements.values()
    ):
        with pytest.raises(ValueError, match="realized operator"):
            verify(design, problem, ladder)


def _square_core():
    """Integrate the separable continuum intensity in polar coordinates.

    Returns:
        Energy in a disc centered on the translated point source, with
        adaptive quadrature to 1e-13 absolute accuracy in mean intensity.
    """
    return square_mean(math.inf, AnnulusRegion(0, 0.7)) * math.pi * 0.7**2


def _square_peak():
    """Locate the first sidelobe maximum by differentiating sinc.

    Returns:
        Continuum maximum over the closed band including its boundaries.
    """
    root = brentq(lambda u: math.tan(math.pi * u) - math.pi * u, 1.36, 1.49)
    return max(np.sinc([1.36, root, 1.52]) ** 2)


@pytest.mark.float64_only(reason="double precision refinement and camera bounds")
@vv.case("airy-fraunhofer", "solution-verification", refined_parameter="n_pupil")
def test_square_caps_and_floor():
    """Fails if fitting-grid samples decide peaks, partial regions or aperture sums.

    The closed square transform gives independent continuum references.
    Each failing requirement has a companion with enough margin to pass.
    """
    problem = Problem(
        (
            LeakageCap("peak", "max", BAND, 0.0468, 0.0045),
            LeakageCap("mean", "mean", MEAN, 0.008, 0.0008),
            ThroughputFloor("core", 0.28975, 0.76, 0.075),
            LeakageCap("peak_ok", "max", BAND, 0.05, 0.0045),
            LeakageCap("mean_ok", "mean", MEAN, 0.02, 0.0008),
            ThroughputFloor("core_ok", 0.28975, 0.7, 0.06),
        )
    )
    design = _square()
    ladder = Ladder.standard(design, SamplingPlan(256))
    record = verify(design, problem, ladder)
    assert record.rule == "continuum-refinement-v2"
    assert len(record.measurements) == 4
    assert record.problem_stamp == stamp_tree(dataclasses.asdict(problem))
    assert record.prescription_stamp == design.stamp()
    assert [v.status for v in record.verdicts] == ["fail"] * 3 + ["pass"] * 3
    references = (_square_peak(), square_mean(math.inf, MEAN), _square_core())
    for result, reference in zip(record.verdicts, references * 2, strict=True):
        assert result.problem_stamp == record.problem_stamp
        assert result.evidence == "refinement"
        assert result.continuum.lower <= reference <= result.continuum.upper
        assert result.uncertainty <= result.allowance
        assert result.flags == ("check_charged",)
    peak = record.verdicts[0]
    assert peak.continuum.lower > peak.limit
    assert (
        peak.witness_lod == dict(record.measurements[2].statistics)["peak"].witness_lod
    )
    assert BAND.contains(*peak.witness_lod)


@pytest.mark.float64_only(reason="resolve a leakage violation near 1e-10")
@vv.case("airy-fraunhofer", "solution-verification", refined_parameter="n_pupil")
def test_scaled_sidelobe():
    """Fails if a field attenuator rescales the entrance peak or hides a violation."""
    cap = LeakageCap("peak", "max", BAND, 1e-10, 1e-11)
    amplitude = math.sqrt(cap.limit / 0.0468)
    design = _square(amplitude)
    ladder = Ladder.standard(design, SamplingPlan(256))
    result = verify(design, Problem((cap,)), ladder).verdicts[0]
    assert result.status == "fail"
    assert (
        cap.limit
        < result.continuum.lower
        <= _square_peak() * amplitude**2
        <= result.continuum.upper
    )


def _double_coverage(x_lod, shift_px):
    """Compute the erroneous squared column coverage as an offset challenge.

    Args:
        x_lod: Horizontal witness in lambda/D.
        shift_px: Horizontal sampling offset in pixels.

    Returns:
        Intensity from a separate finite sum with two fractional end columns.
    """
    x_px = np.arange(129) - 64.5
    weights = np.ones(129)
    weights[0], weights[-1] = shift_px, 1 - shift_px
    return abs(np.exp(-2j * math.pi * x_lod * x_px / 128) @ weights**2 / 128) ** 2


@pytest.mark.float64_only(reason="resolve partial columns at a strip edge")
@vv.case("design-stripe-bound", "code-verification", basis="mutation")
def test_strip_edge_enters_once():
    """Fails if a shifted strip squares the entrance coverage or can veto a cap.

    Sinc decreases across the band. The direct squared-edge challenges
    use a half pixel at the former central sample and 0.37 at the true
    left edge. Both exceed the allowance by more than a factor of seven.
    """
    cap = LeakageCap(
        "strip", "max", RectangleRegion(0.989, 0.991, -0.01, 0.01), 1.4e-4, 1e-5
    )
    design = _square(1.0)
    ladder = Ladder.standard(design, SamplingPlan(128))
    record = verify(design, Problem((cap,)), ladder)
    result = record.verdicts[0]
    assert result.status == "pass"
    assert result.continuum.lower <= np.sinc(0.989) ** 2 <= result.continuum.upper
    row = tuple(dict(m.statistics)["strip"] for m in record.measurements[:3])
    for x_lod, offset_px in ((0.99, 0.5), (0.989, 0.37)):
        wrong = _double_coverage(x_lod, offset_px)
        assert wrong > cap.limit and wrong - row[-1].midpoint > 7 * cap.allowance
        changed = requirement_verdict(
            cap, (("n_pupil", row),), (), _reading(wrong), problem_stamp="synthetic"
        )
        assert changed.status == "unresolved"
        assert changed.uncertainty > cap.allowance
        assert changed.continuum.lower <= cap.limit < changed.continuum.upper


@pytest.mark.float64_only(reason="sign of a near-zero strip field")
@vv.case("design-stripe-bound", "code-verification", basis="exact-algebra")
def test_strip_near_null_and_partial_band():
    """Fails if a rounded null or a sampled endpoint yields a false decision.

    At b just above 1, reduce the sine argument before evaluation. The
    alternating-series lower bound using pi < 22/7 proves the sign using
    exact rational arithmetic on the represented endpoint.
    """
    b = 1.00000999
    region = RectangleRegion(1.0, b, -0.01, 0.01)
    cap = LeakageCap("null", "max", region, 9.979810598869421e-11, 9e-12)
    with pytest.raises(ValueError, match="allowance"):
        dataclasses.replace(cap, allowance=0.0)
    t = Fraction(b) - 1
    lower = (t / (1 + t) * (1 - (22 * t / 7) ** 2 / 6)) ** 2
    stable = (float(t) * np.sinc(float(t)) / b) ** 2
    assert cap.limit < lower <= stable
    design = _square(1.0)
    ladder = Ladder.standard(design, SamplingPlan(128))
    verdict = verify(design, Problem((cap,)), ladder).verdicts[0]
    assert verdict.status == "unresolved"
    assert verdict.continuum.lower < cap.limit < stable <= verdict.continuum.upper

    region = RectangleRegion(1.484999999, 1.99, -0.01, 0.01)
    cap = LeakageCap("edge", "max", region, 0.045849007, 0.004)
    verdict = verify(_square(), Problem((cap,)), ladder).verdicts[0]
    assert verdict.status == "unresolved"
    assert verdict.continuum.lower <= np.sinc(region.x_min_lod) ** 2 < cap.limit
    assert cap.limit < verdict.base.lower


def _radial_mean(order):
    """Compute the concentric Lyot mean by two radial Fourier integrals.

    Args:
        order: Gauss order on the spot, stop and annular radius.

    Returns:
        Annular mean normalized by the circular entrance peak.
    """
    nodes, weights = roots_legendre(order)
    spot_lod = 0.75 * (1 + nodes)
    r_diam = 0.2 * (1 + nodes)
    inverse = j0(math.tau * np.outer(r_diam, spot_lod))
    stopped = 1 - math.pi * 0.75 * (inverse @ (weights * j1(math.pi * spot_lod)))
    u_lod = 3.5 + 1.5 * nodes
    forward = j0(math.tau * np.outer(u_lod, r_diam))
    field = 8 * 0.2 * (forward @ (weights * r_diam * stopped))
    return 3 * np.sum(weights * u_lod * field**2) / 21


@pytest.mark.slow(
    reason="seven pupil and focal-mask combinations plus radial reference"
)
@pytest.mark.float64_only(reason="sub-ppm two-axis refinement charges")
@vv.case(
    "design-sampling-ladder",
    "solution-verification",
    refined_parameter="pupil and mask sampling",
)
def test_concentric_lyot_reference():
    """Fails if a radial reference escapes or an axis, corner or check is lost.

    The two radial orders must both lie inside the interval. For contracting
    histories use extreme endpoints to recompute each charge. Allow eight
    roundings at the peak intensity scale for the midpoint transformations.
    """
    design = _lyot()
    ladder = Ladder.standard(design, SamplingPlan(192, 32.0))
    cap = LeakageCap("ring", "mean", AnnulusRegion(2.0, 5.0), 1e-4, 1e-5)
    with patch("physicaloptix.design.verify.evaluate", wraps=evaluate) as replays:
        record = verify(design, Problem((cap,)), ladder)
    assert replays.call_count == len(record.measurements) == 7
    result = record.verdicts[0]
    assert result.status == "pass"
    assert set(result.flags) == {"interaction_charged", "check_charged"}
    for order in (40, 80):
        assert result.continuum.lower < _radial_mean(order) < result.continuum.upper

    readings = {}
    for plan, measurement in zip(ladder.plans(), record.measurements, strict=True):
        shapes = dict(measurement.realized)
        assert shapes["pupil"] == (plan.n_raster,) * 2
        side = int(6 * plan.mask_samples_per_lod)
        assert shapes["masks"] == (("spot", (side, side)),)
        interval = dict(measurement.statistics)["ring"].interval
        readings[measurement.plan_stamp] = (interval.lower, interval.upper)
    assert len(readings) == 7
    edges = dict(record.comparison_edges)
    expected = {}
    for key in AXES:
        first, second, _ = edges[key]
        expected[key] = (
            max(abs(a - b) for a, b in product(readings[first], readings[second])) / 2
        )
    mixed = "interaction:n_pupil:mask_samples_per_lod"
    expected[mixed] = max(
        abs(a - b - c + d)
        for a, b, c, d in product(*(readings[k] for k in edges[mixed]))
    )
    expected["check"] = max(
        abs(a - b) for a, b in product(*(readings[k] for k in edges["check"]))
    )
    assert set(dict(result.error_terms)) == set(expected)
    for name, charge in result.error_terms:
        assert abs(charge - expected[name]) <= ulps(8, cap.limit)
    assert abs(result.error - sum(expected.values())) <= ulps(8, cap.limit)


@pytest.mark.float64_only(reason="narrow gaps can reverse a 1e-10 decision")
@vv.case("design-stripe-bound", "code-verification", basis="mutation")
def test_four_gaps_in_a_square():
    """Fails if long rectangle edges obscure a gap narrower than a pixel.

    At four cycles the full square has a null. Subtract the four exact
    strip integrals and normalize by the remaining area. All edge
    locations and the gap width are exact binary fractions.
    """
    width_diam = 1 / 2048
    centers = np.array([-24.125, -8.25, 8.25, 24.125]) / 128
    left = [-0.5, *(centers + width_diam / 2)]
    right = [*(centers - width_diam / 2), 0.5]
    loops = []
    for a, b in zip(left, right, strict=True):
        vertices = [(a, -0.5), (b, -0.5), (b, 0.5), (a, 0.5)]
        loops.append([Segment(vertices[i - 1], p) for i, p in enumerate(vertices)])
    outline = Outline.from_loops(loops, unit="m", frame="pupil")
    design = Prescription(outline, (), 500.0, 1.0)
    region = RectangleRegion(4 - 1e-5, 4 + 1e-5, -1e-5, 1e-5)
    cap = LeakageCap("peak", "max", region, 1e-10, 1e-11)
    removed = width_diam * np.sinc(4 * width_diam) * np.cos(8 * math.pi * centers).sum()
    assert (removed / (1 - 4 * width_diam)) ** 2 > cap.limit
    assert design.feature_scale_diam() == width_diam
    ladder = Ladder.standard(design, SamplingPlan(128))
    result = verify(design, Problem((cap,)), ladder)
    verdict = result.verdicts[0]
    assert (verdict.status, verdict.reason) == ("unknown", "pupil_resolution")
    assert verdict.detail == {"feature_scale_diam": width_diam, "n_min": 32}
    assert all(m.failures[0][1] == "pupil_resolution" for m in result.measurements)


@pytest.mark.float64_only(reason="measure the modulus before source replay")
@vv.case("design-requirement-controls", "code-verification", basis="mutation")
def test_active_pupil_invalidates_every_source():
    """Fails if gain of either sign passes or one rounding counts as gain."""
    problem = Problem(
        (
            LeakageCap("star", "mean", BAND, 1.0, 0.1),
            ThroughputFloor("planet", 2.0, 0.9, 0.09),
        )
    )
    design = _square(2.0)
    record = verify(design, problem, Ladder.standard(design, SamplingPlan(128)))
    assert record.statuses() == {"star": "unknown", "planet": "unknown"}
    for verdict in record.verdicts:
        assert verdict.reason == "nonpassive_pupil"
        assert verdict.detail == {"stage_index": 0, "modulus": 2.0}
    assert all(len(m.failures) == 2 for m in record.measurements)
    plan = SamplingPlan(64)
    negative = evaluate(_square(-2.0), problem, plan)
    assert negative.failures[0][1] == "nonpassive_pupil"
    rounded = evaluate(_square(math.nextafter(1.0, 2.0)), problem, plan)
    assert not rounded.failures


@pytest.mark.float64_only(reason="verify refuses an uncalibrated mask before drawing")
@vv.case("design-requirement-controls", "code-verification", basis="mutation")
def test_unrecognized_focal_drawing_is_unsupported():
    """Fails if a mask without a refinement axis can receive a verdict."""

    class UnknownMask(AbstractFocalDrawing):
        """A mask whose sampling has no refinement rule."""

        def stage_op(self, pupil_grid, frame, mask_samples_per_lod):
            """Reject any attempt to build this unsupported stage.

            Args:
                pupil_grid: Pupil geometry.
                frame: Angular convention.
                mask_samples_per_lod: Mask density.

            Raises:
                AssertionError: The path should have been refused first.
            """
            raise AssertionError("unexpected mask replay")

    opening = square_outline(0.5)
    stages = (("spot", UnknownMask()), ("stop", opening))
    design = Prescription(opening, stages, 500.0, 1.0)
    problem = Problem((LeakageCap("star", "mean", BAND, 1.0, 0.1),))
    result = verify(design, problem, Ladder.standard(design, SamplingPlan(128)))
    verdict = result.verdicts[0]
    assert (verdict.status, verdict.reason) == ("unknown", "unsupported_focal")
    assert verdict.detail == {"stage_index": 0}
