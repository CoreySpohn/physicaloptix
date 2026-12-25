"""Absolute field, entrance power and sampling checks for a frozen pupil."""

import dataclasses
import math
import re

import ineedvalidation as vv
import numpy as np
import pytest
from hwoutils.testing import ulps
from optixstuff import Outline
from optixstuff.grids import PixelGrid
from optixstuff.placement import Segment
from optixstuff.pupil import SegmentedPupil

from physicaloptix.design._failure import MeasurementError
from physicaloptix.design._geometry import outline_scales_m
from physicaloptix.design.drawings import (
    DiscOcculter,
    LatticeApodizer,
    StripApodizer,
    VortexMask,
    circular_outline,
    square_outline,
)
from physicaloptix.design.prescription import Prescription, SamplingPlan
from physicaloptix.design.problem import AnnulusRegion, RectangleRegion
from physicaloptix.design.pupil import (
    final_pupil,
    normalization_gate,
    passivity_gate,
    region_reach_gate,
    resolution_gate,
    source_reach_gate,
    terminal_support_gate,
    unsupported_path_gate,
)
from physicaloptix.sources import point_source
from physicaloptix.transforms import Fraunhofer


@pytest.fixture(scope="module")
def offset_train():
    """An asymmetric sampling of a full-width square with a focal spot and stop.

    Returns:
        The prescription, sampling plan and path to the last pupil.
    """
    design = Prescription(
        square_outline(3.0),
        (("spot", DiscOcculter(1.5)), ("stop", circular_outline(2.4))),
        500.0,
        6.0,
    )
    plan = SamplingPlan(
        32,
        mask_samples_per_lod=4.0,
        pupil_offset_px=(0.375, -0.25),
        pupil_guard_px=1,
    )
    return design, plan, design.draw(plan)


@pytest.mark.float64_only(reason="complex camera phase and amplitude in float64")
@vv.case("airy-fraunhofer", "code-verification", basis="mutation")
def test_tilted_point_sum_matches_camera(offset_train):
    """Fails if a tilt, offset, axis order, support limit or pixel area is wrong.

    Allow eight roundings per row sample at the absolute mass scale for
    two complex dot products, phase evaluation and pairwise summation.
    Both a transposition and a reversed drawing offset must break the bound.

    Args:
        offset_train: A guarded path with distinct shifts in x and y.
    """
    design, plan, drawn = offset_train
    source_lod = (1.5, -0.5)
    incident = point_source(drawn.entrance, position_lod=source_lod)
    last, _ = drawn.path.propagate(incident)
    camera = Fraunhofer(last.grid, PixelGrid.focal(9, 0.5, design.frame()))
    image = np.asarray(camera.forward(last).data)
    pupil = final_pupil(design, plan, source_lod=source_lod)
    assert pupil.pitch_diam == 1 / 32
    assert pupil.entrance_peak == pupil.entering_energy_diam2 == 1
    # The stop extends to row 29.55, just into the pixel centered at 30.
    assert pupil.support_radius_diam == (30 - 16.5) / 32
    x_diam, y_diam = np.meshgrid(pupil.axis_diam, pupil.axis_diam)
    sky_lod = np.arange(-4, 5) / 2

    def direct(field):
        """Evaluate the complex Fourier sum independently at each camera pixel.

        Args:
            field: Complex pupil raster.

        Returns:
            Complex image with vertical angle on the first index.
        """
        values = np.empty(image.shape, dtype=np.complex128)
        for row, v_lod in enumerate(sky_lod):
            for column, u_lod in enumerate(sky_lod):
                phase = -2j * np.pi * (u_lod * x_diam + v_lod * y_diam)
                values[row, column] = np.sum(field * np.exp(phase))
        return pupil.pitch_diam**2 * values

    mass = np.sum(abs(pupil.field)) / 32**2
    tolerance = float(ulps(8 * plan.n_raster, mass))
    np.testing.assert_allclose(direct(pupil.field), image, rtol=0, atol=tolerance)
    reversed_plan = dataclasses.replace(plan, pupil_offset_px=(-0.375, 0.25))
    flipped = final_pupil(design, reversed_plan, source_lod=source_lod)
    for wrong in (pupil.field.T, flipped.field):
        assert np.max(abs(direct(wrong) - image)) > tolerance


@pytest.mark.float64_only(reason="compare the same double precision optical stages")
@vv.case("design-stop-edge", "code-verification", basis="exact-algebra")
def test_camera_free_draw_and_guard_coverage(offset_train):
    """Fails if the path continues past the stop or clips a shifted edge.

    The dyadic offsets put 3/8 of a column and 1/4 of a row into the guards.
    All edge areas and the total area are exactly representable.

    Args:
        offset_train: A square entrance spanning a full diameter.
    """
    _, _, drawn = offset_train
    assert tuple(stage.name for stage in drawn.path.stages) == ("spot", "stop")
    coverage = np.asarray(drawn.entrance.data).real
    assert coverage.sum() == 32**2
    assert coverage[16, 0] == 3 / 8
    assert coverage[-1, 16] == 1 / 4
    assert coverage[-1, 0] == 3 / 32


def _squared_circle_area_diam2(n):
    """Integrate the circle in one quadrant by inclusion and exclusion.

    Outside the disc, the rectangle from the origin to (x, y) cuts off
    disjoint horizontal and vertical caps. Integrating the two chords and
    subtracting the quadrant area leaves the covered rectangle. Differencing
    rectangles in both directions gives the individual pixel coverages.

    Args:
        n: Even number of pixels across a diameter.

    Returns:
        Integral of squared pixel coverage in square diameters.
    """
    radius_px = n // 2
    edges_px = np.arange(radius_px + 1, dtype=np.float64)
    chord_px = np.sqrt(radius_px**2 - edges_px**2)
    angle_rad = np.arcsin(edges_px / radius_px)
    integral_px2 = (edges_px * chord_px + radius_px**2 * angle_rad) / 2
    rectangles_px2 = np.where(
        edges_px[:, None] ** 2 + edges_px**2 <= radius_px**2,
        np.outer(edges_px, edges_px),
        integral_px2[:, None] + integral_px2 - math.pi * radius_px**2 / 4,
    )
    coverage = np.diff(np.diff(rectangles_px2, axis=0), axis=1)
    return 4 * math.fsum((coverage**2).flat) / n**2


@pytest.mark.float64_only(reason="float64 coverage and entrance normalizations")
@vv.case("design-edge-area", "code-verification", basis="floating-point")
def test_binary_circle_power_counts_partial_pixels_once():
    """Fails if the entrance power squares the coverage of a partial pixel.

    At 128 samples the coverage integral is 0.7853981633974483 square
    diameters and the squared-coverage integral is 0.781520994661783.
    Compare to the analytic disc and a separate compensated pixel sum.
    Allow 32 ULPs for arc integration, reduction and squaring the amplitude.
    For differences of cumulative areas along the boundary, allow eight
    roundings at area scale per diameter sample.
    A true throughput of 0.48 would cross 0.481 with the wrong denominator.
    """
    design = Prescription(circular_outline(3.0), (), 500.0, 6.0)
    for n in (32, 64, 128):
        pupil = final_pupil(design, SamplingPlan(n))
        coverage = pupil.field.real
        area_diam2 = math.fsum(coverage.flat) / n**2
        squared_diam2 = math.fsum((coverage**2).flat) / n**2
        np.testing.assert_array_max_ulp(area_diam2, math.pi / 4, maxulp=32)
        np.testing.assert_array_max_ulp(
            pupil.entering_energy_diam2, area_diam2, maxulp=32
        )
        np.testing.assert_array_max_ulp(
            pupil.entrance_peak, (math.pi / 4) ** 2, maxulp=32
        )
        loss_diam2 = pupil.entering_energy_diam2 - squared_diam2
        expected_diam2 = math.pi / 4 - _squared_circle_area_diam2(n)
        assert abs(loss_diam2 - expected_diam2) <= ulps(8 * n, math.pi / 4)
        core_diam2 = 0.48 * math.pi / 4
        throughput = core_diam2 / pupil.entering_energy_diam2
        assert throughput < 0.481 < core_diam2 / squared_diam2


@pytest.mark.float64_only(reason="an opaque replay still needs valid entrance scales")
@vv.case("design-requirement-controls", "code-verification", basis="exact-algebra")
def test_blocked_pupil_has_zero_support():
    """Fails if a dark pupil loses its entrance normalization or has nonzero extent."""
    design = Prescription(
        square_outline(0.5), (("block", StripApodizer([0.0])),), 500.0, 1.0
    )
    pupil = final_pupil(design, SamplingPlan(32))
    assert not pupil.field.any()
    assert pupil.support_radius_diam == 0
    assert pupil.entrance_peak == pupil.entering_energy_diam2 == 1


@vv.case("design-stripe-bound", "code-verification", basis="exact-algebra")
def test_narrow_slits_fail_before_rasterization():
    """Fails if invisible slits can pass based on coarsely sampled transmission.

    The four off-axis openings span exactly 1/2048 of a diameter each.
    The optional central opening alone lies within the innermost strip pair.
    """
    loops = []
    for center_m in (8.25 / 128, -8.25 / 128, 24.125 / 128, -24.125 / 128, 0.0):
        left_m, right_m = center_m - 1 / 4096, center_m + 1 / 4096
        corners = [(left_m, -0.5), (right_m, -0.5), (right_m, 0.5), (left_m, 0.5)]
        loop = [Segment(corners[i - 1], point) for i, point in enumerate(corners)]
        loops.append(loop)

    for count in (4, 5):
        opening = Outline.from_loops(loops[:count], unit="m", frame="pupil")
        stages = () if count == 4 else (("gray", StripApodizer([0.05] + [1.0] * 7)),)
        design = Prescription(opening, stages, 500.0, 1.0)
        assert design.numerical_axes() == ("n_pupil",)
        for n in (32, 64, 128):
            assert resolution_gate(design, n, 8) == (
                "pupil_resolution",
                {"feature_scale_diam": 1 / 2048, "n_min": n},
            )
        assert resolution_gate(design, 2048, 8) is None

    strips = StripApodizer(np.arange(1024) % 2.0)
    striped = Prescription(square_outline(0.5), (("slits", strips),), 500.0, 1.0)
    assert resolution_gate(striped, 2047, 8)[0] == "pupil_resolution"
    assert resolution_gate(striped, 2048, 8) is None


@vv.case("design-requirement-controls", "code-verification", basis="exact-algebra")
def test_lyot_resolution_and_mask_axis():
    """Fails if lattice pitch, a later focal spot or the mask axis is lost.

    There are 47 linear ramps across a diameter. The smaller disc in
    the second train has diameter 1/32 lambda/D regardless of its margin.
    """
    aperture = circular_outline(3.0, 0.36, 0.12)
    apodizer = LatticeApodizer.from_aperture(aperture, 6.0, 48, "d4", 128)
    stages = (
        ("apodizer", apodizer),
        ("occulter", DiscOcculter(5.0)),
        ("lyot", circular_outline(2.76, 0.6, 0.24)),
    )
    design = Prescription(aperture, stages, 500.0, 6.0)
    assert design.numerical_axes() == ("n_pupil", "mask_samples_per_lod")
    assert terminal_support_gate(design) is None
    assert resolution_gate(design, 512, 32) is None
    # The 0.12 m strut is narrower than the hat. Remove just that strut
    # to isolate the lattice threshold at 47 samples per diameter.
    unresolved = resolution_gate(design, 47, 32)
    assert unresolved.token == "pupil_resolution"
    # The sampling that the message asks for is one that the gate accepts.
    message = str(MeasurementError(*unresolved))
    asked = int(re.search(r"n_pupil of at least (\d+)", message)[1])
    assert resolution_gate(design, asked - 1, 32) is not None
    assert resolution_gate(design, asked, 32) is None
    lattice = Prescription(circular_outline(3.0, 0.36), stages, 500.0, 6.0)
    assert resolution_gate(lattice, 46, 32).token == "pupil_resolution"
    assert resolution_gate(lattice, 47, 32) is None

    extra = (("spot", DiscOcculter(1 / 64)), ("stop", circular_outline(2.4)))
    pair = Prescription(aperture, stages + extra, 500.0, 6.0)
    assert pair.numerical_axes() == ("n_pupil", "mask_samples_per_lod")
    assert resolution_gate(pair, 512, 31) == (
        "mask_resolution",
        {"stage_index": 3, "feature_scale_lod": 1 / 32, "mask_samples_per_lod": 31},
    )
    assert resolution_gate(pair, 512, 32) is None


@vv.case("design-edge-area", "code-verification", basis="floating-point")
def test_shortest_stop_arc_is_measured_in_diameters():
    """Fails if a stop, clockwise arc, full turn or meter conversion is lost.

    The hole has radius 0.5 m. Struts of width 0.5 m remove 30 degrees
    from either end of each quadrant. Allow eight ULPs for the trigonometric
    intersections and angle subtraction across the branch cut. The smaller
    gap is the radial width for the ring and a chord between the strut
    ends for the cut ring. The two arc polylines can shift the distance
    by at most the sum of their sagittas.
    """
    for width_m, arc_rad in ((0.0, math.tau), (0.5, math.pi / 6)):
        stop = circular_outline(2.4, 0.5, width_m)
        stages = (("spot", DiscOcculter(1.0)), ("stop", stop))
        design = Prescription(square_outline(3.0), stages, 500.0, 6.0)
        length_m, _ = outline_scales_m(stop)
        np.testing.assert_array_max_ulp(length_m / 6, 0.5 * arc_rad / 6, maxulp=8)
        gap_m = 1.9 if width_m == 0 else math.sin(arc_rad / 2)
        sagitta_m = (2.4 + 0.5) * (1 - math.cos(math.pi / 4096))
        assert abs(design.feature_scale_diam() - gap_m / 6) <= sagitta_m / 6


@vv.case("design-requirement-controls", "code-verification", basis="exact-algebra")
def test_terminal_masks_and_unsupported_paths():
    """Fails if an earlier stop bounds a new mask or a vortex uses the disc axis."""
    opening = square_outline(0.5)
    mask = ("spot", DiscOcculter(0.02))
    terminal = Prescription(opening, (mask,), 500.0, 1.0)
    assert unsupported_path_gate(terminal) is None
    assert terminal_support_gate(terminal) == (
        "terminal_support",
        {"last_focal_index": 0, "last_stage_index": 0},
    )
    assert resolution_gate(terminal, 32, 25) is None
    assert resolution_gate(terminal, 32, 24)[0] == "mask_resolution"
    stages = (mask, ("stop", opening), ("second", DiscOcculter(1.0)))
    repeated = Prescription(opening, stages, 500.0, 1.0)
    with pytest.raises(MeasurementError, match="hard stop") as missing:
        repeated.check_terminal_support()
    assert missing.value.token == "terminal_support"
    assert terminal_support_gate(repeated)[1]["last_focal_index"] == 2
    # Without a stop between masks the raster itself cuts the first relay.
    missing_middle = Prescription(opening, (mask, stages[2], stages[1]), 500.0, 1.0)
    assert terminal_support_gate(missing_middle)[1]["last_focal_index"] == 0

    vortex = Prescription(
        opening, (("vortex", VortexMask(2)), ("stop", opening)), 500.0, 1.0
    )
    assert terminal_support_gate(vortex) is None
    assert vortex.numerical_axes() == ("n_pupil",)
    assert unsupported_path_gate(vortex) == (
        "unsupported_vortex",
        {"stage_index": 0, "charge": 2},
    )
    empty = Prescription(opening, (("spot", DiscOcculter(0.0)),), 500.0, 1.0)
    assert empty.numerical_axes() == ("n_pupil",)


@vv.case("design-requirement-controls", "code-verification", basis="exact-algebra")
def test_euclidean_reach_includes_boundaries_and_core_radius():
    """Fails if reach uses one axis, the annulus box, or only the source center."""
    box = RectangleRegion(-6.0, 1.0, -8.0, 2.0)
    assert region_reach_gate(box, 32) == (
        "region_reach",
        {"reach_lod": 10.0, "limit_lod": 8.0},
    )
    assert region_reach_gate(box, 40) is None
    ring = AnnulusRegion(1, 3, -3, 4)
    assert region_reach_gate(ring, 32) is None
    assert region_reach_gate(ring, 31)[1]["reach_lod"] == 8
    assert source_reach_gate((3, -4), 3, 32) is None
    assert source_reach_gate((3, -4), 3.5, 32)[0] == "source_reach"
    assert source_reach_gate((12, 0), 0.7, 32) == (
        "source_reach",
        {"reach_lod": 12.7, "limit_lod": 8.0},
    )
    assert source_reach_gate((12, 0), 0.7, 64) is None


@vv.case("design-requirement-controls", "code-verification", basis="exact-algebra")
def test_normalization_gate_rejects_each_invalid_denominator():
    """Fails if a nonpositive or nonfinite scale reaches a field division."""
    assert normalization_gate(1.0, 1.0) is None
    for bad in (0.0, -1.0, math.inf, math.nan):
        for peak, energy_diam2 in ((bad, 1.0), (1.0, bad)):
            reason, detail = normalization_gate(peak, energy_diam2)
            assert reason == "invalid_normalization"
            np.testing.assert_equal(
                detail, {"entrance_peak": peak, "entering_energy_diam2": energy_diam2}
            )


@vv.case("design-edge-area", "code-verification", basis="floating-point")
def test_separated_boundaries_limit_resolution():
    """Fails if a strut or a thin ring is assigned its shortest edge length.

    Each chord departs from the circle by at most the sagitta for its
    radius. The sum of the two radii is bounded by one diameter.
    """
    tolerance_diam = 1 - math.cos(math.pi / 4096)
    for aperture, width_diam in (
        (circular_outline(0.5, 0.1, 0.002), 0.002),
        (circular_outline(0.5, 0.499), 0.001),
    ):
        design = Prescription(aperture, (), 500.0, 1.0)
        assert abs(design.feature_scale_diam() - width_diam) <= tolerance_diam
        assert resolution_gate(design, 128, 8).token == "pupil_resolution"


@vv.case("design-edge-area", "code-verification", basis="floating-point")
def test_abutting_hexagons_keep_their_side_length():
    """Fails if a shared side or vertex becomes a microscopic gap.

    Two rings have 18 abutting hexagons. Allow 32 roundings at side
    scale for independent vertex coordinates, projections and norms.
    """
    side_m = 0.68
    pupil = SegmentedPupil(n_rings=2, segment_point_to_point_m=2 * side_m)
    angles_rad = np.arange(6) * math.pi / 3
    offsets_m = side_m * np.column_stack((np.cos(angles_rad), np.sin(angles_rad)))
    loops = []
    for center_m in pupil.segment_centers_m[1:]:
        vertices_m = center_m + offsets_m
        loops.append([Segment(vertices_m[i - 1], p) for i, p in enumerate(vertices_m)])
    assert len(loops) == 18
    outline = Outline.from_loops(loops, unit="m", frame="pupil")
    design = Prescription(outline, (), 500.0, 6.0)
    np.testing.assert_array_max_ulp(design.feature_scale_diam(), side_m / 6, maxulp=32)


@vv.case("design-edge-area", "code-verification", basis="exact-algebra")
def test_gap_between_staggered_segments():
    """Fails if only vertices or edges in the same block are compared.

    Offset the last square by a quarter side along the facing edges.
    The closest pair is on the first and last loops, with exactly
    representable endpoints and perpendicular projections.
    """
    gap_m = 1 / 2048
    origins_m = [(2 * i, 0) for i in range(128)] + [(-1 - gap_m, 0.25)]
    loops = []
    for x, y in origins_m:
        corners = [(x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1)]
        loops.append([Segment(corners[i - 1], p) for i, p in enumerate(corners)])
    outline = Outline.from_loops(loops, unit="m", frame="pupil")
    assert outline_scales_m(outline) == (1, gap_m)


@pytest.mark.float64_only(reason="the drawn transmission is a float64 pixel mean")
@vv.case("design-requirement-controls", "code-verification", basis="floating-point")
def test_fine_raster_rounding_is_not_gain():
    """Fails if the rounding of pixel means on a fine raster is read as gain.

    A lattice with every coefficient at one is a partition of unity, so its
    transmission is one inside the aperture up to rounding. The pixel mean
    divides a difference of antiderivatives by the pixel width, so the
    excess over one grows with the samples across the raster: about 80
    spacings of one at 2048 samples, where a fixed 64 refuses the design.
    """
    aperture = circular_outline(3.0, 0.0, 0.0)
    lattice = LatticeApodizer.from_aperture(aperture, 6.0, 48, "d4", 128)
    ones = dataclasses.replace(lattice, coeffs=np.ones_like(lattice.coeffs))
    design = Prescription(aperture, (("apodizer", ones),), 500.0, 6.0)
    drawn = design.draw(SamplingPlan(2048))
    modulus = np.abs(np.asarray(drawn.path.stage("apodizer").transmission))
    assert 1.0 < modulus.max() < 1.0 + ulps(512, 1.0)
    assert passivity_gate(drawn) is None
