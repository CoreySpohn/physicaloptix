"""Analytic controls for the design package: drawing, measuring and identity.

Each control has a closed-form answer, so a wrong normalization, a mislabeled
measurement rule or a requirement that cannot fail shows up without any
optimized design.
"""

import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils import PrecisionError
from hwoutils.testing import ulps
from optixstuff.grids import PixelGrid
from scipy.special import j0, j1

import physicaloptix.design as design_api
from physicaloptix.core import Field, PlaneKind, inner
from physicaloptix.core.stage import (
    is_field_linear,
    preserves_spectrum,
    stage_norm_bound,
)
from physicaloptix.design import (
    AnnulusRegion,
    CentroidStop,
    DiscOcculter,
    Ladder,
    LatticeApodizer,
    LeakageCap,
    Prescription,
    Problem,
    SamplingPlan,
    StripApodizer,
    ThroughputFloor,
    VortexMask,
    circular_outline,
    evaluate,
    field_products,
    normalized_image,
    square_outline,
    verify,
)
from physicaloptix.design._failure import MeasurementError
from physicaloptix.elements import Element
from physicaloptix.elements.stop_renderer import outline_coverage, outline_moments

WAVELENGTH_NM = 500.0
DIAMETER_M = 6.0
HOLE = AnnulusRegion(6.0, 15.0)


def _lyot_design(stop):
    """Build a clear entrance and a disc occulter followed by a pupil stop.

    Args:
        stop: Lyot-plane drawing or outline.

    Returns:
        The prescription with a fully transmitting apodizer.
    """
    aperture = circular_outline(3.0)
    apodizer = LatticeApodizer.from_aperture(aperture, DIAMETER_M, 12, "d4", 64)
    return Prescription(
        aperture,
        (
            ("apodizer", apodizer),
            ("occulter", DiscOcculter(5.0)),
            ("lyot", stop),
        ),
        WAVELENGTH_NM,
        DIAMETER_M,
    )


@pytest.mark.float64_only(reason="design functions require float64")
@vv.case("airy-fraunhofer", "code-verification", basis="exact-algebra")
def test_open_circle_matches_airy_and_encircled_energy():
    """Fails if the image scale, normalization or core aperture is wrong.

    The pixel-mean raster depresses intensity by about (pi r / n)^2 / 3.
    Allow three times the largest such change within five lambda/D to
    cover sampling replicas. The integrated core must contain the Airy
    encircled energy at each separation after refinement. An attenuator
    with continuum throughput 0.48 must fail a floor of 0.481 even though
    dividing by squared coverage would have met it at 128 samples.
    """
    design = Prescription(circular_outline(3.0), (), WAVELENGTH_NM, DIAMETER_M)
    plan = SamplingPlan(128)
    grid = PixelGrid.focal(160, 0.25, design.frame())
    image, _ = normalized_image(design.draw(plan), design.frame(), grid)
    axis_lod = (np.arange(160) - 79.5) / 4
    r = np.hypot(axis_lod, axis_lod[:, None])
    inner = r <= 5.0
    airy = (2 * j1(np.pi * r[inner]) / (np.pi * r[inner])) ** 2
    smear = 3 * np.max(airy * (np.pi * r[inner] / plan.n_pupil) ** 2 / 3)
    np.testing.assert_allclose(image[inner], airy, rtol=0, atol=smear)

    problem = Problem(
        tuple(ThroughputFloor(str(s), s, 0.5, 0.05) for s in (0.0, 2.0, 8.0, 12.0))
    )
    record = verify(design, problem, Ladder.standard(design, SamplingPlan(256)))
    assert record.rule == "continuum-refinement-v2"
    encircled = 1 - j0(np.pi * 0.7) ** 2 - j1(np.pi * 0.7) ** 2
    for result in record.verdicts:
        assert result.status == "pass"
        assert result.continuum.lower <= encircled <= result.continuum.upper

    amplitude = 0.8411108518335346
    stages = (("gray", StripApodizer([amplitude])),)
    attenuated = Prescription(design.entrance, stages, WAVELENGTH_NM, DIAMETER_M)
    problem = Problem((ThroughputFloor("core", 8.0, 0.481, 0.048),))
    result = verify(attenuated, problem, record.ladder).verdicts[0]
    assert result.status == "fail"
    assert result.continuum.lower <= encircled * amplitude**2 <= result.continuum.upper


@pytest.mark.medium(reason="seven sampling plans, each compiled once")
@pytest.mark.float64_only(reason="design functions require float64")
@vv.case("design-requirement-controls", "code-verification", basis="exact-algebra")
def test_blocked_lyot_train_meets_the_cap_and_fails_the_floor():
    """A fully blocked Lyot train is dark, and the throughput floor says fail.

    Fails if a leakage cap alone can make a design acceptable: an opaque
    downstream optic meets any cap exactly, so only the floor can reject it.
    """
    problem = Problem(
        (
            LeakageCap("hole_mean", "mean", HOLE, 1e-10, 1e-11),
            ThroughputFloor("core", 8.0, 0.2, 0.02),
        )
    )
    stages = (
        ("opaque", StripApodizer([0.0])),
        ("occulter", DiscOcculter(5.0)),
        ("lyot", circular_outline(2.76)),
    )
    design = Prescription(circular_outline(3.0), stages, WAVELENGTH_NM, DIAMETER_M)
    ladder = Ladder.standard(design, SamplingPlan(256, mask_samples_per_lod=16.0))
    record = verify(design, problem, ladder)
    assert record.statuses() == {"hole_mean": "pass", "core": "fail"}
    for result in record.verdicts:
        assert result.evidence == "refinement"
        assert result.continuum.lower == result.continuum.upper == 0.0
        assert result.uncertainty == 0.0


@pytest.mark.float64_only(reason="design functions require float64")
@vv.case("vortex-ideal-null", "code-verification", basis="literature")
@pytest.mark.parametrize("charge", [2, 4])
def test_even_charge_vortex_reaches_its_null(charge):
    """An even-charge vortex on a clear circle is dark behind a Lyot stop.

    Fails if a focal drawing is bound to the wrong pupil sampling or the
    leakage normalization is off by a large factor. The exact answer is zero
    (Mawet et al. 2005); the residual limit of 1e-10 was fixed beforehand as
    the deepest leakage requirement these design functions are used at.

    Args:
        charge: Even topological charge of the vortex.
    """
    design = Prescription(
        circular_outline(3.0),
        (("vortex", VortexMask(charge)), ("lyot", circular_outline(2.4))),
        WAVELENGTH_NM,
        DIAMETER_M,
    )
    problem = Problem(
        (LeakageCap("null", "mean", AnnulusRegion(3.0, 10.0), 1e-10, 1e-11),)
    )
    plan = SamplingPlan(128)
    drawn = design.draw(plan)
    grid = PixelGrid.focal(160, 0.25, design.frame())
    image, _ = normalized_image(drawn, design.frame(), grid)
    region = problem.requirements[0].region
    sky = grid.coordinates()
    assert 0 <= image[region.contains(sky.x, sky.y)].mean() < 1e-10
    measured = evaluate(design, problem, plan)
    assert measured.statistics == (("null", None),)
    assert measured.failures[0][1] == "unsupported_vortex"


@pytest.mark.float64_only(reason="design functions require float64")
@vv.case("design-identity", "code-verification", basis="exact-algebra")
def test_identity_binds_the_entrance_and_redraw_is_grid_free():
    """The stamp covers the entrance; coefficients redraw at any sampling.

    Fails if the same stages behind a different aperture share an identity,
    if a coefficient change leaves the identity unchanged, or if redrawing
    the lattice at twice the sampling changes the block means when all
    lattice nodes fall on coarse pixel boundaries. Allow 40 ULPs at unit
    transmission for hat integration, mode summation and averaging.
    """
    design = _lyot_design(circular_outline(2.76))
    obscured = Prescription(
        circular_outline(3.0, 0.36, 0.12), design.stages, WAVELENGTH_NM, DIAMETER_M
    )
    apodizer = design.stage("apodizer")
    coeffs = np.linspace(0.2, 1.0, apodizer.coeffs.shape[0])
    changed = design.with_coeffs("apodizer", coeffs)
    assert len({design.stamp(), obscured.stamp(), changed.stamp()}) == 3
    assert changed.with_coeffs("apodizer", coeffs).stamp() == changed.stamp()

    drawing = changed.stage("apodizer")
    coarse = np.asarray(drawing.draw(*SamplingPlan(44).pupil_axes()))
    fine = np.asarray(drawing.draw(*SamplingPlan(88).pupil_axes()))
    blocks = fine.reshape(44, 2, 44, 2).mean(axis=(1, 3))
    modes = drawing.modes(*SamplingPlan(44).pupil_axes())
    np.testing.assert_allclose(
        np.tensordot(coeffs, modes, axes=1), coarse, rtol=0, atol=ulps(40, 1.0)
    )
    # 12 lattice nodes span 11 cells of 4 coarse pixels: nodes sit on coarse
    # pixel edges, never inside a 2 x 2 fine block.
    np.testing.assert_allclose(blocks, coarse, rtol=0, atol=ulps(40, 1.0))


@pytest.mark.float64_only(reason="design functions require float64")
@vv.case("design-identity", "code-verification", basis="exact-algebra")
def test_pixel_mean_lattice_nests_exactly_across_samplings():
    """Pixel-mean hats are exact means: block means of a finer drawing agree.

    Fails if the pixel-mean drawing is not the exact average of the bilinear
    function over each pixel (a wrong primitive, kink handling or pitch).
    Exact means nest: the mean of each 2 x 2 block at 106 samples is the
    pixel mean at 53 samples, for a 13-node lattice whose nodes fall inside
    pixels at both samplings. The mode stack must give the same drawing.
    Allow 40 ULPs at unit transmission for the primitive differences,
    summation and block means.
    """
    aperture = circular_outline(3.0)
    start = LatticeApodizer.from_aperture(aperture, DIAMETER_M, 13, "d4", 53)
    coeffs = np.linspace(0.1, 1.0, start.coeffs.shape[0]) ** 2
    exact = LatticeApodizer(coeffs, 13, "d4", start.keep)
    coarse = np.asarray(exact.draw(*SamplingPlan(53).pupil_axes()))
    fine = np.asarray(exact.draw(*SamplingPlan(106).pupil_axes()))
    blocks = fine.reshape(53, 2, 53, 2).mean(axis=(1, 3))
    np.testing.assert_allclose(blocks, coarse, rtol=0, atol=ulps(40, 1.0))
    axes = SamplingPlan(53, pupil_offset_px=(0.3, -0.2)).pupil_axes()
    np.testing.assert_allclose(
        np.tensordot(coeffs, exact.modes(*axes), axes=1),
        np.asarray(exact.draw(*axes)),
        rtol=0,
        atol=ulps(40, 1.0),
    )


@vv.case("design-edge-area", "code-verification", basis="floating-point")
@pytest.mark.parametrize(
    ("inner_radius_m", "width_m"),
    [(0.0, 0.0), (0.36, 0.0), (0.36, 0.12), (0.04, 0.12)],
)
def test_circular_outline_area(inner_radius_m, width_m):
    """Fails if a hole winds forward or struts cut the wrong area at a tip.

    Integrate each strip across the disc. Their intersection is a square
    of side width_m. It lies inside the hole for the annular petals and
    covers the hole for the pointed petals. Allow 32 ULPs for intersections
    and the sum of the raster.

    Args:
        inner_radius_m: Radius of the obstruction in meters.
        width_m: Full diagonal strut width in meters.
    """
    outer_m = DIAMETER_M / 2
    half_m = width_m / 2

    def band_area_m2(radius_m):
        """Integrate a chord across a strip centered on the disc.

        Args:
            radius_m: Disc radius in meters.

        Returns:
            Area of one strip within the disc, in square meters.
        """
        return 2 * (
            half_m * np.sqrt(radius_m**2 - half_m**2)
            + radius_m**2 * np.arcsin(half_m / radius_m)
        )

    area_m2 = np.pi * outer_m**2 - 2 * band_area_m2(outer_m)
    if inner_radius_m > width_m / np.sqrt(2):
        area_m2 -= np.pi * inner_radius_m**2 - 2 * band_area_m2(inner_radius_m)
    else:
        area_m2 += width_m**2
    outline = circular_outline(outer_m, inner_radius_m, width_m)
    coverage = outline_coverage(outline, PixelGrid.pupil(64), DIAMETER_M)
    np.testing.assert_array_max_ulp(
        coverage.sum() * (DIAMETER_M / 64) ** 2, area_m2, maxulp=32
    )


@vv.case("design-edge-area", "code-verification", basis="floating-point")
def test_square_outline_area():
    """Fails if half width is treated as side length or the winding is reversed.

    Allow eight ULPs for coordinate conversion and summing the cut pixels.
    """
    half_width_m = 2.4
    coverage = outline_coverage(
        square_outline(half_width_m), PixelGrid.pupil(64), DIAMETER_M
    )
    np.testing.assert_array_max_ulp(
        coverage.sum() * (DIAMETER_M / 64) ** 2, (2 * half_width_m) ** 2, maxulp=8
    )


@vv.case("design-edge-area", "code-verification", basis="exact-algebra")
def test_circular_outline_rejects_invalid_openings():
    """Fails if negative dimensions or struts closing the petals are accepted."""
    with pytest.raises(ValueError, match="radii"):
        circular_outline(3.0, -0.1)
    with pytest.raises(ValueError, match="radii"):
        circular_outline(3.0, 3.0)
    with pytest.raises(ValueError, match="strut_width_m"):
        circular_outline(3.0, strut_width_m=-0.1)
    with pytest.raises(ValueError, match="strut_width_m"):
        circular_outline(3.0, strut_width_m=3.0 * np.sqrt(2))


@pytest.mark.float64_only(reason="design functions require float64")
@vv.case("design-edge-area", "code-verification", basis="floating-point")
def test_disc_occulter_blocks_the_exact_disc_area():
    """Fails if the mask uses point counts or a radius in the wrong units.

    A nonintegral radius cuts the focal pixels. Allow 16 ULPs for the
    angular conversion, circle intersections and the transmission sum.
    """
    radius_lod = 2.37
    design = Prescription(
        circular_outline(3.0), (("mask", DiscOcculter(radius_lod)),), 620.0, DIAMETER_M
    )
    plan = SamplingPlan(64, mask_samples_per_lod=5.0)
    mask = design.draw(plan).path.stage("mask")
    blocked = 1 - np.asarray(mask.transmission)
    np.testing.assert_array_max_ulp(
        blocked.sum() / plan.mask_samples_per_lod**2, np.pi * radius_lod**2, maxulp=16
    )


@vv.case("design-stop-edge", "code-verification", basis="exact-algebra")
def test_same_plane_stop_belongs_in_the_entrance_outline():
    """Fails if a pupil multiplier permits a second coverage on the same plane."""
    entrance = circular_outline(3.0)
    stages = (("strips", StripApodizer([1.0])), ("stop", entrance))
    with pytest.raises(ValueError, match="entrance outline"):
        Prescription(entrance, stages, WAVELENGTH_NM, DIAMETER_M)


@pytest.mark.float64_only(reason="design functions require float64")
@vv.case("design-stop-edge", "code-verification", basis="exact-algebra")
def test_pupil_offset_requires_guard_for_entrance_and_stop():
    """Fails if an offset can silently crop either pupil outline."""
    disc = circular_outline(3.0)
    plan = SamplingPlan(64, pupil_offset_px=(0.5, 0.0))
    design = Prescription(disc, (), WAVELENGTH_NM, DIAMETER_M)
    with pytest.raises(
        MeasurementError, match=r"clips the entrance.*pupil_guard_px"
    ) as clipped:
        design.draw(plan)
    assert clipped.value.token == "pupil_clipped"
    stages = (("mask", DiscOcculter(3.0)), ("lyot", disc))
    small = Prescription(circular_outline(2.4), stages, WAVELENGTH_NM, DIAMETER_M)
    with pytest.raises(
        MeasurementError, match=r"clips stop 'lyot'.*pupil_guard_px"
    ) as clipped:
        small.draw(plan)
    assert clipped.value.token == "pupil_clipped"
    guarded = SamplingPlan(64, pupil_offset_px=(0.5, 0.0), pupil_guard_px=1)
    assert design.draw(guarded).entrance.data.shape == (66, 66)
    assert small.draw(guarded).path.stage("lyot").coverage.shape == (66, 66)


@pytest.mark.float64_only(reason="design functions require float64")
@vv.case("design-identity", "code-verification", basis="floating-point")
def test_disc_and_lattice_share_the_pupil_offset():
    """Fails if either drawing swaps or reverses the offset or shifts the field.

    A disc's first moment includes the centroid offsets of its cut pixels.
    The central hat spans an integer number of pixels on each side, so its
    pixel-center weighted mean is exact. Allow 32 ULPs at unit pixel scale
    for the cancellations about the raster center and the two divisions.
    """
    disc = circular_outline(3.0)
    hat = LatticeApodizer([1.0], 3, "d4", (False, False, True))
    stages = (("hat", hat), ("mask", DiscOcculter(3.0)), ("stop", disc))
    design = Prescription(disc, stages, WAVELENGTH_NM, DIAMETER_M)
    plan = SamplingPlan(64, pupil_offset_px=(0.3, -0.2), pupil_guard_px=1)
    drawn = design.draw(plan)
    grid = drawn.entrance.grid
    assert grid.is_geometric
    rows, cols = np.indices(grid.shape)
    coords_px = np.array([cols - grid.center_x, rows - grid.center_y])
    stop = drawn.path.stage("stop")
    coverage = np.asarray(drawn.entrance.data.real)
    np.testing.assert_array_equal(coverage, stop.coverage)
    inside_px = coords_px + np.array([stop.centroid_x_px, stop.centroid_y_px])
    lattice = np.asarray(drawn.path.stage("hat").transmission)
    for weights, points_px in ((coverage, inside_px), (lattice, coords_px)):
        center_px = (weights * points_px).sum(axis=(1, 2)) / weights.sum()
        np.testing.assert_allclose(center_px, [-0.3, 0.2], rtol=0, atol=ulps(32, 1.0))


@pytest.mark.float64_only(reason="design functions require float64")
@vv.case("design-stop-edge", "code-verification", basis="exact-algebra")
def test_centroid_stop_is_the_pixel_mean_of_a_stopped_linear_field():
    """A centroid stop returns the exact pixel mean of stop times a linear field.

    Fails if the centroid moments have the wrong sign, axis or unit, or if
    the stop multiplies by coverage alone. A square clips each pixel to a
    rectangle. The integral is its area times the field at its midpoint.
    Allow 40 ULPs at unit amplitude for clipping and central differences.
    """
    half_width_m = 2.4
    design = _lyot_design(square_outline(half_width_m))
    plan = SamplingPlan(40, pupil_offset_px=(0.3, -0.2), pupil_guard_px=1)
    x, y, pitch = plan.pupil_axes()

    def linear(px, py):
        """Evaluate a complex affine field.

        Args:
            px: Horizontal position in pupil diameters.
            py: Vertical position in pupil diameters.

        Returns:
            Field amplitude.
        """
        return (0.7 - 0.2j) + (1.3 + 0.4j) * px + (-0.6 + 0.9j) * py

    drawn = design.draw(plan)
    field = Field(linear(x, y), drawn.entrance.grid, PlaneKind.PUPIL)
    stop = drawn.path.stage("lyot")
    half = half_width_m / DIAMETER_M
    left, right = np.clip([x - pitch / 2, x + pitch / 2], -half, half)
    bottom, top = np.clip([y - pitch / 2, y + pitch / 2], -half, half)
    area = (right - left) * (top - bottom)
    mean = area / pitch**2 * linear((left + right) / 2, (bottom + top) / 2)
    np.testing.assert_allclose(stop(field).data, mean, rtol=0, atol=ulps(40, 1.0))
    assert np.abs(stop.coverage * linear(x, y) - mean).max() > 1e-3


@pytest.fixture
def edge_stop():
    """Build a small stop with cut pixels on all four raster edges.

    Returns:
        The pupil grid and its stop.
    """
    grid = PixelGrid.pupil(6)
    disc = circular_outline(3.0)
    return grid, CentroidStop(*outline_moments(disc, grid, DIAMETER_M))


@pytest.mark.float64_only(reason="design functions require float64")
@vv.case("design-stop-edge", "code-verification", basis="floating-point")
def test_centroid_stop_adjoint(edge_stop, chromatic_field):
    """Fails if the transpose drops replicated edge terms or mixes wavelengths.

    Allow 32 ULPs at the Cauchy-Schwarz scale for the complex products,
    differences and reductions.

    Args:
        edge_stop: Grid and pupil stop with cut edge pixels.
        chromatic_field: Supplies a three-node spectrum.
    """
    grid, stop = edge_stop
    assert isinstance(stop, Element) and is_field_linear(stop)
    assert preserves_spectrum(stop) and not stop.pointwise
    spectrum = chromatic_field.spectrum
    rng = np.random.default_rng(0)
    shape = (2, spectrum.nodes_nm.shape[1], *grid.shape)
    samples = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    u, v = (Field(data, grid, PlaneKind.PUPIL, spectrum) for data in samples)
    forward = stop(u)
    adjoint = stop.adjoint(v)
    assert forward.spectrum is adjoint.spectrum is spectrum
    mono = Field(u.data[1], grid, PlaneKind.PUPIL)
    np.testing.assert_array_equal(forward.data[1], stop(mono).data)
    lhs, rhs = inner(forward, v), inner(u, adjoint)
    scale = jnp.sqrt(inner(forward, forward).real * inner(v, v).real)
    np.testing.assert_allclose(lhs, rhs, rtol=0, atol=ulps(32, scale))


@pytest.mark.float64_only(reason="design functions require float64")
@vv.case("design-stop-edge", "code-verification", basis="floating-point")
def test_centroid_stop_norm_bound(edge_stop):
    """Fails if the declared gain ignores amplification by the differences.

    The singular values are unchanged by the common pixel area. Allow
    36 ULPs for the dense singular value calculation on 36 columns.

    Args:
        edge_stop: Grid and pupil stop with cut edge pixels.
    """
    grid, stop = edge_stop
    size = np.prod(grid.shape)

    def column(vector):
        """Apply the stop to one coordinate vector.

        Args:
            vector: Flattened unit impulse.

        Returns:
            One column of the dense operator.
        """
        field = Field(vector.reshape(grid.shape), grid, PlaneKind.PUPIL)
        return stop(field).data.ravel()

    matrix = jax.vmap(column, out_axes=1)(jnp.eye(size))
    largest = np.linalg.svd(np.asarray(matrix), compute_uv=False)[0]
    bound = stage_norm_bound(stop)
    assert 1.0 < largest <= bound + ulps(size, largest)


@vv.case("design-identity", "code-verification", basis="exact-algebra")
def test_free_drawings_refuse_coefficients_off_the_working_precision():
    """A coefficient vector must be floating at the working precision.

    Fails if an integer vector is accepted: fitted coefficients are cast to
    the vector's dtype, so a solved transmission of 0.4 would be stored as 0
    while the solve record reports the requirement met. No existing test
    covered the coefficient dtype.
    """
    with pytest.raises(ValueError, match="coefficients must be"):
        StripApodizer(np.asarray([1, 1]))
    narrow = np.float16
    with pytest.raises(ValueError, match="coefficients must be"):
        StripApodizer(np.asarray([1.0, 1.0], dtype=narrow))
    assert StripApodizer(jnp.ones(2)).coeffs.dtype == jnp.ones(2).dtype


@pytest.mark.float32_only(reason="checks the float64 refusal")
@vv.case("design-requirement-controls", "code-verification", basis="exact-algebra")
def test_design_functions_refuse_float32():
    """Design functions raise instead of running in float32.

    Fails if a design could be measured at a precision that cannot represent
    1e-10 leakage.
    """
    design = Prescription(circular_outline(3.0), (), WAVELENGTH_NM, DIAMETER_M)
    problem = Problem((ThroughputFloor("core", 8.0, 0.5, 0.05),))
    grid = PixelGrid.focal(9, 0.5, design.frame())
    with pytest.raises(PrecisionError):
        field_products(design, SamplingPlan(32), (), image_grid=grid)
    with pytest.raises(PrecisionError):
        normalized_image(design.draw(SamplingPlan(32)), design.frame(), grid)
    with pytest.raises(PrecisionError):
        evaluate(design, problem, SamplingPlan(32))
    with pytest.raises(PrecisionError):
        verify(design, problem, Ladder.standard(design, SamplingPlan(128)))


@vv.case("design-identity", "code-verification", basis="exact-algebra")
def test_public_design_api():
    """Fails if a user entry vanishes or a camera implementation leaks out."""
    expected = {
        "AbstractFocalDrawing",
        "AbstractFreeDrawing",
        "AbstractPupilDrawing",
        "AnnulusRegion",
        "AxisError",
        "CameraPolicy",
        "CameraRecord",
        "CentroidStop",
        "DiscOcculter",
        "Drawn",
        "FieldProducts",
        "FitPolicy",
        "ImageStatistic",
        "Interval",
        "Ladder",
        "LatticeApodizer",
        "LeakageCap",
        "Measurement",
        "MeasurementError",
        "Perturbation",
        "Prescription",
        "Problem",
        "RectangleRegion",
        "SamplingPlan",
        "SolveRecord",
        "StripApodizer",
        "ThroughputFloor",
        "Verdict",
        "VerifyRecord",
        "VortexMask",
        "circular_outline",
        "evaluate",
        "field_margin",
        "field_products",
        "half_far_crossing",
        "normalized_image",
        "score_at_samplings",
        "solve",
        "square_outline",
        "verify",
    }
    assert sorted(design_api.__all__) == sorted(expected)
    assert all(hasattr(design_api, name) for name in expected)
