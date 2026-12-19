"""Analytic controls for the design package: drawing, measuring and identity.

Each control has a closed-form answer, so a wrong normalization, a mislabeled
measurement rule or a requirement that cannot fail shows up without any
optimized design.
"""

import ineedvalidation as vv
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils import PrecisionError
from scipy.interpolate import RegularGridInterpolator
from scipy.special import j0, j1

from physicaloptix.core import Field, PlaneKind
from physicaloptix.design import (
    LEGACY_RULE,
    AnnulusRegion,
    CircularAperture,
    DiscOcculter,
    Ladder,
    LatticeApodizer,
    LeakageCap,
    Prescription,
    Problem,
    SamplingPlan,
    SquareAperture,
    StripApodizer,
    ThroughputFloor,
    VortexMask,
    evaluate,
    normalized_image,
    verify,
)
from physicaloptix.design.measure import image_axes, normalized_field

WAVELENGTH_NM = 500.0
DIAMETER_M = 6.0
HOLE = AnnulusRegion(6.0, 15.0)


def _lyot_design(lyot_radius):
    aperture = CircularAperture(0.5)
    return Prescription(
        aperture,
        (
            ("apodizer", LatticeApodizer.covering(aperture, 12, "d4", 64)),
            ("occulter", DiscOcculter(5.0)),
            ("lyot", CircularAperture(lyot_radius)),
        ),
        WAVELENGTH_NM,
        DIAMETER_M,
    )


@pytest.mark.float64_only(reason="design functions require float64")
@vv.case("airy-fraunhofer", "code-verification", basis="exact-algebra")
def test_open_circle_matches_airy_and_legacy_core_is_labeled():
    """An open circle images to the Airy pattern; the legacy core reads low.

        Fails if the entrance-peak normalization or the image scale is wrong, or
    if the whole-pixel core rule silently became true aperture photometry.
    The gray-edge raster is the aperture averaged over one pixel, which
    multiplies the image intensity by about 1 - (pi r / n)^2 / 3; the
    tolerance is 3 times the largest such change inside 5 lambda/D (about
    1e-4 of the peak at n = 128), the margin covering the sampling replicas,
    and is far below a normalization error. The legacy core counts the 24
    quarter-pitch pixels whose centers lie within 0.7 lambda/D (area 1.50
    against pi 0.7^2 = 1.539, 2.5 percent less), so it must read below the
    closed-form encircled energy, by about one percent, and not equal it.
    """
    design = Prescription(CircularAperture(0.5), (), WAVELENGTH_NM, DIAMETER_M)
    plan = SamplingPlan(128)
    image, _ = normalized_image(design.draw(plan), design.frame())
    x, y = image_axes(design.draw(plan).image_grid)
    r = np.hypot(x, y)
    inner = r <= 5.0
    airy = (2 * j1(np.pi * r[inner]) / (np.pi * r[inner])) ** 2
    smear = 3 * np.max(airy * (np.pi * r[inner] / plan.n_pupil) ** 2 / 3)
    np.testing.assert_allclose(image[inner], airy, rtol=0, atol=smear)

    problem = Problem((ThroughputFloor("core", 8.0, 0.5, 0.05),))
    measured = evaluate(design, problem, plan)
    assert measured.rule == LEGACY_RULE
    encircled = 1 - j0(np.pi * 0.7) ** 2 - j1(np.pi * 0.7) ** 2
    ratio = measured.values["core"] / encircled
    assert 0.985 < ratio < 0.995


@pytest.mark.medium(reason="seven sampling plans, each compiled once")
@pytest.mark.float64_only(reason="design functions require float64")
@vv.case("design-requirement-controls", "code-verification", basis="exact-algebra")
def test_blocked_lyot_stop_meets_the_cap_and_fails_the_floor():
    """A fully blocked Lyot stop is dark, and the throughput floor says fail.

    Fails if a leakage cap alone can make a design acceptable: an opaque
    downstream optic meets any cap exactly, so only the floor can reject it.
    """
    problem = Problem(
        (
            LeakageCap("hole_mean", "mean", HOLE, 1e-10, 1e-11),
            ThroughputFloor("core", 8.0, 0.2, 0.02),
        )
    )
    ladder = Ladder.doubling(SamplingPlan(64, mask_samples_per_lod=4.0))
    record = verify(_lyot_design(0.0), problem, ladder)
    assert record.statuses() == {"hole_mean": "pass", "core": "fail"}
    assert {v.evidence for v in record.verdicts} == {"replayed"}
    assert record.verdicts[1].value == 0.0


@pytest.mark.float64_only(reason="design functions require float64")
@vv.case("vortex-ideal-null", "code-verification", basis="literature")
@pytest.mark.parametrize("charge", [2, 4])
def test_even_charge_vortex_reaches_its_null(charge):
    """An even-charge vortex on a clear circle is dark behind a Lyot stop.

    Fails if a focal drawing is bound to the wrong pupil sampling or the
    leakage normalization is off by a large factor. The exact answer is zero
    (Mawet et al. 2005); the residual limit of 1e-10 was fixed beforehand as
    the deepest leakage requirement these design functions are used at.
    """
    design = Prescription(
        CircularAperture(0.5),
        (("vortex", VortexMask(charge)), ("lyot", CircularAperture(0.4))),
        WAVELENGTH_NM,
        DIAMETER_M,
    )
    problem = Problem((LeakageCap("null", "mean", AnnulusRegion(3.0, 10.0), 1e-10, 0),))
    measured = evaluate(design, problem, SamplingPlan(128))
    assert 0 <= measured.values["null"] < 1e-10


@pytest.mark.float64_only(reason="design functions require float64")
@vv.case("design-identity", "code-verification", basis="exact-algebra")
def test_identity_binds_the_entrance_and_redraw_is_grid_free():
    """The digest covers the entrance; coefficients redraw at any sampling.

    Fails if the same stages behind a different aperture share an identity,
    if an offset that pushes the aperture off the raster is drawn silently,
    if a coefficient change leaves the identity unchanged, or if redrawing
    the lattice at twice the sampling does not reproduce the same function
    (the coarse pixel centers interleave the fine ones, so the mean of each
    2 x 2 block of a bilinear function equals the coarse sample wherever no
    lattice node falls inside the block).
    """
    design = _lyot_design(0.46)
    obscured = Prescription(
        CircularAperture(0.5, 0.06, 0.02), design.stages, WAVELENGTH_NM, DIAMETER_M
    )
    apodizer = design.stage("apodizer")
    coeffs = np.linspace(0.2, 1.0, apodizer.coeffs.shape[0])
    changed = design.with_coeffs("apodizer", coeffs)
    assert len({design.digest(), obscured.digest(), changed.digest()}) == 3
    with pytest.raises(ValueError, match="clips the entrance"):
        design.draw(SamplingPlan(64, pupil_offset_px=(0.5, 0.0)))
    guarded = SamplingPlan(64, pupil_offset_px=(0.5, 0.0), pupil_guard_px=1)
    assert design.draw(guarded).entrance.data.shape == (66, 66)
    assert changed.with_coeffs("apodizer", coeffs).digest() == changed.digest()

    drawing = changed.stage("apodizer")
    coarse = np.asarray(drawing.draw(*SamplingPlan(44).pupil_axes()))
    fine = np.asarray(drawing.draw(*SamplingPlan(88).pupil_axes()))
    blocks = fine.reshape(44, 2, 44, 2).mean(axis=(1, 3))
    modes = drawing.modes(*SamplingPlan(44).pupil_axes())
    np.testing.assert_allclose(
        np.tensordot(coeffs, modes, axes=1), coarse, rtol=0, atol=1e-14
    )
    # 12 lattice nodes span 11 cells of 4 coarse pixels: nodes sit on coarse
    # pixel edges, never inside a 2 x 2 fine block.
    np.testing.assert_allclose(blocks, coarse, rtol=0, atol=1e-14)


@pytest.mark.float64_only(reason="design functions require float64")
@vv.case("design-identity", "code-verification", basis="exact-algebra")
def test_pixel_mean_lattice_nests_exactly_across_samplings():
    """Pixel-mean hats are exact means: block means of a finer drawing agree.

    Fails if the pixel-mean drawing is not the exact average of the bilinear
    function over each pixel (a wrong primitive, kink handling or pitch).
    Exact means nest: the mean of each 2 x 2 block at 106 samples is the
    pixel mean at 53 samples, for a 13-node lattice whose nodes fall inside
    pixels at both samplings. Point sampling does not have this property,
    which the control asserts. The mode stack must give the same drawing.
    """
    aperture = CircularAperture(0.5)
    start = LatticeApodizer.covering(aperture, 13, "d4", 53)
    coeffs = np.linspace(0.1, 1.0, start.coeffs.shape[0]) ** 2
    exact = LatticeApodizer(coeffs, 13, "d4", start.keep, "pixel_mean")
    centers = LatticeApodizer(coeffs, 13, "d4", start.keep)
    assert exact != centers

    def block_error(drawing):
        coarse = np.asarray(drawing.draw(*SamplingPlan(53).pupil_axes()))
        fine = np.asarray(drawing.draw(*SamplingPlan(106).pupil_axes()))
        return np.abs(fine.reshape(53, 2, 53, 2).mean(axis=(1, 3)) - coarse).max()

    assert block_error(exact) < 1e-14
    assert block_error(centers) > 1e-4
    axes = SamplingPlan(53, pupil_offset_px=(0.3, -0.2)).pupil_axes()
    np.testing.assert_allclose(
        np.tensordot(coeffs, exact.modes(*axes), axes=1),
        np.asarray(exact.draw(*axes)),
        rtol=0,
        atol=1e-14,
    )


@pytest.mark.float64_only(reason="design functions require float64")
@vv.case("design-identity", "code-verification", basis="exact-algebra")
def test_covered_mean_makes_the_edge_product_a_pixel_mean():
    """Coverage times a covered-mean apodizer is the mean of the product.

    Fails if the apodizer on aperture edge pixels is averaged over the wrong
    region or with the wrong node weights, or if the mode stack disagrees
    with the drawing. The reference averages aperture times apodizer over
    the same 8 x 8 sub-pixel points, with the apodizer evaluated by an
    independent bilinear interpolator on node values read off a drawing at
    the node positions. Pixels the edge does not cut must hold the pixel
    mean. The offset plan puts the edge at generic sub-pixel positions.
    """
    aperture = CircularAperture(0.5, 0.11, 0.03)
    start = LatticeApodizer.covering(aperture, 13, "d4", 48)
    coeffs = np.linspace(0.1, 1.0, start.coeffs.shape[0]) ** 2
    edge = LatticeApodizer(coeffs, 13, "d4", start.keep, "covered_mean")
    plain = LatticeApodizer(coeffs, 13, "d4", start.keep, "pixel_mean")
    design = Prescription(aperture, (("apodizer", edge),), WAVELENGTH_NM, DIAMETER_M)
    plan = SamplingPlan(48, pupil_offset_px=(0.3, -0.2), pupil_guard_px=1)
    x, y, pitch = plan.pupil_axes()

    nodes_at = np.linspace(-0.5, 0.5, 13)
    centers = LatticeApodizer(coeffs, 13, "d4", start.keep)
    node_values = np.asarray(centers.draw(nodes_at[None, :], nodes_at[:, None], 1.0))
    interpolate = RegularGridInterpolator((nodes_at, nodes_at), node_values)
    sub = ((np.arange(8) + 0.5) / 8 - 0.5) * pitch
    product = np.zeros((50, 50))
    for dy in sub:
        for dx in sub:
            px, py = np.broadcast_arrays(x + dx, y + dy)
            inside = aperture.inside(px, py)
            points = np.stack([py[inside], px[inside]], axis=-1)
            product[inside] += interpolate(points) / 64

    cover = aperture.draw(x, y, pitch)
    drawn = np.asarray(design.draw(plan).path.stage("apodizer").transmission)
    cut = (cover > 0) & (cover < 1)
    assert cut.sum() > 300
    np.testing.assert_allclose((cover * drawn)[cut], product[cut], rtol=0, atol=1e-14)
    np.testing.assert_allclose(
        drawn[~cut], np.asarray(plain.draw(x, y, pitch))[~cut], rtol=0, atol=1e-14
    )
    np.testing.assert_allclose(
        np.tensordot(coeffs, edge.modes(x, y, pitch, behind=aperture), axes=1),
        drawn,
        rtol=0,
        atol=1e-14,
    )


@pytest.mark.float64_only(reason="design functions require float64")
@vv.case("design-stop-edge", "code-verification", basis="exact-algebra")
def test_centroid_stop_is_the_pixel_mean_of_a_stopped_linear_field():
    """A centroid stop returns the exact pixel mean of stop times a linear field.

    Fails if the centroid moments have the wrong sign, axis or unit, or if
    the stop multiplies by coverage alone. For a field a + b x + c y the
    covered-part mean is the field at the covered centroid, so the stop's
    output must equal the brute-force mean of stop times field over the same
    8 x 8 sub-pixel points, on every pixel. Plain coverage must not, which
    the control asserts.
    """
    stop = CircularAperture(0.4, 0.13, 0.05, edge="centroid")
    design = Prescription(
        SquareAperture(0.5), (("stop", stop),), WAVELENGTH_NM, DIAMETER_M
    )
    plan = SamplingPlan(40, pupil_offset_px=(0.3, -0.2), pupil_guard_px=1)
    x, y, pitch = plan.pupil_axes()

    def linear(px, py):
        return (0.7 - 0.2j) + (1.3 + 0.4j) * px + (-0.6 + 0.9j) * py

    drawn = design.draw(plan)
    field = Field(jnp.asarray(linear(x, y)), drawn.entrance.grid, PlaneKind.PUPIL)
    stopped = np.asarray(drawn.path.stage("stop")(field).data)

    sub = ((np.arange(8) + 0.5) / 8 - 0.5) * pitch
    mean = np.zeros((42, 42), dtype=complex)
    for dy in sub:
        for dx in sub:
            mean += stop.inside(x + dx, y + dy) * linear(x + dx, y + dy) / 64
    np.testing.assert_allclose(stopped, mean, rtol=0, atol=1e-14)
    cover = stop.draw(x, y, pitch)
    assert np.abs(cover * linear(x, y) - mean).max() > 1e-3


@pytest.mark.medium(reason="four propagations up to 512 pupil samples")
@pytest.mark.float64_only(reason="design functions require float64")
@vv.case(
    "design-stop-edge",
    "solution-verification",
    refined_parameter="pupil samples across the diameter",
)
def test_centroid_stop_cuts_the_lyot_edge_error():
    """A centroid Lyot stop lowers the hole-field error at fixed sampling.

    Fails if the centroid stop stops correcting the field at the Lyot edge
    (the leading sampling error of an apodized Lyot path, whose Lyot-plane
    field is of order one at the stop edge). The error is the hole mean of
    the squared field difference from the same design at 512 samples, after
    dividing out the sinc(x / n) sinc(y / n) factor of a pixel-mean raster.
    Measured for this non-dark apodizer: 6.6e-10 with coverage and 2.5e-11
    with centroids at 128 samples, a factor of 26; the test asks for 10.
    """
    hole = AnnulusRegion(6.0, 15.0)

    def hole_field(edge, n):
        aperture = CircularAperture(0.5)
        start = LatticeApodizer.covering(aperture, 24, "d4", 128)
        coeffs = 0.55 + 0.45 * np.cos(0.37 * np.arange(start.coeffs.shape[0]))
        design = Prescription(
            aperture,
            (
                (
                    "apodizer",
                    LatticeApodizer(coeffs, 24, "d4", start.keep, "covered_mean"),
                ),
                ("occulter", DiscOcculter(5.0)),
                ("lyot", CircularAperture(0.46, edge=edge)),
            ),
            WAVELENGTH_NM,
            DIAMETER_M,
        )
        drawn = design.draw(SamplingPlan(n, mask_samples_per_lod=n / 16))
        x, y = image_axes(drawn.image_grid)
        field = normalized_field(drawn, design.frame())
        return (field / (np.sinc(x / n) * np.sinc(y / n)))[hole.contains(x, y)]

    reference = hole_field("centroid", 512)
    errors = {
        edge: np.mean(np.abs(hole_field(edge, 128) - reference) ** 2)
        for edge in ("coverage", "centroid")
    }
    assert errors["coverage"] == pytest.approx(6.6e-10, rel=0.2)
    assert errors["centroid"] < errors["coverage"] / 10


@vv.case("design-edge-area", "code-verification", basis="exact-algebra")
def test_row_quadrature_draws_a_strutted_aperture_to_its_closed_form_area():
    """Row integration reproduces the area of an obscured, strutted circle.

    Fails if the row breakpoints miss an edge, if a sliver along a pixel
    boundary is dropped, or if point counting is silently used. The area is
    pi (R^2 - r^2) minus the two strut bands between the circles, each band
    2 [h sqrt(q^2 - h^2) + q^2 asin(h / q)] evaluated at q = R minus q = r for
    half width h (the struts cross inside the obscuration). Rows sample only
    y, with error from the square-root ends of the chords, measured 7e-7
    relative at 128 samples and 32 rows; the test allows 1e-5. Point counts
    on the same lattice are off by 1.5e-4, which the control asserts.
    """
    outer, inner, width = 0.5, 0.06, 0.02
    half = width / 2

    def band(q):
        return 2 * (half * np.sqrt(q**2 - half**2) + q**2 * np.arcsin(half / q))

    area = np.pi * (outer**2 - inner**2) - 2 * (band(outer) - band(inner))
    x, y, pitch = SamplingPlan(
        128, pupil_offset_px=(0.3, -0.2), pupil_guard_px=1
    ).pupil_axes()

    def drawn(quadrature):
        aperture = CircularAperture(outer, inner, width, 32, quadrature=quadrature)
        return aperture.draw(x, y, pitch).sum() * pitch**2

    assert drawn("rows") == pytest.approx(area, rel=1e-5)
    assert abs(drawn("points") / area - 1) > 5e-5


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
def test_design_functions_refuse_float32():
    """Design functions raise instead of running in float32.

    Fails if a design could be measured at a precision that cannot represent
    1e-10 leakage.
    """
    design = Prescription(CircularAperture(0.5), (), WAVELENGTH_NM, DIAMETER_M)
    problem = Problem((ThroughputFloor("core", 8.0, 0.5, 0.05),))
    with pytest.raises(PrecisionError):
        evaluate(design, problem, SamplingPlan(32))
