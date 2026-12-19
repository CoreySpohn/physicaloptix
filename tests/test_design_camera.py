"""Field interpolation controls on synthetic complex pupils."""

import dataclasses
import math

import ineedvalidation as vv
import numpy as np
import pytest
from hwoutils import PrecisionError
from hwoutils.testing import ulps
from optixstuff.grids import PixelGrid

from physicaloptix.core.grid import grid_axis
from physicaloptix.design.camera import (
    CameraPolicy,
    FinalPupil,
    ImageInterpolant,
    _remainder_field,
    build_interpolants,
    evaluate_interpolant,
    probe_residual,
)
from physicaloptix.transforms import cmft_fwd

BOX = (-15.0, 15.0, -15.0, 15.0)
POLICY = CameraPolicy()


def _pupil(field, pitch_diam):
    """Place a synthetic field on the camera axis of an open unit square.

    Args:
        field: Complex pupil samples.
        pitch_diam: Sampling pitch in pupil diameters.

    Returns:
        Final pupil normalized to a unit peak and unit entering energy.
    """
    grid = PixelGrid.regular(field.shape, pitch_diam, "pupil_diameter")
    axis = grid_axis(grid)
    row, column = np.nonzero(field)
    radius = np.max(abs(axis[np.r_[row, column]]), initial=0.0)
    return FinalPupil(field, axis, pitch_diam, radius, 1.0, 1.0)


def _probes(box_lod):
    """Choose center, side midpoints, corners and a witness on the inner ring.

    Args:
        box_lod: Bounds of a square in lambda/D.

    Returns:
        Box probes, inner cardinal points and an off-axis witness.
    """
    left, right, bottom, top = box_lod
    x, y = (left + right) / 2, (bottom + top) / 2
    radius = (right - left) / 4
    return [
        *((u, v) for u in (left, x, right) for v in (bottom, y, top)),
        (x + radius, y),
        (x - radius, y),
        (x, y - radius),
        (x, y + radius),
        (x + 0.6 * radius, y + 0.8 * radius),
    ]


@pytest.mark.float64_only(reason="double precision field error budget")
@vv.case("airy-fraunhofer", "code-verification", basis="floating-point")
def test_order_and_remainder():
    """Fails if the search stops too early or misses the first admissible order.

    Compare logarithmic evaluation to direct integer factorials. Allow 512
    roundings at the bound scale for exponentiating logs of order 350.
    """
    field = np.zeros((17, 17), dtype=np.complex128)
    field[:-1, :-1] = 1
    pupil = _pupil(field, 1 / 16)
    primary, check = build_interpolants(pupil, BOX, 1, POLICY)
    assert primary.l1_mass == 1
    assert primary.pad_field == 1e-10
    assert (primary.order, check.order) == (89, 96)
    for order in (49, 88, 89, 96, 97):
        bound = _remainder_field(order, 0.5, (15, 15), 1)
        reference = 4 * order * (7.5 * math.pi) ** order / math.factorial(order)
        assert abs(bound - reference) <= ulps(512, reference)
        assert (reference <= 1e-11) == (order >= 89)
        if order == primary.order:
            assert primary.remainder_field == bound
        if order == check.order:
            assert check.remainder_field == bound
    with pytest.raises(RuntimeError, match="exhausted"):
        build_interpolants(pupil, BOX, 1, CameraPolicy(max_order=88))
    with pytest.raises(RuntimeError, match="400"):
        build_interpolants(pupil, (-300, 300, 0, 1), 1, POLICY)
    # A small enough mass would meet the target before the tails decrease.
    tiny = _pupil(field * 1e-30, 1 / 16)
    early, other = build_interpolants(tiny, BOX, 1, CameraPolicy(order_offset=3))
    assert (early.order, other.order) == (25, 28)


@pytest.mark.float64_only(reason="complex128 transform and remainder bound")
@vv.case("airy-fraunhofer", "code-verification", basis="floating-point")
@pytest.mark.parametrize("n", [16, 31, 48])
def test_random_fields_and_boxes(n):
    """Fails if the camera swaps axes, clips mass or understates the remainder.

    Compare 1000 independent coordinate pairs with the matrix transform.
    Allow 64 eps n times absolute mass for kernel phases, two length-n
    products and the cosine transform. Check the smaller weighted tail
    against direct powers, allowing 256 roundings for the logarithms.

    Args:
        n: Even, odd or extended raster size.
    """
    rng = np.random.default_rng(0)
    real, imag = rng.normal(size=(2, n, n))
    pitch = 1 / (n - 2)
    pupil = _pupil(real + 1j * imag, pitch)
    normalization = 2.5 if n == 31 else 0.75
    mass = math.fsum(np.hypot(real, imag).flat) * pitch**2 / normalization
    center = rng.uniform(-1, 1, size=2)
    hx, hy = rng.uniform(0.4, 1.5, size=2)
    left, right = center[0] - hx, center[0] + hx
    bottom, top = center[1] - hy, center[1] + hy
    box = (left, right, bottom, top)
    x = rng.uniform(left, right, size=1000)
    y = rng.uniform(bottom, top, size=1000)
    direct = np.asarray(cmft_fwd(pupil.field, pupil.axis_diam, y, x))
    reference = np.diag(direct) / normalization
    for polynomial in build_interpolants(pupil, box, normalization, POLICY):
        np.testing.assert_array_max_ulp(polynomial.l1_mass, mass, maxulp=4)
        np.testing.assert_array_max_ulp(
            polynomial.pad_field, 1e-10 * max(1, mass), maxulp=5
        )
        order = polynomial.order
        scale = math.pi * (n - 1) * pitch / 2
        a, b = sorted((scale * hx, scale * hy))
        bound = (
            2 * mass * (b**order + (2 * order - 1) * a**order) / math.factorial(order)
        )
        assert abs(polynomial.remainder_field - bound) <= ulps(256, bound)
        residual = np.max(abs(evaluate_interpolant(polynomial, x, y) - reference))
        assert residual <= polynomial.remainder_field + ulps(64 * n, mass)


@pytest.mark.float64_only(reason="independent double precision phase and scale probes")
@vv.case("airy-fraunhofer", "code-verification", basis="mutation")
def test_probe_rejects_coordinate_orientation_and_scale_errors():
    """Fails if the probe shares the camera axis, orientation or field scale.

    Mutate only one side of the comparison. The probe budget is one tenth
    of the arithmetic pad plus the actual interpolation remainder.
    """
    rng = np.random.default_rng(0)
    real, imag = rng.normal(size=(2, 16, 16))
    pupil = _pupil(real + 1j * imag, 1 / 16)
    normalization = math.sqrt(2)
    box = (-1.5, 2.5, -3.0, 1.0)
    points = _probes(box)
    primary, check = build_interpolants(pupil, box, normalization, POLICY)
    for polynomial in (primary, check):
        residual = probe_residual(pupil, polynomial, points, normalization)
        assert residual <= polynomial.pad_field / 10 + polynomial.remainder_field

    shifted = dataclasses.replace(
        pupil,
        axis_diam=pupil.axis_diam + pupil.pitch_diam / 2,
        support_radius_diam=0.5,
    )
    wrong, _ = build_interpolants(shifted, box, normalization, POLICY)
    transposed = dataclasses.replace(pupil, field=pupil.field.T)
    for source, polynomial, divisor in (
        (shifted, wrong, normalization),
        (transposed, primary, normalization),
        (pupil, primary, 2 * normalization),
    ):
        residual = probe_residual(source, polynomial, points, divisor)
        assert residual > polynomial.pad_field / 10 + polynomial.remainder_field


@pytest.mark.float64_only(reason="double precision blocked and constant fields")
@vv.case("airy-fraunhofer", "code-verification", basis="exact-algebra")
def test_zero_mass_and_zero_radius():
    """Fails if a blocked path pays a pad or a central pixel loses its phase."""
    field = np.zeros((5, 5), dtype=np.complex128)
    blocked = _pupil(field, 0.25)
    field[2, 2] = 1 - 2j
    point = _pupil(field, 0.25)
    for pupil, expected in ((blocked, 0j), (point, (1 - 2j) / 32)):
        for polynomial in build_interpolants(pupil, BOX, 2, POLICY):
            assert polynomial.remainder_field == 0
            if pupil is blocked:
                assert polynomial.pad_field == 0
            values = evaluate_interpolant(polynomial, [[0], [2]], [0, -1, 3])
            np.testing.assert_array_equal(values, np.full((2, 3), expected))
            assert probe_residual(pupil, polynomial, _probes(BOX), 2) == 0


@pytest.mark.float64_only(reason="immutable double precision host samples")
@vv.case("design-identity", "code-verification", basis="exact-algebra")
def test_camera_inputs_and_ownership():
    """Fails if aliased arrays change a field or invalid inputs create an image."""
    axis = np.array([-0.25, 0.25])
    field = np.eye(2, dtype=np.complex128)
    pupil = FinalPupil(field, axis, 0.5, 0.25, 1, 1)
    polynomial = ImageInterpolant(field, BOX, 2, 0, 0, 1)
    field.fill(0)
    axis.fill(0)
    assert pupil.axis_diam[0] == -0.25
    assert pupil.field[0, 0] == polynomial.coefficients[0, 0] == 1
    for array in (pupil.axis_diam, pupil.field, polynomial.coefficients):
        assert not array.flags.writeable
    with pytest.raises(PrecisionError):
        dataclasses.replace(pupil, field=field.astype(np.complex64))
    with pytest.raises(ValueError, match="radius"):
        dataclasses.replace(pupil, support_radius_diam=0.1)
    with pytest.raises(ValueError, match="finite"):
        dataclasses.replace(pupil, field=np.full_like(field, math.nan))
    for divisor in (0, -1, math.inf, math.nan):
        with pytest.raises(ValueError, match="normalization"):
            build_interpolants(pupil, BOX, divisor, POLICY)
        with pytest.raises(ValueError, match="normalization"):
            probe_residual(pupil, polynomial, [(0, 0)], divisor)
    tiny = dataclasses.replace(pupil, field=pupil.field * 1e-200)
    with pytest.raises(ValueError, match="underflow"):
        build_interpolants(tiny, BOX, 1e200, POLICY)
    for box in ((), (0, 0, -1, 1), (0, 1, 1, -1), (0, 1, 0, math.inf)):
        with pytest.raises(ValueError):
            build_interpolants(pupil, box, 1, POLICY)
    with pytest.raises(ValueError, match="probe"):
        probe_residual(pupil, polynomial, [], 1)


@pytest.mark.float32_only(reason="image interpolation requires double precision")
@vv.case("design-requirement-controls", "code-verification", basis="exact-algebra")
def test_camera_refuses_single_precision_lane():
    """Fails if a camera can silently narrow a double precision pupil."""
    with pytest.raises(PrecisionError):
        _pupil(np.eye(2, dtype=np.complex128), 0.5)
