"""Field remainder, automatic derivatives and held-out direction measurements."""

from dataclasses import replace
from io import BytesIO
from math import sqrt
from typing import ClassVar

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import TEST_FRAME
from hwoutils.constants import two_pi
from hwoutils.provenance import StampMismatchError
from hwoutils.status import NO_LINEAR_BOUND, NONFINITE, OUT_OF_LINEAR_RANGE
from hwoutils.testing import ulps
from optixstuff.grids import PixelGrid
from optixstuff.spectral import Band, Quadrature, within_band
from scipy.stats import beta

from physicaloptix import (
    Field,
    ModeBasis,
    OpticalPath,
    PhaseScreen,
    PlaneKind,
    SampledOptic,
    Stage,
    linearity_residual,
    linearize,
    measure_remainder,
    remainder_bound,
)
from physicaloptix.multichannel import linearize_shared
from physicaloptix.sources import broadcast_to_spectrum
from physicaloptix.system import BeamSplitter, Branch, OpticalSystem
from physicaloptix.transforms import Fraunhofer


@pytest.fixture
def optics():
    grid = PixelGrid.pupil(2)
    field = Field(jnp.ones((2, 2)), grid, PlaneKind.PUPIL)
    basis = ModeBasis(jnp.array([[[1.0, 0.0], [-1.0, 0.0]]]), jnp.zeros(1))
    return OpticalPath(()), field, basis


class Difference(eqx.Module):
    plane: ClassVar = PlaneKind.PUPIL
    field_linear: ClassVar = True
    preserves_spectrum: ClassVar[bool] = True
    norm_bound: ClassVar = 1.0

    def __call__(self, field):
        # Two orthogonal rows of a normalized Hadamard matrix.
        a, b, c, d = field.data.ravel()
        data = jnp.stack([a + b - c - d, a - b + c - d, 0, 0]).reshape(2, 2) / 2
        return eqx.tree_at(lambda f: f.data, field, data)


class Square(eqx.Module):
    plane: ClassVar = PlaneKind.PUPIL

    def __call__(self, field):
        return eqx.tree_at(lambda f: f.data, field, field.data**2)


@vv.case("linearization", "code-verification", basis="exact-algebra")
def test_amplitude_law(optics):
    path, field, _ = optics
    basis = ModeBasis(jnp.ones((1, 2, 2)), jnp.zeros(1), "amplitude")
    eps = jnp.ones(1)
    mono = linearize(path, field, basis, wavelength_nm=500)
    assert mono.response.remainder.exact
    assert mono.response.remainder.command_law == "affine"
    assert linearity_residual(mono, path, field, basis, eps) == 0
    rule = Quadrature.build((Band(495, 505),), order=2)
    chrom = broadcast_to_spectrum(field, rule)
    lin = linearize(path, chrom, basis, wavelengths_nm=rule.nodes_nm[0])
    assert lin.response.remainder.command_law == "exponential"
    assert not lin.response.remainder.pure_phase
    error = linearity_residual(lin, path, chrom, basis, eps)
    np.testing.assert_allclose(error, np.expm1(1) - 1, atol=ulps(4, error), rtol=0)
    # One of two modes changes the amplitude too, so the smaller bound does not hold.
    two = ModeBasis(jnp.ones((2, 2, 2)), jnp.zeros(2))
    table = jnp.array([[1j, 1j], [0.5 + 1j, 0.5 + 1j]])
    nodes = rule.nodes_nm[0]
    lin = linearize(path, chrom, two, wavelengths_nm=nodes, dispersion=table)
    assert lin.response.remainder.bounded and not lin.response.remainder.pure_phase


@vv.case("linearization", "code-verification", basis="exact-algebra")
@pytest.mark.parametrize("stage_kind", ["undeclared", "method", "guard"])
def test_undeclared_stage_uses_derivative(optics, stage_kind):
    _, field, basis = optics
    expected = 2j * basis.B
    if stage_kind == "method":

        class MethodFlag(Square):
            def field_linear(self):
                return False

        op = MethodFlag()
    elif stage_kind == "guard":
        op = SampledOptic(
            jnp.zeros(field.grid.shape), field.grid, field.plane, guard=jnp.array(1.0)
        )
        expected = jnp.zeros_like(expected)
    else:
        op = Square()
    path = OpticalPath((Stage("optic", op),))
    lin = linearize(path, field, basis, wavelength_nm=2 * np.pi, method="analytic")
    assert lin.method in ("jvp", "jacfwd")
    assert not lin.response.remainder.bounded
    np.testing.assert_allclose(
        lin.response.G[0], expected, rtol=0, atol=ulps(4, jnp.asarray(2.0))
    )
    for model in [lin, linearize(path, field, basis, wavelength_nm=10, remainder=None)]:
        assert model.field(jnp.zeros(1), tolerance=1)[1] == NO_LINEAR_BOUND
    amplitude = ModeBasis(basis.B, basis.coeffs, "amplitude")
    affine = linearize(path, field, amplitude, wavelength_nm=500)
    assert not (affine.response.remainder.exact or affine.response.remainder.bounded)
    assert affine.field(jnp.array([0.1]), tolerance=0)[1] == NO_LINEAR_BOUND


@vv.case("linearization", "code-verification", basis="exact-algebra")
def test_dark_output_stage_order_and_intensity(optics, record_property):
    _, field, basis = optics
    wavelength = 2 * np.pi
    path = OpticalPath(
        (
            Stage("command", PhaseScreen(basis, field.grid, wavelength_nm=wavelength)),
            Stage("difference", Difference()),
        )
    )
    lin = linearize(
        path,
        field,
        wavelength_nm=wavelength,
        perturbation_stage="command",
        method="jvp",
    )
    assert jnp.all(lin.response.e_nom[0] == 0)
    step = jnp.array([0.1])
    smaller, larger = (
        linearity_residual(lin, path, field, None, proposal)
        for proposal in (step, 2 * step)
    )
    assert isinstance(smaller, jax.Array)
    order = float(jnp.log2(larger / smaller))
    record_property("observed_order", order)
    assert 1.9 < order < 2.1
    model, _ = lin.field(step, tolerance=1)
    exact = path.with_commands({"command": step}).propagate(field)[0].data
    assert linearity_residual(lin, path, field, basis, step) == smaller
    assert model[0, 1] == 0
    delta = remainder_bound(lin, path, field, None, step)
    intensity = abs(exact[0, 1]) ** 2 / jnp.sum(abs(field.data) ** 2)
    intensity_bound = delta**2  # The reference pixel is dark.
    record_property("dark_pixel_intensity", float(intensity))
    record_property("intensity_bound", float(intensity_bound))
    assert 0 < intensity <= intensity_bound


@vv.case("linearization", "code-verification", basis="exact-algebra")
def test_field_lanes_and_numerical_status(optics):
    path, field, basis = optics
    lin = linearize(path, field, basis, wavelength_nm=2 * np.pi)
    proposals = jnp.array([[0.1], [2.0], [0.0], [jnp.inf], [jnp.nan]])
    tolerance = 0.1

    def evaluate(eps):
        return lin.field(eps, tolerance=tolerance)

    predicted, words = jax.jit(jax.vmap(evaluate))(proposals)
    direct, word = jax.jit(lin.field)(proposals[0], tolerance=tolerance)
    np.testing.assert_array_equal(direct, predicted[0])
    assert word == words[0]
    assert jnp.all(jnp.isfinite(predicted))
    # A nonfinite command is broken, not out of range: no rebuild recovers it.
    np.testing.assert_array_equal(
        words, [0, OUT_OF_LINEAR_RANGE, 0, NONFINITE, NONFINITE]
    )

    def summed(eps):
        return evaluate(eps)[0][0, 0].imag

    grad = jax.grad(summed)
    batched = jax.jit(jax.vmap(grad))(proposals)
    # A unit-amplitude sample under a unit piston in radians has tangent +i.
    np.testing.assert_array_equal(grad(proposals[0]), [1.0])
    np.testing.assert_array_equal(batched[jnp.array([0, 3, 4])], [[1.0], [0.0], [0.0]])
    selected_grad = jax.jit(jax.grad(lambda x: jax.vmap(evaluate)(x)[0][0, 0, 0].imag))
    np.testing.assert_array_equal(selected_grad(proposals), [[1.0], [0], [0], [0], [0]])

    def selected_pixel(g):
        model = replace(lin, response=replace(lin.response, G=g[None]))
        pixels, _ = jax.vmap(lambda step: model.field(step, tolerance=tolerance))(
            proposals[jnp.array([0, 4])]
        )
        return pixels[0, 0, 0].imag

    expected_g = jnp.zeros_like(lin.response.G[0]).at[0, 0, 0].set(-0.1j)
    np.testing.assert_array_equal(
        jax.grad(selected_pixel)(lin.response.G[0]), expected_g
    )
    relabeled = replace(
        lin.response, wavelengths_nm=jnp.array([500.0]), tolerance=tolerance
    )
    assert relabeled.field(proposals[0])[1][0] == OUT_OF_LINEAR_RANGE
    with pytest.raises(ValueError, match="tolerance"):
        replace(lin.response, tolerance=jnp.nan)


@vv.case("linearization", "code-verification", basis="exact-algebra")
def test_probe_physical_radii_and_counts(optics, record_property):
    path, field, basis = optics
    basis = ModeBasis(
        jnp.concatenate([basis.B, 3 * jnp.ones_like(basis.B)]), jnp.zeros(2)
    )
    lin = linearize(path, field, basis, wavelength_nm=2 * np.pi)
    radii = jnp.array([0.1, 0.3])
    tolerance, count, seed = 0.0387, 6, 5
    weight = jnp.array([[1.0, 0.5], [0.5, 1.0]])

    def measure(scale, radii):
        return measure_remainder(
            lin,
            path,
            field,
            basis,
            scale=scale,
            radii=radii,
            tolerance=tolerance,
            n_probes=count,
            seed=seed,
            weight=weight,
        )

    def directions(seed):
        draws = jax.random.normal(jax.random.key(seed), (count, 2), dtype=radii.dtype)
        return draws / jnp.linalg.norm(draws, axis=1, keepdims=True)

    def direct(eps):
        phase = jnp.tensordot(eps, basis.B, axes=1)
        return (
            jnp.linalg.norm(jnp.sqrt(weight) * (jnp.expm1(1j * phase) - 1j * phase)) / 2
        )

    record = measure(jnp.ones(2), radii)
    proposals = directions(seed)[:, None] * radii[None, :, None]
    expected = jax.vmap(jax.vmap(direct))(proposals)
    np.testing.assert_allclose(
        record.probe_errors, expected, atol=ulps(8, jnp.ones(())), rtol=0
    )
    np.testing.assert_allclose(
        record.probe_radii,
        jnp.linalg.norm(proposals, axis=-1),
        atol=ulps(3, radii.max()),
        rtol=0,
    )
    rescaled = measure(2 * jnp.ones(2), radii / 2)
    np.testing.assert_array_equal(rescaled.probe_errors, record.probe_errors)
    assert rescaled.bound(jnp.ones(2)) == record.bound(jnp.ones(2))
    radius = jnp.max(jnp.where(jnp.max(expected, axis=0) <= tolerance, radii, 0))
    assert record.suggested_radius == radius
    held_out = jax.vmap(direct)(directions(seed + 1) * radius)
    k = int(jnp.count_nonzero(held_out > tolerance))
    assert 0 < k < count
    upper = 1.0 if k == count else beta.ppf(0.95, k + 1, count - k)
    record_property("holdout_exceedances", k)
    record_property("upper_95", float(upper))
    np.testing.assert_allclose(
        record.exceedance_upper, upper, atol=ulps(2, record.exceedance_upper), rtol=0
    )


@vv.case("linearization", "code-verification", basis="exact-algebra")
@pytest.mark.parametrize("place", ["input", "stage", "stage without a bound"])
def test_a_mode_beyond_the_light_does_not_widen_the_bound(place):
    """Fails if the bound reads a mode where the pupil is dark.

    The mode is 100 times larger there than under the light. The gain of the basis,
    that of the same modes behind a stop, and one with another scale are those of the
    modes without their far part, also in front of a stage without a norm bound.
    """
    grid = PixelGrid.pupil(4)
    light = jnp.zeros((4, 4)).at[1:3, 1:3].set(1.0)
    ramp = jnp.arange(16.0).reshape(4, 4) / 16
    far = jnp.stack([jnp.where(light > 0, ramp, 100.0), ramp])
    gains = []
    for modes in (far, far * light):
        basis = ModeBasis(modes, jnp.zeros(2))
        if place != "input":
            field = Field(jnp.ones((4, 4)), grid, PlaneKind.PUPIL)
            stop = SampledOptic(light, grid, PlaneKind.PUPIL)
            screen = PhaseScreen(basis, grid, wavelength_nm=500.0)
            path = OpticalPath((Stage("stop", stop), Stage("screen", screen)))
            if place == "stage without a bound":
                path = OpticalPath((*path.stages, Stage("free", Square())))
            lin = linearize(
                path, field, wavelength_nm=500.0, perturbation_stage="screen"
            )
            basis = None
        else:
            path, field = OpticalPath(()), Field(light, grid, PlaneKind.PUPIL)
            lin = linearize(path, field, basis, wavelength_nm=500.0)
        scaled = measure_remainder(lin, path, field, basis, scale=[1.0, 3.0])
        records = (lin.response.remainder, scaled)
        assert all(record.bounded == (place[5:] == "") for record in records)
        gains.append([float(record.row_gain) for record in records])
    np.testing.assert_array_equal(*gains)
    assert 0 < gains[0][0] < 0.02


@vv.case("linearization", "code-verification", basis="exact-algebra")
def test_probe_validation(optics):
    path, field, basis = optics
    lin = linearize(path, field, basis, wavelength_nm=2 * np.pi)
    with pytest.raises(ValueError, match="weight"):
        measure_remainder(lin, path, field, basis, weight=jnp.zeros((2, 2)))
    with pytest.raises(ValueError, match=r"shape|broadcast"):
        measure_remainder(
            lin, path, field, basis, weight=jnp.ones((4, 2, 2)), n_probes=1
        )
    with pytest.raises(ValueError, match="floor"):
        measure_remainder(lin, path, field, basis, radii=[1e-20])
    zero = eqx.tree_at(lambda f: f.data, field, jnp.zeros_like(field.data))
    with pytest.raises(ValueError, match="input_energy"):
        linearize(path, zero, basis, wavelength_nm=2 * np.pi)
    probed = linearize(
        path, field, basis, wavelength_nm=2 * np.pi, remainder="bound+probe"
    )
    assert probed.response.remainder.probe_errors.size > 0
    missing = linearize(path, field, basis, wavelength_nm=2 * np.pi, remainder=None)
    diagnostic = measure_remainder(missing, path, field, basis)
    assert not diagnostic.bounded
    assert diagnostic.status(jnp.zeros(1), 1) == NO_LINEAR_BOUND


def test_stale_basis_in_mapped_proposal(optics):
    path, field, basis = optics
    lin = linearize(path, field, basis, wavelength_nm=500.0)
    stale = eqx.tree_at(lambda b: b.B, basis, jnp.zeros_like(basis.B))
    with pytest.raises(StampMismatchError, match="center"):
        jax.jit(lambda eps: remainder_bound(lin, path, field, stale, eps))(jnp.ones(1))

    step = jnp.array([0.1])
    dynamic = jax.jit(lambda b: remainder_bound(lin, path, field, b, step))(stale)
    phase = 2 * np.pi * 0.1 / 500
    true_error = abs(np.expm1(1j * phase) - 1j * phase) / np.sqrt(2)
    assert dynamic >= true_error
    # An older record may carry unknown center words.
    unknown = eqx.tree_at(
        lambda m: m.response.remainder.center,
        lin,
        jnp.zeros_like(lin.response.remainder.center),
    )
    with pytest.warns(UserWarning, match="center"):
        assert jnp.isinf(remainder_bound(unknown, path, field, stale, step))


def test_affine_path_without_norm_bound(optics):
    _, field, mode = optics

    class Linear(Difference):
        field_linear: ClassVar = True
        preserves_spectrum: ClassVar[bool] = True
        norm_bound: ClassVar = None

    path = OpticalPath((Stage("difference", Linear()),))
    basis = ModeBasis(mode.B, mode.coeffs, "amplitude")
    lin = linearize(path, field, basis, wavelength_nm=500)
    assert not lin.response.remainder.bounded
    assert lin.response.remainder.exact
    assert lin.field(jnp.ones(1), tolerance=0)[1] == 0
    assert remainder_bound(lin, path, field, basis, jnp.ones(1)) == 0


@vv.case("linearization", "code-verification", basis="exact-algebra")
@pytest.mark.parametrize(
    "override", ["entrance-path", "entrance-basis", "named-path", "named-basis"]
)
def test_path_override_needs_its_own_declaration(optics, override):
    _, field, mode = optics

    class SquaringPath(OpticalPath):
        def propagate(self, field):
            output, taps = super().propagate(field)
            return Square()(output), taps

    class TenfoldBasis(ModeBasis):
        def opd(self):
            return 10 * super().opd()

    if override == "entrance-path":
        path = SquaringPath(())
        basis = ModeBasis(mode.B, mode.coeffs, "amplitude")
        lin = linearize(path, field, basis, wavelength_nm=500)
        expected = 2 * basis.B
    elif override == "entrance-basis":
        basis = TenfoldBasis(mode.B, mode.coeffs, "amplitude")
        lin = linearize(OpticalPath(()), field, basis, wavelength_nm=500)
        expected = basis.B
    else:
        basis_type, path_type, slope = (
            (ModeBasis, SquaringPath, 2)
            if override == "named-path"
            else (TenfoldBasis, OpticalPath, 10)
        )
        basis = basis_type(jnp.ones_like(mode.B), mode.coeffs)
        wavelength = 2 * np.pi
        screen = PhaseScreen(basis, field.grid, wavelength_nm=wavelength)
        path = path_type((Stage("phase", screen),))
        lin = linearize(
            path, field, wavelength_nm=wavelength, perturbation_stage="phase"
        )
        expected = slope * 1j * basis.B
        exact, _ = path.with_commands({"phase": jnp.array([0.1])}).propagate(field)
        np.testing.assert_allclose(exact.data, np.exp(0.1j * slope), rtol=1e-6)
    assert not lin.response.remainder.bounded
    assert not lin.response.remainder.exact
    np.testing.assert_allclose(lin.response.G[0], expected, rtol=1e-6, atol=0)
    assert lin.field(jnp.array([0.1]), tolerance=0.01)[1] == NO_LINEAR_BOUND


@pytest.mark.parametrize("named", [False, True])
def test_spectrum_override_is_unbounded(optics, named):
    _, field, mode = optics
    blue = Quadrature.monochromatic(250.0)

    class ShiftSpectrum(eqx.Module):
        plane: ClassVar = PlaneKind.PUPIL
        field_linear: ClassVar[bool] = True
        norm_bound: ClassVar[float] = 1.0

        def __call__(self, field):
            return eqx.tree_at(lambda f: f.spectrum, field, blue)

    red = Quadrature.monochromatic(500.0)
    basis = ModeBasis(jnp.ones_like(mode.B), mode.coeffs)
    if named:
        screen = PhaseScreen(basis, field.grid, wavelength_nm=500.0)
        output = Stage("screen", screen)
        args = {"perturbation_stage": "screen"}
    else:
        transform = Fraunhofer(
            field.grid,
            PixelGrid.focal(2, 1.0, TEST_FRAME),
            reference_wavelength_nm=500.0,
            on_undersampled="record",
        )
        output = Stage("focus", transform)
        data = jnp.array([[1.0, -1.0], [-1.0, 1.0]])
        field = eqx.tree_at(lambda f: f.data, field, data)
        args = {"basis": basis}
    field = broadcast_to_spectrum(field, red)
    path = OpticalPath((Stage("shift", ShiftSpectrum()), output))
    exact, _ = path.propagate(field)
    if not named:
        np.testing.assert_allclose(
            jnp.sqrt(exact.energy() / field.energy()), 4, rtol=1e-6
        )
    lin = linearize(path, field, wavelengths_nm=red.nodes_nm[0], **args)
    assert not lin.response.remainder.bounded
    assert lin.field(jnp.ones(1), tolerance=1)[1] == NO_LINEAR_BOUND


@pytest.mark.parametrize("transform", ["grad", "jacfwd", "vmap", "jit"])
def test_transformed_stop_transmission(optics, transform):
    _, field, basis = optics

    def slope(transmission):
        stop = SampledOptic(
            jnp.full(field.grid.shape, transmission), field.grid, field.plane
        )
        path = OpticalPath((Stage("stop", stop),))
        model = linearize(path, field, basis, wavelength_nm=2 * np.pi)
        return model.response.G[0, 0, 0, 0].imag, model.field(jnp.ones(1), tolerance=0)[
            1
        ]

    # The unit piston at this pixel has tangent i times the transmission.
    if transform == "vmap":
        values = jnp.array([0.25, 0.5])
        tangents, words = jax.vmap(slope)(values)
        np.testing.assert_allclose(tangents, values)
        np.testing.assert_array_equal(words, [NO_LINEAR_BOUND] * 2)
    elif transform == "jit":
        tangent, word = jax.jit(slope)(0.5)
        assert tangent == pytest.approx(0.5)
        assert word == NO_LINEAR_BOUND
        assert jax.jit(jax.grad(lambda t: slope(t)[0]))(0.5) == pytest.approx(1)
    else:
        assert getattr(jax, transform)(lambda t: slope(t)[0])(0.5) == pytest.approx(1)


def test_traced_incident_field_and_wavelength(optics):
    path, field, basis = optics

    def slope(amplitude, wavelength):
        incident = Field(amplitude * field.data, field.grid, field.plane)
        model = linearize(path, incident, basis, wavelength_nm=wavelength)
        return (
            model.response.G[0, 0, 0, 0].imag,
            model.response.remainder is None,
            model.response.wavelengths_nm,
            model.response.input_energy,
        )

    # A unit OPD gives i * amplitude * 2*pi / wavelength at the first pixel.
    tangent, unverified, waves, power = jax.jit(slope)(0.5, two_pi)
    np.testing.assert_allclose(waves, [two_pi])
    np.testing.assert_array_equal(power, [0.25])
    assert unverified and tangent == pytest.approx(0.5)
    derivative = jax.grad(lambda a, w: slope(a, w)[0], argnums=(0, 1))
    da, dw = jax.jit(derivative)(0.5, two_pi)
    assert da == pytest.approx(1)
    assert dw == pytest.approx(-0.5 / two_pi)


@pytest.mark.parametrize("shared", [False, True])
def test_traced_stage_grid_preserves_piston_tangent(shared):
    """Relabeling a grid leaves the unit piston tangent equal to i.

    Args:
        shared: Whether the geometry stage sits in a splitter branch.
    """

    class RelabelGrid(eqx.Module):
        plane: ClassVar = PlaneKind.FOCAL
        field_linear: ClassVar = True
        preserves_spectrum: ClassVar = True
        source: PixelGrid
        target: PixelGrid

        @property
        def norm_bound(self):
            """Scale the field energy norm by the square root of the area ratio."""
            return sqrt(self.target.pixel_area / self.source.pixel_area)

        def __call__(self, field):
            return Field(field.data, self.target, field.plane, field.spectrum)

    grid = PixelGrid.focal(2, 1.0, TEST_FRAME)
    field = Field(jnp.ones(grid.shape), grid, PlaneKind.FOCAL)
    basis = ModeBasis(jnp.ones((1, *grid.shape)), jnp.zeros(1))
    split = BeamSplitter.energy(0.0, grid=grid, plane=field.plane)

    def slope(wavelength):
        target = grid.to_arcsec(wavelength)
        path = OpticalPath(
            (
                Stage("relabel", RelabelGrid(grid, target)),
                Stage("restore", RelabelGrid(target, grid)),
            )
        )
        if shared:
            system = OpticalSystem(
                OpticalPath(()), split, (Branch("sci", "transmit", path),)
            )
            model = linearize_shared(system, field, wavelength_nm=two_pi, basis=basis)
            science = model["sci"]
            return science.g_shared[0, 0, 0], science.remainder is None
        model = linearize(path, field, basis, wavelength_nm=two_pi)
        return model.response.G[0, 0, 0, 0], model.response.remainder is None

    tangents, unverified = jax.vmap(slope)(jnp.array([500.0, 510.0]))
    np.testing.assert_array_equal(tangents, [1j, 1j])
    assert jnp.all(unverified)


@pytest.mark.parametrize("chunk_size", [None, 1])
def test_empty_command(optics, chunk_size):
    path, field, _ = optics
    basis = ModeBasis(jnp.empty((0, *field.grid.shape)), jnp.empty(0))
    model = linearize(path, field, basis, wavelength_nm=500, chunk_size=chunk_size)
    assert model.response.G[0].shape == (0, *field.grid.shape)
    assert model.response.remainder.row_gain == 0
    np.testing.assert_array_equal(model.response.e_nom[0], field.data)


def test_infinite_bound_at_infinite_tolerance(optics):
    path, field, basis = optics
    model = linearize(path, field, basis, wavelength_nm=2 * np.pi)
    # Half the squared phase exceeds the largest number in the record dtype.
    step = jnp.array(
        [2 * np.sqrt(float(jnp.finfo(field.data.real.dtype).max))],
        dtype=field.data.real.dtype,
    )
    assert jnp.isinf(model.response.remainder.bound(step))
    with pytest.raises(ValueError, match="tolerance"):
        replace(model.response, tolerance=jnp.inf)
    assert model.response.command_status(step) == OUT_OF_LINEAR_RANGE


@pytest.mark.parametrize("kind", ["amplitude", "opd"])
def test_entrance_ignores_integer_center(optics, kind):
    path, field, _ = optics
    basis = ModeBasis(jnp.ones((1, 2, 2), jnp.float32), jnp.zeros(1, jnp.int8), kind)
    model = linearize(path, field, basis, wavelength_nm=two_pi)
    eps = jnp.array([0.125], jnp.float32)
    bound = remainder_bound(model, path, field, basis, eps)
    error = abs(np.expm1(0.125j) - 0.125j) if kind == "opd" else 0
    if kind == "amplitude":
        assert model.response.remainder.exact and bound == 0
    assert error <= bound <= 0.008
    assert model.field(eps, tolerance=0.008)[1] == 0


@pytest.mark.parametrize("kind", ["amplitude", "opd"])
def test_nonfinite_record_displacements(optics, kind):
    path, field, _ = optics
    # Both the affine law and a zero phase mode have zero error for finite commands.
    modes = jnp.full((1, 2, 2), float(kind == "amplitude"), jnp.float32)
    basis = ModeBasis(modes, jnp.zeros(1, modes.dtype), kind)
    model = linearize(path, field, basis, wavelength_nm=500)
    steps = jnp.array([[0.0], [jnp.nan], [jnp.inf]], jnp.float32)

    @jax.jit
    def evaluate(eps):
        owner_bounds = jax.vmap(
            lambda e: remainder_bound(model, path, field, basis, e)
        )(eps)
        return (
            model.response.remainder.status(eps, 0),
            model.response.remainder.bound(eps),
            owner_bounds,
        )

    words, detached, owner = evaluate(steps)
    np.testing.assert_array_equal(words, [0, NONFINITE, NONFINITE])
    assert model.response.remainder.status(steps[0], jnp.nan) == NONFINITE
    np.testing.assert_array_equal(detached, [0, np.inf, np.inf])
    np.testing.assert_array_equal(owner, [0, np.inf, np.inf])


@pytest.mark.parametrize("invalid", [np.nan, np.inf])
def test_finite_record_bound_gradient_with_nonfinite_lane(optics, invalid):
    """For a unit piston, the bound is linear in gain with slope eps**2 / 2.

    Args:
        optics: Identity path and unit incident field fixture.
        invalid: The nonfinite displacement in the second lane.
    """
    path, field, _ = optics
    basis = ModeBasis(jnp.ones((1, *field.grid.shape)), jnp.zeros(1))
    record = linearize(path, field, basis, wavelength_nm=two_pi).response.remainder
    steps = jnp.array([[0.1], [invalid]])

    def first_bound(gain, eps):
        return jax.vmap(replace(record, path_gain=gain).bound)(eps)[0]

    evaluate = jax.jit(jax.value_and_grad(first_bound))
    finite = evaluate(record.path_gain, steps[:1])
    mixed = evaluate(record.path_gain, steps)
    expected = 0.5 * float(steps[0, 0]) ** 2
    np.testing.assert_allclose(finite, expected, atol=ulps(4, finite[0]), rtol=0)
    np.testing.assert_array_equal(mixed, finite)


@pytest.mark.parametrize("case", ["entrance", "screen", "screen-zero"])
def test_integer_command_cannot_certify(optics, case):
    path, field, _ = optics
    field = Field(jnp.ones(field.grid.shape, jnp.complex64), field.grid, field.plane)
    named = case != "entrance"
    basis = ModeBasis(
        jnp.full((1, *field.grid.shape), 16, jnp.int8),
        jnp.array([16 if named else 0], jnp.int8),
        "opd" if named else "amplitude",
    )
    if named:
        screen = PhaseScreen(basis, field.grid, wavelength_nm=500)
        path = OpticalPath((Stage("phase", screen),))
        model = linearize(path, field, wavelength_nm=500, perturbation_stage="phase")
        step = jnp.array([0 if case == "screen-zero" else 1e-4], jnp.float32)
        owner = None
        # The nominal int8 OPD wraps to zero. Both the JVP at the center and
        # the displaced floating command use an unwrapped center of 256 nm.
        angular_rate = 2 * np.pi / 500
        dphase = angular_rate * 16 * float(step[0])
        phasor = np.exp(1j * angular_rate * 256)
        expected = abs(phasor * np.exp(1j * dphase) - (1 + 1j * dphase * phasor))
    else:
        model = linearize(path, field, basis, wavelength_nm=500)
        step = jnp.array([16], jnp.int8)
        owner = basis
        # The int8 map wraps 256 to zero. Reject the displacement before
        # predicting a field, then check the unwrapped floating command.
        with pytest.raises(TypeError, match="real floating"):
            linearity_residual(model, path, field, owner, step)
        with pytest.raises(TypeError, match="real floating"):
            model.field(step, tolerance=1e-9)
        step = step.astype(jnp.float32)
        np.testing.assert_array_equal(model.response.increment(step), 256.0)
        expected = 0.0
    residual = linearity_residual(model, path, field, owner, step)
    assert float(residual) == pytest.approx(
        expected, abs=float(ulps(4, jnp.float32(expected)))
    )
    assert model.field(step, tolerance=1e-9)[1] == NO_LINEAR_BOUND
    assert not model.response.remainder.exact and not model.response.remainder.bounded
    assert jnp.isinf(remainder_bound(model, path, field, owner, step))
    assert model.response.remainder.status(step, 1) == NO_LINEAR_BOUND
    assert jnp.isinf(model.response.remainder.bound(step))


@pytest.mark.parametrize("kind", ["amplitude", "opd"])
def test_integer_displacement_is_refused(optics, kind):
    path, field, mode = optics
    basis = ModeBasis(mode.B, mode.coeffs, kind)
    model = linearize(path, field, basis, wavelength_nm=500)
    step = jnp.array([16], jnp.int8)
    with pytest.raises(TypeError, match="real floating"):
        model.response.field(step)
    with pytest.raises(TypeError, match="real floating"):
        model.response.remainder.status(step, 1)
    with pytest.raises(TypeError, match="real floating"):
        model.response.remainder.bound(step)
    with pytest.raises(TypeError, match="real floating"):
        remainder_bound(model, path, field, basis, step)


def test_tiny_field_referenced_to_its_incident_energy():
    grid = PixelGrid.focal(2, 1.0, TEST_FRAME)
    field = Field(jnp.full(grid.shape, 2.0**-64, jnp.complex64), grid, PlaneKind.FOCAL)
    basis = ModeBasis(
        jnp.ones((1, *grid.shape), jnp.float32), jnp.zeros(1, jnp.float32)
    )
    model = linearize(OpticalPath(()), field, basis, wavelength_nm=500)
    energy = np.float32(4 * (2.0**-64) ** 2)
    process = model.to_speckle_process(
        input_energy=energy,
        per_mode_rms=1,
        knee_hz=1,
        tolerance=0,
    )
    phase = 2 * np.pi * 25 / 500
    error = abs(np.expm1(1j * phase) - 1j * phase)
    assert process.remainder.bound(jnp.array([25.0])) >= error
    _, status = process.response.field(jnp.array([25.0], jnp.float32))
    assert status[0] == OUT_OF_LINEAR_RANGE
    assert model.response.input_energy[0] == energy
    assert process.remainder.path_gain == 1


def test_unrepresentable_reference_energy_cannot_extinguish_gain():
    grid = PixelGrid.focal(2, 1.0, TEST_FRAME)
    field = Field(jnp.full(grid.shape, 2.0**-100, jnp.complex64), grid, PlaneKind.FOCAL)
    basis = ModeBasis(
        jnp.ones((1, *grid.shape), jnp.float32), jnp.zeros(1, jnp.float32)
    )
    with pytest.raises(ValueError, match="input_energy"):
        linearize(OpticalPath(()), field, basis, wavelength_nm=500)


@pytest.mark.float64_only(reason="The power ratio is below the float64 subnormal range")
def test_referenced_gain_survives_underflowing_power_ratio():
    grid = PixelGrid.focal(2, 1.0, TEST_FRAME)
    field = Field(jnp.full(grid.shape, 2.0**-301), grid, PlaneKind.FOCAL)
    basis = ModeBasis(jnp.ones((1, *grid.shape)), jnp.zeros(1))
    model = linearize(OpticalPath(()), field, basis, wavelength_nm=500)
    process = model.to_speckle_process(input_energy=2.0**600, per_mode_rms=1, knee_hz=1)
    assert model.response.input_energy[0] == 2.0**-600
    assert process.remainder.path_gain == 2.0**-600


@pytest.mark.parametrize("case", ["list", "weight", "intercept", "tiny"])
def test_identity_residual(optics, case):
    path, field, _ = optics
    amplitude = 1e-17 if case == "tiny" else 1.0
    field = Field(
        jnp.full(field.grid.shape, amplitude, jnp.complex64), field.grid, field.plane
    )
    basis = ModeBasis(
        jnp.ones((1, *field.grid.shape), jnp.float32), jnp.zeros(1, jnp.float32)
    )
    model = linearize(path, field, basis, wavelength_nm=2 * np.pi)
    step = jnp.array([0.1], jnp.float32)
    if case == "weight":
        with pytest.raises(ValueError):
            linearity_residual(
                model, path, field, basis, step, weight=jnp.ones((4, 2, 2))
            )
    elif case == "intercept":
        offset = 2 * np.finfo(np.float32).eps
        model = replace(
            model, response=replace(model.response, e_nom=model.response.e_nom + offset)
        )

        def at_center(owner):
            return linearity_residual(model, path, field, owner, 0 * step)

        assert at_center(basis) == pytest.approx(offset)
        assert jax.jit(at_center)(basis) == pytest.approx(offset)
    else:
        error = linearity_residual(
            model, path, field, basis, [0.1] if case == "list" else step
        )
        expected = abs(np.expm1(0.1j) - 0.1j)
        # The exact and tangent fields are subtracted in complex64.
        assert abs(float(error) - expected) < 2 * np.finfo(np.float32).eps


@vv.seam("physicaloptix", "optixstuff")
@vv.case("linearization", "code-verification", basis="exact-algebra")
def test_edge_node_admitted_by_response(optics):
    """Fails if response certification uses strict edges unlike band dispatch.

    The former inclusive comparison rejected all three exterior neighbors.
    The registered edge admits distances below four float32 spacings.
    """
    path, field, basis = optics
    response = linearize(path, field, basis, wavelength_nm=500.0).response
    offsets = np.array([0, 1, 3, 5]) * np.spacing(np.float32(500))
    waves = jnp.asarray(500.0 + offsets)
    admitted = within_band(np.asarray(waves), 450.0, 500.0)
    np.testing.assert_array_equal(admitted, [True, True, True, False])
    np.testing.assert_array_equal(
        jax.jit(type(response).wavelength_status)(response, waves) == 0, admitted
    )


def test_old_linearization_requires_rebuild(optics):
    """Fails if the old unlabelled leaf stream loads as a spectral response."""
    path, field, basis = optics
    model = linearize(path, field, basis, wavelength_nm=500.0, remainder=None)
    stream = BytesIO()
    # Test-only copy of the former mono leaf order. Wavelength and energy
    # were static, so the stream held only nominal samples and derivatives.
    response = model.response
    # Old positional samples must not bind as response and method.
    with pytest.raises(TypeError):
        type(model)(
            response.e_nom[0], response.G[0], 500.0, "analytic", "opd", field.grid, 1.0
        )
    with pytest.raises(TypeError, match="rebuild"):
        type(model)(response.e_nom[0], method="analytic")
    eqx.tree_serialise_leaves(stream, (response.e_nom[0], response.G[0], response.grid))
    stream.seek(0)
    with pytest.raises(RuntimeError, match=r"leaf|shape"):
        eqx.tree_deserialise_leaves(stream, model)
    current = BytesIO()
    eqx.tree_serialise_leaves(current, model)
    current.seek(0)
    rebuilt = eqx.tree_deserialise_leaves(current, model)
    assert eqx.tree_equal(model, rebuilt)
