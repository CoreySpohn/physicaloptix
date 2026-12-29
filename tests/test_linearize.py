"""Tests for OpticalPath.linearize: the unified (E_nom, G) entry point."""

import warnings
from dataclasses import replace

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import TEST_FRAME
from hwoutils.constants import two_pi
from hwoutils.leaves import canonical
from hwoutils.provenance import StampMismatchError, UnverifiedWarning, stamp_value
from hwoutils.status import OUT_OF_LINEAR_RANGE
from hwoutils.testbudget.compiles import compile_count, install
from hwoutils.testing import assert_precision_closed, precision_pair, ulps
from optixstuff.grids import PixelGrid
from optixstuff.spectral import Band, Quadrature
from slopes import check_slopes

from physicaloptix import check_linearization, command_response, intensity_columns
from physicaloptix.core import Field, PlaneKind
from physicaloptix.core.grid import grid_axis
from physicaloptix.elements import (
    AngularMask,
    BandLimitedRoundMask,
    CoordinateInversion,
    DispersiveScreen,
    ModeBasis,
    PhaseScreen,
    SampledOptic,
)
from physicaloptix.linearize import linearity_residual, linearize, linearize_stages
from physicaloptix.path import OpticalPath, Stage
from physicaloptix.sources import broadcast_to_spectrum
from physicaloptix.speckle import SpeckleProcess
from physicaloptix.trains import MirrorSpec, build_mirror_train, synthesize_psd_surface
from physicaloptix.transforms import Fraunhofer, FullBandFraunhofer

WL_NM = 500.0


def test_ripple_intensity_columns():
    """Fails if a two-cycle wave misses either sideband or batches mix modes.

    A reference ripple of amplitude 1/2 puts field 1/4 at each sideband.
    A unit ripple adds field 1/2 there and 1/4 on axis.
    """
    pupil = PixelGrid.pupil(18)
    focal = PixelGrid.focal(17, 1.0, TEST_FRAME)
    path = OpticalPath((Stage("focus", Fraunhofer(pupil, focal)),))
    x = jnp.asarray(grid_axis(pupil))
    waves = jnp.cos(two_pi * jnp.arange(1, 8)[:, None, None] * x)
    maps = jnp.broadcast_to(waves, (7, *pupil.shape))
    field = Field(1 + 0.5 * maps[1], pupil, PlaneKind.PUPIL)
    field = broadcast_to_spectrum(field, Quadrature.monochromatic(WL_NM))
    basis = ModeBasis(maps, jnp.zeros(7), "amplitude")
    batch = intensity_columns(path, field, basis, stage="focus", weights=[2.0])
    expected = np.zeros(focal.shape)
    expected[8, [6, 8, 10]] = [0.5, 1, 0.5]
    np.testing.assert_allclose(batch[1], expected, rtol=0, atol=ulps(64, batch.max()))
    for wave, column in zip(maps, batch, strict=True):
        one = ModeBasis(wave[None], jnp.zeros(1), "amplitude")
        single = intensity_columns(path, field, one, stage="focus", weights=[2.0])
        np.testing.assert_allclose(
            single[0], column, rtol=0, atol=ulps(64, batch.max())
        )
    with pytest.raises(ValueError, match="weight"):
        intensity_columns(path, field, basis, stage="focus", weights=[1.0, 2.0])

    # A reflected sine takes light from the positive sideband. At twice the
    # wavelength its angle doubles, phase halves and density falls fourfold.
    fixed = Fraunhofer(pupil, focal, reference_wavelength_nm=WL_NM)
    reflected = OpticalPath(
        (Stage("flip", CoordinateInversion(pupil, "x")), Stage("focus", fixed))
    )
    rule = Quadrature((Band(500, 1000),), [[500.0, 1000.0]], [[1.0, 1.0]])
    light = broadcast_to_spectrum(Field(field.data[0], pupil, field.plane), rule)
    sine = jnp.broadcast_to(jnp.sin(two_pi * 2 * x), (1, *pupil.shape))
    phase = ModeBasis(sine * (WL_NM / two_pi), jnp.zeros(1))
    signed = intensity_columns(
        reflected, light, phase, stage="flip", weights=[2.0, 4.0]
    )
    np.testing.assert_allclose(
        signed[0, 8, jnp.array([4, 6, 10, 12])],
        [0.125, 0.5, -0.5, -0.125],
        rtol=0,
        atol=ulps(64, signed.max()),
    )


def test_fractional_change_on_an_opaque_sample(precision):
    """Fails if a relative mask change opens the center or misses the clear area."""
    pupil = PixelGrid.pupil(9)
    pair = FullBandFraunhofer(pupil, TEST_FRAME, 3)
    mask = AngularMask(BandLimitedRoundMask(20.0), pair)
    path = OpticalPath((Stage("mask", mask), Stage("focus", pair)))
    light = Field(jnp.ones(pupil.shape), pupil, PlaneKind.PUPIL)
    field = broadcast_to_spectrum(light, Quadrature.monochromatic(WL_NM))

    def patches(x, y, nm):
        center = (x == 0) & (y == 0)
        return jnp.stack((center, ~center)).astype(nm.dtype)

    def slopes(optics, incident, weights):
        return intensity_columns(
            optics, incident, patches, stage="mask", weights=weights
        )

    args = path, field, jnp.ones(1)
    dark, clear = slopes(*args)
    image = path.at_wavelength(WL_NM).propagate(light)[0].intensity().data
    np.testing.assert_array_equal(dark, 0)
    np.testing.assert_allclose(clear, 2 * image, rtol=0, atol=ulps(64, clear.max()))
    if precision == "float64":
        assert_precision_closed(slopes, *canonical(args, precision="float32"))
        precision_pair(slopes, args, bound=float(ulps(64, np.float32(1))))


@pytest.mark.float64_only(reason="finite differences of the wavefront command JVP")
def test_command_response_jvp_has_correct_tangent_derivative(mono_field, opd_basis):
    """Fails if the command JVP's forward or reverse derivative is wrong."""
    screen = PhaseScreen(opd_basis, mono_field.grid, wavelength_nm=WL_NM)
    screen = screen.with_command(jnp.zeros_like(screen.command, dtype=int))
    path = OpticalPath(stages=(Stage("screen", screen),))
    response = command_response(path, mono_field, "screen")
    check_slopes(
        response.jvp,
        (jnp.array([0.5, -1.0, 0.75, 1.5]),),
        order=2,
        modes=("fwd", "rev"),
        eps=1e-4,
        atol=1e-4,
        rtol=1e-4,
    )


@pytest.mark.float64_only(reason="exact comparison with the propagated derivative")
def test_command_response_runs_the_stage_apply_contract(mono_field, opd_basis):
    """Fails if the command route calls the commanded element directly: a screen whose
    ``apply`` doubles the field must give the Jacobian of ``path.propagate``, which
    folds stages through ``apply``.
    """

    class Doubling(PhaseScreen):
        def apply(self, field):
            out = super().apply(field)
            return eqx.tree_at(lambda f: f.data, out, 2.0 * out.data)

    screen = Doubling(opd_basis, mono_field.grid, wavelength_nm=WL_NM)
    path = OpticalPath(stages=(Stage("screen", screen),))
    tangent = jnp.array([0.5, -1.0, 0.75, 1.5])
    command = screen.command

    def propagated(c):
        return path.with_commands({"screen": c}).propagate(mono_field)[0].data

    want = jax.jvp(propagated, (command,), (tangent,))[1]
    got = command_response(path, mono_field, "screen").jvp(tangent)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=0)


@pytest.fixture
def setup():
    npup = 24
    pupil_grid = PixelGrid.pupil(npup)
    focal_grid = PixelGrid.focal(32, 0.5, TEST_FRAME)
    x = np.asarray(grid_axis(pupil_grid))
    xx, yy = np.meshgrid(x, x)
    disk = ((xx**2 + yy**2) <= 0.25).astype(float)
    path = OpticalPath(
        stages=(
            Stage(
                "stop",
                SampledOptic(
                    transmission=jnp.asarray(disk),
                    grid=pupil_grid,
                    plane=PlaneKind.PUPIL,
                ),
            ),
            Stage("science", Fraunhofer(grid_in=pupil_grid, grid_out=focal_grid)),
        )
    )
    field = Field(
        data=jnp.asarray(disk).astype(complex),
        grid=pupil_grid,
        plane=PlaneKind.PUPIL,
    )
    rng = np.random.default_rng(0)
    basis = ModeBasis(
        B=jnp.asarray(rng.standard_normal((4, npup, npup))),
        coeffs=jnp.zeros(4),
    )
    return path, field, basis


class TestMethodsAgree:
    def test_analytic_matches_jvp(self, setup):
        path, field, basis = setup
        lin_a = path.linearize(field, basis, wavelength_nm=WL_NM, method="analytic")
        lin_j = path.linearize(field, basis, wavelength_nm=WL_NM, method="jvp")
        np.testing.assert_allclose(
            np.asarray(lin_a.response.G[0]),
            np.asarray(lin_j.response.G[0]),
            rtol=0,
            atol=1e-12,
        )

    def test_jacfwd_matches_jvp(self, setup):
        path, field, basis = setup
        lin_f = path.linearize(field, basis, wavelength_nm=WL_NM, method="jacfwd")
        lin_j = path.linearize(field, basis, wavelength_nm=WL_NM, method="jvp")
        np.testing.assert_allclose(
            np.asarray(lin_f.response.G[0]),
            np.asarray(lin_j.response.G[0]),
            rtol=0,
            atol=1e-12,
        )

    def test_chunked_streaming_matches_batched(self, setup):
        path, field, basis = setup
        full = path.linearize(field, basis, wavelength_nm=WL_NM, method="analytic")
        chunked = path.linearize(
            field, basis, wavelength_nm=WL_NM, method="analytic", chunk_size=1
        )
        np.testing.assert_array_equal(
            np.asarray(full.response.G[0]), np.asarray(chunked.response.G[0])
        )


class TestLinearizationProduct:
    def test_e_nom_matches_plain_propagation(self, setup):
        path, field, basis = setup
        lin = path.linearize(field, basis, wavelength_nm=WL_NM)
        out, _ = path.propagate(field)
        np.testing.assert_allclose(
            np.asarray(lin.response.e_nom[0]), np.asarray(out.data), rtol=0, atol=1e-15
        )

    def test_shapes_and_meta(self, setup):
        path, field, basis = setup
        lin = path.linearize(field, basis, wavelength_nm=WL_NM)
        assert lin.response.G.shape == (1, 4, 32, 32)
        assert lin.response.e_nom.shape == (1, 32, 32)
        assert lin.n_modes == 4
        assert lin.response.wavelength_law == "opd"
        assert lin.response.wavelengths_nm[0] == WL_NM
        assert lin.method in ("analytic", "jvp", "jacfwd")

    def test_stamps_primitives_and_carries_them_to_speckle(self, setup):
        """linearize records the output pixel scale AND the input energy, and
        to_speckle_process derives the flux-fraction normalization from them
        -- so the speckle/coronagraph plate-scale and photometry equalities
        can be checked downstream."""
        path, field, basis = setup
        lin = path.linearize(field, basis, wavelength_nm=WL_NM)
        assert lin.response.grid.step == 0.5  # the focal grid's dx
        assert lin.response.input_energy[0] == pytest.approx(float(field.energy()))
        proc = lin.to_speckle_process(per_mode_rms=1.0, knee_hz=1e-3)
        assert proc.response.grid.step == 0.5
        assert proc.response.grid == lin.response.grid
        np.testing.assert_array_equal(proc.response.G, lin.response.G)

    def test_auto_resolves_by_memory_budget(self, setup):
        path, field, basis = setup
        lin = path.linearize(field, basis, wavelength_nm=WL_NM, memory_budget_bytes=1)
        # A one-byte budget forces the streaming path; result is unchanged.
        full = path.linearize(field, basis, wavelength_nm=WL_NM)
        np.testing.assert_array_equal(
            np.asarray(lin.response.G[0]), np.asarray(full.response.G[0])
        )

    def test_rejects_unknown_basis_kind(self, setup):
        _, _, basis = setup
        with pytest.raises(ValueError, match="kind"):
            ModeBasis(B=basis.B, coeffs=basis.coeffs, kind="banana")


class TestLinearity:
    def test_residual_is_small_and_quadratic(self, setup):
        """The first-order model's residual scales as eps^2 (ratio 4 at 2x).

        Half a nanometer at a wavelength near 500 nm gives a milliradian-scale phase.
        Its square exceeds complex64 roundoff while the cubic term stays small at
        twice the command.

        Args:
            setup: Pupil path, incident field and mode basis.
        """
        path, field, basis = setup
        lin = path.linearize(field, basis, wavelength_nm=WL_NM)
        rng = np.random.default_rng(0)
        direction = jnp.asarray(rng.standard_normal(4))
        eps1 = 0.5 * direction  # nm-scale OPD against a 500 nm wavelength
        eps2 = 2 * eps1
        r1 = linearity_residual(lin, path, field, basis, eps1)
        r2 = linearity_residual(lin, path, field, basis, eps2)
        assert r1 < 1e-4
        np.testing.assert_allclose(r2 / r1, 4.0, rtol=0.05)
        # The norms are roots of energy, each on the samples of its own plane.
        eps = 40 * eps1
        turned = jnp.exp(2j * np.pi / WL_NM * jnp.tensordot(eps, basis.B, 1))
        moved = path.propagate(Field(field.data * turned, field.grid, field.plane))[0]
        missed = moved.data - lin.response.e_nom[0]
        missed = missed - jnp.tensordot(eps, lin.response.G[0], 1)
        expected = Field(missed, moved.grid, moved.plane).energy() / field.energy()
        stated = linearity_residual(lin, path, field, basis, eps)
        np.testing.assert_allclose(stated, expected**0.5, rtol=1e-6)


class TestLinearityPairing:
    """linearity_residual refuses inputs the product was not built from."""

    @pytest.fixture
    def built(self, setup):
        path, field, basis = setup
        return path.linearize(field, basis, wavelength_nm=WL_NM)

    def test_records_one_basis_digest(self, built, setup):
        """Fails if the stamp omits the basis kind or the mode samples."""
        _, _, basis = setup
        assert built.built_at == (("basis", stamp_value((basis.kind, basis.B))),)

    def test_old_argument_order_raises(self, setup, built):
        """Fails if the old positional order of linearity_residual is accepted."""
        path, field, basis = setup
        # The path lands in the linearization slot and lacks its attributes.
        with pytest.raises(AttributeError):
            linearity_residual(path, field, basis, built, jnp.full(4, 1e-3))

    def test_mismatched_path_raises(self, setup, built):
        """Fails if a path with another stop is accepted, or one a little changed."""
        path, field, basis = setup
        own = path.stages[0].op
        x = np.asarray(grid_axis(own.grid))
        xx, yy = np.meshgrid(x, x)
        smaller = jnp.asarray(((xx**2 + yy**2) <= 0.16).astype(float))
        slack = 1e4 * float(jnp.finfo(field.data.dtype).eps)
        for stop in (smaller, own.transmission * (1 + slack)):
            other = replace(own, transmission=stop)
            wrong = OpticalPath(stages=(Stage("stop", other), path.stages[1]))
            with pytest.raises(ValueError, match="nominal focal field"):
                linearity_residual(built, wrong, field, basis, jnp.full(4, 1e-3))

    def test_mismatched_field_energy_raises(self, setup, built):
        """Fails if a field with another energy is accepted."""
        path, field, basis = setup
        wrong = eqx.tree_at(lambda f: f.data, field, 0.9 * field.data)
        with pytest.raises(ValueError, match="field energy"):
            linearity_residual(built, path, wrong, basis, jnp.full(4, 1e-3))

    def test_mismatched_field_same_energy_raises(self, setup, built):
        """Fails if a shifted field of equal energy slips past the energy check."""
        path, field, basis = setup
        wrong = eqx.tree_at(lambda f: f.data, field, jnp.roll(field.data, 2, axis=0))
        with pytest.raises(ValueError, match="nominal focal field"):
            linearity_residual(built, path, wrong, basis, jnp.full(4, 1e-3))

    def test_mismatched_basis_raises(self, setup, built):
        """Fails if another basis of the same kind and size is accepted."""
        path, field, basis = setup
        wrong = replace(basis, B=basis.B[::-1])
        with pytest.raises(StampMismatchError, match="basis"):
            linearity_residual(built, path, field, wrong, jnp.full(4, 1e-3))

    def test_stamp_failure_precedes_the_energy_check(self, setup, built):
        """Fails if a value check runs before the stamps and hides their error."""
        path, field, basis = setup
        wrong_field = eqx.tree_at(lambda f: f.data, field, 0.9 * field.data)
        wrong_basis = replace(basis, B=basis.B[::-1])
        with pytest.raises(StampMismatchError, match="basis"):
            check_linearization(built, path, wrong_field, wrong_basis)

    def test_mismatched_basis_shape_raises(self, setup, built):
        """Fails if a basis with another mode count or kind is accepted."""
        path, field, basis = setup
        three = ModeBasis(B=basis.B[:3], coeffs=jnp.zeros(3))
        with pytest.raises(ValueError, match="3 modes"):
            linearity_residual(built, path, field, three, jnp.full(4, 1e-3))
        amp = ModeBasis(B=basis.B, coeffs=basis.coeffs, kind="amplitude")
        with pytest.raises(ValueError, match="basis kind"):
            linearity_residual(built, path, field, amp, jnp.full(4, 1e-3))

    def test_product_without_digest_warns_unverified(self, setup, built):
        """Fails if a product with no recorded digest is checked silently."""
        path, field, basis = setup
        old = replace(built, built_at=())
        with pytest.warns(
            UnverifiedWarning, match="unverified build stamps: basis"
        ) as seen:
            linearity_residual(old, path, field, basis, jnp.full(4, 1e-3))
        assert seen[0].filename == __file__

    def test_strict_filter_turns_unverified_into_an_error(self, setup, built):
        """Fails if the warning filter cannot make the read strict."""
        path, field, basis = setup
        old = replace(built, built_at=())
        with warnings.catch_warnings():
            warnings.simplefilter("error", UnverifiedWarning)
            with pytest.raises(UnverifiedWarning):
                linearity_residual(old, path, field, basis, jnp.full(4, 1e-3))

    def test_check_returns_labels_and_never_warns(self, setup, built):
        """Fails if the check warns, or drops the labels of a stampless product."""
        path, field, basis = setup
        old = replace(built, built_at=())
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert check_linearization(old, path, field, basis) == ("basis",)
            assert check_linearization(built, path, field, basis) == ()

    def test_traced_inputs_skip_the_value_checks(self, setup, built):
        """Fails if a traced field is value-checked, or the skip goes unreported."""
        path, field, basis = setup
        seen = []

        def probe(data):
            seen.append(
                check_linearization(
                    built, path, eqx.tree_at(lambda f: f.data, field, data), basis
                )
            )
            return data.real.sum()

        jax.jit(probe)(field.data)
        assert seen == [("basis", "energy", "nominal")]


class TestSpeckleBridge:
    def test_to_speckle_process_round_trip(self, setup):
        path, field, basis = setup
        lin = path.linearize(field, basis, wavelength_nm=WL_NM)
        process = lin.to_speckle_process(decorr_hours=1.0, total_rms=0.01)
        assert isinstance(process, SpeckleProcess)
        np.testing.assert_array_equal(
            np.asarray(process.response.G), np.asarray(lin.response.G)
        )
        assert process.response.names == lin.response.names


class TestAmplitudeKind:
    def test_analytic_matches_jvp_for_amplitude_modes(self, setup):
        path, field, basis = setup
        amp = ModeBasis(B=basis.B, coeffs=basis.coeffs, kind="amplitude")
        lin_a = path.linearize(field, amp, wavelength_nm=WL_NM, method="analytic")
        lin_j = path.linearize(field, amp, wavelength_nm=WL_NM, method="jvp")
        np.testing.assert_allclose(
            np.asarray(lin_a.response.G[0]),
            np.asarray(lin_j.response.G[0]),
            rtol=0,
            atol=1e-12,
        )
        assert lin_a.response.wavelength_law == "amplitude"

    def test_amplitude_columns_are_achromatic(self, setup):
        """Amplitude modes carry no phase factor: G is wavelength-free."""
        path, field, basis = setup
        amp = ModeBasis(B=basis.B, coeffs=basis.coeffs, kind="amplitude")
        lin_500 = path.linearize(field, amp, wavelength_nm=500.0)
        lin_1000 = path.linearize(field, amp, wavelength_nm=1000.0)
        np.testing.assert_array_equal(
            np.asarray(lin_500.response.G[0]), np.asarray(lin_1000.response.G[0])
        )

    def test_amplitude_linear_model_is_exact(self, setup):
        """E(eps) = E (1 + B.eps) is affine: the linear model is exact.

        The direct field and linear reconstruction traverse two pupil-width
        contractions plus the mode sum. Bound their normalized difference at unit
        field norm.

        Args:
            setup: Pupil path, incident field and mode basis.
        """
        path, field, basis = setup
        amp = ModeBasis(B=basis.B, coeffs=basis.coeffs, kind="amplitude")
        lin = path.linearize(field, amp, wavelength_nm=WL_NM)
        rng = np.random.default_rng(0)
        eps = 0.05 * jnp.asarray(rng.standard_normal(4))
        assert linearity_residual(lin, path, field, amp, eps) < ulps(
            2 * field.grid.shape[0] + basis.n_modes, field.data.real.dtype.type(1)
        )


@vv.seam("physicaloptix.linearize", "optixstuff.FocalResponse")
@pytest.mark.parametrize("kind", ["amplitude", "opd"])
def test_mono_response_matches_perturbed_pupil_at_1000_nm(setup, kind, record_property):
    """Direct propagation of a clear pupil at fixed native lambda/D is truth.

    Swapping the basis laws mis-scales the coherent excess at twice the
    reference wavelength. The analytic amplitude bound is 1e-4 of the
    largest linear intensity term (squared 1% ripple). The OPD spike gave
    1.975e-5 of nominal peak intensity. Its exact-algebra bound allows
    1.1 times the squared phase (2 pi * 1 nm / 1000 nm)^2 for the omitted
    quadratic term.

    Propagate the pupil increment directly and use the coherent cross term plus its
    squared magnitude to resolve the excess near the bright nominal peak.

    Args:
        setup: Pupil path, incident field and mode basis.
        kind: Amplitude or optical-path perturbation law.
        record_property: Pytest recorder for the numerical error metrics.
    """
    path, field, _ = setup
    x, _ = field.grid.coordinates()
    ripple = jnp.cos(4 * jnp.pi * x + jnp.pi / 4)
    opd_phase = 2 * jnp.pi / 1000.0
    if kind == "amplitude":
        mode = 0.01 * ripple
        pupil_increment = mode
    else:
        mode = ripple  # nm of OPD at unit coefficient
        pupil_increment = jnp.expm1(1j * opd_phase * mode)
    basis = ModeBasis(B=mode[None], coeffs=jnp.zeros(1), kind=kind)
    lin = path.linearize(field, basis, wavelength_nm=500.0)
    response = lin.to_speckle_process(per_mode_rms=1.0, knee_hz=1e-3).response
    moved, status = response.field(jnp.ones(1), wavelength_nm=1000.0)
    assert status[0] == OUT_OF_LINEAR_RANGE
    change = moved[0] - response.e_nom[0]
    got = 2 * jnp.real(response.e_nom[0].conj() * change) + jnp.abs(change) ** 2
    got = got * response.grid.pixel_area / response.input_energy[0]

    # The fixture's Fraunhofer has no fixed angular reference: its kernel
    # samples the same native lambda/D coordinates for both wavelengths.
    nominal, _ = path.propagate(field)
    increment = Field(field.data * pupil_increment, field.grid, field.plane)
    delta, _ = path.propagate(increment)
    norm = nominal.grid.pixel_area / field.energy()
    linear_term = 2 * jnp.real(nominal.data.conj() * delta.data)
    expected = (linear_term + abs(delta.data) ** 2) * norm
    error = jnp.max(abs(got - expected))
    if kind == "amplitude":
        scale = jnp.max(abs(linear_term)) * norm
        bound = 1e-4
    else:
        scale = jnp.max(abs(nominal.data) ** 2) * norm
        bound = 1.1 * opd_phase**2
    record_property("max_flux_fraction_error", float(error))
    record_property("normalized_error", float(error / scale))
    assert error / scale < bound


def test_unknown_basis_kind_stays_a_node_table(setup):
    """Basis metadata defines the mono law (mutation, exact exception).

    Fails if a stage with unknown kind silently acquires an amplitude law.
    """
    path, field, basis = setup
    lin = path.linearize(field, basis, wavelength_nm=500.0)
    table = replace(lin, response=replace(lin.response, wavelength_law=None))
    process = table.to_speckle_process(per_mode_rms=1.0, knee_hz=1e-3)
    assert process.response.wavelength_law is None
    assert process.response.wavelength_status(1000) != 0


def test_rejects_chromatic_field(setup):
    """linearize is monochromatic; a chromatic field must raise, not silently
    apply the design-wavelength phase factor to every channel."""
    path, field, basis = setup
    spectrum = Quadrature.build(
        (Band(500.0 * (1 - 0.2 / 2), 500.0 * (1 + 0.2 / 2)),), order=3
    )
    chrom = Field(
        data=jnp.broadcast_to(field.data, (3, *field.data.shape)),
        grid=field.grid,
        plane=field.plane,
        spectrum=spectrum,
    )
    with pytest.raises(ValueError, match="monochromatic"):
        path.linearize(chrom, basis, wavelength_nm=500.0)


def _dispersive_path(base_path, table_wavelengths_nm, kernel_row, wavelength_nm=500.0):
    """base_path with a one-mode DispersiveScreen prepended at the pupil.

    kernel_row: complex (n_table,) dispersion curve for the single mode.
    Deterministic (seeded) so repeated calls build identical screens.
    """
    grid = base_path.stages[0].op.grid
    rng = np.random.default_rng(1)
    basis = ModeBasis(
        B=jnp.asarray(rng.standard_normal((1, grid.shape[0], grid.shape[0]))),
        coeffs=jnp.array([0.3]),
    )
    screen = DispersiveScreen(
        basis,
        jnp.asarray(kernel_row, dtype=complex)[None, :],
        jnp.asarray(table_wavelengths_nm, dtype=float),
        grid,
        wavelength_nm=wavelength_nm,
    )
    return OpticalPath(stages=(Stage("coating", screen), *base_path.stages))


class TestChromaticLinearize:
    """Chromatic G stacks: per-band exactness, autodiff agreement, scaling law."""

    def test_matches_per_band_mono_linearize(
        self, small_path, chromatic_field, opd_basis
    ):
        """The correctness anchor: chromatic == the validated mono path per band.

        Batched and per-band derivative fields each contract two pupil-width Fourier
        axes. Compare at the peak derivative of each band.

        Args:
            small_path: Pupil stop and native-grid Fraunhofer propagation.
            chromatic_field: Input field at three wavelengths.
            opd_basis: OPD modes in nanometers.
        """
        wavelengths = chromatic_field.spectrum.nodes_nm[0]
        lin = linearize(
            small_path, chromatic_field, opd_basis, wavelengths_nm=wavelengths
        )
        assert lin.response.G.shape[0] == wavelengths.shape[0]
        assert lin.n_modes == opd_basis.n_modes  # shape[-3], not shape[0]
        # input_energy is the cross-task contract the next task consumes:
        # one entry per wavelength band, matching field.energy() exactly.
        assert len(lin.response.input_energy) == wavelengths.shape[0]
        np.testing.assert_allclose(
            np.asarray(lin.response.input_energy),
            np.asarray(chromatic_field.energy()),
            rtol=0,
            atol=1e-12,
        )
        for w, wl in enumerate(wavelengths):
            mono_field = Field(
                data=chromatic_field.data[w],
                grid=chromatic_field.grid,
                plane=chromatic_field.plane,
            )
            mono = linearize(small_path, mono_field, opd_basis, wavelength_nm=float(wl))
            np.testing.assert_allclose(
                np.asarray(lin.response.G[w]),
                np.asarray(mono.response.G[0]),
                rtol=0,
                atol=float(
                    ulps(
                        2 * chromatic_field.grid.shape[0], abs(mono.response.G[0]).max()
                    )
                ),
            )
            np.testing.assert_allclose(
                np.asarray(lin.response.e_nom[w]),
                np.asarray(mono.response.e_nom[0]),
                rtol=0,
                atol=1e-12,
            )

    def test_in_path_dispersive_matches_per_band_mono(
        self, small_path, chromatic_field, opd_basis, record_property
    ):
        """The anchor WITH a chromatic element in the path (equality, not
        just the breaks-scaling inequality). Table nodes sit at the band
        wavelengths, so a per-band mono rebuild of the screen is exact.
        Fails if propagated chromaticity is replaced by phase scaling.
        The shared-law comparison allows 64 eps of the map peak for the
        complex contraction and amplitude conversion; the scaling mutant
        must differ by more than 1e-3 in relative L2 norm.

        Batched and per-band derivative fields each contract two pupil-width Fourier
        axes. Compare at the peak derivative of each band.

        Args:
            small_path: Pupil stop and native-grid Fraunhofer propagation.
            chromatic_field: Input field at three wavelengths.
            opd_basis: OPD modes in nanometers.
            record_property: Pytest recorder for the numerical error metrics.
        """
        wavelengths = chromatic_field.spectrum.nodes_nm[0]
        kernel_row = 0.002j * wavelengths  # linear in lambda: interp-exact
        path = _dispersive_path(small_path, wavelengths, kernel_row)
        lin = linearize(path, chromatic_field, opd_basis, wavelengths_nm=wavelengths)
        for w, wl in enumerate(wavelengths):
            mono_path = _dispersive_path(
                small_path, wavelengths, kernel_row, wavelength_nm=float(wl)
            )
            mono_field = Field(
                data=chromatic_field.data[w],
                grid=chromatic_field.grid,
                plane=chromatic_field.plane,
            )
            mono = linearize(mono_path, mono_field, opd_basis, wavelength_nm=float(wl))
            np.testing.assert_allclose(
                np.asarray(lin.response.G[w]),
                np.asarray(mono.response.G[0]),
                rtol=0,
                atol=float(
                    ulps(
                        2 * chromatic_field.grid.shape[0], abs(mono.response.G[0]).max()
                    )
                ),
            )

        # Propagated chromaticity is retained, rather than a reference/lambda model.
        eps, still = 0.2 * jnp.ones(opd_basis.n_modes), lin.response.e_nom[-1]
        change = lin.response.field(eps, wavelength_nm=wavelengths[-1])[0][0] - still
        middle = lin.response.at_wavelength(
            lin.response.grid.frame.reference_wavelength_nm
        )
        reference = replace(middle, wavelength_law="opd", source_nodes_nm=None)
        scaled = (
            reference.field(eps, wavelength_nm=wavelengths[-1])[0][0] - middle.e_nom[0]
        )
        relative = float(jnp.linalg.norm(change - scaled) / jnp.linalg.norm(change))
        # Mutation bound: discarding propagated chromaticity must be detectable.
        assert relative > 1e-3
        record_property("chromatic_relative_l2", relative)
        record_property("chromatic_max_abs", float(jnp.max(jnp.abs(change - scaled))))

    def test_kernel_feeds_dispersion_for_input_plane_screen(
        self, small_path, chromatic_field
    ):
        """The kernel_at -> dispersion contract: linearizing w.r.t. an
        input-plane screen's own coefficients via dispersion=kernel_at(...)
        equals autodiff through eqx.tree_at on those coefficients."""
        wavelengths = chromatic_field.spectrum.nodes_nm[0]
        kernel_row = 0.001 + 0.002j * wavelengths
        path = _dispersive_path(small_path, wavelengths, kernel_row)
        screen = path.stages[0].op
        lin = linearize(
            path,
            chromatic_field,
            screen.basis,
            wavelengths_nm=wavelengths,
            dispersion=screen.kernel_at(wavelengths),
        )
        process = lin.to_speckle_process(per_mode_rms=1.0, knee_hz=1e-3)
        assert process.response.wavelength_law is None

        def run(coeffs):
            p = eqx.tree_at(lambda q: q.stages[0].op, path, screen.with_command(coeffs))
            out, _ = p.propagate(chromatic_field)
            return out.data

        jac = jax.jacfwd(run)(screen.command)  # (w, y, x, m)
        g_ad = jnp.moveaxis(jac, -1, 1)  # (w, m, y, x)
        np.testing.assert_allclose(
            np.asarray(lin.response.G), np.asarray(g_ad), rtol=0, atol=1e-12
        )

    def test_dispersive_stage_has_no_monochromatic_law(
        self, small_path, mono_field, chromatic_field, opd_basis
    ):
        """A dispersion kernel sets its own wavelength law (mutation, exact).

        The kernel here is a coating log-amplitude, achromatic, on an
        OPD-tagged basis, so the basis tag would scale it as a phase off the
        design wavelength. Fails if the stage route records the basis kind, if
        the mono product exports a law, or if a tabulated merge with a phase
        screen is refused.
        """
        wavelengths = chromatic_field.spectrum.nodes_nm[0]
        kernel_row = jnp.full(wavelengths.shape, 0.01 + 0.0j)
        path = _dispersive_path(small_path, wavelengths, kernel_row)
        mono = linearize(
            path,
            mono_field,
            wavelength_nm=500.0,
            method="jacfwd",
            perturbation_stage="coating",
        )
        assert mono.response.wavelength_law is None
        single = mono.to_speckle_process(per_mode_rms=1.0, knee_hz=1e-3)
        assert single.response.wavelength_law is None
        np.testing.assert_array_equal(single.response.wavelengths_nm, [500.0])

        screen = PhaseScreen(opd_basis, path.stages[0].op.grid, wavelength_nm=500.0)
        mixed = OpticalPath(
            stages=(path.stages[0], Stage("drift", screen), *path.stages[1:])
        )
        merged, _ = linearize_stages(
            mixed, chromatic_field, ("coating", "drift"), wavelengths_nm=wavelengths
        )
        assert merged.response.wavelength_law is None
        process = merged.to_speckle_process(per_mode_rms=1.0, knee_hz=1e-3)
        assert process.response.wavelength_law is None

    def test_dispersion_table_matches_jacfwd(
        self, small_path, chromatic_field, opd_basis
    ):
        """A non-trivial D(lambda) table: analytic columns == autodiff Jacobian."""
        wavelengths = chromatic_field.spectrum.nodes_nm[0]
        key = jax.random.PRNGKey(0)
        d = 0.1 * (
            jax.random.normal(key, (opd_basis.n_modes, len(wavelengths), 2))
            @ jnp.array([1.0, 1j])
        )
        kwargs = dict(wavelengths_nm=wavelengths, dispersion=d)
        lin = linearize(small_path, chromatic_field, opd_basis, **kwargs)
        lin_ad = linearize(
            small_path, chromatic_field, opd_basis, method="jacfwd", **kwargs
        )
        assert (
            lin_ad.response.G.shape == lin.response.G.shape
        )  # (w, m, y, x) after normalization
        np.testing.assert_allclose(
            np.asarray(lin.response.G),
            np.asarray(lin_ad.response.G),
            rtol=0,
            atol=1e-12,
        )
        # The stored dispersion is linearity_residual's only route back to
        # the exact nonlinear map; pin it against the supplied table so a
        # regression that drops it to None cannot hide behind the default
        # OPD table being rebuilt identically.
        np.testing.assert_allclose(
            np.asarray(lin.dispersion), np.asarray(d), rtol=0, atol=1e-12
        )

    def test_chromatic_jvp_matches_analytic(
        self, small_path, chromatic_field, opd_basis
    ):
        """The jvp branch needs the same (w, m, y, x) layout normalization."""
        wavelengths = chromatic_field.spectrum.nodes_nm[0]
        lin_a = linearize(
            small_path, chromatic_field, opd_basis, wavelengths_nm=wavelengths
        )
        lin_j = linearize(
            small_path,
            chromatic_field,
            opd_basis,
            wavelengths_nm=wavelengths,
            method="jvp",
        )
        assert lin_j.response.G.shape == lin_a.response.G.shape
        np.testing.assert_allclose(
            np.asarray(lin_a.response.G),
            np.asarray(lin_j.response.G),
            rtol=0,
            atol=1e-12,
        )

    def test_chromatic_chunked_matches_batched(
        self, small_path, chromatic_field, opd_basis
    ):
        """The chunk loop must slice the factor table in lockstep with B."""
        wavelengths = chromatic_field.spectrum.nodes_nm[0]
        full = linearize(
            small_path, chromatic_field, opd_basis, wavelengths_nm=wavelengths
        )
        chunked = linearize(
            small_path,
            chromatic_field,
            opd_basis,
            wavelengths_nm=wavelengths,
            chunk_size=1,
        )
        np.testing.assert_array_equal(
            np.asarray(full.response.G), np.asarray(chunked.response.G)
        )

    def test_opd_reduces_to_lambda_scaling_on_achromatic_path(
        self, small_path, chromatic_field, opd_basis
    ):
        """Achromatic masks + native lambda/D output + identical input slices:
        G(w) == G(0) * (wl0/wlw) exactly -- the regime where
        reference/wavelength scaling is exact, pinned as an equality.

        Scaling before or after two pupil-width Fourier sums permits their
        accumulation roundoff plus one multiply at peak column amplitude.

        Args:
            small_path: Pupil stop and native-grid Fraunhofer propagation.
            chromatic_field: Input field at three wavelengths.
            opd_basis: OPD modes in nanometers.
        """
        wavelengths = chromatic_field.spectrum.nodes_nm[0]
        lin = linearize(
            small_path, chromatic_field, opd_basis, wavelengths_nm=wavelengths
        )
        for w in range(1, len(wavelengths)):
            scale = wavelengths[0] / wavelengths[w]
            np.testing.assert_allclose(
                np.asarray(lin.response.G[w]),
                np.asarray(lin.response.G[0] * scale),
                rtol=0,
                atol=float(
                    ulps(
                        2 * chromatic_field.grid.shape[0] + 1,
                        abs(lin.response.G[w]).max(),
                    )
                ),
            )

    def test_dispersive_screen_breaks_lambda_scaling(
        self, small_path, chromatic_field, opd_basis
    ):
        """Mutation direction: a genuinely non-OPD dispersion (phase INCREASING
        with lambda) must break the scaling law."""
        wavelengths = chromatic_field.spectrum.nodes_nm[0]
        path = _dispersive_path(
            small_path, jnp.array([400.0, 700.0]), jnp.array([0.5j, 1.5j])
        )
        lin = linearize(path, chromatic_field, opd_basis, wavelengths_nm=wavelengths)
        scale = wavelengths[0] / wavelengths[-1]
        assert not jnp.allclose(
            lin.response.G[-1], lin.response.G[0] * scale, rtol=1e-3
        )

    def test_chromatic_amplitude_columns_achromatic(
        self, small_path, chromatic_field, opd_basis
    ):
        """kind="amplitude" default factors are 1 at every band."""
        amp_basis = ModeBasis(B=opd_basis.B, coeffs=opd_basis.coeffs, kind="amplitude")
        wavelengths = chromatic_field.spectrum.nodes_nm[0]
        lin = linearize(
            small_path, chromatic_field, amp_basis, wavelengths_nm=wavelengths
        )
        for w in range(1, len(wavelengths)):
            np.testing.assert_allclose(
                np.asarray(lin.response.G[w]),
                np.asarray(lin.response.G[0]),
                rtol=0,
                atol=1e-12,
            )

    def test_chromatic_residual_is_small_and_quadratic(
        self, small_path, chromatic_field, opd_basis
    ):
        """linearity_residual generalizes: small at small eps, scales as eps^2.

        Half a nanometer at a wavelength near 500 nm gives a milliradian-scale phase.
        Its square exceeds complex64 roundoff while the cubic term stays small at
        twice the command.

        Args:
            small_path: Pupil stop and native-grid Fraunhofer propagation.
            chromatic_field: Input field at three wavelengths.
            opd_basis: OPD modes in nanometers.
        """
        wavelengths = chromatic_field.spectrum.nodes_nm[0]
        lin = linearize(
            small_path, chromatic_field, opd_basis, wavelengths_nm=wavelengths
        )
        rng = np.random.default_rng(0)
        direction = jnp.asarray(rng.standard_normal(opd_basis.n_modes))
        r1 = linearity_residual(
            lin, small_path, chromatic_field, opd_basis, 0.5 * direction
        )
        r2 = linearity_residual(lin, small_path, chromatic_field, opd_basis, direction)
        assert r1 < 1e-4
        np.testing.assert_allclose(r2 / r1, 4.0, rtol=0.05)

    def test_mono_call_unchanged(self, small_path, mono_field, opd_basis):
        """An off-reference propagation has a singleton node axis."""
        lin = linearize(small_path, mono_field, opd_basis, wavelength_nm=550.0)
        assert lin.response.wavelengths_nm[0] == 550.0
        assert lin.response.G.ndim == 4

    @pytest.mark.parametrize("method", ["auto", "jvp", "jacfwd"])
    def test_rejects_dispersion_without_wavelengths(
        self, small_path, mono_field, opd_basis, method
    ):
        """The guard must fire on every method, not just the analytic
        default -- jvp/jacfwd only reach _factors through perturbed_map,
        which is gated on wavelengths_nm and would otherwise silently
        discard a mono-call dispersion table."""
        with pytest.raises(ValueError, match="dispersion requires wavelengths_nm"):
            linearize(
                small_path,
                mono_field,
                opd_basis,
                wavelength_nm=550.0,
                dispersion=jnp.ones((4, 3), dtype=complex),
                method=method,
            )

    def test_rejects_dispersion_shape_mismatch(
        self, small_path, chromatic_field, opd_basis
    ):
        wavelengths = chromatic_field.spectrum.nodes_nm[0]
        with pytest.raises(ValueError, match="dispersion shape"):
            linearize(
                small_path,
                chromatic_field,
                opd_basis,
                wavelengths_nm=wavelengths,
                dispersion=jnp.ones((2, 3), dtype=complex),
            )

    def test_rejects_wavelengths_length_mismatch(
        self, small_path, chromatic_field, opd_basis
    ):
        """A different-length wavelengths_nm (e.g. band edges instead of
        band centers, or a resampled grid) must raise the intended
        length-mismatch message, not numpy's opaque broadcast ValueError
        from allclose on differently-shaped arrays."""
        wavelengths = chromatic_field.spectrum.nodes_nm[0]
        with pytest.raises(ValueError, match="wavelengths_nm must match"):
            linearize(
                small_path,
                chromatic_field,
                opd_basis,
                wavelengths_nm=wavelengths[:-1],
            )

    def test_rejects_wavelengths_on_mono_field(self, small_path, mono_field, opd_basis):
        with pytest.raises(ValueError, match="chromatic field"):
            linearize(
                small_path,
                mono_field,
                opd_basis,
                wavelengths_nm=jnp.array([500.0, 550.0]),
            )


def _train_and_field(nlam=None, npix=96):
    grid = PixelGrid.pupil(npix)
    coords = grid_axis(grid)
    xx, yy = np.meshgrid(coords, coords)
    aperture = (np.hypot(xx, yy) <= 0.5).astype(complex)
    drift = ModeBasis(
        B=jnp.stack(
            [
                synthesize_psd_surface(40, grid, rms_nm=1.0, k_max=30),
                synthesize_psd_surface(41, grid, rms_nm=1.0, k_max=30),
            ]
        ),
        coeffs=jnp.zeros(2),
    )
    specs = (
        MirrorSpec(name="p", alpha=0.0, drift_basis=drift),
        MirrorSpec(
            name="q",
            alpha=9.4e-4,
            surface_nm=synthesize_psd_surface(42, grid, rms_nm=1.0, k_max=30),
            drift_basis=drift,
        ),
    )
    path = build_mirror_train(specs, grid, wavelength_nm=500.0, beam_diameter_m=0.085)
    field = Field(data=jnp.asarray(aperture), grid=grid, plane=PlaneKind.PUPIL)
    if nlam is not None:
        spectrum = Quadrature.build(
            (Band(500.0 * (1 - 0.2 / 2), 500.0 * (1 + 0.2 / 2)),), order=nlam
        )
        field = broadcast_to_spectrum(field, spectrum)
    return path, field


class TestPerturbationStage:
    def test_basis_and_stage_are_exclusive(self):
        path, field = _train_and_field()
        with pytest.raises(ValueError, match="basis"):
            linearize(
                path,
                field,
                ModeBasis(B=jnp.zeros((1, 96, 96)), coeffs=jnp.zeros(1)),
                wavelength_nm=500.0,
                perturbation_stage="q_drift",
            )

    def test_pupil_stage_matches_input_plane_route(self):
        """Four log2(N) butterfly stages in a forward/inverse Fresnel transform and four
        screen phase operations set the roundoff scale of the Jacobian."""
        path, field = _train_and_field()
        stage_basis = path.stages[0].op.basis  # p_drift at the pupil
        lin_input = linearize(
            path, field, stage_basis, wavelength_nm=500.0, method="jacfwd"
        )
        lin_stage = linearize(
            path,
            field,
            wavelength_nm=500.0,
            method="jacfwd",
            perturbation_stage="p_drift",
        )
        np.testing.assert_allclose(
            np.asarray(lin_stage.response.G[0]),
            np.asarray(lin_input.response.G[0]),
            rtol=0,
            atol=float(
                ulps(
                    4 * int(np.ceil(np.log2(field.grid.shape[0]))) + 4,
                    abs(lin_input.response.G[0]).max(),
                )
            ),
        )

    @pytest.mark.float64_only(
        reason="finite differences of downstream wavefront commands"
    )
    def test_downstream_stage_matches_finite_difference(self):
        path, field = _train_and_field()
        lin = linearize(
            path,
            field,
            wavelength_nm=500.0,
            method="jacfwd",
            perturbation_stage="q_drift",
        )
        index = [s.name for s in path.stages].index("q_drift")
        eps = 1e-4
        bumped = eqx.tree_at(
            lambda p: p.stages[index].op,
            path,
            path.stage("q_drift").with_command(jnp.zeros(2).at[0].set(eps)),
        )
        e_plus, _ = bumped.propagate(field)
        e_zero, _ = path.propagate(field)
        fd = (np.asarray(e_plus.data) - np.asarray(e_zero.data)) / eps
        np.testing.assert_allclose(np.asarray(lin.response.G[0, 0]), fd, atol=1e-6)

    def test_downstream_stage_differs_from_input_plane_injection(self):
        path, field = _train_and_field()
        stage_basis = path.stages[
            [s.name for s in path.stages].index("q_drift")
        ].op.basis
        lin_wrong = linearize(
            path, field, stage_basis, wavelength_nm=500.0, method="jacfwd"
        )
        lin_right = linearize(
            path,
            field,
            wavelength_nm=500.0,
            method="jacfwd",
            perturbation_stage="q_drift",
        )
        rel = (
            np.abs(
                np.asarray(lin_wrong.response.G[0])
                - np.asarray(lin_right.response.G[0])
            ).max()
            / np.abs(np.asarray(lin_right.response.G[0])).max()
        )
        # Input-plane injection does not commute with the Fresnel hop, so the
        # two routes must differ measurably for a downstream stage.
        assert rel > 1e-3

    def test_chromatic_layout_and_method_cross_check(self):
        # A mono control at a band-edge wavelength is NOT comparable here:
        # PhaseScreen carries a static wavelength_nm and the train's z was
        # derived from alpha at the reference wavelength, so a mono rebuild
        # changes the physics. Compare single-column and batched
        # materialization on the same chromatic path.
        path, field = _train_and_field(nlam=3)
        wavelengths = np.asarray(field.spectrum.nodes_nm[0])
        lin_fwd = linearize(
            path,
            field,
            method="jacfwd",
            perturbation_stage="q_drift",
            wavelengths_nm=wavelengths,
        )
        assert np.asarray(lin_fwd.response.G).shape == (3, 2, 96, 96)
        lin_jvp = linearize(
            path,
            field,
            method="jvp",
            perturbation_stage="q_drift",
            wavelengths_nm=wavelengths,
        )
        # Use the Fresnel butterfly and screen phase roundoff budget from
        # the pupil-stage comparison, scaled to the peak reference amplitude.
        roundoff = ulps(
            4 * int(np.ceil(np.log2(field.grid.shape[0]))) + 4,
            abs(lin_jvp.response.G).max(),
        )
        np.testing.assert_allclose(
            np.asarray(lin_fwd.response.G),
            np.asarray(lin_jvp.response.G),
            rtol=0,
            atol=max(1e-11, float(roundoff)),
        )
        # and the bands genuinely differ (the chromatic physics is present)
        assert not np.allclose(
            np.asarray(lin_fwd.response.G[0]),
            np.asarray(lin_fwd.response.G[-1]),
            atol=1e-6,
        )

    def test_linearity_residual_uses_stage_command(self):
        """The stage residual follows the command at its optical plane."""
        path, field = _train_and_field()
        lin = linearize(
            path,
            field,
            wavelength_nm=500.0,
            method="jacfwd",
            perturbation_stage="q_drift",
        )
        eps = jnp.array([0.5, -0.2])
        expected = path.with_commands({"q_drift": path.stage("q_drift").command + eps})
        delta = expected.propagate(field)[0].data - (
            lin.response.e_nom[0] + jnp.einsum("m,myx->yx", eps, lin.response.G[0])
        )
        assert linearity_residual(lin, path, field, None, eps) == pytest.approx(
            float(jnp.linalg.norm(delta) / jnp.linalg.norm(field.data))
        )


class TestLinearizeStages:
    def test_jitted_merge_omits_remainder(self):
        """Fails if tracing prevents the merge, changes G, or keeps a record."""
        path, field = _train_and_field()
        stage_names = ("p_drift", "q_drift")
        concrete, _ = linearize_stages(path, field, stage_names, wavelength_nm=500.0)

        @jax.jit
        def merge(data):
            traced_field = eqx.tree_at(lambda f: f.data, field, data)
            merged, _ = linearize_stages(
                path, traced_field, stage_names, wavelength_nm=500.0
            )
            return merged.response.G[0], jnp.asarray(merged.response.remainder is None)

        g, no_remainder = merge(field.data)
        assert no_remainder
        # JIT can fuse propagation operations, so allow accumulated roundoff
        # at the peak column scale, including where a sample is near zero.
        atol = 32 * np.finfo(g.real.dtype).eps * np.max(np.abs(concrete.response.G[0]))
        np.testing.assert_allclose(g, concrete.response.G[0], rtol=0, atol=atol)

    def test_concatenation_and_slices(self):
        path, field = _train_and_field()
        lin, slices = linearize_stages(
            path, field, ("p_drift", "q_drift"), wavelength_nm=500.0
        )
        assert np.asarray(lin.response.G[0]).shape[0] == 4
        assert slices == {"p_drift": slice(0, 2), "q_drift": slice(2, 4)}
        single = linearize(
            path,
            field,
            wavelength_nm=500.0,
            method="jacfwd",
            perturbation_stage="q_drift",
        )
        np.testing.assert_allclose(
            np.asarray(lin.response.G[0, slices["q_drift"]]),
            np.asarray(single.response.G[0]),
            atol=1e-12,
        )

    def test_merged_linearization_is_marked_as_stage_route(self):
        """Every linearize_stages output is stage-route by construction, so
        it must identify the perturbed stages and their separate command
        laws without assigning a common dispersion table."""
        path, field = _train_and_field()
        lin, _ = linearize_stages(
            path, field, ("p_drift", "q_drift"), wavelength_nm=500.0
        )
        assert lin.perturbation_stage == "p_drift,q_drift"
        assert lin.dispersion is None

    def test_linearity_residual_uses_joint_stage_commands(self):
        """A merged model must perturb both physical stages together."""
        path, field = _train_and_field()
        lin, _ = linearize_stages(
            path, field, ("p_drift", "q_drift"), wavelength_nm=500.0
        )
        eps = jnp.array([1.0, -0.25, 0.5, 0.3])
        commands = {"p_drift": eps[:2], "q_drift": eps[2:]}
        exact = path.with_commands(commands).propagate(field)[0].data
        delta = exact - (
            lin.response.e_nom[0] + jnp.einsum("m,myx->yx", eps, lin.response.G[0])
        )
        assert linearity_residual(lin, path, field, None, eps) == pytest.approx(
            float(jnp.linalg.norm(delta) / jnp.linalg.norm(field.data))
        )


@vv.case("airy-fraunhofer", "code-verification", basis="spike")
def test_jvp_compiled_temp_memory_is_flat_in_the_mode_count(setup):
    """The compiled scratch of the ``jvp`` columns does not grow with the number of
    modes, because the program maps over them one at a time.

    Spike basis, measured on CPU before the test was written (2 versus 16 modes,
    24 px pupil): mapped temp 50,376 B and 52,360 B in float64 (ratio 1.039) and
    25,284 B and 26,244 B in float32 (ratio 1.038), the growth being a few
    hundred bytes of loop bookkeeping. A ``vmap`` over the unit tangents holds
    every mode and measured 45,056 B and 274,432 B in float64 (ratio 6.1) and
    22,528 B and 137,216 B in float32 (ratio 6.1). The bound is 1.1, above the
    mapped ratio and far below any per-mode growth. The output stack is not scratch.
    """
    from physicaloptix.linearize import _check_linearize_args, _jvp

    path, field, _ = setup
    probe = jax.jit(lambda x: x + 1.0).lower(jnp.ones(2)).compile()
    if probe.memory_analysis() is None:
        pytest.skip("this backend's compiled executables give no memory_analysis")

    def temp_bytes(n_modes):
        basis = ModeBasis(
            B=jnp.ones((n_modes, *field.data.shape)), coeffs=jnp.zeros(n_modes)
        )
        plan = _check_linearize_args(
            field, basis, WL_NM, "jvp", None, 2**30, None, None, None
        )
        fn = jax.jit(lambda b: _jvp(path, field, ModeBasis(b, basis.coeffs), plan)[0])
        return fn.lower(basis.B).compile().memory_analysis().temp_size_in_bytes

    few, many = temp_bytes(2), temp_bytes(16)
    assert many <= 1.1 * few


def test_jvp_second_call_compiles_nothing(setup):
    """A second ``jvp`` linearization of the same shapes, with new mode values,
    compiles no program.

    Fails if the mapped columns are rebuilt per call (a fresh closure under
    ``lax.map`` that is traced and compiled every time), which raised the warm time
    of the profile workload from 0.05 s to 0.08 s. The counter is warmed inside the
    test and the assertion is a delta.
    """
    path, field, _ = setup
    install()

    def call(seed):
        rng = np.random.default_rng(seed)
        basis = ModeBasis(
            B=jnp.asarray(rng.standard_normal((4, *field.data.shape))),
            coeffs=jnp.zeros(4),
        )
        return linearize(
            path, field, basis, wavelength_nm=WL_NM, method="jvp"
        ).response.G

    jax.block_until_ready(call(0))
    before = compile_count()
    jax.block_until_ready(call(1))
    assert compile_count() - before == 0
