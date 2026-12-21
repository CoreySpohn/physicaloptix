"""Validity of linearized field products at their wavelengths of use."""

from dataclasses import replace
from typing import ClassVar

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import EPOCH, TEST_FRAME
from hwoutils.testing import ulps
from optixstuff import (
    NO_LINEAR_BOUND,
    NONFINITE,
    OUT_OF_LINEAR_RANGE,
    FocalResponse,
)
from optixstuff.grids import PixelGrid
from optixstuff.spectral import Band, Quadrature

from physicaloptix.core import Field, PlaneKind
from physicaloptix.elements import ModeBasis, PhaseScreen
from physicaloptix.field_factor import FieldFactor
from physicaloptix.linearize import linearize
from physicaloptix.multichannel import linearize_shared
from physicaloptix.path import OpticalPath, Stage
from physicaloptix.speckle import (
    AnalyticSpeckleField,
    ChromaticAnalyticSpeckleField,
    SpeckleProcess,
)
from physicaloptix.system import BeamSplitter, Branch, OpticalSystem


@vv.case("linearization", "code-verification", basis="exact-algebra")
@pytest.mark.parametrize("chromatic", [False, True])
def test_realization_wavelength_status(
    small_path, mono_field, chromatic_field, opd_basis, chromatic
):
    """A rescaled or interpolated sensitivity must flag extrapolation."""
    if chromatic:
        nodes = chromatic_field.spectrum.nodes_nm[0]
        model = linearize(small_path, chromatic_field, opd_basis, wavelengths_nm=nodes)
    else:
        nodes = jnp.array([500.0])
        model = linearize(small_path, mono_field, opd_basis, wavelength_nm=500.0)
    process = model.to_speckle_process(
        per_mode_rms=0.01, knee_hz=1.0, n_freq=2, tolerance=0.01, epoch=EPOCH
    )
    assert process.remainder is model.response.remainder
    frozen = process.draw(jax.random.key(13))
    np.testing.assert_array_equal(
        frozen.response.remainder.center, model.response.remainder.center
    )
    wavelengths = jnp.array([nodes[0] - 1, nodes[0], nodes[-1], nodes[-1] + 1])
    image = eqx.filter_jit(lambda f, w: f.realize(wavelength_nm=w))(frozen, wavelengths)
    np.testing.assert_array_equal(
        image.status, [OUT_OF_LINEAR_RANGE, 0, 0, OUT_OF_LINEAR_RANGE]
    )
    assert image.status.dtype == jnp.int32
    assert image.image.data.shape == (*wavelengths.shape, *model.response.grid.shape)
    average = frozen.realize_average(wavelength_nm=wavelengths, exposure_s=1.0, n_sub=2)
    np.testing.assert_array_equal(average.status, image.status)
    _, peak_status = frozen.peak_contrast(
        telescope_peak=1.0, wavelength_nm=wavelengths[0], return_status=True
    )
    assert peak_status == OUT_OF_LINEAR_RANGE
    if chromatic:
        with pytest.raises(ValueError, match="linearization's nodes"):
            model.to_speckle_process(
                per_mode_rms=1, knee_hz=1, epoch=EPOCH, wavelengths_nm=nodes + 1
            )
        sampled = frozen.at_wavelength(wavelengths[0])
        assert sampled.realize(wavelength_nm=nodes[0]).status == OUT_OF_LINEAR_RANGE
        quadrature = Quadrature.build((Band(490.0, 510.0), Band(540.0, 560.0)), order=2)
        np.testing.assert_array_equal(
            frozen.broadened(quadrature=quadrature).status, [OUT_OF_LINEAR_RANGE] * 2
        )


@vv.case("linearization", "code-verification", basis="exact-algebra")
def test_speckle_bound_changes_with_photometric_reference(
    small_path, chromatic_field, opd_basis
):
    """Doubling pitch and dividing one band's reference by 16 multiplies its
    normalized amplitude by eight. Diagnostics from the old units must expire.
    """
    model = linearize(
        small_path,
        chromatic_field,
        opd_basis,
        wavelengths_nm=chromatic_field.spectrum.nodes_nm[0],
    )
    record = replace(
        model.response.remainder,
        probe_radii=jnp.ones((2, 2)),
        probe_errors=jnp.ones((2, 2)),
        suggested_radius=0.1,
        exceedance_upper=0.2,
        probe_status=OUT_OF_LINEAR_RANGE,
    )
    model = replace(model, response=replace(model.response, remainder=record))
    options = dict(per_mode_rms=0.1, knee_hz=0.1, epoch=EPOCH)
    assert (
        model.to_speckle_process(
            input_energy=model.response.input_energy,
            grid=model.response.grid,
            **options,
        ).remainder
        is record
    )
    grid = PixelGrid.focal(
        model.response.grid.shape[0],
        model.response.grid.step * 2,
        model.response.grid.frame,
    )
    energy = jnp.asarray(model.response.input_energy)
    unchanged = model.to_speckle_process(grid=grid, input_energy=4 * energy, **options)
    assert unchanged.remainder.path_gain == record.path_gain
    assert unchanged.remainder.probe_errors.size == 0
    process = model.to_speckle_process(
        input_energy=energy / jnp.array([1, 16, 4]),
        grid=grid,
        **options,
    )
    scaled = process.remainder
    assert scaled.path_gain == 8 * record.path_gain
    np.testing.assert_array_equal(scaled.center, record.center)
    assert scaled.probe_radii.shape == scaled.probe_errors.shape == (0, 0)
    assert scaled.suggested_radius == 0
    assert scaled.exceedance_upper == 1
    assert scaled.probe_status == 0
    assert scaled.probe_status.dtype == jnp.int32


@vv.case("linearization", "code-verification", basis="exact-algebra")
def test_field_factor_preserves_physical_remainder(small_path, mono_field, opd_basis):
    """A rank-one root selects the signed second column exactly."""
    model = linearize(small_path, mono_field, opd_basis, wavelength_nm=500)
    root = jnp.zeros((model.n_modes, 1)).at[1, 0].set(-2)
    factor = FieldFactor.from_linearization(model, root)
    assert factor.remainder is model.response.remainder
    assert factor.grid == model.response.grid
    np.testing.assert_array_equal(
        factor.e_nom, (model.response.e_nom * model.response.grid.step).ravel()
    )
    np.testing.assert_array_equal(
        factor.factor[:, 0],
        -2 * model.response.G[0, 1].ravel() * model.response.grid.step,
    )


@vv.case("linearization", "code-verification", basis="floating-point")
@pytest.mark.parametrize("named", [False, True])
def test_channel_record_includes_splitter_gain(mono_field, opd_basis, named):
    """The splitter amplitude equals sqrt(port power), to rounding its square root."""
    grid = mono_field.grid
    empty = OpticalPath(())
    screen = PhaseScreen(opd_basis, grid, wavelength_nm=500.0)
    trunk = OpticalPath((Stage("screen", screen),)) if named else empty
    splitter = BeamSplitter.energy(0.25, plane=mono_field.plane, grid=grid)
    system = OpticalSystem(
        trunk, splitter, (Branch("a", "transmit", empty), Branch("b", "reflect", empty))
    )
    kwargs = {"shared_stage": "screen"} if named else {"basis": opd_basis}
    channels = linearize_shared(system, mono_field, wavelength_nm=500.0, **kwargs)
    for name, gain in (("a", np.sqrt(0.75)), ("b", 0.5)):
        record = channels[name].remainder
        assert record.bounded
        assert abs(record.path_gain - gain) <= ulps(2, record.path_gain)
        np.testing.assert_array_equal(record.wavelength_domain_nm, [500.0, 500.0])
    assert not np.array_equal(
        channels["a"].remainder.center, channels["b"].remainder.center
    )


@vv.case("linearization", "code-verification", basis="floating-point")
@pytest.mark.parametrize("override", ["branch", "system"])
def test_nonlinear_branch_differentiates_at_nominal(mono_field, opd_basis, override):
    """Squaring doubles the fractional phase slope, up to its arithmetic roundoff."""

    class Square(eqx.Module):
        plane: ClassVar = PlaneKind.PUPIL

        def __call__(self, field):
            return eqx.tree_at(lambda f: f.data, field, field.data**2)

    class SquaringSystem(OpticalSystem):
        def propagate(self, field, *, taps=()):
            outputs, saved = super().propagate(field, taps=taps)
            return {name: Square()(out) for name, out in outputs.items()}, saved

    empty = OpticalPath(())
    if override == "branch":
        split = BeamSplitter.energy(0.25, plane=mono_field.plane, grid=mono_field.grid)
        path = OpticalPath((Stage("detector", Square()),))
        system = OpticalSystem(empty, split, (Branch("square", "reflect", path),))
        basis = opd_basis
        expected = -0.25 * mono_field.data**2 * (4j * np.pi / 500) * basis.B
    else:
        grid = PixelGrid.pupil(2)
        mono_field = Field(jnp.ones(grid.shape), grid, PlaneKind.PUPIL)
        split = BeamSplitter.energy(0.0, plane=mono_field.plane, grid=grid)
        system = SquaringSystem(empty, split, (Branch("square", "transmit", empty),))
        basis = ModeBasis(jnp.ones((1, *grid.shape)), jnp.zeros(1), "amplitude")
        expected = jnp.full_like(basis.B, 2)
    channel = linearize_shared(system, mono_field, wavelength_nm=500, basis=basis)[
        "square"
    ]
    assert not channel.remainder.bounded
    assert not channel.remainder.exact
    np.testing.assert_allclose(
        channel.g_shared, expected, atol=ulps(6, abs(expected).max()), rtol=0
    )


@pytest.mark.parametrize("case", ["piston", "average", "interpolated", "peak"])
def test_frozen_piston_status(case):
    grid = PixelGrid.focal(2, 1.0, TEST_FRAME)
    path = OpticalPath(())
    basis = ModeBasis(jnp.ones((1, *grid.shape)), jnp.zeros(1))
    if case == "interpolated":
        nodes = jnp.array([400.0, 800.0])
        rule = Quadrature((Band(400, 800),), nodes[None], jnp.ones((1, 2)))
        field = Field(jnp.ones((2, *grid.shape)), grid, PlaneKind.FOCAL, rule)
        model = linearize(path, field, basis, wavelengths_nm=nodes)
    else:
        field = Field(jnp.ones(grid.shape), grid, PlaneKind.FOCAL)
        model = linearize(path, field, basis, wavelength_nm=500)
    process = model.to_speckle_process(
        per_mode_rms=1, knee_hz=1, n_freq=2, coherent=True, tolerance=0.01, epoch=EPOCH
    )
    frozen = process.draw(jax.random.key(0))
    amplitude = 0.001 if case == "interpolated" else 250.0
    # Opposite lines cancel at t=0 and add to amplitude at t=1.
    frozen = replace(
        frozen,
        amplitudes=jnp.array([[amplitude, -amplitude]]) / 2,
        frequencies_hz=jnp.array([0.0, 0.5]),
        phases=jnp.zeros((1, 2)),
    )
    if case == "interpolated":
        sampled = frozen.at_wavelength(600.0)
        prediction = sampled.response.e_nom[0] + amplitude * sampled.response.G[0, 0]
        error = abs(np.exp(2j * np.pi * amplitude / 600) - complex(prediction[0, 0]))
        assert 1.30e-6 < error < 1.32e-6
        assert error > model.response.remainder.bound(jnp.array([amplitude]))
        assert sampled.response.wavelength_status(600.0) == OUT_OF_LINEAR_RANGE
        images = frozen.realize(
            wavelength_nm=jnp.array([400.0, 600.0, 800.0]),
            elapsed_s=jnp.array([0.0, 1.0]),
        )
        np.testing.assert_array_equal(
            images.status, [[0, 0], [OUT_OF_LINEAR_RANGE] * 2, [0, 0]]
        )
        assert (
            frozen.realize(wavelength_nm=600.0, elapsed_s=1.0).status
            == OUT_OF_LINEAR_RANGE
        )
        # Relabeling the same tangent would interpolate the 400 nm node
        # halfway between the two rows, where its phase slope is too small.
        with pytest.raises(ValueError, match="nodes"):
            SpeckleProcess(
                process.response, 1, 1, epoch=EPOCH, wavelengths_nm=nodes - 200
            )
    elif case == "peak":
        contrast = frozen.peak_contrast(
            telescope_peak=1, wavelength_nm=500, elapsed_s=1
        )
        assert jnp.all(jnp.isnan(contrast))
    elif case == "average":
        average = frozen.realize_average(
            wavelength_nm=500.0, start_elapsed_s=-0.5, exposure_s=2.0, n_sub=2
        )
        assert average.image.data.sum() == pytest.approx(np.pi**2 / 2)
        assert average.status == OUT_OF_LINEAR_RANGE
    else:
        image = frozen.realize(wavelength_nm=500.0, elapsed_s=jnp.array([0.0, 1.0]))
        # A phase-only piston conserves exact flux. Its tangent predicts this excess.
        np.testing.assert_allclose(
            image.image.data.sum(axis=(-2, -1)), [0.0, np.pi**2], rtol=1e-6
        )
        np.testing.assert_array_equal(image.status, [0, OUT_OF_LINEAR_RANGE])


@pytest.mark.float64_only(reason="the midpoint lies between adjacent float32 values")
def test_interpolated_slice_keeps_query_precision():
    """Fails if a midpoint amplitude of two is certified at the unit-amplitude node."""
    grid = PixelGrid.focal(2, 1.0, TEST_FRAME)
    nodes = jnp.array([400, 400 + 2**-15], dtype=jnp.float32)
    rule = Quadrature((Band(400, 401),), nodes[None], jnp.ones_like(nodes[None]))
    amplitudes = jnp.array([1, 3], dtype=jnp.complex64)[:, None, None]
    field = Field(
        jnp.broadcast_to(amplitudes, (2, *grid.shape)), grid, PlaneKind.FOCAL, rule
    )
    basis = ModeBasis(
        jnp.ones((1, *grid.shape), jnp.float32), jnp.zeros(1, jnp.float32)
    )
    process = linearize(
        OpticalPath(()), field, basis, wavelengths_nm=nodes
    ).to_speckle_process(
        per_mode_rms=0.001,
        knee_hz=1,
        n_freq=2,
        tolerance=1e-8,
        coherent=True,
        epoch=EPOCH,
    )
    frozen = process.draw(jax.random.key(0))
    midpoint = jnp.asarray(400 + 2**-16, dtype=jnp.float64)
    sampled = frozen.at_wavelength(midpoint)
    np.testing.assert_array_equal(sampled.response.e_nom, 2)
    assert sampled.realize(wavelength_nm=nodes[0]).status == OUT_OF_LINEAR_RANGE


@pytest.mark.float32_only(reason="the intermediate intensities overflow float32")
@pytest.mark.parametrize("average", [False, True])
def test_affine_image_overflow_status(average):
    """Fails if an overflowing snapshot or sum of finite snapshots is certified."""
    grid = PixelGrid.focal(2, 1.0, TEST_FRAME)
    amplitude = 1 if average else 2.0**60
    command = 3.0 * 2**62 if average else 16.0
    field = Field(jnp.full(grid.shape, amplitude, jnp.complex64), grid, PlaneKind.FOCAL)
    basis = ModeBasis(jnp.ones((1, *grid.shape)), jnp.zeros(1), "amplitude")
    model = linearize(OpticalPath(()), field, basis, wavelength_nm=500)
    process = model.to_speckle_process(per_mode_rms=1, knee_hz=1, epoch=EPOCH)
    frozen = AnalyticSpeckleField(
        response=process.response,
        amplitudes=jnp.array([[command]]),
        frequencies_hz=jnp.zeros(1),
        phases=jnp.zeros((1, 1)),
        epoch=EPOCH,
    )
    # A uniform affine field deposits the same excess in all four pixels.
    expected = (2 * command + command**2) / 4
    snapshot = frozen.realize(wavelength_nm=500)
    if average:
        np.testing.assert_array_max_ulp(
            snapshot.image.data, jnp.full(grid.shape, expected), 2
        )
        assert snapshot.status == 0
        image = frozen.realize_average(wavelength_nm=500, exposure_s=1, n_sub=8)
    else:
        image = snapshot
    if jnp.all(jnp.isfinite(image.image.data)):
        np.testing.assert_array_max_ulp(
            image.image.data, jnp.full(grid.shape, expected), 2
        )
        assert image.status == 0
    else:
        assert image.status == NONFINITE


def test_nonfinite_speckle_inputs_set_their_own_bit():
    """Fails if a NaN command or wavelength sets the linear-range bit.

    A staged fit relinearizes on a pure range word, so a broken input must carry
    only NONFINITE: a NaN amplitude reaches the command check and the pixels,
    and a NaN wavelength reaches the domain check and the pixels. An infinite,
    NaN or zero telescope peak gives a nonfinite contrast map, flagged the same
    way.
    """
    grid = PixelGrid.focal(2, 1.0, TEST_FRAME)
    field = Field(jnp.ones(grid.shape), grid, PlaneKind.FOCAL)
    basis = ModeBasis(jnp.ones((1, *grid.shape)), jnp.zeros(1), "amplitude")
    model = linearize(OpticalPath(()), field, basis, wavelength_nm=500)
    process = model.to_speckle_process(per_mode_rms=1, knee_hz=1, epoch=EPOCH)
    frozen = AnalyticSpeckleField(
        response=process.response,
        amplitudes=jnp.nan * jnp.ones((1, 1)),
        frequencies_hz=jnp.zeros(1),
        phases=jnp.zeros((1, 1)),
        epoch=EPOCH,
    )
    assert frozen.realize(wavelength_nm=500).status == NONFINITE
    finite = replace(frozen, amplitudes=jnp.ones((1, 1)))
    assert finite.realize(wavelength_nm=500).status == 0
    assert finite.realize(wavelength_nm=jnp.nan).status == NONFINITE
    for peak in (jnp.inf, jnp.nan, 0.0):
        _, word = finite.peak_contrast(
            telescope_peak=peak, wavelength_nm=500, return_status=True
        )
        assert word == NONFINITE, peak


@vv.case("linearization", "code-verification", basis="exact-algebra")
def test_field_without_record_sets_no_linear_bound():
    """Fails if a field whose response has no record reports a valid or curable word.

    The record is what licenses the linear law at a finite displacement, so a
    response built by hand, or a linearization asked for no record, has no
    bound: the monochromatic and the chromatic field report NO_LINEAR_BOUND,
    never OUT_OF_LINEAR_RANGE, at every wavelength and time, including the
    nodes, and their peak contrast without the word is NaN. A linearization
    with no record reports the same bit from ``field``, whatever the command.
    """
    grid = PixelGrid.focal(2, 1.0, TEST_FRAME)
    field = Field(jnp.ones(grid.shape), grid, PlaneKind.FOCAL)
    basis = ModeBasis(jnp.ones((1, *grid.shape)), jnp.zeros(1), "amplitude")
    model = linearize(OpticalPath(()), field, basis, wavelength_nm=500, remainder=None)
    process = model.to_speckle_process(per_mode_rms=1, knee_hz=1, epoch=EPOCH)
    assert process.response.remainder is None
    spectrum = dict(
        amplitudes=jnp.ones((1, 1)),
        frequencies_hz=jnp.zeros(1),
        phases=jnp.zeros((1, 1)),
    )
    mono = AnalyticSpeckleField(response=process.response, epoch=EPOCH, **spectrum)
    words = mono.realize(
        wavelength_nm=jnp.array([500.0, 600.0]), elapsed_s=jnp.array([0.0, 1.0])
    ).status
    np.testing.assert_array_equal(words, [[NO_LINEAR_BOUND] * 2] * 2)
    assert model.response.field(jnp.zeros(1))[1][0] == NO_LINEAR_BOUND
    for command in (jnp.array([1e-3j]), jnp.array([1], jnp.int8)):
        with pytest.raises(TypeError, match="real floating"):
            model.response.field(command)
    assert jnp.all(jnp.isnan(mono.peak_contrast(telescope_peak=1, wavelength_nm=500)))

    nodes = jnp.array([500.0, 600.0])
    table = FocalResponse(
        jnp.ones((2, *grid.shape), jnp.complex64),
        jnp.ones((2, 1, *grid.shape), jnp.complex64),
        grid,
        jnp.ones_like(nodes),
        wavelengths_nm=nodes,
        wavelength_law=None,
    )
    chromatic = ChromaticAnalyticSpeckleField(response=table, epoch=EPOCH, **spectrum)
    np.testing.assert_array_equal(
        chromatic.realize(
            wavelength_nm=jnp.array([500.0, 550.0, 600.0]),
            elapsed_s=jnp.array([0.0, 1.0]),
        ).status,
        [[NO_LINEAR_BOUND] * 2] * 3,
    )
    contrast = chromatic.peak_contrast(telescope_peak=1, wavelength_nm=550.0)
    assert jnp.all(jnp.isnan(contrast))
