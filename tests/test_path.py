"""Tests for Stage/OpticalPath composition, plane checking, and taps."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import TEST_FRAME
from optixstuff.grids import Frame, PixelGrid
from optixstuff.spectral import Quadrature

from physicaloptix import diagnostics, random_fields
from physicaloptix.command import CommandResponse
from physicaloptix.core import Field, PlaneKind
from physicaloptix.core.grid import grid_axis
from physicaloptix.elements import (
    CoordinateInversion,
    ModeBasis,
    PhaseScreen,
    SampledOptic,
    SampledPhaseScreen,
    modes,
    stop_renderer,
)
from physicaloptix.elements.base import AbstractCommandableElement
from physicaloptix.elements.vortex import MultiScaleVortex
from physicaloptix.path import OpticalPath, Stage
from physicaloptix.transforms import Fraunhofer, Fresnel


@pytest.fixture
def simple_chain():
    pupil_grid = PixelGrid.pupil(32)
    focal_grid = PixelGrid.focal(64, 0.5, TEST_FRAME)
    x = np.asarray(grid_axis(pupil_grid))
    xx, yy = np.meshgrid(x, x)
    disk = ((xx**2 + yy**2) <= 0.25).astype(float)
    stop = SampledOptic(
        transmission=jnp.asarray(disk), grid=pupil_grid, plane=PlaneKind.PUPIL
    )
    prop = Fraunhofer(grid_in=pupil_grid, grid_out=focal_grid)
    path = OpticalPath(stages=(Stage("stop", stop), Stage("science", prop)))
    field = Field(
        data=jnp.ones((32, 32), dtype=complex),
        grid=pupil_grid,
        plane=PlaneKind.PUPIL,
    )
    return path, field, disk


class TestSampledOptic:
    def test_applies_transmission(self, simple_chain):
        path, field, disk = simple_chain
        optic = path.stages[0].op
        out = optic(field)
        np.testing.assert_array_equal(np.asarray(out.data), disk.astype(complex))

    def test_rejects_wrong_plane(self, simple_chain):
        path, field, _ = simple_chain
        optic = path.stages[0].op
        bad = Field(data=field.data, grid=field.grid, plane=PlaneKind.FOCAL)
        with pytest.raises(ValueError, match="plane"):
            optic(bad)

    def test_rejects_mismatched_grid(self):
        optic = SampledOptic(
            transmission=jnp.ones((16, 16)),
            grid=PixelGrid.pupil(16),
            plane=PlaneKind.PUPIL,
        )
        field = Field(
            data=jnp.ones((32, 32), dtype=complex),
            grid=PixelGrid.pupil(32),
            plane=PlaneKind.PUPIL,
        )
        with pytest.raises(ValueError, match="grid"):
            optic(field)


class TestOpticalPath:
    def test_propagate_returns_field_and_empty_taps(self, simple_chain):
        path, field, _ = simple_chain
        out, taps = path.propagate(field)
        assert out.plane is PlaneKind.FOCAL
        assert taps == {}

    def test_taps_capture_named_stages(self, simple_chain):
        path, field, disk = simple_chain
        _, taps = path.propagate(field, taps=("stop",))
        assert set(taps) == {"stop"}
        assert taps["stop"].plane is PlaneKind.PUPIL
        np.testing.assert_array_equal(
            np.asarray(taps["stop"].data), disk.astype(complex)
        )

    def test_taps_do_not_change_the_result(self, simple_chain):
        path, field, _ = simple_chain
        plain, _ = path.propagate(field)
        tapped, _ = path.propagate(field, taps=("stop", "science"))
        np.testing.assert_array_equal(np.asarray(plain.data), np.asarray(tapped.data))

    def test_unknown_tap_name_raises(self, simple_chain):
        path, field, _ = simple_chain
        with pytest.raises(ValueError, match="tap"):
            path.propagate(field, taps=("nonexistent",))

    def test_inconsistent_chain_rejected_at_construction(self, simple_chain):
        """A focal-plane element after a pupil stage fails at build time."""
        path, _, _ = simple_chain
        focal_optic = SampledOptic(
            transmission=jnp.ones((64, 64)),
            grid=PixelGrid.focal(64, 0.5, TEST_FRAME),
            plane=PlaneKind.FOCAL,
        )
        with pytest.raises(ValueError, match="plane"):
            OpticalPath(stages=(path.stages[0], Stage("bad", focal_optic)))

    def test_multi_output_op_rejected_at_construction(self):
        """A multi-output op (a beamsplitter) cannot be a Stage of the fold."""

        class _TwoPort(eqx.Module):
            plane: PlaneKind = eqx.field(static=True)
            multi_output: bool = eqx.field(static=True, default=True)

        with pytest.raises(ValueError, match="multi-output"):
            OpticalPath(stages=(Stage("split", _TwoPort(plane=PlaneKind.PUPIL)),))

    def test_propagate_is_jit_clean(self, simple_chain):
        path, field, _ = simple_chain

        @eqx.filter_jit
        def run(tr, f):
            out, _ = tr.propagate(f)
            return out.data

        jitted = run(path, field)
        eager, _ = path.propagate(field)
        np.testing.assert_allclose(
            np.asarray(jitted), np.asarray(eager.data), atol=1e-15
        )


class TestStageByName:
    """``OpticalPath.stage`` addresses a stage's op by name."""

    def test_stage_returns_the_op_and_works_inside_tree_at(self):
        """Truth source: identity (the op object is the stage's op) and the
        ``tree_at`` replacement landing on the named stage only. Exact.
        """
        grid = PixelGrid.pupil(8)
        first = SampledOptic(jnp.ones((8, 8)), grid, PlaneKind.PUPIL)
        second = SampledOptic(2.0 * jnp.ones((8, 8)), grid, PlaneKind.PUPIL)
        path = OpticalPath((Stage("a", first), Stage("b", second)))
        assert path.stage("a") is first
        assert path.stage("b") is second
        new = jnp.full((8, 8), 5.0)
        swapped = eqx.tree_at(lambda p: p.stage("b").transmission, path, new)
        np.testing.assert_array_equal(swapped.stage("b").transmission, new)
        np.testing.assert_array_equal(swapped.stage("a").transmission, 1.0)

    def test_unknown_stage_raises(self):
        grid = PixelGrid.pupil(8)
        path = OpticalPath(
            (Stage("a", SampledOptic(jnp.ones((8, 8)), grid, PlaneKind.PUPIL)),)
        )
        with pytest.raises(KeyError, match="no stage named"):
            path.stage("missing")


class TestStageIndexAndCommands:
    """``_stage_index`` and ``with_commands`` address stages by name."""

    def _path(self):
        grid = PixelGrid.pupil(8)
        optic = SampledOptic(jnp.ones((8, 8)), grid, PlaneKind.PUPIL)
        basis = ModeBasis(
            B=jnp.asarray(np.random.default_rng(0).standard_normal((2, 8, 8))),
            coeffs=jnp.zeros(2),
        )
        screen = PhaseScreen(basis, grid, wavelength_nm=500.0)
        return OpticalPath((Stage("a", optic), Stage("dm", screen)))

    def test_stage_index_is_the_position_and_matches_stage(self):
        """Truth source: the stage tuple order. Exact."""
        path = self._path()
        assert path._stage_index("a") == 0
        assert path._stage_index("dm") == 1
        assert path.stages[path._stage_index("dm")].op is path.stage("dm")

    def test_unknown_stage_index_raises_key_error(self):
        with pytest.raises(KeyError, match="no stage named"):
            self._path()._stage_index("missing")

    def test_with_commands_writes_the_named_command(self):
        """Truth source: ``with_command`` on the same op. Bit-identical."""
        path = self._path()
        new = jnp.array([1.0, -2.0])
        written = path.with_commands({"dm": new})
        np.testing.assert_array_equal(
            np.asarray(written.stage("dm").command),
            np.asarray(path.stage("dm").with_command(new).command),
        )
        np.testing.assert_array_equal(np.asarray(written.stage("a").transmission), 1.0)
        assert path.with_commands({}) is path

    def test_with_commands_refuses_unknown_and_non_commandable(self):
        path = self._path()
        with pytest.raises(KeyError, match="no stage named"):
            path.with_commands({"missing": jnp.zeros(2)})
        with pytest.raises(TypeError, match="not a commandable element"):
            path.with_commands({"a": jnp.zeros(2)})


def test_matrix_command_derivatives():
    """Each of four square tiles controls a disjoint quarter of the field."""

    class Tiles(AbstractCommandableElement):
        command: jax.Array
        plane = PlaneKind.PUPIL
        field_linear = True
        preserves_spectrum = True

        @property
        def command_kind(self):
            return None

        def spectral_breaks_nm(self):
            return np.empty(0)

        def with_command(self, command):
            return Tiles(command)

        def __call__(self, field):
            gain = jnp.repeat(jnp.repeat(1 + self.command, 16, 0), 16, 1)
            return eqx.tree_at(lambda f: f.data, field, field.data * gain)

    field = Field(jnp.ones((32, 32), complex), PixelGrid.pupil(32), PlaneKind.PUPIL)
    response = CommandResponse(Tiles(jnp.zeros((2, 2))), field, OpticalPath(()))
    columns = response.materialize(chunk_size=2)
    np.testing.assert_array_equal(columns.sum(axis=(1, 2)), np.full(4, 256.0))


def test_reverse_sampling():
    """Changing the sign of propagation conjugates the chirp."""
    grid = PixelGrid.pupil(64)
    ratio = diagnostics.fresnel_sampling_parameter
    assert ratio(grid, -0.1) == ratio(grid, 0.1)


def test_inversion_origin():
    """Reversal cannot reflect an offset grid about the optical axis."""
    grid = PixelGrid.regular((8, 8), 1.0, "pupil_diameter", center=(2.0, 3.5))
    with pytest.raises(ValueError, match="centered"):
        CoordinateInversion(grid, "x")


def test_defocus_broadcast():
    """Defocus is constant in angle, but sampled at all azimuths."""
    assert modes.noll_zernike(4, np.ones((4, 1)), np.zeros((1, 5))).shape == (4, 5)


def test_rectangular_phase():
    """A zero phase screen retains both dimensions."""
    grid = PixelGrid.regular((4, 6), 0.25, "pupil_diameter")
    assert SampledPhaseScreen(np.zeros(grid.shape), grid).opd_nm.shape == grid.shape


def test_empty_inside():
    """No query points give no membership decisions."""
    assert stop_renderer._inside(np.empty((0, 2)), [np.eye(2)]).size == 0


def test_fractional_taper():
    """The taper begins at its fraction of the physical cap."""
    stage = MultiScaleVortex.build(
        6, 32, q=8, window_size=4, cap_num_airy0=10.4, outer_taper=0.75
    )
    assert stage.untapered_half_width_lod == 10.4 * 0.75


def test_whiten_exterior():
    """A masked impulse has no Fourier content."""
    support = np.ones((8, 8), bool)
    support[:, 0] = False
    field = random_fields.StationaryGaussianField(np.ones((8, 8)), support)
    np.testing.assert_array_equal(field.whiten((~support).astype(float)), 0.0)


def test_bound_blue_wavelength():
    """Half the wavelength halves the sampling margin."""
    grid = PixelGrid.focal(64, 0.5, Frame(1000.0, 6.0, "circumscribed"))
    with pytest.raises(ValueError, match="undersampled"):
        Fraunhofer(
            PixelGrid.pupil(32),
            grid,
            reference_wavelength_nm=1000.0,
            wavelength_nm=500.0,
            on_undersampled="raise",
        )


@pytest.mark.float64_only(reason="distinct nodes coincide in single precision")
def test_close_fresnel_wavelengths():
    """Different static and stored wavelengths must not share a transfer."""
    grid = PixelGrid.pupil(16)
    hop = Fresnel(
        grid,
        distance_m=1.0,
        beam_diameter_m=0.01,
        wavelength_nm=550.0,
        method="exact",
        spectral_nodes_nm=(550.00001,),
        on_undersampled="record",
    )
    field = Field(
        jnp.ones((1, 16, 16), complex),
        grid,
        PlaneKind.PUPIL,
        Quadrature.monochromatic(550.0),
    )
    with pytest.raises(Exception, match="stored wavelength"):
        hop.forward(field)


def test_largest_phase_step_limits_sampling():
    """The second interval traverses 0.99 cycles, nearly twice the Nyquist limit."""
    assert diagnostics.mft_sampling_parameter(
        [0, 0.01, 1], [-1, -0.9]
    ) == pytest.approx(0.5 / 0.99)


def test_device_bound_uses_transform_pitch():
    """The spectral norm of a kernel is at least the norm of any column."""
    from physicaloptix.transforms.cmft import cmft_norm_bound

    x = jnp.array([0.0, 0.01, 0.26, 0.51])
    u = jnp.arange(4.0)
    assert cmft_norm_bound(x, u) >= 0.25 * 4


def test_relative_piston_residual():
    """After one step the center misses almost all piston and neither tilt."""
    from physicaloptix.elements.basis import tilt_free_colouring

    xy = np.stack(np.meshgrid(np.arange(-4, 5), np.arange(-4, 5)))
    radius = np.max(np.abs(xy), axis=0)
    gain = jnp.where(radius == 0, 0.01, 1.0)
    result = tilt_free_colouring(
        lambda white: gain * white,
        (radius <= 1).astype(float),
        xy,
        maxiter=1,
        null_tol=0.05,
    )
    # Piston misses 1/9 of its norm, above 5% even on a small illuminated patch.
    assert result.n_removed == 2
