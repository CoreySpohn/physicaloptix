"""Tests for Stage/OpticalPath composition, plane checking, and taps."""

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import TEST_FRAME
from optixstuff.grids import PixelGrid

from physicaloptix.core import Field, PlaneKind
from physicaloptix.core.grid import grid_axis
from physicaloptix.elements import ModeBasis, PhaseScreen, SampledOptic
from physicaloptix.path import OpticalPath, Stage
from physicaloptix.transforms import Fraunhofer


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
