"""Tests for the beamsplitter and the forked optical system."""

from typing import ClassVar

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import TEST_FRAME
from hwoutils.constants import nm2m, two_pi
from hwoutils.numerics import same_tolerance
from hwoutils.status import OUT_OF_LINEAR_RANGE
from hwoutils.testing import ulps
from optixstuff.grids import PixelGrid
from optixstuff.spectral import Band, Quadrature

from physicaloptix.command import command_response
from physicaloptix.core import Field, PlaneKind
from physicaloptix.core.grid import grid_axis
from physicaloptix.elements import (
    ModeBasis,
    PhaseScreen,
    SampledOptic,
    SampledPhaseScreen,
)
from physicaloptix.path import OpticalPath, Stage
from physicaloptix.sources import PointSource, broadcast_to_spectrum
from physicaloptix.system import BeamSplitter, Branch, OpticalSystem
from physicaloptix.transforms import Fraunhofer, Fresnel

NPIX = 16


def _pupil_field(npix=NPIX):
    grid = PixelGrid.pupil(npix)
    x = np.asarray(grid_axis(grid))
    xx, yy = np.meshgrid(x, x)
    disk = ((xx**2 + yy**2) <= 0.25).astype(complex)
    ramp = np.exp(1j * 2 * np.pi * 1.5 * xx)  # structure, so ports differ
    field = Field(data=jnp.asarray(disk * ramp), grid=grid, plane=PlaneKind.PUPIL)
    return field, grid


def _binary_mask(npix=NPIX, radius=0.2):
    x = np.asarray(grid_axis(PixelGrid.pupil(npix)))
    xx, yy = np.meshgrid(x, x)
    return ((xx**2 + yy**2) <= radius**2).astype(float)


class TestFromMask:
    def test_transmit_port_bit_identical_to_sampled_optic(self):
        field, grid = _pupil_field()
        mask = _binary_mask()
        split = BeamSplitter.from_mask(
            jnp.asarray(mask), grid=grid, plane=PlaneKind.PUPIL
        )
        optic = SampledOptic(
            transmission=jnp.asarray(mask), grid=grid, plane=PlaneKind.PUPIL
        )
        ports = split(field)
        np.testing.assert_array_equal(
            np.asarray(ports["transmit"].data), np.asarray(optic(field).data)
        )

    def test_binary_babinet_conserves_energy_exactly(self):
        field, grid = _pupil_field()
        mask = _binary_mask()
        split = BeamSplitter.from_mask(
            jnp.asarray(mask), grid=grid, plane=PlaneKind.PUPIL
        )
        assert float(split.energy_residual) == 0.0
        ports = split(field)
        total = (
            np.abs(np.asarray(ports["transmit"].data)) ** 2
            + np.abs(np.asarray(ports["reflect"].data)) ** 2
        )
        np.testing.assert_allclose(
            total, np.abs(np.asarray(field.data)) ** 2, atol=1e-15
        )

    def test_reject_port_is_the_babinet_complement(self):
        field, grid = _pupil_field()
        mask = _binary_mask()
        split = BeamSplitter.from_mask(
            jnp.asarray(mask), grid=grid, plane=PlaneKind.PUPIL
        )
        ports = split(field)
        np.testing.assert_array_equal(
            np.asarray(ports["reflect"].data),
            np.asarray(field.data) * (1.0 - mask),
        )

    def test_refuses_grey_mask(self):
        _, grid = _pupil_field()
        gray = jnp.full((NPIX, NPIX), 0.5)
        with pytest.raises(ValueError, match="binary"):
            BeamSplitter.from_mask(gray, grid=grid, plane=PlaneKind.PUPIL)


class TestEnergySplit:
    @pytest.mark.parametrize("reflectance", [0.2, 0.5])
    def test_lossless_split_at_float32_precision(self, reflectance):
        """Accept float32 energy roundoff when rebuilding the split under x64."""
        grid = PixelGrid.pupil(2)
        with jax.enable_x64(False):
            split = BeamSplitter.energy(reflectance, grid=grid, plane=PlaneKind.PUPIL)
            assert split.t.dtype == jnp.complex64
            assert split.energy_residual <= np.finfo(np.float32).eps

        with jax.enable_x64(True):
            widened = BeamSplitter(
                t=split.t, r=split.r, grid=grid, plane=PlaneKind.PUPIL
            )
            assert widened.energy_residual <= np.finfo(np.float32).eps

    def test_conserves_and_uses_quadrature_phase(self):
        """Floating-point: two roots, complex products, norms squared and a sum
        cost at most 16 roundings of incident intensity. Division of the
        complex ports costs eight roundings at the modulus of their ratio.
        """
        field, grid = _pupil_field()
        split = BeamSplitter.energy(0.3, grid=grid, plane=PlaneKind.PUPIL)
        assert float(split.energy_residual) <= ulps(4, split.t.real.dtype.type(1))
        ports = split(field)
        total = (
            np.abs(np.asarray(ports["transmit"].data)) ** 2
            + np.abs(np.asarray(ports["reflect"].data)) ** 2
        )
        np.testing.assert_allclose(
            total,
            np.abs(np.asarray(field.data)) ** 2,
            rtol=0,
            atol=ulps(16, np.max(np.abs(field.data)) ** 2),
        )
        # The lossless-symmetric convention puts the ports in quadrature.
        transmit = np.asarray(ports["transmit"].data)
        reflect = np.asarray(ports["reflect"].data)
        lit = transmit != 0
        ratio = reflect[lit] / transmit[lit]
        np.testing.assert_allclose(
            np.real(ratio), 0.0, rtol=0, atol=ulps(8, np.max(np.abs(ratio)))
        )

    @pytest.mark.parametrize("direction", [-1, 0, 1])
    def test_energy_gate_uses_original_amplitudes(self, direction):
        """Host amplitudes straddling the energy limit can narrow to one value.

        Args:
            direction: Select the lossless point or either side of the limit.
        """
        grid = PixelGrid.pupil(2)
        threshold = np.sqrt(same_tolerance(1.0, ulps=4))
        r = 0.0 if direction == 0 else threshold * (1 + direction * 2.0**-26)

        def build():
            return BeamSplitter(t=1.0, r=r, grid=grid, plane=PlaneKind.PUPIL).r

        for call in (build, jax.jit(build)):
            if direction > 0:
                with pytest.raises(ValueError, match="energy residual"):
                    call()
            else:
                actual = call()
                assert float(actual) == np.asarray(r, dtype=actual.dtype)

    def test_energy_gate_raises_by_default(self):
        _, grid = _pupil_field()
        with pytest.raises(ValueError, match="energy"):
            BeamSplitter(
                t=jnp.asarray(0.9),
                r=jnp.asarray(0.1),
                grid=grid,
                plane=PlaneKind.PUPIL,
            )

    def test_energy_gate_record_policy_builds_and_records(self):
        _, grid = _pupil_field()
        split = BeamSplitter(
            t=jnp.asarray(0.9),
            r=jnp.asarray(0.1),
            grid=grid,
            plane=PlaneKind.PUPIL,
            on_violation="record",
        )
        assert float(split.energy_residual) > 0.1

    def test_refuses_bare_nlam_transmission(self):
        _, grid = _pupil_field()
        with pytest.raises(ValueError, match="rank"):
            BeamSplitter(
                t=jnp.ones(3) / np.sqrt(2.0),
                r=jnp.ones(3) / np.sqrt(2.0),
                grid=grid,
                plane=PlaneKind.PUPIL,
            )

    @pytest.mark.parametrize("port", ["t", "r"])
    def test_refuses_an_amplitude_of_other_wavelengths(self, port):
        """Fails if one plane of either port serves two wavelengths."""
        field, grid = _pupil_field()
        two = Quadrature.build((Band(400.0, 600.0),), order=2)
        gains = {"t": 0.0, "r": 0.0, port: jnp.ones((1, *grid.shape))}
        split = BeamSplitter(**gains, grid=grid, plane=PlaneKind.PUPIL)
        for light in (field, broadcast_to_spectrum(field, two)):
            with pytest.raises(ValueError, match="matching nlam"):
                split(light)


class TestDichroic:
    def test_routes_color_and_conserves_per_wavelength(self):
        """Floating-point: interpolation, two roots, port products, two
        squared norms and their sum cost 20 roundings at incident intensity.
        """
        mono, grid = _pupil_field()
        # Step from transmit to reflect across the band.
        split = BeamSplitter.dichroic(
            wavelengths_nm=jnp.asarray([440.0, 560.0]),
            transmittance=jnp.asarray([1.0, 0.0]),
            grid=grid,
            plane=PlaneKind.PUPIL,
        )
        band = Band(430.0, 570.0)
        system, _, _ = _two_arm_system()
        system = eqx.tree_at(lambda s: s.split, system, split)
        channel, _ = system.as_channel_path("sci")
        np.testing.assert_array_equal(channel.spectral_breaks_nm(), [440, 560])
        spectrum = Quadrature.build((band,), system, order=1)
        field = broadcast_to_spectrum(mono, spectrum)
        np.testing.assert_array_equal(spectrum.nodes_nm[0], [435.0, 500.0, 565.0])
        ports = split(field)
        t_int = np.abs(np.asarray(ports["transmit"].data)) ** 2
        r_int = np.abs(np.asarray(ports["reflect"].data)) ** 2
        np.testing.assert_allclose(
            t_int + r_int,
            np.abs(np.asarray(field.data)) ** 2,
            rtol=0,
            atol=ulps(20, np.max(np.abs(field.data)) ** 2),
        )
        # The blue end mostly transmits; the red end mostly reflects.
        assert t_int[0].sum() > r_int[0].sum()
        assert r_int[-1].sum() > t_int[-1].sum()

    def test_requires_a_chromatic_field(self):
        mono, grid = _pupil_field()
        split = BeamSplitter.dichroic(
            wavelengths_nm=jnp.asarray([440.0, 560.0]),
            transmittance=jnp.asarray([1.0, 0.0]),
            grid=grid,
            plane=PlaneKind.PUPIL,
        )
        for table in ([100.0, 0.0], [jnp.nan, 0.0]):  # percent was cut to one
            with pytest.raises(ValueError, match="transmittance"):
                BeamSplitter.dichroic(
                    wavelengths_nm=[440.0, 560.0],
                    transmittance=table,
                    grid=grid,
                    plane=PlaneKind.PUPIL,
                )
        with pytest.raises(ValueError, match="spectrum"):
            split(mono)


class _Counting(eqx.Module):
    """A pupil optic that counts its applications (eager-mode test helper)."""

    inner: SampledOptic
    calls: list = eqx.field(static=True)

    @property
    def plane(self):
        return self.inner.plane

    def __call__(self, field):
        self.calls.append(1)
        return self.inner(field)


def _two_arm_system(npix=NPIX, counting=False):
    field, grid = _pupil_field(npix)
    focal = PixelGrid.focal(2 * npix, 0.5, TEST_FRAME)
    disk = _binary_mask(npix, radius=0.45)
    stop = SampledOptic(
        transmission=jnp.asarray(disk), grid=grid, plane=PlaneKind.PUPIL
    )
    calls = []
    op = _Counting(inner=stop, calls=calls) if counting else stop
    trunk = OpticalPath(stages=(Stage("stop", op),))
    split = BeamSplitter.energy(0.2, grid=grid, plane=PlaneKind.PUPIL)
    sci = OpticalPath(
        stages=(Stage("science", Fraunhofer(grid_in=grid, grid_out=focal)),)
    )
    wfs = OpticalPath(stages=())  # a bare pupil (re-imaging) detector arm
    system = OpticalSystem(
        trunk=trunk,
        split=split,
        branches=(Branch("sci", "transmit", sci), Branch("wfs", "reflect", wfs)),
    )
    return system, field, calls


class TestOpticalSystem:
    def test_propagates_every_branch(self):
        system, field, _ = _two_arm_system()
        outs, taps = system.propagate(field)
        assert set(outs) == {"sci", "wfs"}
        assert outs["sci"].plane is PlaneKind.FOCAL
        assert outs["wfs"].plane is PlaneKind.PUPIL
        assert taps == {}

    def test_trunk_runs_exactly_once(self):
        system, field, calls = _two_arm_system(counting=True)
        system.propagate(field)
        assert len(calls) == 1  # one trunk pass feeds both branches

    def test_matches_manual_composition(self):
        system, field, _ = _two_arm_system()
        outs, _ = system.propagate(field)
        trunk_out, _ = system.trunk.propagate(field)
        ports = system.split(trunk_out)
        sci_manual, _ = system.branches[0].path.propagate(ports["transmit"])
        np.testing.assert_array_equal(
            np.asarray(outs["sci"].data), np.asarray(sci_manual.data)
        )
        np.testing.assert_array_equal(
            np.asarray(outs["wfs"].data), np.asarray(ports["reflect"].data)
        )

    def test_namespaced_taps(self):
        system, field, _ = _two_arm_system()
        _, taps = system.propagate(field, taps=("trunk/stop", "sci/science"))
        assert set(taps) == {"trunk/stop", "sci/science"}
        assert taps["trunk/stop"].plane is PlaneKind.PUPIL
        assert taps["sci/science"].plane is PlaneKind.FOCAL

    def test_unknown_tap_raises(self):
        system, field, _ = _two_arm_system()
        with pytest.raises(ValueError, match="tap"):
            system.propagate(field, taps=("sci/nonexistent",))
        with pytest.raises(ValueError, match="tap"):
            system.propagate(field, taps=("nobranch/stop",))

    def test_chromatic_threads_through(self):
        system, mono, _ = _two_arm_system()
        spectrum = Quadrature.build(
            (Band(500.0 * (1 - 0.1 / 2), 500.0 * (1 + 0.1 / 2)),), order=3
        )
        field = broadcast_to_spectrum(mono, spectrum)
        outs, _ = system.propagate(field)
        assert outs["sci"].data.shape[0] == 3
        assert outs["wfs"].spectrum is spectrum

    def test_rejects_plane_discontinuity_at_construction(self):
        system, _, _ = _two_arm_system()
        focal = PixelGrid.focal(2 * NPIX, 0.5, TEST_FRAME)
        bad_first = SampledOptic(
            transmission=jnp.ones((2 * NPIX, 2 * NPIX)),
            grid=focal,
            plane=PlaneKind.FOCAL,
        )
        with pytest.raises(ValueError, match="plane"):
            OpticalSystem(
                trunk=system.trunk,
                split=system.split,
                branches=(
                    Branch(
                        "bad", "transmit", OpticalPath(stages=(Stage("m", bad_first),))
                    ),
                ),
            )

    def test_rejects_duplicate_branch_names(self):
        system, _, _ = _two_arm_system()
        with pytest.raises(ValueError, match="duplicate"):
            OpticalSystem(
                trunk=system.trunk,
                split=system.split,
                branches=(system.branches[0], system.branches[0]),
            )

    def test_rejects_unknown_port(self):
        system, _, _ = _two_arm_system()
        with pytest.raises(ValueError, match="port"):
            OpticalSystem(
                trunk=system.trunk,
                split=system.split,
                branches=(Branch("sci", "backdoor", system.branches[0].path),),
            )


class TestCommandsByName:
    """``branch`` and ``with_commands`` address a forked system by name."""

    def _system(self):
        grid = PixelGrid.pupil(NPIX)
        rng = np.random.default_rng(0)

        def screen():
            basis = ModeBasis(
                B=jnp.asarray(rng.standard_normal((2, NPIX, NPIX))), coeffs=jnp.zeros(2)
            )
            return PhaseScreen(basis, grid, wavelength_nm=500.0)

        split = BeamSplitter.energy(0.2, grid=grid, plane=PlaneKind.PUPIL)
        return OpticalSystem(
            trunk=OpticalPath(stages=(Stage("dm", screen()),)),
            split=split,
            branches=(
                Branch(
                    "sci", "transmit", OpticalPath(stages=(Stage("local", screen()),))
                ),
                Branch("wfs", "reflect", OpticalPath(stages=())),
            ),
        )

    def test_with_commands_writes_trunk_and_branch(self):
        """Truth source: ``with_command`` on each op. Bit-identical."""
        system = self._system()
        a, b = jnp.array([1.0, 2.0]), jnp.array([-3.0, 0.5])
        written = system.with_commands(trunk={"dm": a}, branches={"sci": {"local": b}})
        np.testing.assert_array_equal(np.asarray(written.trunk.stage("dm").command), a)
        np.testing.assert_array_equal(
            np.asarray(written.branch("sci").path.stage("local").command), b
        )
        assert system.with_commands() is system

    def test_trunk_columns_exclude_the_local_command(self):
        system = self._system()
        field, _ = _pupil_field()
        columns = command_response(system, field, "dm").materialize()
        assert columns["sci"].shape == (
            system.trunk.stage("dm").command.size,
            *field.data.shape,
        )

    def test_unknown_branch_raises_key_error(self):
        system = self._system()
        with pytest.raises(KeyError, match="no branch named"):
            system.branch("missing")
        with pytest.raises(KeyError, match="no branch named"):
            system.with_commands(branches={"missing": {"local": jnp.zeros(2)}})


class TestAsChannelPath:
    def test_flattened_channel_matches_container(self):
        system, field, _ = _two_arm_system()
        outs, _ = system.propagate(field)
        for name in ("sci", "wfs"):
            flat, _ = system.as_channel_path(name)
            out_flat, _ = flat.propagate(field)
            np.testing.assert_allclose(
                np.asarray(out_flat.data), np.asarray(outs[name].data), atol=1e-15
            )

    def test_flattened_chromatic_matches(self):
        system, mono, _ = _two_arm_system()
        field = broadcast_to_spectrum(
            mono,
            Quadrature.build(
                (Band(500.0 * (1 - 0.1 / 2), 500.0 * (1 + 0.1 / 2)),), order=3
            ),
        )
        outs, _ = system.propagate(field)
        flat, _ = system.as_channel_path("sci")
        out_flat, _ = flat.propagate(field)
        np.testing.assert_allclose(
            np.asarray(out_flat.data), np.asarray(outs["sci"].data), atol=1e-15
        )

    def test_index_map_locates_every_stage(self):
        system, _, _ = _two_arm_system()
        flat, index_map = system.as_channel_path("sci")
        assert index_map["stop"] == 0  # trunk stage first
        assert index_map["sci_port"] == 1  # the port shim
        assert index_map["science"] == 2  # branch stage after
        assert flat.stages[index_map["science"]].name == "science"

    def test_unknown_branch_raises(self):
        system, _, _ = _two_arm_system()
        with pytest.raises(ValueError, match="branch"):
            system.as_channel_path("nope")


class TestFoldIntegration:
    def test_cannot_be_a_stage_of_the_linear_fold(self):
        _, grid = _pupil_field()
        split = BeamSplitter.energy(0.5, grid=grid, plane=PlaneKind.PUPIL)
        with pytest.raises(ValueError, match="multi-output"):
            OpticalPath(stages=(Stage("split", split),))

    def test_validates_plane_and_grid(self):
        field, grid = _pupil_field()
        split = BeamSplitter.energy(0.5, grid=grid, plane=PlaneKind.PUPIL)
        bad_plane = Field(data=field.data, grid=grid, plane=PlaneKind.FOCAL)
        with pytest.raises(ValueError, match="plane"):
            split(bad_plane)


def _leaf_cases(cast):
    grid = PixelGrid.pupil(NPIX)
    flat = cast(np.ones((NPIX, NPIX)))
    return {
        "sampled_optic": (
            SampledOptic(flat, grid, PlaneKind.PUPIL),
            ["transmission"],
            "float",
        ),
        "sampled_optic_phasor": (
            SampledOptic(cast(np.ones((NPIX, NPIX)) * 1j), grid, PlaneKind.PUPIL),
            ["transmission"],
            "complex",
        ),
        "phase_screen": (SampledPhaseScreen(flat, grid), ["opd_nm"], "float"),
        "point_source": (
            PointSource(
                cast([0.1, -0.2]), flux=cast(2.0), spectral_weights=cast([1.0, 0.5])
            ),
            ["position_arcsec", "flux", "spectral_weights"],
            "float",
        ),
        "beam_splitter": (
            BeamSplitter(t=cast(1.0), r=cast(0.0), grid=grid, plane=PlaneKind.PUPIL),
            ["t", "r"],
            "float",
        ),
        "dichroic": (
            BeamSplitter(
                wavelengths_nm=cast([500.0, 600.0]),
                transmit_table=cast([0.5, 0.25]),
                grid=grid,
                plane=PlaneKind.PUPIL,
            ),
            ["wavelengths_nm", "transmit_table"],
            "float",
        ),
    }


def _narrow(value):
    """NumPy float32 or complex64, the input a float64 build must widen."""
    return np.asarray(value, np.complex64 if np.iscomplexobj(value) else np.float32)


def _wide(value):
    """NumPy float64 or complex128, the input a float32 build must narrow."""
    return np.asarray(value, complex if np.iscomplexobj(value) else float)


@pytest.mark.parametrize("case", list(_leaf_cases(_wide)))
def test_converted_fields_are_strong_leaves(case, precision):
    """NumPy arrays and scalars given at construction are stored as strongly
    typed arrays of the active dtype whatever their own width: float32 (a
    complex value complex64) under x32 from float64 input, float64 (complex128)
    under x64 from float32 input. Truth source: the leaf rule; dtypes are
    exact, so there is no tolerance."""
    x64 = precision == np.dtype("float64")
    module, names, kind = _leaf_cases(_narrow if x64 else _wide)[case]
    expected = {
        "float": jnp.float64 if x64 else jnp.float32,
        "complex": jnp.complex128 if x64 else jnp.complex64,
    }[kind]
    for name in names:
        leaf = getattr(module, name)
        assert isinstance(leaf, jax.Array), name
        assert leaf.dtype == expected, name
        assert not leaf.weak_type, name


def _piston_system(trunk_gain, port_gain, branch_gain, amplitude):
    """Transmit a uniform field and a one-radian piston through two stops."""
    grid = PixelGrid.pupil(2)
    plane = PlaneKind.PUPIL
    field = Field(jnp.full(grid.shape, amplitude, jnp.complex64), grid, plane)
    basis = ModeBasis(
        jnp.ones((1, *grid.shape), jnp.float32), jnp.zeros(1, jnp.float32)
    )

    def stop_path(name, gain):
        optic = SampledOptic(jnp.full(grid.shape, gain, jnp.float32), grid, plane)
        return OpticalPath((Stage(name, optic),))

    split = BeamSplitter(
        t=jnp.float32(port_gain),
        r=jnp.float32(np.sqrt(1 - port_gain**2)),
        grid=grid,
        plane=plane,
    )
    system = OpticalSystem(
        stop_path("first", trunk_gain),
        split,
        (Branch("sci", "transmit", stop_path("last", branch_gain)),),
    )
    return system, field, basis


class TestChannelResponse:
    def test_compensating_channel_gains_bound_piston(self):
        """The three transmissions give a net gain of one half for every pixel."""
        system, field, basis = _piston_system(2.0**-64, 2.0**-64, 2.0**127, 2.0**40)
        path, _ = system.as_channel_path("sci")
        record = path.linearize(field, basis, wavelength_nm=two_pi).response.remainder
        eps = jnp.array([0.1], jnp.float32)
        phase = float(eps[0])
        residual = 0.5 * abs(np.exp(1j * phase) - 1 - 1j * phase)
        assert not record.bounded or record.path_gain >= 0.5
        assert record.bound(eps) >= residual
        assert record.status(eps, tolerance=0) == OUT_OF_LINEAR_RANGE

    @pytest.mark.parametrize("owner", ["trunk", "branch", "splitter"])
    def test_traced_transmission_preserves_piston_tangent(self, owner):
        system, field, basis = _piston_system(1.0, 1.0, 1.0, 1.0)

        def slope(transmission):
            if owner == "splitter":
                varied = eqx.tree_at(
                    lambda s: (s.split.t, s.split.r),
                    system,
                    (transmission, jnp.sqrt(1 - transmission**2)),
                )
            else:

                def stop(s):
                    path = s.trunk if owner == "trunk" else s.branches[0].path
                    return path.stages[0].op.transmission

                varied = eqx.tree_at(
                    stop, system, jnp.full(field.grid.shape, transmission)
                )
            path, _ = varied.as_channel_path("sci")
            response = path.linearize(field, basis, wavelength_nm=two_pi).response
            return response.G[0, 0, 0, 0].imag, response.remainder is not None

        transmissions = jnp.array([0.25, 0.5], jnp.float32)
        tangents, recorded = jax.vmap(slope)(transmissions)
        np.testing.assert_array_equal(tangents, transmissions)
        assert not jnp.any(recorded)
        # At one radian per command unit, the piston tangent is i * transmission.
        for derivative in (jax.grad, jax.jacfwd):
            assert derivative(lambda t: slope(t)[0])(transmissions[0]) == 1

    @pytest.mark.parametrize("named", [False, True])
    def test_traced_calibration_arm_keeps_science_record(self, named):
        """A calibration phase cannot change the transmitted piston response.

        Args:
            named: Whether the piston is a named trunk screen.
        """
        grid = PixelGrid.pupil(2)
        plane = PlaneKind.PUPIL
        field = Field(jnp.ones(grid.shape), grid, plane)
        basis = ModeBasis(jnp.ones((1, *grid.shape)), jnp.zeros(1))
        screen = PhaseScreen(basis, grid, wavelength_nm=two_pi)
        empty = OpticalPath(())
        trunk = OpticalPath((Stage("piston", screen),)) if named else empty
        split = BeamSplitter.energy(0.5, grid=grid, plane=plane)
        args = {"perturbation_stage": "piston"} if named else {"basis": basis}
        step = jnp.array([0.1])

        def science_piston(coefficient):
            calibration = OpticalPath(
                (Stage("screen", screen.with_command(coefficient[None])),)
            )
            system = OpticalSystem(
                trunk,
                split,
                (
                    Branch("sci", "transmit", empty),
                    Branch("cal", "reflect", calibration),
                ),
            )
            sci, _ = system.as_channel_path("sci")
            cal, _ = system.as_channel_path("cal")
            science = sci.linearize(field, wavelength_nm=two_pi, **args).response
            calibration = cal.linearize(field, wavelength_nm=two_pi, **args).response
            record = science.remainder
            bound = (
                record.bound(step) if record is not None and record.bounded else jnp.inf
            )
            return science.G[0, 0, 0, 0], bound, calibration.remainder is None

        tangents, bounds, calibration_unverified = jax.vmap(science_piston)(
            jnp.array([0.25, 0.5])
        )
        amplitude = np.sqrt(0.5)
        np.testing.assert_allclose(
            tangents, 1j * amplitude, atol=ulps(4, tangents[0].imag), rtol=0
        )
        assert jnp.all(jnp.isfinite(bounds))
        expected_bound = 0.5 * amplitude * float(step[0]) ** 2
        np.testing.assert_allclose(
            bounds, expected_bound, atol=ulps(4, bounds[0]), rtol=0
        )
        assert jnp.all(calibration_unverified)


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
    kwargs = {"perturbation_stage": "screen"} if named else {"basis": opd_basis}
    centers = []
    for name, gain in (("a", np.sqrt(0.75)), ("b", 0.5)):
        path, _ = system.as_channel_path(name)
        response = path.linearize(mono_field, wavelength_nm=500.0, **kwargs).response
        record = response.remainder
        centers.append(record.center)
        power = jnp.sum(jnp.abs(response.e_nom[0]) ** 2) * grid.pixel_area
        np.testing.assert_allclose(power, gain**2 * mono_field.energy(), rtol=1e-6)
        assert record.bounded
        assert abs(record.path_gain - gain) <= ulps(2, record.path_gain)
        np.testing.assert_array_equal(record.wavelength_domain_nm, [500.0, 500.0])
    assert not np.array_equal(*centers)


@vv.case("linearization", "code-verification", basis="floating-point")
def test_nonlinear_branch_differentiates_at_nominal(mono_field, opd_basis):
    """Squaring doubles the fractional phase slope, up to its arithmetic roundoff."""

    class Square(eqx.Module):
        plane: ClassVar = PlaneKind.PUPIL

        def __call__(self, field):
            return eqx.tree_at(lambda f: f.data, field, field.data**2)

    empty = OpticalPath(())
    split = BeamSplitter.energy(0.25, plane=mono_field.plane, grid=mono_field.grid)
    path = OpticalPath((Stage("detector", Square()),))
    system = OpticalSystem(empty, split, (Branch("square", "reflect", path),))
    basis = opd_basis
    expected = -0.25 * mono_field.data**2 * (4j * np.pi / 500) * basis.B
    path, _ = system.as_channel_path("square")
    channel = path.linearize(mono_field, basis, wavelength_nm=500).response
    assert not channel.remainder.bounded
    assert not channel.remainder.exact
    np.testing.assert_allclose(
        channel.G[0], expected, atol=ulps(6, abs(expected).max()), rtol=0
    )


@pytest.mark.parametrize("interior", [False, True])
def test_trunk_response_matches_each_path(interior):
    """Differentiate the trunk command on both sides of a lossless split."""
    original, field, _ = _two_arm_system()
    grid = field.grid
    modes = np.random.default_rng(0).standard_normal((3, *grid.shape))
    basis = ModeBasis(jnp.asarray(modes), jnp.zeros(3))
    plane = PlaneKind.INTERMEDIATE if interior else PlaneKind.PUPIL
    screen = PhaseScreen(basis, grid, wavelength_nm=500.0, plane=plane)
    stages = (Stage("screen", screen),)
    if interior:
        diameter = 0.02
        distance = 0.05 * diameter**2 / (500.0 * nm2m)

        def hop(z, start, end):
            return Fresnel(
                grid=grid,
                distance_m=z,
                beam_diameter_m=diameter,
                wavelength_nm=500.0,
                plane_in=start,
                plane_out=end,
                on_undersampled="record",
            )

        stages = (
            Stage("hop", hop(distance, field.plane, plane)),
            *stages,
            Stage("back", hop(-distance, plane, field.plane)),
        )
    trunk = OpticalPath((*stages, *original.trunk.stages))
    system = OpticalSystem(trunk, original.split, original.branches)
    blocks = command_response(system, field, "screen").materialize(chunk_size=2)
    outputs, _ = system.propagate(field)
    assert set(blocks) == {"sci", "wfs"}
    for name, block in blocks.items():
        path, _ = system.as_channel_path(name)
        response = path.linearize(
            field, wavelength_nm=500.0, perturbation_stage="screen"
        ).response
        assert response.grid == outputs[name].grid
        np.testing.assert_allclose(response.e_nom[0], outputs[name].data, atol=1e-15)
        assert response.input_energy[0] == pytest.approx(float(field.energy()))

        def output(command, path=path):
            return path.with_commands({"screen": command}).propagate(field)[0].data

        truth = jnp.moveaxis(jax.jacfwd(output)(screen.command), -1, 0)
        assert block.shape[0] == basis.n_modes
        for columns in (block, response.G[0]):
            relative = jnp.linalg.norm(columns - truth) / jnp.linalg.norm(truth)
            assert relative < ulps(2 * NPIX + 3, truth.real.dtype.type(1))
        if interior:
            entrance = path.linearize(field, basis, wavelength_nm=500.0).response.G[0]
            assert jnp.linalg.norm(entrance - truth) > 1e-3 * jnp.linalg.norm(truth)


def test_trunk_response_uses_custom_propagation():
    """Squaring the output doubles the phase slope at unit transmission."""

    class SquaringSystem(OpticalSystem):
        def propagate(self, field, *, taps=()):
            outputs, saved = super().propagate(field, taps=taps)
            return {
                name: eqx.tree_at(lambda f: f.data, out, out.data**2)
                for name, out in outputs.items()
            }, saved

    grid = PixelGrid.pupil(2)
    field = Field(jnp.ones(grid.shape), grid, PlaneKind.PUPIL)
    basis = ModeBasis(jnp.ones((1, *grid.shape)), jnp.zeros(1))
    screen = PhaseScreen(basis, grid, wavelength_nm=two_pi)
    system = SquaringSystem(
        OpticalPath((Stage("command", screen),)),
        BeamSplitter.energy(0.0, plane=field.plane, grid=grid),
        (Branch("square", "transmit", OpticalPath(())),),
    )
    slope = command_response(system, field, "command").materialize()["square"]
    np.testing.assert_allclose(
        slope, 2j * basis.B, atol=ulps(6, slope.imag.max()), rtol=0
    )


def test_splitter_routes_pixels_on_a_rectangular_grid():
    """Each mask cell selects exactly one output at that same position."""
    grid = PixelGrid.regular((2, 3), 1.0, "pixel")
    mask = np.array([[0, 1, 1], [1, 1, 1]])
    split = BeamSplitter.from_mask(mask, grid=grid, plane=PlaneKind.PUPIL)
    ports = split(Field(jnp.ones(grid.shape), grid, PlaneKind.PUPIL))
    np.testing.assert_array_equal(ports["reflect"].data, 1 - mask)
    np.testing.assert_array_equal(ports["transmit"].data, mask)
