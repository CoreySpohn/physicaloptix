"""Tests for the shared-trunk multi-channel linearization."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import TEST_FRAME
from hwoutils.constants import two_pi
from hwoutils.testing import ulps
from optixstuff import OUT_OF_LINEAR_RANGE
from optixstuff.grids import PixelGrid
from optixstuff.spectral import Band, Quadrature

from physicaloptix.core import Field, PlaneKind
from physicaloptix.core.grid import grid_axis
from physicaloptix.elements import ModeBasis, PhaseScreen, SampledOptic
from physicaloptix.multichannel import linearize_shared, ncpa_differential_opd
from physicaloptix.path import OpticalPath, Stage
from physicaloptix.sources import broadcast_to_spectrum
from physicaloptix.system import BeamSplitter, Branch, OpticalSystem
from physicaloptix.transforms import Fraunhofer, Fresnel

NPIX, WL, DIAM_M = 16, 500.0, 0.02


def _grid_bits(npix=NPIX):
    grid = PixelGrid.pupil(npix)
    x = np.asarray(grid_axis(grid))
    xx, yy = np.meshgrid(x, x)
    disk = ((xx**2 + yy**2) <= 0.25).astype(float)
    return grid, xx, yy, disk


def _mode_basis(xx, yy, n=3, amp_nm=4.0):
    modes = [
        amp_nm * np.cos(2 * np.pi * (2 * xx)),
        amp_nm * np.sin(2 * np.pi * (2 * xx + yy)),
        amp_nm * np.cos(2 * np.pi * (3 * yy + 0.3)),
    ][:n]
    stack = jnp.asarray(np.stack(modes))
    return ModeBasis(B=stack, coeffs=jnp.zeros(n))


def _entrance_system(npix=NPIX):
    """Screen at the trunk entrance; split; sci (Fraunhofer) + wfs (bare)."""
    grid, xx, yy, disk = _grid_bits(npix)
    focal = PixelGrid.focal(2 * npix, 0.5, TEST_FRAME)
    basis = _mode_basis(xx, yy)
    trunk = OpticalPath(
        stages=(
            Stage("screen", PhaseScreen(basis, grid, wavelength_nm=WL)),
            Stage(
                "stop",
                SampledOptic(
                    transmission=jnp.asarray(disk), grid=grid, plane=PlaneKind.PUPIL
                ),
            ),
        )
    )
    split = BeamSplitter.energy(0.3, grid=grid, plane=PlaneKind.PUPIL)
    sci = OpticalPath(
        stages=(Stage("science", Fraunhofer(grid_in=grid, grid_out=focal)),)
    )
    wfs = OpticalPath(stages=())
    system = OpticalSystem(
        trunk=trunk,
        split=split,
        branches=(Branch("sci", "transmit", sci), Branch("wfs", "reflect", wfs)),
    )
    field = Field(
        data=jnp.asarray(disk).astype(complex), grid=grid, plane=PlaneKind.PUPIL
    )
    return system, field, basis


def _interior_system(npix=NPIX):
    """A Fresnel hop BEFORE the shared screen, so entrance injection is wrong."""
    grid, xx, yy, disk = _grid_bits(npix)
    focal = PixelGrid.focal(2 * npix, 0.5, TEST_FRAME)
    basis = _mode_basis(xx, yy)
    z = 0.05 * DIAM_M**2 / (WL * 1e-9)

    def fresnel(dist, pin, pout):
        return Fresnel(
            grid=grid,
            distance_m=dist,
            beam_diameter_m=DIAM_M,
            wavelength_nm=WL,
            plane_in=pin,
            plane_out=pout,
            on_undersampled="record",
        )

    trunk = OpticalPath(
        stages=(
            Stage(
                "stop",
                SampledOptic(
                    transmission=jnp.asarray(disk), grid=grid, plane=PlaneKind.PUPIL
                ),
            ),
            Stage("hop", fresnel(z, PlaneKind.PUPIL, PlaneKind.INTERMEDIATE)),
            Stage(
                "screen",
                PhaseScreen(
                    basis, grid, wavelength_nm=WL, plane=PlaneKind.INTERMEDIATE
                ),
            ),
            Stage("back", fresnel(-z, PlaneKind.INTERMEDIATE, PlaneKind.PUPIL)),
        )
    )
    split = BeamSplitter.energy(0.3, grid=grid, plane=PlaneKind.PUPIL)
    sci = OpticalPath(
        stages=(Stage("science", Fraunhofer(grid_in=grid, grid_out=focal)),)
    )
    wfs = OpticalPath(stages=())
    system = OpticalSystem(
        trunk=trunk,
        split=split,
        branches=(Branch("sci", "transmit", sci), Branch("wfs", "reflect", wfs)),
    )
    field = Field(
        data=jnp.asarray(disk).astype(complex), grid=grid, plane=PlaneKind.PUPIL
    )
    return system, field, basis


def _channel_jacobian(system, field, name, screen_stage):
    """Differentiate the same command on the corresponding single path."""
    flat, index_map = system.as_channel_path(name)
    stage = flat.stages[index_map[screen_stage]].name
    return flat.linearize(
        field, wavelength_nm=WL, method="jacfwd", perturbation_stage=stage
    ).response.G[0]


def _piston_system(trunk_gain, port_gain, branch_gain, amplitude):
    """Transmit a uniform field and a one-radian piston through two stops."""
    grid = PixelGrid.pupil(2)
    plane = PlaneKind.PUPIL
    field = Field(jnp.full(grid.shape, amplitude, jnp.complex64), grid, plane)
    basis = ModeBasis(
        jnp.ones((1, *grid.shape), jnp.float32), jnp.zeros(1, jnp.float32)
    )

    def stop_path(gain):
        optic = SampledOptic(jnp.full(grid.shape, gain, jnp.float32), grid, plane)
        return OpticalPath((Stage("stop", optic),))

    split = BeamSplitter(
        t=jnp.float32(port_gain),
        r=jnp.float32(np.sqrt(1 - port_gain**2)),
        grid=grid,
        plane=plane,
    )
    system = OpticalSystem(
        stop_path(trunk_gain),
        split,
        (Branch("sci", "transmit", stop_path(branch_gain)),),
    )
    return system, field, basis


class TestLinearizeShared:
    def test_compensating_channel_gains_bound_piston(self):
        """The three transmissions give a net gain of one half for every pixel."""
        system, field, basis = _piston_system(2.0**-64, 2.0**-64, 2.0**127, 2.0**40)
        channel = linearize_shared(system, field, wavelength_nm=two_pi, basis=basis)[
            "sci"
        ]
        record = channel.remainder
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
            channel = linearize_shared(
                varied, field, wavelength_nm=two_pi, basis=basis
            )["sci"]
            record = channel.remainder
            return channel.g_shared[0, 0, 0].imag, record is not None and record.bounded

        transmissions = jnp.array([0.25, 0.5], jnp.float32)
        tangents, bounded = jax.vmap(slope)(transmissions)
        np.testing.assert_array_equal(tangents, transmissions)
        assert not jnp.any(bounded)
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
        args = {"shared_stage": "piston"} if named else {"basis": basis}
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
            model = linearize_shared(system, field, wavelength_nm=two_pi, **args)
            science = model["sci"]
            record = science.remainder
            bound = (
                record.bound(step) if record is not None and record.bounded else jnp.inf
            )
            return science.g_shared[0, 0, 0], bound, model["cal"].remainder is None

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

    def test_entrance_screen_matches_jacfwd_per_channel(self):
        """Fails if a chunked trunk derivative differs from either channel path.

        Both paths apply a splitter and a phase derivative; the camera adds two
        pupil-width dot products. Bound the relative field norm at the Jacobian
        precision.
        """
        system, field, _basis = _entrance_system()
        mcl = linearize_shared(
            system, field, wavelength_nm=WL, shared_stage="screen", chunk_size=2
        )
        assert set(mcl.names) == {"sci", "wfs"}
        # the shared photometric primitive is recorded once for all channels
        assert mcl.input_energy == pytest.approx(float(field.energy()))
        for name in mcl.names:
            truth = _channel_jacobian(system, field, name, "screen")
            got = mcl[name].g_shared
            rel = float(jnp.linalg.norm(got - truth) / jnp.linalg.norm(truth))
            assert rel < ulps(2 * NPIX + 3, truth.real.dtype.type(1))

    def test_e_nom_matches_container_propagation(self):
        system, field, _basis = _entrance_system()
        mcl = linearize_shared(system, field, wavelength_nm=WL, shared_stage="screen")
        outs, _ = system.propagate(field)
        for name in mcl.names:
            assert mcl[name].grid == outs[name].grid
            np.testing.assert_allclose(
                np.asarray(mcl[name].e_nom),
                np.asarray(outs[name].data),
                atol=1e-15,
            )

    def test_interior_screen_matches_jacfwd_and_entrance_injection_is_wrong(self):
        system, field, basis = _interior_system()
        mcl = linearize_shared(system, field, wavelength_nm=WL, shared_stage="screen")
        truth = _channel_jacobian(system, field, "sci", "screen")
        got = mcl["sci"].g_shared
        rel = float(jnp.linalg.norm(got - truth) / jnp.linalg.norm(truth))
        assert rel < 1e-10
        # The naive entrance injection (mode applied at the entrance pupil)
        # is NOT the interior sensitivity: the pre-screen Fresnel hop does
        # not commute with the mode multiply.
        naive = linearize_shared(system, field, wavelength_nm=WL, basis=basis)[
            "sci"
        ].g_shared
        rel_naive = float(jnp.linalg.norm(naive - truth) / jnp.linalg.norm(truth))
        assert rel_naive > 1e-3

    def test_shared_and_local_columns_are_block_separated(self):
        """A branch-local screen never appears in the shared block."""
        system, field, _basis = _entrance_system()
        mcl = linearize_shared(system, field, wavelength_nm=WL, shared_stage="screen")
        assert mcl["sci"].g_shared.shape[0] == 3  # only the shared modes

    def test_refuses_chromatic_field(self):
        system, mono, _basis = _entrance_system()
        field = broadcast_to_spectrum(
            mono,
            Quadrature.build((Band(WL * (1 - 0.1 / 2), WL * (1 + 0.1 / 2)),), order=3),
        )
        with pytest.raises(ValueError, match="monochromatic"):
            linearize_shared(system, field, wavelength_nm=WL, shared_stage="screen")

    def test_requires_stage_or_basis(self):
        system, field, _basis = _entrance_system()
        with pytest.raises(ValueError, match="shared_stage"):
            linearize_shared(system, field, wavelength_nm=WL)


class TestNcpaDifferential:
    def test_differential_opd_between_branches(self):
        """Both branch OPDs contract three modes before subtraction. The largest
        coefficient times peak mode height bounds their scale at near-zero
        differences."""
        grid, xx, yy, _disk = _grid_bits()
        focal = PixelGrid.focal(2 * NPIX, 0.5, TEST_FRAME)
        basis = _mode_basis(xx, yy)
        ncpa_a = PhaseScreen(
            ModeBasis(B=basis.B, coeffs=jnp.asarray([1.0, 0.0, 0.5])),
            grid,
            wavelength_nm=WL,
        )
        ncpa_b = PhaseScreen(
            ModeBasis(B=basis.B, coeffs=jnp.asarray([0.0, 2.0, 0.0])),
            grid,
            wavelength_nm=WL,
        )
        trunk = OpticalPath(stages=())
        split = BeamSplitter.energy(0.5, grid=grid, plane=PlaneKind.PUPIL)
        arm_a = OpticalPath(
            stages=(
                Stage("ncpa", ncpa_a),
                Stage("science", Fraunhofer(grid_in=grid, grid_out=focal)),
            )
        )
        arm_b = OpticalPath(stages=(Stage("ncpa", ncpa_b),))
        system = OpticalSystem(
            trunk=trunk,
            split=split,
            branches=(Branch("a", "transmit", arm_a), Branch("b", "reflect", arm_b)),
        )
        diff = ncpa_differential_opd(system, "a", "b")
        expected = np.tensordot(
            np.asarray([1.0, 0.0, 0.5]), np.asarray(basis.B), axes=1
        ) - np.tensordot(np.asarray([0.0, 2.0, 0.0]), np.asarray(basis.B), axes=1)
        np.testing.assert_allclose(
            np.asarray(diff),
            expected,
            rtol=0,
            atol=float(ulps(2 * basis.n_modes + 1, abs(basis.B).max() * 2)),
        )

    def test_unknown_branch_name_raises_key_error(self):
        """An unknown branch name is refused with a ``KeyError`` naming it."""
        grid, _xx, _yy, _disk = _grid_bits()
        split = BeamSplitter.energy(0.5, grid=grid, plane=PlaneKind.PUPIL)
        system = OpticalSystem(
            trunk=OpticalPath(stages=()),
            split=split,
            branches=(
                Branch("a", "transmit", OpticalPath(stages=())),
                Branch("b", "reflect", OpticalPath(stages=())),
            ),
        )
        with pytest.raises(KeyError, match="no branch named 'c'"):
            ncpa_differential_opd(system, "a", "c")
