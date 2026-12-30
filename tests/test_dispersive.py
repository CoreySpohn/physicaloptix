"""Tests for DispersiveScreen (chromatic per-element response)."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.testing import ulps
from optixstuff.grids import PixelGrid
from optixstuff.spectral import Band, Quadrature

from physicaloptix.core import Field, PlaneKind
from physicaloptix.elements import (
    DispersiveScreen,
    DispersiveTilt,
    ModeBasis,
    PhaseScreen,
    TabulatedPhaseScreen,
)

NPIX = 64
WL0 = 550.0


def _grid():
    return PixelGrid.pupil(NPIX)


def _basis(grid, m=3, seed=0):
    key = jax.random.PRNGKey(seed)
    b = jax.random.normal(key, (m, NPIX, NPIX))
    coeffs = 0.1 * jnp.arange(1.0, m + 1.0)
    return ModeBasis(B=b, coeffs=coeffs)


def _flat_field(grid, spectrum=None):
    shape = (
        (NPIX, NPIX) if spectrum is None else (spectrum.nodes_nm.shape[1], NPIX, NPIX)
    )
    return Field(
        data=jnp.ones(shape, dtype=complex),
        grid=grid,
        plane=PlaneKind.PUPIL,
        spectrum=spectrum,
    )


class TestOpdEquivalence:
    """D(lambda) = i 2 pi / lambda must reproduce PhaseScreen exactly."""

    def test_monochromatic(self):
        """The unit-amplitude phasor allows a multiply and sum per mode, wavelength
        scaling and the complex exponential."""
        grid = _grid()
        basis = _basis(grid)
        table = jnp.linspace(400.0, 700.0, 7)  # contains 550.0 as a node
        kernel = jnp.broadcast_to(1j * 2.0 * jnp.pi / table, (basis.n_modes, 7))
        screen = DispersiveScreen(basis, kernel, table, grid, wavelength_nm=WL0)
        reference = PhaseScreen(basis, grid, wavelength_nm=WL0)
        field = _flat_field(grid)
        np.testing.assert_allclose(
            screen(field).data,
            reference(field).data,
            rtol=0,
            atol=float(ulps(2 * basis.n_modes + 4, abs(field.data).max())),
        )

    def test_chromatic(self):
        """The unit-amplitude phasor allows a multiply and sum per mode, wavelength
        scaling and the complex exponential."""
        grid = _grid()
        basis = _basis(grid)
        spectrum = Quadrature.build(
            (Band(WL0 * (1 - 0.2 / 2), WL0 * (1 + 0.2 / 2)),), order=5
        )
        table = spectrum.nodes_nm[0]  # nodes AT the samples: interp exact
        kernel = jnp.broadcast_to(1j * 2.0 * jnp.pi / table, (basis.n_modes, 5))
        screen = DispersiveScreen(basis, kernel, table, grid, wavelength_nm=WL0)
        reference = PhaseScreen(basis, grid, wavelength_nm=WL0)
        field = _flat_field(grid, spectrum)
        np.testing.assert_allclose(
            screen(field).data,
            reference(field).data,
            rtol=0,
            atol=float(ulps(2 * basis.n_modes + 4, abs(field.data).max())),
        )


class TestDispersiveResponse:
    def test_flat_kernel_is_achromatic(self):
        """A wavelength-constant kernel applies the identical multiplier per slice."""
        grid = _grid()
        basis = _basis(grid)
        spectrum = Quadrature.build(
            (Band(WL0 * (1 - 0.2 / 2), WL0 * (1 + 0.2 / 2)),), order=5
        )
        kernel = jnp.full((basis.n_modes, 2), 0.1 + 0.2j)
        screen = DispersiveScreen(
            basis, kernel, jnp.array([400.0, 700.0]), grid, wavelength_nm=WL0
        )
        out = screen(_flat_field(grid, spectrum)).data
        for w in range(1, 5):
            np.testing.assert_allclose(out[w], out[0], rtol=0, atol=1e-12)

    def test_real_kernel_changes_amplitude_only(self):
        grid = _grid()
        basis = _basis(grid)
        kernel = jnp.full((basis.n_modes, 2), -0.05 + 0.0j)
        screen = DispersiveScreen(
            basis, kernel, jnp.array([400.0, 700.0]), grid, wavelength_nm=WL0
        )
        out = screen(_flat_field(grid)).data
        assert jnp.all(jnp.abs(jnp.imag(out)) < 1e-14)

    def test_per_mode_kernels_act_on_their_own_modes(self):
        """Mode-axis mutation guard: only the mode whose kernel is nonzero acts.

        Every other test uses mode-degenerate kernels, so a transposed or
        collapsed mode axis in kernel_at or the einsum would pass them all.
        """
        grid = _grid()
        basis = _basis(grid)
        table = jnp.array([400.0, 700.0])
        kernel = jnp.zeros((basis.n_modes, 2), dtype=complex).at[1].set(1.0j)
        screen = DispersiveScreen(basis, kernel, table, grid, wavelength_nm=WL0)
        out = screen(_flat_field(grid)).data
        expected = jnp.exp(1j * basis.coeffs[1] * basis.B[1])
        np.testing.assert_allclose(out, expected, rtol=0, atol=1e-12)

    def test_kernel_interpolates_linearly_between_table_points(self):
        """A kernel linear in lambda is interpolated exactly at ANY wavelength."""
        grid = _grid()
        basis = _basis(grid)
        table = jnp.array([400.0, 700.0])
        kernel = jnp.stack([(0.001 + 0.002j) * table] * basis.n_modes)
        screen = DispersiveScreen(basis, kernel, table, grid, wavelength_nm=WL0)
        np.testing.assert_array_equal(screen.spectral_breaks_nm(), table)
        query = jnp.array([475.0, 550.0])
        got = screen.kernel_at(query)
        expected = jnp.stack([(0.001 + 0.002j) * query] * basis.n_modes)
        np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12)
        field = _flat_field(grid)
        mapped = jax.vmap(lambda nm: screen.at_wavelength(nm)(field).data)(query)
        response = jnp.exp(jnp.einsum("m,mw,myx->wyx", basis.coeffs, expected, basis.B))
        np.testing.assert_allclose(mapped, response, rtol=0, atol=1e-12)

    def test_gradient_through_coefficients(self):
        grid = _grid()
        basis = _basis(grid)
        kernel = jnp.full((basis.n_modes, 2), 0.0 + 1.0j)
        screen = DispersiveScreen(
            basis, kernel, jnp.array([400.0, 700.0]), grid, wavelength_nm=WL0
        )
        field = _flat_field(grid)

        def loss(coeffs):
            s = screen.with_command(coeffs)
            return jnp.sum(jnp.abs(s(field).data) ** 2)

        g = jax.grad(loss)(basis.coeffs)
        assert jnp.all(jnp.isfinite(g))


class TestValidation:
    def test_rejects_non_monotonic_table(self):
        grid = _grid()
        basis = _basis(grid)
        kernel = jnp.zeros((basis.n_modes, 2), dtype=complex)
        with pytest.raises(ValueError, match="increasing"):
            DispersiveScreen(
                basis, kernel, jnp.array([700.0, 400.0]), grid, wavelength_nm=WL0
            )

    def test_rejects_kernel_mode_mismatch(self):
        grid = _grid()
        basis = _basis(grid)
        kernel = jnp.zeros((basis.n_modes + 1, 2), dtype=complex)
        with pytest.raises(ValueError, match="kernel"):
            DispersiveScreen(
                basis, kernel, jnp.array([400.0, 700.0]), grid, wavelength_nm=WL0
            )


def test_path_between_measured_wavelengths():
    """Fails if phase and not path is interpolated, or a table is extended.

    Two maps of 90 and 30 nm at 3000 and 3600 nm give 70 nm at 3200 nm.
    """
    pupil = PixelGrid.pupil(4)
    maps = np.stack([np.full((4, 4), 90.0), np.full((4, 4), 30.0)])
    screen = TabulatedPhaseScreen(maps, (3000.0, 3600.0), pupil)
    expected = np.exp(2j * np.pi * 70.0 / 3200.0)

    @eqx.filter_jit
    def bound(screen, nm):
        return screen.at_wavelength(nm).transmission

    got = bound(screen, jnp.asarray(3200.0))
    np.testing.assert_allclose(got, expected, rtol=0, atol=float(ulps(16, 1.0)))
    np.testing.assert_array_equal(screen.spectral_breaks_nm(), [3000.0, 3600.0])
    with pytest.raises(eqx.EquinoxRuntimeError, match="knot range"):
        bound(screen, jnp.asarray(3601.0)).block_until_ready()
    with pytest.raises(ValueError, match="increase"):
        TabulatedPhaseScreen(maps, (3600.0, 3000.0), pupil)
    with pytest.raises(ValueError, match="one per"):
        TabulatedPhaseScreen(maps, (3000.0,), pupil)
    with pytest.raises(ValueError, match="two or more"):
        TabulatedPhaseScreen(maps[:1], (3000.0,), pupil)
    with pytest.raises(ValueError, match="positive"):
        TabulatedPhaseScreen(maps, (-100.0, 3500.0), pupil)


def test_tilt_refuses_what_gives_no_angle():
    """Fails if one row stands for two axes, or a pupil in meters for diameters."""
    known = dict(reference_nm=500.0, diameter_m=6.0, grid=PixelGrid.pupil(4))
    with pytest.raises(ValueError, match="row"):
        DispersiveTilt([1.0, 2.0], **known)
    with pytest.raises(ValueError, match="reference_nm"):
        DispersiveTilt([[1.0, 2.0]], **known | {"reference_nm": 0.0})
    with pytest.raises(ValueError, match="diameter_m"):
        DispersiveTilt([[1.0, 2.0]], **known | {"diameter_m": np.inf})
    with pytest.raises(ValueError, match="pupil diameters"):
        grid = PixelGrid.regular((4, 4), 1.5, "arcsec")
        DispersiveTilt([[1.0, 2.0]], **known | {"grid": grid})
