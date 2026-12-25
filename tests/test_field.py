"""Tests for Field and PlaneKind (physicaloptix.core.field)."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import TEST_FRAME
from hwoutils.testing import ulps
from optixstuff.grids import GridArray, Image, Measure, PixelGrid
from optixstuff.spectral import Band, Quadrature

from physicaloptix._sky import entrance_energy
from physicaloptix.core import Field, PlaneKind
from physicaloptix.core.grid import grid_axis
from physicaloptix.elements import CoordinateInversion


def disk_field(npix=64):
    grid = PixelGrid.pupil(npix)
    x = np.asarray(grid_axis(grid))
    xx, yy = np.meshgrid(x, x)
    data = ((xx**2 + yy**2) <= 0.25).astype(np.complex128)
    return Field(data=jnp.asarray(data), grid=grid, plane=PlaneKind.PUPIL)


class TestFieldConstruction:
    def test_mono_field_is_2d(self):
        field = disk_field()
        assert field.data.shape == (64, 64)
        assert field.spectrum is None
        assert field.plane is PlaneKind.PUPIL

    def test_mono_field_rejects_3d_data(self):
        grid = PixelGrid.pupil(8)
        with pytest.raises(ValueError, match="spectrum"):
            Field(
                data=jnp.zeros((2, 8, 8), dtype=complex),
                grid=grid,
                plane=PlaneKind.PUPIL,
            )

    def test_chromatic_field_requires_matching_leading_axis(self):
        grid = PixelGrid.pupil(8)
        spectrum = Quadrature((Band(500.0, 600.0),), [[500.0, 600.0]], [[50.0, 50.0]])
        field = Field(
            data=jnp.zeros((2, 8, 8), dtype=complex),
            grid=grid,
            plane=PlaneKind.PUPIL,
            spectrum=spectrum,
        )
        assert field.data.shape == (2, 8, 8)
        with pytest.raises(ValueError, match="one-band"):
            Field(
                field.data,
                grid,
                PlaneKind.PUPIL,
                Quadrature.build((Band(500, 550), Band(550, 600)), order=2),
            )
        with pytest.raises(ValueError, match="wavelength"):
            Field(
                data=jnp.zeros((3, 8, 8), dtype=complex),
                grid=grid,
                plane=PlaneKind.PUPIL,
                spectrum=spectrum,
            )

    def test_data_shape_must_match_grid(self):
        with pytest.raises(ValueError, match="grid"):
            Field(
                data=jnp.zeros((8, 16), dtype=complex),
                grid=PixelGrid.pupil(8),
                plane=PlaneKind.PUPIL,
            )


class TestFieldPytree:
    def test_mono_field_has_one_leaf(self):
        """data is the only dynamic leaf: grid/plane are structure."""
        field = disk_field()
        leaves = jax.tree.leaves(field)
        assert len(leaves) == 1
        assert leaves[0] is field.data

    def test_partition_combine_round_trip(self):
        field = disk_field()
        params, static = eqx.partition(field, eqx.is_array)
        rebuilt = eqx.combine(params, static)
        assert rebuilt.plane is field.plane
        assert rebuilt.grid == field.grid
        np.testing.assert_array_equal(np.asarray(rebuilt.data), np.asarray(field.data))

    def test_filter_jit_round_trip(self):
        field = disk_field()

        @eqx.filter_jit
        def double(f):
            return eqx.tree_at(lambda t: t.data, f, f.data * 2.0)

        out = double(field)
        np.testing.assert_array_equal(
            np.asarray(out.data), 2.0 * np.asarray(field.data)
        )


class TestFieldPhysics:
    def test_energy_is_weighted_power(self):
        field = disk_field(npix=64)
        n_in = int(np.sum(np.abs(np.asarray(field.data)) > 0))
        expected = n_in * field.grid.pixel_area
        np.testing.assert_allclose(float(field.energy()), expected, rtol=1e-12)

    @pytest.mark.parametrize(("size", "exponent"), [(8, -66), (1, 63)])
    def test_energy_gradient_at_extreme_amplitude(self, size, exponent):
        grid = PixelGrid.focal(size, 1.0, TEST_FRAME)
        samples = jnp.full(grid.shape, 2.0**exponent, jnp.float32)

        def energy(data):
            return Field(data, grid, PlaneKind.FOCAL).energy()

        np.testing.assert_array_equal(
            jax.jit(jax.grad(energy))(samples), 2 * samples * grid.pixel_area
        )
        np.testing.assert_array_equal(
            energy(samples), jnp.sum(samples**2) * grid.pixel_area
        )

    def test_energy_on_wavelength_scaled_grid(self):
        grid = PixelGrid.focal(2, 1.0, TEST_FRAME)
        samples = jnp.ones(grid.shape)
        wavelengths = jnp.array([500.0, 501.0])
        reference = jnp.asarray(4 * grid.to_arcsec(500.0).pixel_area, samples.dtype)

        def energy(wavelength):
            return Field(samples, grid.to_arcsec(wavelength), PlaneKind.FOCAL).energy()

        # Angular pixel area is quadratic in wavelength.
        derivative = 2 * reference / 500
        expected = reference * (wavelengths / 500) ** 2
        np.testing.assert_allclose(
            jax.jit(energy)(500.0), reference, rtol=0, atol=ulps(4, reference)
        )
        for differentiate in (jax.grad, jax.jacfwd):
            np.testing.assert_allclose(
                differentiate(energy)(500.0),
                derivative,
                rtol=0,
                atol=ulps(4, derivative),
            )
        np.testing.assert_allclose(
            jax.vmap(energy)(wavelengths),
            expected,
            rtol=0,
            atol=ulps(4, expected.max()),
        )

    def test_intensity_mono(self):
        field = disk_field()
        image = field.intensity()
        assert isinstance(field, GridArray) and isinstance(image, Image)
        assert image.measure == Measure.density("grid")
        assert image.reconstruction == "linear"
        intensity = np.asarray(image.data)
        assert intensity.shape == (64, 64)
        np.testing.assert_allclose(
            intensity, np.abs(np.asarray(field.data)) ** 2, rtol=1e-14
        )

    def test_intensity_chromatic_is_weighted_sum(self):
        # The full-field integral must include every skew, displaced pupil cell.
        grid = PixelGrid((5, 8), 13.25, -4.1, ((0.25, 0.1), (-0.5, 0.125)), "meter")
        spectrum = Quadrature((Band(500.0, 600.0),), [[500.0, 600.0]], [[25.0, 75.0]])
        data = jnp.stack(
            [
                jnp.ones(grid.shape, dtype=complex),
                2.0 * jnp.ones(grid.shape, dtype=complex),
            ]
        )
        field = Field(data=data, grid=grid, plane=PlaneKind.FOCAL, spectrum=spectrum)
        image = field.intensity((0.2, 0.3))
        assert isinstance(field, GridArray) and isinstance(image, Image)
        assert image.measure == Measure.density("grid")
        assert image.reconstruction == "band_limited"
        assert image.cutoff_cycles_per_sample == (0.2, 0.3)
        assert field.intensity().reconstruction == "linear"
        intensity = np.asarray(image.data)
        mean_power = 0.25 * 1.0 + 0.75 * 4.0
        np.testing.assert_allclose(intensity, mean_power, rtol=1e-14)
        expected_area = 5 * 8 * (0.25 * 0.125 + 0.1 * 0.5)
        np.testing.assert_allclose(
            entrance_energy(field), mean_power * expected_area, rtol=1e-14
        )

        # Test-only copy of the former band-mean scaling. Independent
        # plane references should instead remove both amplitude factors.
        old = data / jnp.sqrt(mean_power * expected_area)
        common = field.normalized(entrance_energy(field))
        np.testing.assert_allclose(
            common.data, old, rtol=0, atol=ulps(3, abs(old).max())
        )
        by_node = field.normalized(field.energy())
        np.testing.assert_allclose(
            by_node.energy(), 1, rtol=0, atol=ulps(8, data.real[0, 0, 0])
        )
        with pytest.raises(ValueError, match="reference_energy"):
            field.normalized(jnp.ones((2, 1)))


class TestCoordinateInversion:
    """The one lossless axis reflection of a centred field."""

    @pytest.mark.parametrize(("axis", "flipped"), [("y", 0), ("x", 1)])
    def test_reverses_exactly_along_the_axis(self, axis, flipped):
        grid = PixelGrid.pupil(6)
        data = jnp.asarray(np.arange(36.0).reshape(6, 6) + 1j)
        field = Field(data=data, grid=grid, plane=PlaneKind.PUPIL)
        out = CoordinateInversion(grid=grid, axis=axis)(field)
        np.testing.assert_array_equal(
            np.asarray(out.data), np.flip(np.asarray(data), axis=flipped)
        )
        assert out.grid == grid and out.plane is PlaneKind.PUPIL

    def test_is_an_involution(self):
        grid = PixelGrid.pupil(4)
        data = jnp.asarray(np.arange(16.0).reshape(4, 4) + 0j)
        field = Field(data=data, grid=grid, plane=PlaneKind.PUPIL)
        element = CoordinateInversion(grid=grid)
        np.testing.assert_array_equal(
            np.asarray(element(element(field)).data), np.asarray(data)
        )

    def test_refuses_an_unknown_axis_and_a_wrong_plane(self):
        grid = PixelGrid.pupil(4)
        with pytest.raises(ValueError):
            CoordinateInversion(grid=grid, axis="z")
        wrong = Field(data=jnp.ones((4, 4), complex), grid=grid, plane=PlaneKind.FOCAL)
        with pytest.raises(ValueError):
            CoordinateInversion(grid=grid)(wrong)
