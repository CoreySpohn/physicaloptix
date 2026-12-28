"""Tests for mirror-train construction (physicaloptix.trains)."""

import jax.numpy as jnp
import numpy as np
import pytest
from conftest import TEST_FRAME
from hwoutils.testing import ulps
from optixstuff.grids import PixelGrid
from optixstuff.spectral import Band, Quadrature

from physicaloptix import (
    Field,
    ModeBasis,
    PlaneKind,
    broadcast_to_spectrum,
)
from physicaloptix.core.grid import grid_axis
from physicaloptix.trains import (
    REFLECTION_OPD_FACTOR,
    MirrorSpec,
    build_mirror_train,
    load_train_yaml,
    synthesize_psd_surface,
)


class TestSynthesizePsdSurface:
    def test_rms_zero_mean_and_shape(self):
        """Exact-algebra mean/RMS targets, within 1e-12 float64 rescaling error."""
        grid = PixelGrid.pupil(128)
        surf = synthesize_psd_surface(3, grid, rms_nm=1.0)
        assert surf.shape == (128, 128)
        assert abs(float(surf.mean())) < 1e-12
        assert float(surf.std()) == pytest.approx(1.0, rel=1e-12)

    def test_deterministic_and_seed_dependent(self):
        grid = PixelGrid.pupil(64)
        a = synthesize_psd_surface(7, grid, rms_nm=0.5)
        b = synthesize_psd_surface(7, grid, rms_nm=0.5)
        c = synthesize_psd_surface(8, grid, rms_nm=0.5)
        np.testing.assert_array_equal(a, b)
        assert not np.array_equal(a, c)

    def test_band_limited(self, precision):
        """The inverse 2-D FFT traverses two log2(N) butterfly chains before host
        recentering and normalization. By Parseval, fractional leakage power is
        bounded by squared relative amplitude roundoff at synthesis precision.

        Args:
            precision: Floating dtype used for the JAX calculation.
        """
        grid = PixelGrid.pupil(128)
        surf = synthesize_psd_surface(1, grid, rms_nm=1.0, k_min=4.0, k_max=20.0)
        k = np.fft.fftfreq(grid.shape[0], d=grid.step)
        kk = np.hypot(*np.meshgrid(k, k))
        power = np.abs(np.fft.fft2(surf)) ** 2
        out_of_band = power[(kk > 0) & ((kk < 4.0) | (kk > 20.0))].sum()
        assert (
            out_of_band
            < float(ulps(2 * int(np.log2(grid.shape[0])) + 2, precision.type(1))) ** 2
            * power.sum()
        )

    def test_power_law_slope(self):
        grid = PixelGrid.pupil(128)
        surf = synthesize_psd_surface(
            2, grid, rms_nm=1.0, k_min=2.0, k_max=30.0, slope=-2.5
        )
        k = np.fft.fftfreq(grid.shape[0], d=grid.step)
        kk = np.hypot(*np.meshgrid(k, k))
        power = np.abs(np.fft.fft2(surf)) ** 2
        lo = power[(kk >= 2.0) & (kk < 6.0)].mean()
        hi = power[(kk >= 15.0) & (kk < 30.0)].mean()
        measured_slope = np.log(hi / lo) / np.log(20.0 / 3.6)
        assert measured_slope == pytest.approx(-2.5, abs=0.6)

    def test_rejects_nonpositive_k_min(self):
        grid = PixelGrid.pupil(64)
        with pytest.raises(ValueError, match="k_min must be positive"):
            synthesize_psd_surface(1, grid, rms_nm=1.0, k_min=0.0)

    def test_rejects_empty_band(self):
        grid = PixelGrid.pupil(16)
        with pytest.raises(ValueError, match="no grid frequencies fall in"):
            synthesize_psd_surface(1, grid, rms_nm=1.0, k_min=50.0, k_max=51.0)


def _aperture_field(grid, spectrum=None):
    coords = grid_axis(grid)
    xx, yy = np.meshgrid(coords, coords)
    aperture = (np.hypot(xx, yy) <= 0.5).astype(complex)
    field = Field(data=jnp.asarray(aperture), grid=grid, plane=PlaneKind.PUPIL)
    if spectrum is None:
        return field
    return broadcast_to_spectrum(field, spectrum)


def _specs(grid):
    return (
        MirrorSpec(
            name="m_pupil",
            alpha=0.0,
            surface_nm=synthesize_psd_surface(10, grid, rms_nm=1.0, k_max=45),
        ),
        MirrorSpec(
            name="m_near",
            alpha=6.9e-5,
            surface_nm=synthesize_psd_surface(11, grid, rms_nm=1.0, k_max=45),
        ),
        MirrorSpec(
            name="m_far",
            alpha=9.4e-4,
            surface_nm=synthesize_psd_surface(12, grid, rms_nm=1.0, k_max=45),
        ),
    )


class TestBuildMirrorTrain:
    def test_stage_layout_and_planes(self):
        grid = PixelGrid.pupil(128)
        path = build_mirror_train(
            _specs(grid), grid, wavelength_nm=500.0, beam_diameter_m=0.085
        )
        names = [s.name for s in path.stages]
        assert names == [
            "m_pupil_figure",
            "hop_to_m_near",
            "m_near_figure",
            "hop_to_m_far",
            "m_far_figure",
            "hop_to_exit_pupil",
        ]
        assert path.stages[0].op.plane == PlaneKind.PUPIL
        assert path.stages[2].op.plane == PlaneKind.INTERMEDIATE
        assert path.stages[-1].op.plane_out == PlaneKind.PUPIL

    @pytest.mark.parametrize(
        "wrong", [dict(alpha=np.nan), dict(surface_nm=np.full((16, 16), np.nan))]
    )
    def test_a_mirror_that_is_nowhere_is_refused(self, wrong):
        """Fails if a NaN stands for a mirror in the pupil, or fills every field."""
        spec = MirrorSpec(**{"name": "m", "alpha": 0.0, **wrong})
        with pytest.raises(ValueError, match="of mirror m"):
            build_mirror_train(
                (spec,), PixelGrid.pupil(16), wavelength_nm=500.0, beam_diameter_m=0.085
            )

    def test_zero_error_train_is_identity(self):
        """The 3 Fresnel hops each use an FFT, a phase multiply and an inverse FFT, with
        four log2(N) butterfly stages per hop. Bound absolute error at incident peak
        amplitude."""
        grid = PixelGrid.pupil(128)
        specs = tuple(
            MirrorSpec(
                name=s.name,
                alpha=s.alpha,
                surface_nm=np.zeros((grid.shape[0], grid.shape[0])),
            )
            for s in _specs(grid)
        )
        path = build_mirror_train(
            specs, grid, wavelength_nm=500.0, beam_diameter_m=0.085
        )
        field = _aperture_field(grid)
        out, _ = path.propagate(field)
        np.testing.assert_allclose(
            np.asarray(out.data),
            np.asarray(field.data),
            rtol=0,
            atol=float(
                ulps(3 * (4 * int(np.log2(grid.shape[0])) + 1), abs(field.data).max())
            ),
        )

    def test_pupil_mirror_matches_direct_phasor(self):
        grid = PixelGrid.pupil(128)
        surface = synthesize_psd_surface(4, grid, rms_nm=1.0, k_max=45)
        spec = (MirrorSpec(name="m", alpha=0.0, surface_nm=surface),)
        path = build_mirror_train(
            spec, grid, wavelength_nm=500.0, beam_diameter_m=0.085
        )
        field = _aperture_field(grid)
        out, _ = path.propagate(field)
        expected = np.asarray(field.data) * np.exp(
            1j * 2 * np.pi * REFLECTION_OPD_FACTOR * surface / 500.0
        )
        np.testing.assert_allclose(np.asarray(out.data), expected, atol=1e-12)

    def test_drift_stage_present_with_zero_coeffs_is_inert(self):
        """The 2 Fresnel hops each use an FFT, a phase multiply and an inverse FFT, with
        four log2(N) butterfly stages per hop. Bound absolute error at incident peak
        amplitude."""
        grid = PixelGrid.pupil(128)
        drift = ModeBasis(
            B=jnp.stack(
                [
                    synthesize_psd_surface(20, grid, rms_nm=1.0, k_max=45),
                    synthesize_psd_surface(21, grid, rms_nm=1.0, k_max=45),
                ]
            ),
            coeffs=jnp.zeros(2),
        )
        spec = (MirrorSpec(name="m", alpha=6.9e-5, drift_basis=drift),)
        path = build_mirror_train(
            spec, grid, wavelength_nm=500.0, beam_diameter_m=0.085
        )
        assert [s.name for s in path.stages] == [
            "hop_to_m",
            "m_drift",
            "hop_to_exit_pupil",
        ]
        field = _aperture_field(grid)
        out, _ = path.propagate(field)
        np.testing.assert_allclose(
            np.asarray(out.data),
            np.asarray(field.data),
            rtol=0,
            atol=float(
                ulps(2 * (4 * int(np.log2(grid.shape[0])) + 1), abs(field.data).max())
            ),
        )

    def test_chromatic_field_propagates(self):
        grid = PixelGrid.pupil(128)
        spectrum = Quadrature.build(
            (Band(500.0 * (1 - 0.2 / 2), 500.0 * (1 + 0.2 / 2)),), order=3
        )
        path = build_mirror_train(
            _specs(grid), grid, wavelength_nm=500.0, beam_diameter_m=0.085
        )
        out, _ = path.propagate(_aperture_field(grid, spectrum))
        assert np.asarray(out.data).shape == (3, 128, 128)


class TestSpeckleProcessWiring:
    def test_chromatic_train_feeds_speckle_process(self):

        from physicaloptix import Fraunhofer
        from physicaloptix.linearize import linearize_stages
        from physicaloptix.path import OpticalPath, Stage

        grid = PixelGrid.pupil(96)
        coords = grid_axis(grid)
        xx, yy = np.meshgrid(coords, coords)
        aperture = (np.hypot(xx, yy) <= 0.5).astype(complex)
        drift = ModeBasis(
            B=jnp.stack(
                [
                    synthesize_psd_surface(50 + k, grid, rms_nm=0.05, k_max=30)
                    for k in range(3)
                ]
            ),
            coeffs=jnp.zeros(3),
        )
        specs = (
            MirrorSpec(name="a", alpha=0.0, drift_basis=drift),
            MirrorSpec(name="b", alpha=9.4e-4, drift_basis=drift),
        )
        train = build_mirror_train(
            specs, grid, wavelength_nm=500.0, beam_diameter_m=0.085
        )
        focal = PixelGrid.focal(64, 0.3, TEST_FRAME)
        science = Stage("science", Fraunhofer(grid_in=grid, grid_out=focal))
        path = OpticalPath(stages=(*train.stages, science))
        spectrum = Quadrature.build(
            (Band(500.0 * (1 - 0.2 / 2), 500.0 * (1 + 0.2 / 2)),), order=3
        )
        field = broadcast_to_spectrum(
            Field(data=jnp.asarray(aperture), grid=grid, plane=PlaneKind.PUPIL),
            spectrum,
        )
        wavelengths = np.asarray(spectrum.nodes_nm[0])
        lin, slices = linearize_stages(
            path, field, ("a_drift", "b_drift"), wavelengths_nm=wavelengths
        )
        assert np.asarray(lin.response.G).shape == (3, 6, 64, 64)
        assert slices == {"a_drift": slice(0, 3), "b_drift": slice(3, 6)}
        process = lin.to_speckle_process(
            per_mode_rms=0.05 * jnp.ones(6), knee_hz=1e-3, slope=-2.0
        )
        assert process.response.grid == focal
        np.testing.assert_array_equal(process.response.G, lin.response.G)
        # Two stages without names give twelve modes with six names, so they say whose.
        assert lin.response.names[2:4] == ("a_drift mode 2", "b_drift mode 0")


class TestLoadTrainYaml:
    def test_bundled_eac1_config(self):
        config = load_train_yaml()
        assert config["reference_wavelength_nm"] == 500.0
        assert config["beam_diameter_m"] == 0.085
        by_name = {m["name"]: m for m in config["mirrors"]}
        assert by_name["dm2"]["alpha"] == pytest.approx(6.9e-5, rel=0.05)
        assert by_name["dm2"]["provenance"] == "exact"
        assert by_name["oap_far"]["provenance"] == "assumption"
        assert by_name["dm1"]["alpha"] == 0.0


@pytest.mark.float64_only(reason="live wavefront commands")
def test_named_surface_response_reaches_live_optics():
    """One eighth wave in mirror height produces a quarter wave of delay."""
    from optixstuff.light import Wavefront

    from physicaloptix import LiveOptics

    grid = PixelGrid.pupil(6)
    field = Field(jnp.ones(grid.shape), grid, PlaneKind.PUPIL)
    basis = ModeBasis(jnp.ones((1, *grid.shape)), jnp.zeros(1), names=("bend",))
    path = build_mirror_train(
        [MirrorSpec("M", 0, drift_basis=basis)],
        grid,
        wavelength_nm=500.0,
        beam_diameter_m=1.0,
    )
    live = LiveOptics(field, path, Band(500.0, 500.0), 1.0)
    detector = PixelGrid.regular((1, 1), 0.001, "arcsec")

    def at(height):
        wave = Wavefront(("bend",), [height])
        return live.focal_field(jnp.zeros(2), None, 500.0, detector, wave).data

    np.testing.assert_allclose(at(62.5) / at(0.0), 1j, atol=1e-12)
