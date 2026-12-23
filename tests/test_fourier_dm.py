"""Tests for the band-limited Fourier deformable-mirror basis."""

import numpy as np
import pytest
from optixstuff.grids import PixelGrid

from physicaloptix.design import circular_outline
from physicaloptix.elements.modes import fourier_dm_basis
from physicaloptix.elements.stop_renderer import outline_coverage


def _fft_peak_radius(mode):
    """Radius (cycles per aperture) of the dominant Fourier bin of a mode."""
    npix = mode.shape[0]
    freqs = np.fft.fftfreq(npix, d=1.0 / npix)  # integer cycles per aperture
    power = np.abs(np.fft.fft2(np.asarray(mode)))
    iy, ix = np.unravel_index(np.argmax(power), power.shape)
    return np.hypot(freqs[iy], freqs[ix])


def _expected_pair_count(k_min, k_max, nyquist):
    """Half-plane integer frequencies inside the annulus [k_min, k_max]."""
    kcap = int(np.floor(min(k_max, nyquist)))
    count = 0
    for kx in range(0, kcap + 1):
        for ky in range(-kcap, kcap + 1):
            if kx == 0 and ky <= 0:
                continue
            if k_min <= np.hypot(kx, ky) <= min(k_max, nyquist):
                count += 1
    return count


class TestFourierDmBasis:
    def test_mode_count_is_two_per_half_plane_frequency(self):
        grid = PixelGrid.pupil(32)
        basis = fourier_dm_basis(grid, n_actuators=16, k_min=2.0, k_max=7.0)
        expected = 2 * _expected_pair_count(2.0, 7.0, 8.0)
        assert basis.B.shape == (expected, 32, 32)
        assert basis.coeffs.shape == (expected,)
        assert np.allclose(np.asarray(basis.coeffs), 0.0)

    def test_frequencies_are_band_limited_to_the_annulus(self):
        grid = PixelGrid.pupil(48)
        basis = fourier_dm_basis(grid, n_actuators=24, k_min=3.0, k_max=10.0)
        radii = np.array([_fft_peak_radius(m) for m in np.asarray(basis.B)])
        assert radii.min() >= 3.0 - 0.5
        assert radii.max() <= 10.0 + 0.5

    def test_k_max_is_clamped_to_the_actuator_nyquist(self):
        grid = PixelGrid.pupil(64)
        # n_actuators=16 -> Nyquist 8; ask for 100 and expect no mode past 8.
        basis = fourier_dm_basis(grid, n_actuators=16, k_min=1.0, k_max=100.0)
        radii = np.array([_fft_peak_radius(m) for m in np.asarray(basis.B)])
        assert radii.max() <= 8.0 + 0.5

    @pytest.mark.parametrize(("npix", "tolerance"), [(48, 8e-4), (96, 2e-4)])
    def test_a_coefficient_is_the_rms_over_the_full_disk(self, npix, tolerance):
        """Fails if the factor is the rms of the samples or that of a whole period.

        The samples count with the share of their cell inside of the disk. Measured
        worst error of the rms: 6.4e-4 and 1.2e-4 at 48 and 96 samples. A factor from
        the samples gives 2.3e-3 and 8.1e-4, and sqrt(2) in its place 3.5e-2.
        """
        grid = PixelGrid.pupil(npix)
        basis = fourier_dm_basis(
            grid, n_actuators=24, k_min=1.0, k_max=10.0, rms_nm=2.5
        )
        cover = outline_coverage(circular_outline(0.5), grid, 1.0)
        rms = np.sqrt(np.einsum("iyx,yx->i", np.asarray(basis.B) ** 2, cover))
        np.testing.assert_allclose(rms / np.sqrt(cover.sum()), 2.5, rtol=tolerance)

    def test_empty_band_raises(self):
        grid = PixelGrid.pupil(32)
        with pytest.raises(ValueError, match="no modes"):
            fourier_dm_basis(grid, n_actuators=16, k_min=20.0, k_max=30.0)
