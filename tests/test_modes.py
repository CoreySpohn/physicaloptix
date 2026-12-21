"""Tests for the mode-basis constructors (Zernike, segment piston/tip/tilt)."""

import math
import typing

import jax.numpy as jnp
import numpy as np
import pytest
from conftest import TEST_FRAME
from hwoutils.testing import ulps
from optixstuff.grids import PixelGrid

from physicaloptix.apertures import eac1_pupil
from physicaloptix.core import Field, PlaneKind
from physicaloptix.core.grid import grid_axis
from physicaloptix.elements import ModeBasis
from physicaloptix.elements.modes import noll_zernike, segment_ptt_basis, zernike_basis
from physicaloptix.linearize import linearity_residual, linearize
from physicaloptix.path import OpticalPath, Stage
from physicaloptix.transforms import Fraunhofer


@pytest.fixture(scope="module")
def primary():
    return eac1_pupil()


def _aperture(grid, diameter=1.0):
    coords = np.asarray(grid_axis(grid))
    x_grid, y_grid = np.meshgrid(coords, coords)
    return np.sqrt(x_grid**2 + y_grid**2) <= diameter / 2.0


class TestSegmentPTT:
    def test_three_modes_per_segment(self, primary):
        basis = segment_ptt_basis(primary, PixelGrid.pupil(48))
        assert isinstance(basis, ModeBasis)
        assert basis.n_modes == 3 * primary.n_segments

    def test_kind_is_opd(self, primary):
        assert segment_ptt_basis(primary, PixelGrid.pupil(48)).kind == "opd"

    def test_modes_are_segment_local(self, primary):
        """Each of the center segment's three modes is zero outside the
        center hexagon, so a segment-local error cannot leak."""
        npix = 48
        basis = segment_ptt_basis(primary, PixelGrid.pupil(npix))
        centre_support = (
            np.asarray(primary.sample(PixelGrid.pupil(npix), per_segment=True))[0] > 0
        )
        for k in range(3):  # piston, tip, tilt of the center segment
            mode = np.asarray(basis.B[k])
            assert np.all(mode[~centre_support] == 0.0)

    def test_piston_honours_the_nm_unit_contract(self, primary):
        """A piston coefficient of 1 gives ptt_nm of area-weighted RMS over
        its segment: B is delivered in nanometers, not a dimensionless mode."""
        npix = 48
        ptt_nm = 7.0
        basis = segment_ptt_basis(primary, PixelGrid.pupil(npix), ptt_nm=ptt_nm)
        area = np.asarray(primary.sample(PixelGrid.pupil(npix), per_segment=True))[
            0
        ].sum()
        piston = np.asarray(basis.B[0])
        rms = np.sqrt((piston**2).sum() / area)
        np.testing.assert_allclose(rms, ptt_nm, rtol=1e-12)

    def test_tip_carries_no_piston(self, primary):
        """The tip mode is zero-mean over its segment (hexagon symmetry), so
        it is orthogonal to that segment's piston."""
        basis = segment_ptt_basis(primary, PixelGrid.pupil(48))
        tip = np.asarray(basis.B[1])
        assert abs(tip.sum()) < 1e-9 * np.abs(tip).sum()


class TestZernike:
    def test_mode_count_and_kind(self):
        basis = zernike_basis(PixelGrid.pupil(64), 10)
        assert basis.n_modes == 10
        assert basis.kind == "opd"

    def test_piston_is_constant_over_the_aperture(self):
        """Noll mode 1 is a constant (the aperture), zero outside it."""
        grid = PixelGrid.pupil(64)
        piston = np.asarray(zernike_basis(grid, 4, rms_nm=3.0).B[0])
        aperture = _aperture(grid)
        assert np.all(piston[~aperture] == 0.0)
        vals = piston[aperture]
        np.testing.assert_allclose(vals, vals[0], rtol=1e-12)

    def test_unit_contract_rms_over_aperture(self):
        """Every mode carries rms_nm of RMS over the aperture (B is in nm)."""
        grid = PixelGrid.pupil(64)
        rms_nm = 5.0
        basis = zernike_basis(grid, 8, rms_nm=rms_nm)
        npupil = _aperture(grid).sum()
        for j in range(8):
            mode = np.asarray(basis.B[j])
            rms = np.sqrt((mode**2).sum() / npupil)
            np.testing.assert_allclose(rms, rms_nm, rtol=1e-12)

    @staticmethod
    def _worst_cross_correlation(npix, n_modes=6):
        grid = PixelGrid.pupil(npix)
        stack = np.asarray(zernike_basis(grid, n_modes).B)
        npupil = _aperture(grid).sum()
        pairs = [
            abs((stack[i] * stack[j]).sum() / npupil)
            for i in range(n_modes)
            for j in range(i + 1, n_modes)
        ]
        return max(pairs)

    def test_modes_are_orthogonal_over_the_aperture(self):
        """Distinct unit-RMS Zernikes have a small cross-correlation.

        The failure this guards against is CONTAMINATION -- one mode
        carrying a share of another, as a wrong (n, m) mapping produces.
        (Reordering is a different failure and is caught by the Noll
        identity below, since a permutation leaves an orthogonal set
        orthogonal.)

        The bound is what this grid measures (worst pair 1.5e-3 at npix 96)
        rather than a round number, because the round number was not
        catching anything: mutating one mode to carry a fraction of another
        and renormalizing gives a cross-correlation of about that fraction,
        so a 5e-2 bound tolerates 5 percent contamination while this one
        fails at 1 percent.
        """
        assert self._worst_cross_correlation(96) < 3e-3

    def test_orthogonality_is_limited_only_by_edge_quantization(self):
        """Zernikes are orthogonal on the CONTINUOUS disk, so the residual
        here is the hard aperture edge being pixelated -- a boundary term
        that shrinks as the aperture is resolved (5.9e-3 at npix 64 to
        3.8e-5 at 512).

        It shrinks non-monotonically, because which edge pixels fall inside
        the mask jumps around with the grid, so this pins the endpoints
        rather than a per-step trend. That mechanism is also why a
        quadrature-free binary aperture cannot reach the 1e-9 an analytic
        quadrature would: the tolerance above is a sampling statement about
        this grid, not a looser claim about the basis.
        """
        coarse = self._worst_cross_correlation(64)
        fine = self._worst_cross_correlation(512)
        assert fine < coarse / 20.0
        assert fine < 1e-4


class TestNollIdentity:
    """Mode j must BE Noll mode j, not merely an orthonormal basis member.

    The RMS/orthogonality/piston tests all survive an index permutation or a
    sin/cos swap in the (n, m) mapping; a wrong Noll order silently corrupts
    every downstream WFE budget labeled "Z4 defocus". Normalized samples
    of explicit polynomials pin identity and sign; the swapped-
    parity control pins Noll's odd-j-is-sine rule.
    """

    _FORMS: typing.ClassVar = {
        2: lambda rho, th: 2.0 * rho * np.cos(th),
        3: lambda rho, th: 2.0 * rho * np.sin(th),
        4: lambda rho, th: np.sqrt(3.0) * (2.0 * rho**2 - 1.0),
        5: lambda rho, th: np.sqrt(6.0) * rho**2 * np.sin(2.0 * th),
        6: lambda rho, th: np.sqrt(6.0) * rho**2 * np.cos(2.0 * th),
        11: lambda rho, th: np.sqrt(5.0) * (6.0 * rho**4 - 6.0 * rho**2 + 1.0),
    }

    @staticmethod
    def _polar(grid):
        coords = np.asarray(grid_axis(grid))
        x_grid, y_grid = np.meshgrid(coords, coords)
        return 2.0 * np.hypot(x_grid, y_grid), np.arctan2(y_grid, x_grid)

    def test_modes_match_the_explicit_noll_polynomials(self):
        """Compare normalized values directly with host polynomials. The quartic uses
        two powers, coefficient products, adds and normalization, allowing 16
        roundings at peak mode amplitude."""
        grid = PixelGrid.pupil(128)
        basis = zernike_basis(grid, 11, rms_nm=1.0)
        rho, theta = self._polar(grid)
        aperture = rho <= 1.0
        for j, form in self._FORMS.items():
            mode = np.asarray(basis.B[j - 1])[aperture]
            ref = form(rho, theta)[aperture]
            expected = ref / np.sqrt(np.mean(ref**2))
            np.testing.assert_allclose(
                mode,
                expected,
                rtol=0,
                atol=float(ulps(16, abs(mode).max())),
                err_msg=f"Noll j={j}",
            )

    def test_parity_control_rejects_a_sin_cos_swap(self):
        """Noll j=5 is the SINE astigmatism: its correlation with the cosine
        form must vanish (a swapped mapping would score ~1 above and ~0
        here)."""
        grid = PixelGrid.pupil(128)
        basis = zernike_basis(grid, 6, rms_nm=1.0)
        rho, theta = self._polar(grid)
        aperture = rho <= 1.0
        mode5 = np.asarray(basis.B[4])[aperture]
        wrong = (np.sqrt(6.0) * rho**2 * np.cos(2.0 * theta))[aperture]
        corr = (mode5 * wrong).sum() / np.sqrt((mode5**2).sum() * (wrong**2).sum())
        assert abs(corr) < 0.05


def _science_path(pupil, npix_focal=32):
    focal = PixelGrid.focal(npix_focal, 0.5, TEST_FRAME)
    return OpticalPath(
        stages=(Stage("science", Fraunhofer(grid_in=pupil, grid_out=focal)),)
    )


class TestLinearizeIntegration:
    def test_zernike_basis_linearizes_cleanly(self):
        """A Zernike basis feeds linearize: G has the right shape and the
        linear model's error scales quadratically with the coefficient.

        A quarter-nanometer command at 500 nm gives a milliradian-scale phase and a
        resolvable quadratic residual; doubling the command must still quadruple the
        residual.
        """
        pupil = PixelGrid.pupil(48)
        aperture = _aperture(pupil).astype(float)
        path = _science_path(pupil)
        field = Field(
            data=jnp.asarray(aperture, dtype=complex),
            grid=pupil,
            plane=PlaneKind.PUPIL,
        )
        basis = zernike_basis(pupil, 6, rms_nm=1.0)
        lin = linearize(path, field, basis, wavelength_nm=500.0)
        assert lin.response.G[0].shape == (6, 32, 32)
        direction = jnp.asarray(np.random.default_rng(0).standard_normal(6))
        r1 = linearity_residual(lin, path, field, basis, 0.25 * direction)
        r2 = linearity_residual(lin, path, field, basis, 0.5 * direction)
        assert r1 < 1e-4
        assert r2 / r1 == pytest.approx(4.0, rel=0.3)

    def test_segment_ptt_basis_linearizes_cleanly(self, primary):
        """The segment PTT basis feeds linearize on the real EAC pupil.

        A quarter-nanometer command at 500 nm gives a milliradian-scale phase and a
        resolvable quadratic residual; doubling the command must still quadruple the
        residual.

        Args:
            primary: Segmented entrance pupil geometry.
        """
        pupil = PixelGrid.pupil(48)
        pupil_arr = primary.sample(PixelGrid.pupil(48), subpixels=4)
        path = _science_path(pupil)
        field = Field(
            data=jnp.asarray(pupil_arr, dtype=complex),
            grid=pupil,
            plane=PlaneKind.PUPIL,
        )
        basis = segment_ptt_basis(primary, pupil, ptt_nm=1.0, subpixels=4)
        lin = linearize(path, field, basis, wavelength_nm=500.0)
        assert lin.response.G[0].shape == (3 * primary.n_segments, 32, 32)
        direction = jnp.asarray(
            np.random.default_rng(1).standard_normal(3 * primary.n_segments)
        )
        r1 = linearity_residual(lin, path, field, basis, 0.25 * direction)
        r2 = linearity_residual(lin, path, field, basis, 0.5 * direction)
        assert r1 < 1e-4
        assert r2 / r1 == pytest.approx(4.0, rel=0.3)


class TestNollIndexing:
    def test_noll_table_through_radial_order_four(self):
        from physicaloptix.elements.modes import noll_to_nm

        expected = [
            (0, 0), (1, 1), (1, -1), (2, 0), (2, -2), (2, 2), (3, -1), (3, 1),
            (3, -3), (3, 3), (4, 0), (4, 2), (4, -2), (4, 4), (4, -4),
        ]  # fmt: skip
        assert [noll_to_nm(j) for j in range(1, 16)] == expected

    def test_even_j_is_cosine_member(self):
        from physicaloptix.elements.modes import noll_to_nm

        for j in range(2, 60):
            _, m = noll_to_nm(j)
            if m != 0:
                assert (m > 0) == (j % 2 == 0)

    def test_names_and_fallback(self):
        from physicaloptix.elements.modes import zernike_name

        assert zernike_name(4) == "defocus"
        assert zernike_name(11) == "primary spherical"
        assert zernike_name(16) == "Z(5, 1)"

    def test_invalid_index_raises(self):
        from physicaloptix.elements.modes import noll_to_nm

        with pytest.raises(ValueError, match="Noll index"):
            noll_to_nm(0)


class TestNollZernike:
    """The analytic coordinate-level Noll function against closed forms."""

    RHO = np.array([0.0, 0.3, 0.7, 1.0, 1.1])
    THETA = np.array([0.0, 0.5, 2.0, -1.2, 3.0])
    TOL = 1e-13  # tol: algorithm, float64 evaluation of polynomials of degree <= 6

    def test_order_48_at_half_area_and_rim(self):
        """Fails if cancellation corrupts the first order with a wrong rim value.

        Noll j=1177 is sqrt(49) times the Legendre polynomial P_24(2 rho^2 - 1).
        At half the disk area its argument is zero, and at the rim it is one.
        """
        rho = np.array([np.sqrt(0.5), 1.0])
        expected = 7.0 * np.array([math.comb(24, 12) / 2**24, 1.0])
        np.testing.assert_array_max_ulp(
            noll_zernike(1177, rho, 0.0), expected, maxulp=24
        )

    def test_orders_to_six_match_closed_forms(self):
        r, t = self.RHO, self.THETA
        closed = {
            1: np.ones_like(r),
            2: 2 * r * np.cos(t),
            3: 2 * r * np.sin(t),
            4: np.sqrt(3) * (2 * r**2 - 1),
            5: np.sqrt(6) * r**2 * np.sin(2 * t),
            6: np.sqrt(6) * r**2 * np.cos(2 * t),
            7: np.sqrt(8) * (3 * r**3 - 2 * r) * np.sin(t),
            8: np.sqrt(8) * (3 * r**3 - 2 * r) * np.cos(t),
            11: np.sqrt(5) * (6 * r**4 - 6 * r**2 + 1),
            # Above j = 11: the sin/cos pairs at j = 9 and 10, 12 and 13, 14 and
            # 15, 16 and 17, a three-fold mode of radial order five, and an
            # m = 0 mode of order six.
            9: np.sqrt(8) * r**3 * np.sin(3 * t),
            10: np.sqrt(8) * r**3 * np.cos(3 * t),
            12: np.sqrt(10) * (4 * r**4 - 3 * r**2) * np.cos(2 * t),
            13: np.sqrt(10) * (4 * r**4 - 3 * r**2) * np.sin(2 * t),
            14: np.sqrt(10) * r**4 * np.cos(4 * t),
            15: np.sqrt(10) * r**4 * np.sin(4 * t),
            16: np.sqrt(12) * (10 * r**5 - 12 * r**3 + 3 * r) * np.cos(t),
            17: np.sqrt(12) * (10 * r**5 - 12 * r**3 + 3 * r) * np.sin(t),
            18: np.sqrt(12) * (5 * r**5 - 4 * r**3) * np.cos(3 * t),
            19: np.sqrt(12) * (5 * r**5 - 4 * r**3) * np.sin(3 * t),
            22: np.sqrt(7) * (20 * r**6 - 30 * r**4 + 12 * r**2 - 1),
        }
        for j, expected in closed.items():
            np.testing.assert_allclose(
                noll_zernike(j, r, t), expected, rtol=0, atol=self.TOL
            )

    def test_unit_rms_over_the_unit_disk(self):
        axis = (np.arange(400) + 0.5) / 400 * 2 - 1
        x, y = np.meshgrid(axis, axis)
        rho = np.hypot(x, y)
        inside = rho <= 1
        theta = np.arctan2(y, x)
        for j in range(1, 12):
            z = noll_zernike(j, rho, theta)[inside]
            assert np.sqrt(np.mean(z**2)) == pytest.approx(1.0, abs=2e-2)

    # tol: algorithm, the quadrature below is exact for these polynomials, so
    # only float64 round-off remains (measured worst entry 1.4e-14 in both
    # precision lanes, because the host evaluation is NumPy float64); the bound
    # is about 4x the measured worst entry, headroom for another BLAS or libm
    GRAM_TOL = 6e-14

    def test_modes_are_orthonormal_over_the_unit_disk(self):
        """Truth source: the Zernike orthonormality definition,
        ``(1/pi) int Z_i Z_j dA = delta_ij``, evaluated with a quadrature that
        is exact for the integrand: Gauss-Legendre in ``rho`` (20 nodes, exact
        to degree 39, the integrand has degree at most 2 * 7 + 1) and uniform
        samples in ``theta`` (64, exact for harmonics below 64). A swapped
        prefactor or radial polynomial moves a Gram entry by order one. A consistent
        swap of a cos/sin pair only permutes labels and leaves the Gram matrix
        the identity; the parity test below covers that."""
        nodes, weights = np.polynomial.legendre.leggauss(20)
        rho_1d = 0.5 * (nodes + 1.0)
        w_rho = 0.5 * weights * rho_1d
        n_theta = 64
        theta_1d = 2.0 * np.pi * np.arange(n_theta) / n_theta
        rho, theta = np.meshgrid(rho_1d, theta_1d, indexing="ij")
        weight = (w_rho[:, None] * np.ones(n_theta)[None, :]) * (2.0 * np.pi / n_theta)
        modes = np.stack([noll_zernike(j, rho, theta) for j in range(1, 37)])
        gram = np.einsum("irt,jrt,rt->ij", modes, modes, weight) / np.pi
        np.testing.assert_allclose(gram, np.eye(36), rtol=0, atol=self.GRAM_TOL)

    def test_cosine_and_sine_members_follow_the_noll_parity_rule(self):
        """Fails if any cos/sin pair is swapped, at any order up to j = 36.

        Cosine terms are even under ``theta -> -theta`` and sine terms odd, and
        Noll's rule makes the even-j member of a pair the cosine; ``m = 0``
        modes are even. Each mode also repeats with period ``2 pi / |m|``,
        which ties it to the azimuthal order that ``noll_to_nm`` reports.
        """
        from physicaloptix.elements.modes import noll_to_nm

        r, t = self.RHO, self.THETA
        for j in range(1, 37):
            _, m = noll_to_nm(j)
            even = noll_zernike(j, r, t) + noll_zernike(j, r, -t)
            odd = noll_zernike(j, r, t) - noll_zernike(j, r, -t)
            is_cosine = m == 0 or j % 2 == 0
            wrong_half = odd if is_cosine else even
            np.testing.assert_allclose(
                wrong_half, 0.0, rtol=0, atol=self.TOL, err_msg=f"Noll j={j}"
            )
            if m != 0:
                shifted = noll_zernike(j, r, t + 2.0 * np.pi / abs(m))
                np.testing.assert_allclose(
                    shifted,
                    noll_zernike(j, r, t),
                    rtol=0,
                    atol=self.TOL * 10,
                    err_msg=f"Noll j={j}",
                )

    def test_invalid_index_raises(self):
        with pytest.raises(ValueError, match="Noll index"):
            noll_zernike(0, 0.5, 0.0)
