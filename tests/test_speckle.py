"""How the modes of a wavefront wander, and the closed forms of the light they make."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import TEST_FRAME, speckle_grid
from hwoutils.numerics import roundoff
from hwoutils.testing import ulps
from optixstuff import FocalResponse
from priorities import Process

from physicaloptix.core.grid import grid_axis
from physicaloptix.linearize import linearize
from physicaloptix.speckle import SpeckleProcess

float64_only = pytest.mark.float64_only(reason="a history is one of float64 times")

_PAIR_S = jnp.array([0.0, 1.0])


def _halo(response):
    """Leave out the still field, with which the drift interferes."""
    return replace(response, e_nom=jnp.zeros_like(response.e_nom))


def _delta(process, nm):
    """Light of the star over that of the still optics, per pixel and wavelength.

    It is worked out from the arrays, without the star of a camera, whose own test
    says that it shows the same light.
    """
    still, response = process.response.e_nom, process.response
    change = response.increment(nm)
    light = 2 * jnp.real(jnp.conj(still) * change) + jnp.abs(change) ** 2
    energy = response.input_energy[:, None, None]
    return light * response.grid.pixel_area / energy


def _e_in(norm, du=0.25):
    """input_energy that makes the derived normalization equal ``norm``."""
    return norm * du * du


def _process(response, rms, knee_hz=1e-3):
    """Modes that forget with one memory."""
    return SpeckleProcess(response, Process.from_knee(response.names, rms, knee_hz))


@float64_only
def test_a_history_is_a_draw_of_the_drift():
    """Fails if the modes lose their names, or a drift of others is taken for them."""
    process, key = _chromatic_process(coherent=True), jax.random.key(11)
    times = np.array([-3e4, 0.0, 11.0, 4e4])
    history = process.draw(key, times)
    assert history.names == process.response.names and history.held == "linear"
    np.testing.assert_array_equal(history.times_s, times)
    np.testing.assert_array_equal(history.nm, process.drift.sample(key, times))
    for names in (("a", "b", "c", "d"), process.response.names[:3]):
        with pytest.raises(ValueError, match="same modes"):
            SpeckleProcess(process.response, Process.from_knee(names, 1.0, 1e-3))


@float64_only
def test_modes_that_share_pieces_or_noise():
    """Fails if a moment forgets that two modes go together, now or a time later.

    Modes that are mixed from pieces, and the pieces with the response that the mix
    gives them, are one field.
    """
    response = _chromatic_process(coherent=True).response
    times = dict(tau_s=[50.0, 900.0, 3e3], settle_s=[20.0, 900.0, 40.0])
    stir = [[1.0, 0.0], [0.6, 0.8], [1.0, -2.0]]
    mix = [[1.0, 2.0, 0.0], [0.0, 1.0, -1.0], [3.0, 0.0, 1.0], [0.0, 0.0, 1.0]]
    drift = Process(response.names, [0.5, 1.0, 1.5, 2.0], **times, mix=mix, stir=stir)
    pieces = replace(
        response,
        G=jnp.einsum("mk,wmyx->wkyx", drift.gain, response.G),
        names=("x", "y", "z"),
    )
    mixed = SpeckleProcess(response, drift)
    alone = SpeckleProcess(
        pieces, Process(pieces.names, jnp.ones(3), **times, stir=stir)
    )
    mask = np.ones((1, 12), bool)
    for tau_s in (0.0, 200.0):
        one, other = (x.cross_band_moments(tau_s=tau_s) for x in (mixed, alone))
        for name in ("mean_map", "cov_map", "gamma_pixel_map", "p_pixel_map"):
            found, expected = getattr(one, name), getattr(other, name)
            scale = np.abs(expected).max()
            np.testing.assert_allclose(found, expected, atol=1e-13 * scale, rtol=0)
        found, expected = (
            x.joint_covariance(mask, tau_s=tau_s) for x in (mixed, alone)
        )
        scale = np.abs(expected).max()
        np.testing.assert_allclose(found, expected, atol=1e-13 * scale, rtol=0)
        # The map is the part of it for one pixel, and it knows which mode came first.
        np.testing.assert_allclose(
            jnp.einsum("ipjp->ijp", found), one.cov_map[:, :, 0], atol=1e-13 * scale
        )


def _oracle_process(coherent, m=6, dims=8):
    """The Phase-2 self-oracle problem: mixed-rms G from rng(0), 8x8 grid."""
    rng = np.random.default_rng(0)
    e_nom = jnp.asarray(
        rng.standard_normal((dims, dims)) + 1j * rng.standard_normal((dims, dims))
    )
    g = jnp.asarray(
        rng.standard_normal((m, dims, dims)) + 1j * rng.standard_normal((m, dims, dims))
    )
    rms = jnp.asarray(np.linspace(0.02, 0.08, m))
    response = FocalResponse(
        e_nom[None],
        g[None],
        speckle_grid((e_nom).shape[-2:], 0.25, 1000.0),
        jnp.asarray([_e_in(5.0)]),
        wavelengths_nm=jnp.asarray([1000.0]),
        wavelength_law="opd",
    )
    response = response if coherent else _halo(response)
    return _process(response, rms)


class TestMoments:
    """The closed forms of the light at an instant against that of drawn histories.

    Statistical gate: for N iid draws the per-pixel mean estimator has standard
    error sqrt(Var/N) and the variance estimator sqrt((m4 - (N-3)/(N-1) Var^2)/N)
    (both measured from the ensemble, so the gate self-calibrates). We assert at
    5x the standard error; at N = 20000 the measured worst-case z-scores are ~2.7.
    """

    @float64_only
    @pytest.mark.parametrize("coherent", [False, True])
    def test_moments_ensemble_self_oracle(self, coherent):
        """Fails if draws have another mean or variance than the improper-Gaussian
        moments, which are exact for normal modes."""
        proc = _oracle_process(coherent)
        mom = proc.moments()
        n = 20000
        keys = jax.random.split(jax.random.PRNGKey(0), n)

        @jax.jit
        def deltas_of(keys):
            nm = jax.vmap(lambda k: proc.draw(k, _PAIR_S).nm[0])
            return _delta(proc, nm(keys))[:, 0]

        deltas = deltas_of(keys)  # (n, 8, 8)
        mean_meas = deltas.mean(0)
        var_meas = deltas.var(0)
        m4 = jnp.mean((deltas - mean_meas) ** 4, axis=0)
        se_mean = jnp.sqrt(var_meas / n)
        se_var = jnp.sqrt((m4 - (n - 3) / (n - 1) * var_meas**2) / n)
        assert jnp.all(jnp.abs(mean_meas - mom.mean_map) < 5.0 * se_mean)
        assert jnp.all(jnp.abs(var_meas - mom.var_map) < 5.0 * se_var)

    def test_moments_annulus_reductions(self):
        """A mask yields the mask-averaged mean and variance."""
        proc = _oracle_process(coherent=True)
        mask = np.zeros((8, 8), dtype=bool)
        mask[2:6, 2:6] = True
        mom = proc.moments(mask=jnp.asarray(mask))
        assert mom.annulus_mean is not None
        assert jnp.isclose(mom.annulus_mean, mom.mean_map[mask].mean())
        assert jnp.isclose(mom.annulus_var, mom.var_map[mask].mean())

    def test_moments_none_mask_leaves_annulus_none(self):
        proc = _oracle_process(coherent=False)
        mom = proc.moments()
        assert mom.annulus_mean is None
        assert mom.annulus_var is None


class TestTelescopePeak:
    """Anchor against an independent numpy DFT (sign- and scale-visible)."""

    def test_matches_brute_force_dft(self):
        """Floating-point: two length-N complex dot products (four real
        roundings per term) and the final squared modulus at peak intensity.
        """
        from optixstuff.grids import PixelGrid

        from physicaloptix import telescope_peak
        from physicaloptix.core import Field, PlaneKind

        npup = 24
        pupil_grid = PixelGrid.pupil(npup)
        focal_grid = PixelGrid.focal(32, 0.25, TEST_FRAME)
        x = np.asarray(grid_axis(pupil_grid))
        xx, yy = np.meshgrid(x, x)
        disk = ((xx**2 + yy**2) <= 0.25).astype(float)
        field = Field(
            data=jnp.asarray(disk).astype(complex),
            grid=pupil_grid,
            plane=PlaneKind.PUPIL,
        )
        # independent oracle: forward kernel e^{-2 i pi u x}, weights dx^2
        u = np.asarray(grid_axis(focal_grid))
        kernel = np.exp(-2j * np.pi * np.outer(u, x))
        e = kernel @ disk @ kernel.T * pupil_grid.step**2
        expected = float((np.abs(e) ** 2).max())
        got = telescope_peak(field, focal_grid)
        np.testing.assert_allclose(
            got,
            expected,
            rtol=0,
            atol=ulps(8 * npup + 3, field.data.real.dtype.type(expected)),
        )


# input_energy = norm * du^2 makes the derived normalization equal `norm`
# at the default pixel_scale_lod=0.25 (same helper test_speckle.py defines).
_UNIT_E_IN = 0.25**2


class TestChromaticProcess:
    def test_moments_raises_on_chromatic(self):
        w, m, n = 3, 4, 16
        key = jax.random.PRNGKey(0)
        e_nom = jnp.zeros((w, n, n), dtype=complex)
        g = jax.random.normal(key, (w, m, n, n, 2)) @ jnp.array([1.0, 1j])
        proc = _process(
            FocalResponse(
                e_nom,
                g,
                speckle_grid((e_nom).shape[-2:], 0.25, 1000.0),
                jnp.full((e_nom.shape[0],), _UNIT_E_IN),
                wavelengths_nm=jnp.array([500.0, 550.0, 600.0]),
                wavelength_law=None,
            ),
            100.0,
        )
        with pytest.raises(NotImplementedError, match="monochromatic"):
            proc.moments()

    def test_linearization_forwards_wavelengths_and_energies(
        self, small_path, chromatic_field, opd_basis
    ):
        """to_speckle_process inherits BOTH recorded primitives: the channel
        wavelengths and the per-channel input energies."""
        wavelengths = chromatic_field.spectrum.nodes_nm[0]
        lin = linearize(
            small_path, chromatic_field, opd_basis, wavelengths_nm=wavelengths
        )
        process = lin.to_speckle_process(per_mode_rms=100.0, knee_hz=1e-4)
        assert process.wavelengths_nm is not None
        np.testing.assert_allclose(
            np.asarray(process.response.input_energy),
            np.asarray(chromatic_field.energy()),
            rtol=1e-12,
        )
        # The budget is shared by the modes, and not by the wavelengths.
        shared = lin.to_speckle_process(decorr_hours=10.0, total_rms=0.3)
        count = len(lin.response.names)
        np.testing.assert_allclose(shared.drift.sigma, np.full(count, 0.3 / count**0.5))
        np.testing.assert_allclose(shared.drift.tau_s, np.full(count, 36000.0))
        assert lin.to_speckle_process(shared.drift).drift is shared.drift
        for ways in ({}, dict(drift=shared.drift, per_mode_rms=1.0), dict(knee_hz=1.0)):
            with pytest.raises(ValueError, match="one way"):
                lin.to_speckle_process(**ways)
        with pytest.raises(TypeError, match="would change it"):
            lin.to_speckle_process(shared.drift, slope=-3.0)


_CROSS_WLS = (500.0, 550.0, 600.0)


def _chromatic_process(coherent, e_scale=0.5, seed=0):
    """Small chromatic process shared by the cross-band test classes."""
    w, m, ny, nx = 3, 4, 1, 12
    k1, k2 = jax.random.split(jax.random.PRNGKey(seed))
    g = jax.random.normal(k1, (w, m, ny, nx, 2)) @ jnp.array([1.0, 1j])
    e = e_scale * (jax.random.normal(k2, (w, ny, nx, 2)) @ jnp.array([1.0, 1j]))
    response = FocalResponse(
        e,
        g,
        speckle_grid((e).shape[-2:], 0.25, 1000.0),
        _e_in(jnp.array([1.0, 0.5, 2.0])),
        wavelengths_nm=jnp.array(_CROSS_WLS),
        wavelength_law=None,
    )
    return _process(response if coherent else _halo(response), 1.0)


def _cross_band_covariance_scale(proc, equal_time):
    """Bound the absolute covariance terms using equal-time modal power."""
    gamma = np.real(np.einsum("iiyx->iyx", np.asarray(equal_time.gamma_pixel_map)))
    bound = np.sqrt(gamma[:, None] * gamma[None, :])
    e, _ = proc.response.per_pixel()
    energy = proc.response.input_energy[:, None, None]
    norm = energy[:, None] * energy[None, :]
    return (2 * bound**2 + 4 * np.abs(e[:, None] * e[None, :]) * bound) / norm


class TestCrossBandMoments:
    """The exact joint two-wavelength law, validated against moments() and MC."""

    _WLS = _CROSS_WLS

    @pytest.mark.parametrize("coherent", [True, False])
    def test_diagonal_matches_moments(self, coherent):
        """Band-diagonal blocks reproduce the per-channel monochromatic moments.

        Kernels budget two paths of two products, the complex dot and pixel
        conversion. Variance adds the squares, heterodyne and
        normalization. Use Gamma for kernel cancellation and the sum of
        absolute variance terms for covariance cancellation.

        Args:
            coherent: Include the nominal-field cross term.
        """
        proc = _chromatic_process(coherent)
        cbm = proc.cross_band_moments()
        for i in range(len(self._WLS)):
            mono = _process(
                FocalResponse(
                    proc.response.e_nom[i : i + 1],
                    proc.response.G[i : i + 1],
                    speckle_grid((proc.response.e_nom[i]).shape[-2:], 0.25, 1000.0),
                    proc.response.input_energy[i : i + 1],
                    wavelengths_nm=jnp.asarray([1000.0]),
                    wavelength_law="amplitude",
                ),
                proc.drift.sigma,
            ).moments()
            gamma = mono.gamma_pixel_map
            e_pixel, g_pixel = proc.response.per_pixel()
            norm = proc.response.input_energy[i]
            m = g_pixel.shape[1]
            var_scale = 2 * gamma**2
            if coherent:
                var_scale += 4 * jnp.abs(e_pixel[i]) ** 2 * gamma
            for actual, expected, tolerance in (
                (cbm.mean_map[i], mono.mean_map, ulps(2 * (m + 6), mono.mean_map)),
                (
                    cbm.cov_map[i, i],
                    mono.var_map,
                    ulps(2 * (2 * m + 18), var_scale / norm**2),
                ),
                (cbm.gamma_pixel_map[i, i], gamma, ulps(2 * (2 * m + 6), gamma)),
                (cbm.p_pixel_map[i, i], mono.p_pixel_map, ulps(2 * (2 * m + 6), gamma)),
            ):
                assert np.all(np.abs(actual - expected) <= tolerance)

    @float64_only
    def test_covariance_matches_monte_carlo(self):
        """Genuine ensemble test of drawn histories,
        equal-time AND two-time, all band pairs at every pixel."""
        proc = _chromatic_process(coherent=True)
        tau = 110.0  # rho(tau) ~ 0.5 at the 1e-3 Hz knee
        pred_0 = np.asarray(proc.cross_band_moments().cov_map)
        pred_t = np.asarray(proc.cross_band_moments(tau_s=tau).cov_map)
        pred_mean = np.asarray(proc.cross_band_moments().mean_map)

        def sample(key):
            times = jnp.array([0.0, tau])
            now, later = proc.draw(key, times).nm
            return _delta(proc, now), _delta(proc, later)

        batched = jax.jit(jax.vmap(sample))
        n_batch, batch = 12, 4000
        covs, covs_t, means = [], [], []
        key = jax.random.PRNGKey(7)
        for _ in range(n_batch):
            key, sub = jax.random.split(key)
            d0, d1 = (np.asarray(a) for a in batched(jax.random.split(sub, batch)))
            c0 = d0 - d0.mean(axis=0)
            c1 = d1 - d1.mean(axis=0)
            covs.append(np.einsum("niyx,njyx->ijyx", c0, c0) / (batch - 1))
            covs_t.append(np.einsum("niyx,njyx->ijyx", c0, c1) / (batch - 1))
            means.append(d0.mean(axis=0))
        for stack, pred in (
            (np.array(covs), pred_0),
            (np.array(covs_t), pred_t),
            (np.array(means), pred_mean),
        ):
            est = stack.mean(axis=0)
            se = stack.std(axis=0, ddof=1) / np.sqrt(n_batch)
            z = np.abs((est - pred) / se)
            assert z.max() < 7.0, f"max |z| = {z.max():.2f}"
            assert z.mean() < 2.0, f"mean |z| = {z.mean():.2f}"

    def test_mutation_direction_pseudo_covariance_matters(self):
        """The |P|^2 term is load-bearing: dropping it changes cov_map by >10%.

        Guards against a regression that silently drops the pseudo-covariance
        (the circular-Gaussian formula would pass every proper-basis test).
        """
        proc = _chromatic_process(coherent=False)
        cbm = proc.cross_band_moments()
        norms = np.broadcast_to(
            np.asarray(proc.response.input_energy), (len(self._WLS),)
        )
        denom = norms[:, None, None, None] * norms[None, :, None, None]
        wrong = (
            np.asarray(cbm.cov_map) - np.abs(np.asarray(cbm.p_pixel_map)) ** 2 / denom
        )
        rel = np.abs(wrong - np.asarray(cbm.cov_map)) / np.asarray(cbm.cov_map)
        assert rel.max() > 0.1  # the dropped term is a >10% effect somewhere

    def test_achromatic_channels_are_perfectly_correlated(self):
        """Lambda-scaled, zero-offset channels have unit correlation.

        Budget two complex mode sums, their squared norms, and the two
        square roots, product and division at unit correlation.
        """
        _, m, ny, nx = 3, 4, 1, 12
        key = jax.random.PRNGKey(3)
        g0 = jax.random.normal(key, (m, ny, nx, 2)) @ jnp.array([1.0, 1j])
        e_stack = jnp.zeros((3, ny, nx), dtype=complex)
        g_stack = g0[None] * (550.0 / jnp.array(self._WLS))[:, None, None, None]
        proc = _process(
            FocalResponse(
                e_stack,
                g_stack,
                speckle_grid((e_stack).shape[-2:], 0.25, 1000.0),
                jnp.full((e_stack.shape[0],), _e_in(1.0)),
                wavelengths_nm=jnp.array(self._WLS),
                wavelength_law=None,
            ),
            1.0,
        )
        cov = proc.cross_band_moments().cov_map
        d = jnp.sqrt(jnp.einsum("iiyx->iyx", cov))
        rho = cov / (d[:, None] * d[None, :])
        np.testing.assert_allclose(
            rho, 1.0, rtol=0, atol=ulps(4 * m + 12, rho.dtype.type(1))
        )

    def test_two_time_kernels_fade_as_the_drift_does(self):
        """A lag multiplies the kernels by the correlation that all modes share.

        Both complex contractions budget two component operations per mode,
        pixel scaling and lag multiplication at the uncancelled kernel scale
        sqrt(Gamma_ii * Gamma_jj). Mean intensity is lag-independent.
        """
        proc = _chromatic_process(coherent=True)
        tau = 300.0
        r = float(np.asarray(proc.drift.correlation(tau))[0])
        cbm_0 = proc.cross_band_moments()
        cbm_t = proc.cross_band_moments(tau_s=tau)
        diag = np.real(np.einsum("iiyx->iyx", np.asarray(cbm_0.gamma_pixel_map)))
        scale = np.sqrt(diag[:, None] * diag[None, :]) * abs(r)
        n_ops = 2 * (2 * proc.drift.sigma.size + 6)
        for lagged, instant in (
            (cbm_t.gamma_pixel_map, cbm_0.gamma_pixel_map),
            (cbm_t.p_pixel_map, cbm_0.p_pixel_map),
        ):
            assert np.all(
                np.abs(np.asarray(lagged) - r * np.asarray(instant))
                <= ulps(n_ops, scale)
            )
        np.testing.assert_array_equal(cbm_t.mean_map, cbm_0.mean_map)

    def test_mask_reductions(self):
        """Allow six selected-pixel additions and a division per reduction."""
        proc = _chromatic_process(coherent=True)
        mask = jnp.zeros((1, 12), dtype=bool).at[0, :6].set(True)
        cbm = proc.cross_band_moments(mask=mask)
        for actual, selected in (
            (cbm.annulus_cov, cbm.cov_map[..., 0, :6]),
            (cbm.annulus_mean, cbm.mean_map[:, 0, :6]),
        ):
            scale = jnp.abs(selected).mean(-1)
            assert np.all(
                np.abs(actual - selected.mean(-1)) <= ulps(2 * (6 + 1), scale)
            )
        assert proc.cross_band_moments().annulus_cov is None

    def test_jit_compatible(self):
        """Budget both covariance sums and heterodyne at their absolute scale.

        Each route has two complex terms per mode and 14 scalar or
        component roundings for weighting, squares, scaling and summation.
        """
        proc = _chromatic_process(coherent=True)
        jitted = jax.jit(lambda p: p.cross_band_moments().cov_map)
        cbm = proc.cross_band_moments()
        scale = _cross_band_covariance_scale(proc, cbm)
        n_ops = 2 * (2 * proc.drift.sigma.size + 14)
        assert np.all(np.abs(jitted(proc) - cbm.cov_map) <= ulps(n_ops, scale))

    def test_guards(self):
        w, m, ny, nx = 3, 4, 1, 12
        key = jax.random.PRNGKey(0)
        g = jax.random.normal(key, (w, m, ny, nx, 2)) @ jnp.array([1.0, 1j])
        mono = _process(
            FocalResponse(
                jnp.zeros((ny, nx), dtype=complex)[None],
                g[0][None],
                speckle_grid(
                    (jnp.zeros((ny, nx), dtype=complex)).shape[-2:], 0.25, 1000.0
                ),
                jnp.asarray([_e_in(1.0)]),
                wavelengths_nm=jnp.asarray([1000.0]),
                wavelength_law="amplitude",
            ),
            1.0,
        )
        with pytest.raises(ValueError, match="chromatic"):
            mono.cross_band_moments()


class TestCrossBandViews:
    """Derived views and the (band, pixel) x (band, pixel) joint object."""

    _WLS = (500.0, 550.0, 600.0)

    def test_correlation_is_unit_diagonal_and_bounded(self):
        """Two roots, their product and division round at unit correlation."""
        cbm = _chromatic_process(coherent=True).cross_band_moments()
        rho = np.asarray(cbm.correlation())
        atol = ulps(4, rho.dtype.type(1))
        np.testing.assert_allclose(np.einsum("iiyx->iyx", rho), 1.0, rtol=0, atol=atol)
        assert np.all(np.abs(rho) <= 1.0 + atol)
        assert not np.allclose(rho, 1.0)  # chromatic G genuinely decorrelates

    def test_n_eff_is_one_in_the_achromatic_limit(self):
        """Perfectly correlated channels carry one independent look.

        Count the mode products and sums twice for squared covariance,
        then the trace, band-pair reduction, squares and division at one.
        """
        _, m, ny, nx = 3, 4, 1, 12
        key = jax.random.PRNGKey(3)
        g0 = jax.random.normal(key, (m, ny, nx, 2)) @ jnp.array([1.0, 1j])
        e_stack = jnp.zeros((3, ny, nx), dtype=complex)
        g_stack = g0[None] * (550.0 / jnp.array(self._WLS))[:, None, None, None]
        proc = _process(
            FocalResponse(
                e_stack,
                g_stack,
                speckle_grid((e_stack).shape[-2:], 0.25, 1000.0),
                jnp.full((e_stack.shape[0],), _e_in(1.0)),
                wavelengths_nm=jnp.array(self._WLS),
                wavelength_law=None,
            ),
            1.0,
        )
        n_eff = np.asarray(proc.cross_band_moments().n_eff())
        n_ops = 4 * m + 2 * len(self._WLS) ** 2 + 8
        np.testing.assert_allclose(
            n_eff, 1.0, rtol=0, atol=ulps(n_ops, n_eff.dtype.type(1))
        )

    def test_n_eff_between_one_and_w_for_chromatic(self):
        n_eff = np.asarray(
            _chromatic_process(coherent=False).cross_band_moments().n_eff()
        )
        assert np.all(n_eff >= 1.0 - 1e-12)
        assert np.all(n_eff <= 3.0 + 1e-12)
        assert n_eff.max() > 1.01  # genuinely more than one look somewhere

    def test_impropriety_matches_kernels(self):
        """Allow magnitude, norm product, square root and division per path.

        The kernel calculation adds two complex terms per mode and two
        multiplications to the unit Cauchy-Schwarz bound.
        """
        cbm = _chromatic_process(coherent=True).cross_band_moments()
        eta = np.asarray(cbm.impropriety())
        g = np.real(np.einsum("iiyx->iyx", np.asarray(cbm.gamma_pixel_map)))
        expected = np.abs(np.asarray(cbm.p_pixel_map)) / np.sqrt(
            g[:, None] * g[None, :]
        )
        np.testing.assert_allclose(
            eta, expected, rtol=ulps(12, eta.dtype.type(1)), atol=0
        )
        assert np.all(eta <= 1.0 + ulps(2 * (2 * 4 + 2) + 6, eta.dtype.type(1)))

    def test_views_reject_two_time_containers(self):
        cbm = _chromatic_process(coherent=True).cross_band_moments(tau_s=50.0)
        for view in (cbm.correlation, cbm.n_eff, cbm.impropriety):
            with pytest.raises(ValueError, match="equal-time"):
                view()

    def test_joint_covariance_blocks_match_per_pixel_maps(self):
        """Two einsum layouts can order the coincident-pixel mode sums differently.

        Count two real terms per complex mode and fourteen operations for
        weighting, squares, heterodyne and normalization on each route.
        Bound the sum of absolute covariance terms via Cauchy-Schwarz so
        covariance cancellation does not shrink the roundoff scale.
        """
        proc = _chromatic_process(coherent=True)
        mask = jnp.zeros((1, 12), dtype=bool).at[0, 2:7].set(True)
        joint = np.asarray(proc.joint_covariance(mask))  # (w, 5, w, 5)
        cbm = proc.cross_band_moments()
        cov_map = np.asarray(cbm.cov_map)
        scale = _cross_band_covariance_scale(proc, cbm)
        n_ops = 2 * (2 * proc.drift.sigma.size + 14)
        atol = roundoff(
            scale, n_ops=n_ops, dtype=cov_map.dtype
        )  # tol: algorithm, covariance roundoff
        for sel, pix in enumerate(range(2, 7)):
            np.testing.assert_array_less(
                np.abs(joint[:, sel, :, sel] - cov_map[:, :, 0, pix]),
                atol[:, :, 0, pix],
            )

    def test_joint_covariance_blocks_match_per_pixel_maps_at_nonzero_tau(self):
        """The lagged blocks agree for host and float32 lags, eager and JIT.

        Compare coincident-pixel kernels with two mode sums and fourteen
        weighting, product, square and normalization operations per route
        at the absolute sum of the variance terms.
        """
        proc = _chromatic_process(coherent=True)
        pixels = np.arange(2, 7)
        mask = np.zeros((1, 12), dtype=bool)
        mask[0, pixels] = True
        tau = jnp.asarray(50.0, dtype=jnp.float32)

        def joint(lag):
            return proc.joint_covariance(mask, tau_s=lag)

        cbm = proc.cross_band_moments(tau_s=tau)
        host = proc.cross_band_moments(tau_s=50.0)
        np.testing.assert_array_equal(cbm.cov_map, host.cov_map)
        scale = _cross_band_covariance_scale(proc, proc.cross_band_moments())
        tolerance = ulps(2 * (2 * proc.drift.sigma.size + 14), scale)
        for value in (joint(tau), jax.jit(joint)(tau)):
            assert value.dtype == cbm.cov_map.dtype
            for sel, pix in enumerate(pixels):
                assert np.all(
                    np.abs(value[:, sel, :, sel] - cbm.cov_map[:, :, 0, pix])
                    <= tolerance[:, :, 0, pix]
                )

    @float64_only
    def test_joint_covariance_cross_pixel_matches_monte_carlo(self):
        """One genuine cross-pixel cross-band MC anchor (the map route cannot
        see r != r' terms)."""
        proc = _chromatic_process(coherent=True)
        mask = jnp.zeros((1, 12), dtype=bool).at[0, jnp.array([3, 9])].set(True)
        pred = np.asarray(proc.joint_covariance(mask))  # (3, 2, 3, 2)

        def sample(key):
            nm = proc.draw(key, _PAIR_S).nm[0]
            return _delta(proc, nm)[:, 0, jnp.array([3, 9])]  # (w, 2)

        batched = jax.jit(jax.vmap(sample))
        n_batch, batch = 10, 4800
        covs = []
        key = jax.random.PRNGKey(11)
        for _ in range(n_batch):
            key, sub = jax.random.split(key)
            d = np.asarray(batched(jax.random.split(sub, batch)))
            c = d - d.mean(axis=0)
            covs.append(np.einsum("nip,njq->ipjq", c, c) / (batch - 1))
        stack = np.array(covs)
        est = stack.mean(axis=0)
        se = stack.std(axis=0, ddof=1) / np.sqrt(n_batch)
        z = np.abs((est - pred) / se)
        assert z.max() < 7.0, f"max |z| = {z.max():.2f}"

    def test_joint_covariance_guards(self):
        proc = _chromatic_process(coherent=True)
        with pytest.raises(ValueError, match="4096"):
            proc.joint_covariance(jnp.ones((40, 40), dtype=bool))
        mono = _process(
            FocalResponse(
                proc.response.e_nom[:1],
                proc.response.G[:1],
                speckle_grid((proc.response.e_nom[0]).shape[-2:], 0.25, 1000.0),
                jnp.asarray([_e_in(1.0)]),
                wavelengths_nm=jnp.asarray([1000.0]),
                wavelength_law="amplitude",
            ),
            proc.drift.sigma,
        )
        with pytest.raises(ValueError, match="chromatic"):
            mono.joint_covariance(jnp.ones((1, 12), dtype=bool))

    def test_joint_covariance_rejects_off_grid_mask(self):
        """A wrong-shaped mask must raise even when it is under the 4096 cap
        -- (2, 6) has the same 12-element budget as the (1, 12) grid but is
        the wrong shape, so only an explicit shape check catches it (JAX's
        gather would otherwise clamp the out-of-range indices silently)."""
        proc = _chromatic_process(coherent=True)
        with pytest.raises(ValueError, match="shape"):
            proc.joint_covariance(jnp.ones((2, 6), dtype=bool))


class TestSingleBandImpropriety:
    """``SpeckleMoments.impropriety``: eta = |P| / Gamma, the mono counterpart."""

    @staticmethod
    def _mono(g, rms=1.0, e_nom=None):
        ny, nx = g.shape[-2:]
        if e_nom is None:
            e_nom = jnp.zeros((ny, nx), dtype=complex)
        return _process(
            FocalResponse(
                e_nom[None],
                g[None],
                speckle_grid((e_nom).shape[-2:], 0.25, 1000.0),
                jnp.asarray([_e_in(1.0)]),
                wavelengths_nm=jnp.asarray([1000.0]),
                wavelength_law="opd",
            ),
            rms,
        )

    @pytest.mark.float64_only(reason="the mode process requires float64 parameters")
    def test_variance_slope_at_null(self):
        """Fails if the phase of a zero field enters the variance derivative.

        One real normal deviate with response 1+2j gives 50 + 4*x**2.
        """

        def variance(x):
            nominal = jnp.ones((1, 1)) * x
            proc = self._mono(jnp.full((1, 1, 1), 1 + 2j), e_nom=nominal)
            return proc.moments().var_map[0, 0]

        assert jax.grad(variance)(0.0) == 0

    @pytest.mark.float64_only(reason="the mode process requires float64 parameters")
    def test_weak_quadrature(self):
        """Fails if subtracting nearly equal powers loses the pinning term.

        For one standard normal the variance of a*z+b*z**2 is a**2+2*b**2.
        Allow 64 roundings including covariance construction.
        """
        gain = 1e-14 + 1e-9j
        proc = self._mono(jnp.full((1, 1, 1), gain), e_nom=jnp.ones((1, 1)))
        expected = 4 * gain.real**2 + 2 * abs(gain) ** 4
        value = proc.moments().var_map
        np.testing.assert_allclose(
            value, expected, rtol=0, atol=ulps(64, value.dtype.type(expected))
        )

        response = replace(
            proc.response,
            e_nom=jnp.ones((2, 1, 1)),
            G=jnp.full((2, 1, 1, 1), gain),
            input_energy=jnp.full(2, _e_in(1.0)),
            wavelengths_nm=jnp.array([1000.0, 1100.0]),
            wavelength_law=None,
        )
        pair = SpeckleProcess(response, proc.drift)
        for cov in (pair.cross_band_moments().cov_map, pair.joint_covariance([[True]])):
            np.testing.assert_allclose(
                cov, expected, rtol=0, atol=ulps(64, cov.dtype.type(expected))
            )

    def test_matches_kernels(self):
        """Magnitude and division use four roundings on each path."""
        key = jax.random.PRNGKey(0)
        g = jax.random.normal(key, (4, 3, 5, 2)) @ jnp.array([1.0, 1j])
        mom = self._mono(g).moments()
        eta = np.asarray(mom.impropriety())
        gamma = np.asarray(mom.gamma_pixel_map)
        expected = np.abs(np.asarray(mom.p_pixel_map)) / gamma
        np.testing.assert_allclose(
            eta, expected, rtol=ulps(8, eta.dtype.type(1)), atol=0
        )

    def test_one_mode_basis_is_exactly_one(self):
        """One mode has unit impropriety within eight product and norm roundings."""
        key = jax.random.PRNGKey(0)
        g = jax.random.normal(key, (1, 4, 4, 2)) @ jnp.array([1.0, 1j])
        eta = np.asarray(self._mono(g).moments().impropriety())
        np.testing.assert_allclose(eta, 1.0, rtol=0, atol=ulps(8, eta.dtype.type(1)))

    def test_quadrature_pair_is_exactly_zero(self):
        """Two complex squares, their sum and normalization cancel to zero.

        The uncancelled terms sum to Gamma, so use unit impropriety scale.
        """
        key = jax.random.PRNGKey(0)
        g0 = jax.random.normal(key, (4, 4, 2)) @ jnp.array([1.0, 1j])
        g = jnp.stack([g0, 1j * g0])
        eta = np.asarray(self._mono(g).moments().impropriety())
        np.testing.assert_allclose(eta, 0.0, rtol=0, atol=ulps(8, eta.dtype.type(1)))

    def test_bounded_by_one(self):
        key = jax.random.PRNGKey(0)
        g = jax.random.normal(key, (6, 5, 5, 2)) @ jnp.array([1.0, 1j])
        rms = jnp.asarray([1.0, 0.4, 2.0, 0.1, 0.7, 1.3])
        eta = np.asarray(self._mono(g, rms=rms).moments().impropriety())
        assert np.all(eta <= 1.0 + 1e-12)
        assert np.all(eta >= 0.0)

    def test_unresponsive_pixels_are_zero_not_nan(self):
        """Gamma == 0 outside the modal footprint must not produce NaN."""
        g = jnp.zeros((2, 3, 3), dtype=complex).at[:, 1, 1].set(1.0 + 0.0j)
        eta = np.asarray(self._mono(g).moments().impropriety())
        assert np.isfinite(eta).all()
        assert eta[0, 0] == 0.0
        np.testing.assert_allclose(eta[1, 1], 1.0, rtol=0, atol=1e-12)

    def test_gradient_is_finite_through_dead_pixels(self):
        """The double-where guard keeps grad NaN-free where Gamma == 0."""
        g = jnp.zeros((2, 3, 3), dtype=complex).at[:, 1, 1].set(1.0 + 0.0j)

        def total(rms):
            return jnp.sum(self._mono(g, rms=rms).moments().impropriety())

        assert np.isfinite(float(jax.grad(total)(1.0)))

    def test_jit_compatible(self):
        """Budget both three-mode complex sums, squares and division at one."""
        key = jax.random.PRNGKey(0)
        g = jax.random.normal(key, (3, 4, 4, 2)) @ jnp.array([1.0, 1j])
        proc = self._mono(g)
        got = jax.jit(lambda p: p.moments().impropriety())(proc)
        np.testing.assert_allclose(
            got,
            proc.moments().impropriety(),
            rtol=0,
            atol=ulps(2 * (2 * g.shape[0] + 8), got.dtype.type(1)),
        )


class TestPhotometryReport:
    """``SpeckleProcess.photometry``: the primitives, the derived divisor, guards."""

    @staticmethod
    def _proc(e_nom=None, input_energy=None, du=0.25, ny=4, nx=4):
        key = jax.random.PRNGKey(0)
        g = jax.random.normal(key, (2, ny, nx, 2)) @ jnp.array([1.0, 1j])
        if e_nom is None:
            e_nom = jnp.zeros((ny, nx), dtype=complex)
        if input_energy is None:
            input_energy = 1.0
        return _process(
            FocalResponse(
                e_nom[None],
                g[None],
                speckle_grid((e_nom).shape[-2:], du, 1000.0),
                jnp.asarray([input_energy]),
                wavelengths_nm=jnp.asarray([1000.0]),
                wavelength_law="opd",
            ),
            1.0,
        )

    def test_reports_the_primitives_and_the_derived_divisor(self):
        rep = self._proc(input_energy=0.5, du=0.25).photometry()
        assert float(rep.input_energy) == 0.5
        assert rep.grid.step == 0.25
        assert rep.contrast_scale is None
        assert rep.warnings == ()

    def test_contrast_scale_converts_flux_fraction_to_peak_contrast(self):
        proc = self._proc(input_energy=0.5, du=0.25)
        rep = proc.photometry(telescope_peak=2.0)
        np.testing.assert_allclose(
            float(rep.contrast_scale),
            float(proc.response.input_energy[0])
            / (proc.response.grid.pixel_area * 2.0),
            rtol=1e-12,
        )

    def test_e_nom_flux_fraction_matches_parseval(self):
        e_nom = jnp.full((4, 4), 0.1 + 0.0j)
        rep = self._proc(e_nom=e_nom, input_energy=1.0, du=0.25).photometry()
        expected = float(jnp.sum(jnp.abs(e_nom) ** 2) * 0.25**2 / 1.0)
        np.testing.assert_allclose(float(rep.e_nom_flux_fraction), expected, rtol=1e-12)

    def test_warns_when_nominal_field_exceeds_the_input_energy(self):
        """More energy out than in is unphysical: input_energy is not an energy."""
        e_nom = jnp.full((4, 4), 1.0 + 0.0j)
        rep = self._proc(e_nom=e_nom, input_energy=0.9).photometry()
        assert any("input_energy" in w for w in rep.warnings)

    def test_warns_when_contrast_scale_is_unity(self):
        """input_energy == telescope_peak * du^2 means a peak was passed as energy."""
        peak = 3.0
        du = 0.25
        rep = self._proc(input_energy=peak * du**2, du=du).photometry(
            telescope_peak=peak
        )
        assert any("telescope_peak" in w for w in rep.warnings)

    def test_clean_setup_reports_no_warnings(self):
        rep = self._proc(input_energy=1.0, du=0.25).photometry(telescope_peak=0.04)
        assert rep.warnings == ()

    def test_chromatic_reports_per_band(self):
        wls = jnp.array([500.0, 600.0])
        e_stack = jnp.zeros((2, 4, 4), dtype=complex)
        key = jax.random.PRNGKey(0)
        g_stack = jax.random.normal(key, (2, 2, 4, 4, 2)) @ jnp.array([1.0, 1j])
        proc = _process(
            FocalResponse(
                e_stack,
                g_stack,
                speckle_grid((e_stack).shape[-2:], 0.25, 1000.0),
                jnp.array([1.0, 2.0]),
                wavelengths_nm=wls,
                wavelength_law=None,
            ),
            1.0,
        )
        rep = proc.photometry()
        assert np.asarray(rep.input_energy).shape == (2,)
        assert np.asarray(rep.e_nom_flux_fraction).shape == (2,)


@pytest.mark.parametrize("view", ["n_eff", "impropriety"])
def test_dark_band_pair(view):
    """Zero light supplies no independent channels or improper component."""
    cb = _chromatic_process(coherent=False).cross_band_moments()
    dark = jax.tree.map(jnp.zeros_like, cb)
    np.testing.assert_array_equal(getattr(dark, view)(), 0.0)


@pytest.mark.parametrize("view", ["n_eff", "impropriety"])
def test_faint_light_in_32_bits_has_the_same_ratios(view):
    """Fails if a ratio squares the light of a dark hole, 1e-24, to nothing."""
    cb = _chromatic_process(coherent=False).cross_band_moments()

    def narrow(size):
        single = {False: jnp.float32, True: jnp.complex64}
        return jax.tree.map(
            lambda x: (size * x).astype(single[jnp.iscomplexobj(x)]), cb
        )

    bright, faint = (getattr(narrow(size), view)() for size in (1.0, 1e-24))
    np.testing.assert_allclose(faint, bright, rtol=1e-5)
