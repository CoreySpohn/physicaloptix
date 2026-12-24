"""How the modes of a wavefront wander, and the closed forms of the light they make."""

from dataclasses import replace
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import TEST_FRAME, speckle_grid
from hwoutils.numerics import roundoff
from hwoutils.testing import ulps
from optixstuff import FocalResponse
from scipy.integrate import quad
from scipy.stats import norm
from test_error_budget_registry import register

from physicaloptix.core.grid import grid_axis
from physicaloptix.linearize import linearize
from physicaloptix.speckle import (
    SpeckleProcess,
    ou_exposure_neff,
)

float64_only = pytest.mark.float64_only(reason="a history is one of float64 times")

_DIMS, _M = 8, 3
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


class TestSpeckleProcess:
    """The parameter object, and the histories that it draws."""

    def _process(self, **kwargs):
        from physicaloptix import SpeckleProcess

        k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(1), 4)
        e_nom = jax.random.normal(k1, (_DIMS, _DIMS)) + 1j * jax.random.normal(
            k2, (_DIMS, _DIMS)
        )
        g = jax.random.normal(k3, (_M, _DIMS, _DIMS)) + 1j * jax.random.normal(
            k4, (_M, _DIMS, _DIMS)
        )
        response = FocalResponse(
            e_nom[None],
            g[None],
            speckle_grid((_DIMS, _DIMS), reference=1000.0),
            jnp.asarray([_e_in(10.0)]),
            wavelengths_nm=jnp.asarray([1000.0]),
            wavelength_law="opd",
        )
        defaults = dict(response=response, per_mode_rms=0.1, knee_hz=1e-4)
        defaults.update(kwargs)
        return SpeckleProcess(**defaults)

    @float64_only
    def test_a_draw_is_the_cosine_sum_of_its_lines(self):
        """Fails if a line loses its phase, its mode or its frequency, or time shifts.

        The amplitudes and phases of a seeded draw are stored, for both kinds of draw.
        Their sum of cosines is worked out here at uneven times. Allow four roundings
        of the largest phase, and that of a few hundred turns is 2e3.
        """
        path = Path(__file__).parent / "data" / "speckle_draw_reference.npz"
        process, times = self._process(), np.array([-3e4, 0.0, 11.0, 4e4])
        hertz = np.asarray(process.frequencies_hz())
        with np.load(path) as stored:
            for renormalize in (True, False):
                size, phase = (
                    stored[f"float64/{name}_{renormalize}"]
                    for name in ("amplitudes", "phases")
                )
                turns = 2 * np.pi * hertz * times[:, None, None] + phase
                history = process.draw(
                    jax.random.PRNGKey(11), times, renormalize=renormalize
                )
                np.testing.assert_allclose(
                    history.nm,
                    np.sum(size * np.cos(turns), axis=-1),
                    rtol=0,
                    atol=np.sum(size, axis=-1).max() * 4 * np.spacing(2e3),
                )
        assert history.held == "linear" and history.names == process.response.names

    @float64_only
    def test_one_key_is_one_path(self):
        """Fails if the times asked for change the path, or a key does not."""
        process, key = self._process(), jax.random.PRNGKey(3)
        coarse = process.draw(key, jnp.arange(0.0, 9e4, 3e3))
        fine = process.draw(key, jnp.arange(0.0, 9e4, 1e3))
        np.testing.assert_allclose(fine.nm[::3], coarse.nm, rtol=0, atol=1e-12)
        other = process.draw(jax.random.PRNGKey(4), coarse.times_s)
        assert np.abs(other.nm - coarse.nm).max() > 0.1 * process.per_mode_rms[0]

    @float64_only
    @pytest.mark.parametrize("knee_hz", [1e-3, (1e-2, 1e-4, 1e-3)])
    def test_the_rms_is_that_of_the_whole_path(self, knee_hz):
        """Fails if a draw is scaled to the times that it is asked for.

        Over 20000 random times in a hundred turns of the slowest line the mean square
        of each mode is that of the budget, to 1 percent by chance (4 sigma allowed),
        and in the Gaussian draws it scatters by 16 percent. A table that lasts one
        memory has another rms in every draw.
        """
        rms = jnp.array([0.05, 0.1, 0.2])
        process = _small_process(knee_hz=jnp.asarray(knee_hz), per_mode_rms=rms)
        slowest = float(process.frequencies_hz().min())
        times = np.sort(np.random.default_rng(0).uniform(0, 100 / slowest, 20000))
        keys = jax.random.split(jax.random.PRNGKey(5), 6)

        def powers(times, renormalize):
            nm = [process.draw(k, times, renormalize=renormalize).nm for k in keys]
            return np.mean(np.square(nm), axis=1) / np.square(rms)

        np.testing.assert_allclose(powers(times, True), 1.0, atol=0.04)
        assert powers(times, False).std() > 0.1
        memory = 1 / (2 * np.pi * np.max(knee_hz))
        assert powers(np.linspace(0, memory, 50), True).std() > 0.2

    def test_psd_shape(self):
        """PSD is flat below the knee and falls with the given slope above it."""
        proc = self._process(knee_hz=1e-3, slope=-2.0)
        f = proc.frequencies_hz()
        psd = proc.psd(f)
        assert f.shape == psd.shape
        assert jnp.all(jnp.diff(psd) < 0)
        # Two decades above the knee, the -2 slope has fallen by ~1e-4.
        hi = proc.psd(jnp.asarray(1e-1))
        assert hi < 2e-4

    def test_from_decorrelation_matches_knee(self):
        from physicaloptix import SpeckleProcess

        proc = self._process()
        proc2 = SpeckleProcess.from_decorrelation(
            FocalResponse(
                proc.response.e_nom,
                proc.response.G,
                speckle_grid((proc.response.e_nom).shape[-2:], 0.25, 1000.0),
                proc.response.input_energy,
                wavelengths_nm=jnp.asarray([1000.0]),
                wavelength_law="opd",
            ),
            decorr_hours=10.0,
            total_rms=0.3,
        )
        tau_s = 10.0 * 3600.0
        # knee_hz broadcasts to (m,) now (per-mode timescales are expressible).
        assert proc2.knee_hz.shape == (_M,)
        assert jnp.allclose(proc2.knee_hz, 1.0 / (2.0 * jnp.pi * tau_s))
        assert jnp.allclose(proc2.per_mode_rms, 0.3 / jnp.sqrt(_M))

    def test_mode_count_mismatch_raises(self):
        import pytest

        with pytest.raises(ValueError):
            self._process(per_mode_rms=jnp.ones(_M + 1))


def _small_process(m=_M, dims=_DIMS, **kwargs):
    """A reproducible small SpeckleProcess; kwargs override the defaults."""
    from physicaloptix import SpeckleProcess

    k1, k2, k3, k4 = jax.random.split(jax.random.PRNGKey(0), 4)
    e_nom = jax.random.normal(k1, (dims, dims)) + 1j * jax.random.normal(
        k2, (dims, dims)
    )
    g = jax.random.normal(k3, (m, dims, dims)) + 1j * jax.random.normal(
        k4, (m, dims, dims)
    )
    response = FocalResponse(
        e_nom[None],
        g[None],
        speckle_grid((dims, dims), reference=1000.0),
        jnp.asarray([_e_in(10.0)]),
        wavelengths_nm=jnp.asarray([1000.0]),
        wavelength_law="opd",
    )
    defaults = dict(per_mode_rms=0.1, knee_hz=1e-4)
    defaults.update(kwargs)
    return SpeckleProcess(response, **defaults)


class TestPerModePSD:
    """Phase 1: per-mode temporal PSDs (knee_hz / slope broadcast to (m,))."""

    def test_scalar_knee_equals_equal_array_knees(self):
        """A scalar knee and an (m,) array of that same knee are the SAME
        process: one shared 1D grid with the same weights."""
        scalar = _small_process(knee_hz=1e-4)
        array = _small_process(knee_hz=jnp.full(_M, 1e-4))
        assert scalar.per_mode_freq is False
        assert array.per_mode_freq is False
        assert scalar.frequencies_hz().shape == (scalar.n_freq,)
        assert jnp.array_equal(scalar.frequencies_hz(), array.frequencies_hz())
        assert jnp.array_equal(scalar.line_weights(), array.line_weights())

    def test_distinct_knees_give_per_mode_grids(self):
        """Distinct per-mode knees -> an (m, f) grid, one straddling each knee."""
        knees = [1e-2, 1e-4, 1e-3]
        proc = _small_process(knee_hz=jnp.array(knees))
        assert proc.per_mode_freq is True
        f = proc.frequencies_hz()
        assert f.shape == (_M, proc.n_freq)
        for k, knee in enumerate(knees):
            assert float(f[k].min()) < knee < float(f[k].max())

    @float64_only
    def test_fast_knee_decorrelates_before_slow_knee(self):
        """The fast-knee mode loses correlation at a lag where the slow-knee
        mode is still correlated -- each mode drifts on its own timescale."""
        knee_fast, knee_slow = 1e-2, 1e-4
        proc = _small_process(m=2, knee_hz=jnp.array([knee_fast, knee_slow]))
        # 1/(2 pi knee_fast) = 16 s << lag << 1/(2 pi knee_slow) = 1592 s.
        lag = 200.0
        keys = jax.random.split(jax.random.PRNGKey(0), 4000)

        times = jnp.array([0.0, lag])
        eps = jax.vmap(lambda key: proc.draw(key, times).nm)(keys)  # (N, 2, 2)
        e0, elag = eps[:, 0], eps[:, 1]
        autocorr = jnp.mean(e0 * elag, axis=0) / proc.per_mode_rms**2
        assert abs(float(autocorr[0])) < 0.4  # fast: decorrelated (measured -0.18)
        assert float(autocorr[1]) > 0.85  # slow: still correlated (measured 0.98)
        assert float(autocorr[1]) > float(autocorr[0])


class TestTemporalKernel:
    """The synthesized temporal kernel is the PSD's transform (upgrades #7).

    The spectral synthesis draws lines on a LOG grid, so the coefficient of
    line j must carry the quadrature element ``S(f_j) df_j``. Weighting by the
    bare ordinate ``S(f_j)`` instead synthesizes ``S(f) / f``, which
    decorrelates far too slowly -- the bug these tests pin.
    """

    # slope=-2 is a Lorentzian PSD, whose transform is the OU kernel
    # exp(-2 pi knee tau); knee = 1 / (2 pi tau_c) is exactly what
    # from_decorrelation is asked for, so tau_c is the natural lag unit.
    KNEE = 1e-3
    TAU_C = 1.0 / (2.0 * np.pi * KNEE)

    def _lorentzian(self, lags):
        return np.exp(-2.0 * np.pi * self.KNEE * np.asarray(lags))

    def test_autocorrelation_matches_the_lorentzian(self):
        """Trapezoid weighting reproduces exp(-tau / tau_c) to about a percent
        over the lags the grid is built to span (out to ~1 decorrelation
        time), which is what makes `from_decorrelation(tau)` mean tau."""
        proc = _small_process(knee_hz=self.KNEE)
        lags = jnp.array([0.1, 0.25, 0.5, 1.0]) * self.TAU_C
        rho = np.asarray(proc.autocorrelation(lags))[0]
        assert np.allclose(rho, self._lorentzian(lags), atol=0.015)

    @float64_only
    def test_autocorrelation_predicts_the_drawn_ensemble(self):
        """The closed-form rho is the kernel the DRAWS actually realize, not
        an independent formula: an ensemble two-time correlation matches it."""
        proc = _small_process(m=2, knee_hz=self.KNEE)
        lags = jnp.array([0.25, 1.0]) * self.TAU_C
        keys = jax.random.split(jax.random.PRNGKey(0), 4000)

        times = jnp.array([0.0, *lags.tolist()])
        eps = jax.vmap(lambda key: proc.draw(key, times).nm)(keys)  # (N, 1 + n_lags, m)
        measured = jnp.mean(eps[:, :1] * eps[:, 1:], axis=0) / proc.per_mode_rms**2
        predicted = proc.autocorrelation(lags, renormalized=True)  # (m, n_lags)
        # Unit-variance Gaussian modes: the product of two samples with
        # correlation rho has variance 1 + rho^2. The level is shared by cells.
        decision = register("speckle autocorrelation", tails=2, level=1e-4)
        z = norm.isf(decision.tail_level / predicted.size)
        n = eps.shape[0]
        tolerance = z * jnp.sqrt((1.0 + predicted.T**2) / n)
        assert jnp.all(jnp.abs(measured.T - predicted) <= tolerance)

    def test_equal_time_statistics_are_unchanged(self):
        """The line weights are normalized to the per-mode rms, so changing
        them retunes the temporal kernel WITHOUT moving any equal-time
        quantity -- the moments self-oracle is untouched by this fix."""
        fixed = _small_process(knee_hz=self.KNEE)
        other_grid = _small_process(knee_hz=self.KNEE, decades_below=0.7)
        a, b = fixed.moments(), other_grid.moments()
        assert jnp.allclose(a.mean_map, b.mean_map)
        assert jnp.allclose(a.var_map, b.var_map)

    def test_rho_is_one_at_zero_lag(self):
        """A normalization check that holds for any weighting or grid."""
        for proc in (
            _small_process(knee_hz=self.KNEE),
            _small_process(knee_hz=jnp.array([1e-2, 1e-4, 1e-3])),
        ):
            rho = proc.autocorrelation(0.0)
            assert rho.shape == (_M,)
            assert jnp.allclose(rho, 1.0)

    def test_line_weights_carry_the_grid_spacing(self):
        """Trapezoid weighting multiplies the ordinate by trapezoid widths, which on
        a log grid grow with f -- so the two weightings differ by a factor
        proportional to f, not by a constant. Floating-point: multiplying and
        dividing by the PSD and forming the midpoint need four roundings.
        In logspace, endpoint arithmetic and base-ten exponentiation can
        perturb each log coordinate by four eps at its exponent scale.
        """
        proc = _small_process(knee_hz=self.KNEE)
        f = np.asarray(proc.frequencies_hz())
        ratio = np.asarray(proc.line_weights()[0]) / np.asarray(proc.psd(f))
        assert proc.line_weights().shape == (_M, proc.n_freq)
        # The ratio IS df_j: the independently computed trapezoid widths.
        half = 0.5 * np.diff(f)
        df = np.concatenate([[half[0]], half[1:] + half[:-1], [half[-1]]])
        np.testing.assert_allclose(ratio, df, rtol=ulps(4, f.dtype.type(1)), atol=0)
        # On a log grid those widths are proportional to f in the interior,
        # so the two weightings differ by a factor that grows across the
        # band rather than by a constant.
        log_step = np.log(f[-1] / f[0]) / (len(f) - 1)
        expected = np.sinh(log_step)
        # A perturbation to log(f) is a relative perturbation to f;
        # the subtraction in df/f has absolute error on that scale.
        log_scale = f.dtype.type(max(1.0, np.max(np.abs(np.log(f)))))
        np.testing.assert_allclose(
            ratio[1:-1] / f[1:-1], expected, rtol=0, atol=ulps(8, log_scale)
        )

    def test_per_mode_grids_get_per_mode_kernels(self):
        """Each mode's kernel follows its OWN knee on the per-mode grid path."""
        knees = [1e-2, 1e-4]
        proc = _small_process(m=2, knee_hz=jnp.array(knees))
        for k, knee in enumerate(knees):
            tau_c = 1.0 / (2.0 * np.pi * knee)
            lags = jnp.array([0.25, 1.0]) * tau_c
            rho = np.asarray(proc.autocorrelation(lags))[k]
            assert np.allclose(
                rho, np.exp(-2.0 * np.pi * knee * np.asarray(lags)), atol=0.02
            )


def _oracle_process(coherent, m=6, dims=8):
    """The Phase-2 self-oracle problem: mixed-rms G from rng(0), 8x8 grid."""
    from physicaloptix import SpeckleProcess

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
    return SpeckleProcess(response, per_mode_rms=rms, knee_hz=1e-3)


class TestMoments:
    """Phase 2: moments() self-oracle and renormalize=False Gaussian draws.

    Statistical gate: for N iid draws the per-pixel mean estimator has standard
    error sqrt(Var/N) and the variance estimator sqrt((m4 - (N-3)/(N-1) Var^2)/N)
    (both measured from the ensemble, so the gate self-calibrates). We assert at
    5x the standard error; at N = 20000 the measured worst-case z-scores are ~2.7.
    """

    @float64_only
    @pytest.mark.parametrize("coherent", [False, True])
    def test_moments_ensemble_self_oracle(self, coherent):
        """renormalize=False ensemble mean/variance == the closed-form
        improper-Gaussian moments (exact for Gaussian modal coefficients)."""
        proc = _oracle_process(coherent)
        mom = proc.moments()
        n = 20000
        keys = jax.random.split(jax.random.PRNGKey(0), n)

        @jax.jit
        def deltas_of(keys):
            nm = jax.vmap(lambda k: proc.draw(k, _PAIR_S, renormalize=False).nm[0])
            return _delta(proc, nm(keys))[:, 0]

        deltas = deltas_of(keys)  # (n, 8, 8)
        mean_meas = deltas.mean(0)
        var_meas = deltas.var(0)
        m4 = jnp.mean((deltas - mean_meas) ** 4, axis=0)
        se_mean = jnp.sqrt(var_meas / n)
        se_var = jnp.sqrt((m4 - (n - 3) / (n - 1) * var_meas**2) / n)
        assert jnp.all(jnp.abs(mean_meas - mom.mean_map) < 5.0 * se_mean)
        assert jnp.all(jnp.abs(var_meas - mom.var_map) < 5.0 * se_var)

    @float64_only
    def test_renormalize_true_kurtosis_deficit_closes(self):
        """renormalize=True is sub-Gaussian: the ensemble speckle-speckle
        variance falls short of the Gaussian moments() by the measured per-mode
        excess kurtosis, and the kappa-corrected form closes the gap.

        No still field isolates the speckle-speckle term (the heterodyne term
        needs only second moments and takes no correction).
        """
        proc = _oracle_process(coherent=False)
        mom = proc.moments()  # (Gamma^2 + |P|^2) / norm^2
        n = 20000
        keys = jax.random.split(jax.random.PRNGKey(0), n)

        @jax.jit
        def ensemble(keys):
            eps = jax.vmap(lambda key: proc.draw(key, _PAIR_S).nm[0])(keys)
            return _delta(proc, eps)[:, 0], eps

        deltas, eps = ensemble(keys)  # (n, 8, 8), (n, m)
        var_meas = deltas.var(0)

        ek = eps - eps.mean(0)
        kappa = jnp.mean(ek**4, axis=0) / jnp.mean(ek**2, axis=0) ** 2 - 3.0
        assert jnp.all(kappa < 0)  # sub-Gaussian

        rms2 = proc.per_mode_rms**2
        correction = (
            jnp.einsum(
                "k,kyx->yx",
                kappa * rms2**2,
                jnp.abs(proc.response.G[0]) ** 4 * proc.response.grid.pixel_area**2,
            )
            / proc.response.input_energy**2
        )
        corrected = mom.var_map + correction
        # the deficit is real: the Gaussian form overpredicts on average
        assert float(var_meas.mean()) < float(mom.var_map.mean())
        m4 = jnp.mean((deltas - deltas.mean(0)) ** 4, axis=0)
        se_var = jnp.sqrt((m4 - (n - 3) / (n - 1) * var_meas**2) / n)
        assert jnp.all(jnp.abs(var_meas - corrected) < 6.0 * se_var)

    def test_renormalization_kurtosis_equal_weights_law(self):
        """Equal line weights give the uniform-sphere renormalization
        kurtosis -9/(2 (F + 2)) exactly (the quadrature must hit it to well
        under a percent).

        Fails if the renormalized draw loses its uniform-sphere law.
        Exact-algebra basis: two endpoints have equal trapezoid widths;
        a flat PSD therefore gives F=2 equal powers. The 1e-3 tolerance
        bounds the finite log-grid quadrature error.
        """
        from physicaloptix import SpeckleProcess

        rng = np.random.default_rng(0)
        e_nom = jnp.asarray(
            rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
        )
        g = jnp.asarray(
            rng.standard_normal((3, 4, 4)) + 1j * rng.standard_normal((3, 4, 4))
        )
        flat = SpeckleProcess(
            FocalResponse(
                e_nom[None],
                g[None],
                speckle_grid((e_nom).shape[-2:], 0.25, 1000.0),
                jnp.asarray([_e_in(1.0)]),
                wavelengths_nm=jnp.asarray([1000.0]),
                wavelength_law="opd",
            ),
            per_mode_rms=0.1,
            knee_hz=1e-3,
            slope=0.0,
            n_freq=2,
        )
        kappa = flat.renormalization_kurtosis()
        assert kappa.shape == (3,)
        assert jnp.allclose(kappa, -9.0 / (2.0 * (2 + 2)), rtol=1e-3)

    @float64_only
    def test_renormalization_kurtosis_matches_ensemble(self):
        """The closed-form kappa matches the measured renormalize=True modal
        kurtosis, and moments(renormalized=True) closes the variance gap the
        Gaussian form leaves."""
        proc = _oracle_process(coherent=False)
        kappa_closed = proc.renormalization_kurtosis()
        n = 20000
        keys = jax.random.split(jax.random.PRNGKey(0), n)

        @jax.jit
        def ensemble(keys):
            eps = jax.vmap(lambda key: proc.draw(key, _PAIR_S).nm[0])(keys)
            return _delta(proc, eps)[:, 0], eps

        deltas, eps = ensemble(keys)
        ek = eps - eps.mean(0)
        kappa_meas = jnp.mean(ek**4, axis=0) / jnp.mean(ek**2, axis=0) ** 2 - 3.0
        se_mean = float(np.sqrt(24.0 / (n * eps.shape[1])))
        assert abs(float(kappa_meas.mean() - kappa_closed.mean())) < 5.0 * se_mean

        # the closed-form correction closes the per-pixel variance at the same
        # self-calibrated 6 se gate the measured-kappa deficit test uses
        var_meas = deltas.var(0)
        m4 = jnp.mean((deltas - deltas.mean(0)) ** 4, axis=0)
        se_var = jnp.sqrt((m4 - (n - 3) / (n - 1) * var_meas**2) / n)
        corrected = proc.moments(renormalized=True).var_map
        assert float(var_meas.mean()) < float(proc.moments().var_map.mean())
        assert jnp.all(jnp.abs(var_meas - corrected) < 6.0 * se_var)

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


class TestExposureNeff:
    """Closed-form exposure averaging: how many independent realizations a
    frame integrates over (upgrades #6).

    The window transform of each spectral line is exact, so this needs no
    quadrature and no ensemble -- but it must agree with both, which is what
    these pin.
    """

    KNEE = 1e-3
    TAU_C = 1.0 / (2.0 * np.pi * KNEE)

    def test_a_short_exposure_freezes_the_field(self):
        """Far inside the decorrelation time an exposure averages over ONE
        realization, so an instant IS the exposure."""
        proc = _small_process(knee_hz=self.KNEE)
        neff = np.asarray(proc.exposure_neff(1e-3 * self.TAU_C))
        np.testing.assert_allclose(neff, 1.0, rtol=1e-3)

    def test_zero_exposure_is_exactly_one(self):
        proc = _small_process(knee_hz=self.KNEE)
        np.testing.assert_allclose(np.asarray(proc.exposure_neff(0.0)), 1.0, rtol=1e-12)

    def test_grows_with_exposure(self):
        proc = _small_process(knee_hz=self.KNEE)
        exposures = jnp.array([1.0, 10.0, 100.0]) * self.TAU_C
        neff = np.asarray(proc.exposure_neff(exposures))[0]
        assert np.all(np.diff(neff) > 0.0)
        assert neff[-1] > 5.0

    def test_matches_quadrature_of_its_own_autocorrelation(self):
        """The closed form is the exact integral of the SAME kernel
        ``autocorrelation`` reports, so the two cannot drift apart."""
        proc = _small_process(knee_hz=self.KNEE)
        for exposure in (0.5 * self.TAU_C, 5.0 * self.TAU_C, 50.0 * self.TAU_C):
            lags = np.linspace(0.0, exposure, 20001)
            rho = np.asarray(proc.autocorrelation(jnp.asarray(lags)))[0]
            reduction = 2.0 * np.trapezoid((exposure - lags) * rho, lags) / exposure**2
            closed = 1.0 / float(np.asarray(proc.exposure_neff(exposure))[0])
            assert closed == pytest.approx(reduction, rel=2e-4)

    @float64_only
    def test_matches_the_drawn_ensemble(self):
        """The predicted variance suppression is what sub-stepped averaging
        of actual draws delivers."""
        proc = _small_process(knee_hz=self.KNEE)
        exposure = 20.0 * self.TAU_C
        times = jnp.asarray(np.linspace(0.0, exposure, 400))

        keys = jax.random.split(jax.random.PRNGKey(3), 3000)

        def trajectory(key):
            return proc.draw(key, times, renormalize=False).nm

        # Bound the temporary (draw, time, mode, frequency) phase array.
        eps = jax.lax.map(trajectory, keys, batch_size=100)  # (n, t, m)
        measured = np.asarray(eps.mean(axis=1).var(axis=0) / eps[:, 0, :].var(axis=0))
        predicted = 1.0 / np.asarray(proc.exposure_neff(exposure))
        np.testing.assert_allclose(measured, predicted, rtol=0.12)

    def test_per_mode_timescales_give_per_mode_neff(self):
        """A fast mode averages over many realizations in the same exposure a
        slow mode barely moves during."""
        proc = _small_process(knee_hz=jnp.array([1e-2, 1e-4, 1e-3]))
        neff = np.asarray(proc.exposure_neff(500.0))
        assert neff[0] > neff[2] > neff[1]
        assert neff[0] > 10.0  # tau 16 s: the exposure spans ~31 of them
        assert neff[1] < 1.2  # tau 1592 s: barely moves, still near-frozen

    def test_agrees_with_the_exact_ou_form_where_the_kernel_is_faithful(self):
        """slope=-2 names a Lorentzian PSD, whose exact averaging factor is
        ``2(u - 1 + e^-u) / u^2`` at ``u = T / tau``. The synthesis reproduces
        it over the lags its kernel is faithful over -- the same window the
        autocorrelation tests pin."""
        proc = _small_process(knee_hz=self.KNEE)
        for fraction in (0.1, 0.31, 1.0):
            u = fraction
            exact = u**2 / (2.0 * (u - 1.0 + np.exp(-u)))
            got = float(np.asarray(proc.exposure_neff(fraction * self.TAU_C))[0])
            assert got == pytest.approx(exact, rel=0.01)

    def test_long_exposures_inherit_the_finite_line_artifact(self):
        """A KNOWN LIMIT, pinned rather than hidden. The line sum's kernel
        stops decaying past a few decorrelation times, so its integrated
        variance reduction drifts from the Lorentzian it names: still within
        10 percent at 10 tau, but 2x optimistic by 100 tau. This number is the
        exact N_eff OF THIS SYNTHESIS; where the two disagree it is the
        synthesis, not the formula, that departs from the intended process, and
        long-exposure work wants an exact trajectory instead."""
        proc = _small_process(knee_hz=self.KNEE)

        def exact(u):
            return u**2 / (2.0 * (u - 1.0 + np.exp(-u)))

        at_ten = float(np.asarray(proc.exposure_neff(10.0 * self.TAU_C))[0])
        at_hundred = float(np.asarray(proc.exposure_neff(100.0 * self.TAU_C))[0])
        assert at_ten == pytest.approx(exact(10.0), rel=0.10)
        assert at_hundred > 2.0 * exact(100.0)

    def test_broadcasts_over_an_exposure_array(self):
        """Fails if a shared spectrum loses a time axis or swaps modes and times."""
        proc = _small_process(knee_hz=self.KNEE)
        times = jnp.array([1.0, 10.0, 100.0])
        neff = proc.exposure_neff(times)
        assert neff.shape == (_M, 3)
        mixed = _small_process(knee_hz=jnp.array([1e-2, self.KNEE, 1e-4]))
        for name in ("autocorrelation", "exposure_neff"):
            shared = getattr(proc, name)(times[:, None])
            per_mode = getattr(mixed, name)(times[:, None])
            # The two reduction layouts sum the same frequency lines.
            expected = np.broadcast_to(np.asarray(per_mode[1]), (_M, 3, 1))
            np.testing.assert_allclose(
                shared, expected, rtol=0, atol=ulps(proc.n_freq, np.max(abs(expected)))
            )


class TestRealizedSpectrum:
    """The realized time series carries the spectral power the spec asks for.

    Every other temporal test reads the kernel through ``autocorrelation``,
    which is computed from the same line weights the draw uses -- so it cannot
    catch an error in how those weights become a time series. This is the
    independent route: draw, evaluate ``eps(t)`` on a uniform grid, and compare
    the cumulative spectral distribution of its periodogram against the
    cumulative line weights. It exercises placement, weighting, the phase draw
    and the evaluation end to end.
    """

    KNEE = 1e-3
    N_T = 8192
    DT = 2.0
    N_DRAWS = 24

    def _freqs(self):
        return np.fft.rfftfreq(self.N_T, self.DT)

    def _realized_csdf(self, proc):
        times = jnp.arange(self.N_T) * self.DT
        cumulative = []
        for key in jax.random.split(jax.random.PRNGKey(0), self.N_DRAWS):
            series = np.array(proc.draw(key, times, renormalize=False).nm)[:, 0]
            power = np.abs(np.fft.rfft(series - series.mean())) ** 2
            cumulative.append(np.cumsum(power) / power.sum())
        return np.mean(cumulative, axis=0)

    def _intended_csdf(self, proc):
        lines = np.asarray(proc.frequencies_hz())
        weights = np.asarray(proc.line_weights())[0]
        order = np.argsort(lines)
        return np.interp(
            self._freqs(),
            lines[order],
            np.cumsum(weights[order]) / weights.sum(),
            left=0.0,
            right=1.0,
        )

    @float64_only
    def test_periodogram_follows_the_specified_spectrum(self):
        proc = _small_process(knee_hz=self.KNEE)
        deviation = np.abs(self._realized_csdf(proc) - self._intended_csdf(proc)).max()
        # Measured 0.048: the floor is the finite record (its resolution is
        # coarser than the lowest lines) plus spectral leakage, not an error.
        assert deviation < 0.10

    @float64_only
    def test_it_separates_the_density_weighting_from_its_absence(self, monkeypatch):
        """Fails if the spectral check accepts a bare-PSD weighting mutant.

        Mutation basis: omitting trapezoid widths integrates S(f)/f on
        this log grid, well outside the periodogram's 0.10 CDF allowance.
        """
        proc = _small_process(knee_hz=self.KNEE)
        spec = self._intended_csdf(proc)
        monkeypatch.setattr("physicaloptix.speckle.trapezoid_weights", jnp.ones_like)
        assert np.abs(self._realized_csdf(proc) - spec).max() > 0.30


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
    def test_from_decorrelation_chromatic_mode_count(self):
        """The budget split must divide by sqrt(m), not sqrt(w)."""
        w, m, n = 3, 4, 16
        key = jax.random.PRNGKey(0)
        e_nom = jnp.zeros((w, n, n), dtype=complex)
        g = jax.random.normal(key, (w, m, n, n, 2)) @ jnp.array([1.0, 1j])
        proc = SpeckleProcess.from_decorrelation(
            FocalResponse(
                e_nom,
                g,
                speckle_grid((e_nom).shape[-2:], 0.25, 1000.0),
                jnp.full((e_nom.shape[0],), _UNIT_E_IN),
                wavelengths_nm=jnp.array([500.0, 550.0, 600.0]),
                wavelength_law=None,
            ),
            decorr_hours=10.0,
            total_rms=0.3,
        )
        assert proc.per_mode_rms.shape == (m,)
        np.testing.assert_allclose(proc.per_mode_rms, 0.3 / jnp.sqrt(m))

    def test_moments_raises_on_chromatic(self):
        w, m, n = 3, 4, 16
        key = jax.random.PRNGKey(0)
        e_nom = jnp.zeros((w, n, n), dtype=complex)
        g = jax.random.normal(key, (w, m, n, n, 2)) @ jnp.array([1.0, 1j])
        proc = SpeckleProcess(
            FocalResponse(
                e_nom,
                g,
                speckle_grid((e_nom).shape[-2:], 0.25, 1000.0),
                jnp.full((e_nom.shape[0],), _UNIT_E_IN),
                wavelengths_nm=jnp.array([500.0, 550.0, 600.0]),
                wavelength_law=None,
            ),
            100.0,
            1e-4,
        )
        with pytest.raises(NotImplementedError, match="monochromatic"):
            proc.moments()

    def test_rejects_chromatic_wavelengths_with_mono_layout(self):
        m, n = 4, 16
        key = jax.random.PRNGKey(0)
        e_nom = jnp.zeros((n, n), dtype=complex)
        g = jax.random.normal(key, (m, n, n, 2)) @ jnp.array([1.0, 1j])
        with pytest.raises(ValueError, match="chromatic ingredients"):
            SpeckleProcess(
                FocalResponse(
                    e_nom[None],
                    g[None],
                    speckle_grid((e_nom).shape[-2:], 0.25, 1000.0),
                    jnp.asarray([_UNIT_E_IN]),
                    wavelengths_nm=jnp.asarray([1000.0]),
                    wavelength_law="opd",
                ),
                100.0,
                1e-4,
                wavelengths_nm=jnp.array([500.0, 550.0]),
            )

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
        jnp.full((e.shape[0],), _e_in(1.0)),
        wavelengths_nm=jnp.array(_CROSS_WLS),
        wavelength_law=None,
    )
    return SpeckleProcess(response if coherent else _halo(response), 1.0, 1e-3)


def _cross_band_covariance_scale(proc, equal_time):
    """Bound the absolute covariance terms using equal-time modal power."""
    gamma = np.real(np.einsum("iiyx->iyx", np.asarray(equal_time.gamma_pixel_map)))
    bound = np.sqrt(gamma[:, None] * gamma[None, :])
    e, _ = proc.response.per_pixel()
    norm = proc.response.input_energy[0]
    return (2 * bound**2 + 4 * np.abs(e[:, None] * e[None, :]) * bound) / norm**2


class TestCrossBandMoments:
    """The exact joint two-wavelength law, validated against moments() and MC."""

    _WLS = _CROSS_WLS

    @pytest.mark.parametrize("coherent", [True, False])
    @pytest.mark.parametrize("renormalized", [True, False])
    def test_diagonal_matches_moments(self, coherent, renormalized):
        """Band-diagonal blocks reproduce the per-channel monochromatic moments.

        Kernels budget two paths of two products, the complex dot and pixel
        conversion. Variance adds the squares, heterodyne, normalization and
        optional kurtosis. Use Gamma for kernel cancellation and the sum of
        absolute variance terms for covariance cancellation.

        Args:
            coherent: Include the nominal-field cross term.
            renormalized: Include the per-draw RMS correction.
        """
        proc = _chromatic_process(coherent)
        cbm = proc.cross_band_moments(renormalized=renormalized)
        for i in range(len(self._WLS)):
            mono = SpeckleProcess(
                FocalResponse(
                    proc.response.e_nom[i : i + 1],
                    proc.response.G[i : i + 1],
                    speckle_grid((proc.response.e_nom[i]).shape[-2:], 0.25, 1000.0),
                    jnp.asarray([_e_in(1.0)]),
                    wavelengths_nm=jnp.asarray([1000.0]),
                    wavelength_law="amplitude",
                ),
                proc.per_mode_rms,
                proc.knee_hz,
            ).moments(renormalized=renormalized)
            gamma = mono.gamma_pixel_map
            e_pixel, g_pixel = proc.response.per_pixel()
            norm = proc.response.input_energy[i]
            m = g_pixel.shape[1]
            var_scale = 2 * gamma**2
            if coherent:
                var_scale += 4 * jnp.abs(e_pixel[i]) ** 2 * gamma
            if renormalized:
                # The excess kurtosis of a fixed-length projection is >= -2.
                var_scale += 2 * gamma**2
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
            now, later = proc.draw(key, times, renormalize=False).nm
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
        proc = SpeckleProcess(
            FocalResponse(
                e_stack,
                g_stack,
                speckle_grid((e_stack).shape[-2:], 0.25, 1000.0),
                jnp.full((e_stack.shape[0],), _e_in(1.0)),
                wavelengths_nm=jnp.array(self._WLS),
                wavelength_law=None,
            ),
            1.0,
            1e-3,
        )
        cov = proc.cross_band_moments().cov_map
        d = jnp.sqrt(jnp.einsum("iiyx->iyx", cov))
        rho = cov / (d[:, None] * d[None, :])
        np.testing.assert_allclose(
            rho, 1.0, rtol=0, atol=ulps(4 * m + 12, rho.dtype.type(1))
        )

    def test_two_time_kernels_use_the_synthesis_autocorrelation(self):
        """Lag multiplies the kernels by the shared autocorrelation.

        Both complex contractions budget two component operations per mode,
        pixel scaling and lag multiplication at the uncancelled kernel scale
        sqrt(Gamma_ii * Gamma_jj). Mean intensity is lag-independent.
        """
        proc = _chromatic_process(coherent=True)
        tau = 300.0
        r = float(np.asarray(proc.autocorrelation(tau))[0])
        cbm_0 = proc.cross_band_moments()
        cbm_t = proc.cross_band_moments(tau_s=tau)
        diag = np.real(np.einsum("iiyx->iyx", np.asarray(cbm_0.gamma_pixel_map)))
        scale = np.sqrt(diag[:, None] * diag[None, :]) * abs(r)
        n_ops = 2 * (2 * proc.per_mode_rms.size + 6)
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
        n_ops = 2 * (2 * proc.per_mode_rms.size + 14)
        assert np.all(np.abs(jitted(proc) - cbm.cov_map) <= ulps(n_ops, scale))

    def test_guards(self):
        w, m, ny, nx = 3, 4, 1, 12
        key = jax.random.PRNGKey(0)
        g = jax.random.normal(key, (w, m, ny, nx, 2)) @ jnp.array([1.0, 1j])
        mono = SpeckleProcess(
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
            1e-3,
        )
        with pytest.raises(ValueError, match="chromatic"):
            mono.cross_band_moments()
        proc = _chromatic_process(coherent=False)
        with pytest.raises(NotImplementedError, match="equal-time"):
            proc.cross_band_moments(tau_s=10.0, renormalized=True)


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
        proc = SpeckleProcess(
            FocalResponse(
                e_stack,
                g_stack,
                speckle_grid((e_stack).shape[-2:], 0.25, 1000.0),
                jnp.full((e_stack.shape[0],), _e_in(1.0)),
                wavelengths_nm=jnp.array(self._WLS),
                wavelength_law=None,
            ),
            1.0,
            1e-3,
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
        n_ops = 2 * (2 * proc.per_mode_rms.size + 14)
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
        tolerance = ulps(2 * (2 * proc.per_mode_rms.size + 14), scale)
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
            nm = proc.draw(key, _PAIR_S, renormalize=False).nm[0]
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
        mono = SpeckleProcess(
            FocalResponse(
                proc.response.e_nom[:1],
                proc.response.G[:1],
                speckle_grid((proc.response.e_nom[0]).shape[-2:], 0.25, 1000.0),
                jnp.asarray([_e_in(1.0)]),
                wavelengths_nm=jnp.asarray([1000.0]),
                wavelength_law="amplitude",
            ),
            proc.per_mode_rms,
            proc.knee_hz,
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
        return SpeckleProcess(
            FocalResponse(
                e_nom[None],
                g[None],
                speckle_grid((e_nom).shape[-2:], 0.25, 1000.0),
                jnp.asarray([_e_in(1.0)]),
                wavelengths_nm=jnp.asarray([1000.0]),
                wavelength_law="opd",
            ),
            rms,
            1e-3,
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
        return SpeckleProcess(
            FocalResponse(
                e_nom[None],
                g[None],
                speckle_grid((e_nom).shape[-2:], du, 1000.0),
                jnp.asarray([input_energy]),
                wavelengths_nm=jnp.asarray([1000.0]),
                wavelength_law="opd",
            ),
            1.0,
            1e-3,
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
        e_nom = jnp.full((4, 4), 5.0 + 0.0j)
        rep = self._proc(e_nom=e_nom, input_energy=1e-6).photometry()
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
        proc = SpeckleProcess(
            FocalResponse(
                e_stack,
                g_stack,
                speckle_grid((e_stack).shape[-2:], 0.25, 1000.0),
                jnp.array([1.0, 2.0]),
                wavelengths_nm=wls,
                wavelength_law=None,
            ),
            1.0,
            1e-3,
        )
        rep = proc.photometry()
        assert np.asarray(rep.input_energy).shape == (2,)
        assert np.asarray(rep.e_nom_flux_fraction).shape == (2,)


def test_ou_exposure_neff_at_storage_limits():
    """Check extreme scales, the exact zero limit and its analytic tangent.

    The long-exposure oracle uses T / (2*tau). The omitted relative
    correction is at most 2*tau/T, below either lane's roundoff. Eight
    roundings cover mantissa scaling and the divisions, including the
    binary64 closed form at T/tau near ten and the slope 1/(3*tau).
    """
    for tau, exposure in ((1e-40, 0.0), (1.0, 3e38), (0.5, 2e38)):

        def evaluate(t, timescale=tau):
            return ou_exposure_neff(timescale, t)[0]

        expected = 1.0 if exposure == 0 else exposure / (2 * tau)
        for actual in (
            evaluate(exposure),
            evaluate(jnp.asarray(exposure)),
            jax.jit(evaluate)(jnp.asarray(exposure)),
            jax.jit(lambda t=exposure: evaluate(t))(),
        ):
            if exposure == 0:
                assert actual == 1
            else:
                np.testing.assert_allclose(
                    actual, expected, rtol=ulps(8, actual.dtype.type(1)), atol=0
                )

    # The ratio stays near ten even when both input seconds are subnormal.
    tau = 1e-40
    host = 1e-39
    node = jnp.asarray(host)

    def for_short_scale(t):
        return ou_exposure_neff(tau, t)[0]

    for represented, actual in (
        (host, for_short_scale(host)),
        (host, jax.jit(lambda: for_short_scale(host))()),
        (float(node), for_short_scale(node)),
        (float(node), jax.jit(for_short_scale)(node)),
    ):
        ratio = represented / tau
        expected = ratio**2 / (2 * (ratio + np.expm1(-ratio)))
        np.testing.assert_allclose(
            actual, expected, rtol=ulps(8, actual.dtype.type(1)), atol=0
        )

    # This slope fits float32 even though the reciprocal timescale does not.
    def near_zero(t):
        return ou_exposure_neff(1e-39, t)[0]

    zero, one = jnp.asarray(0.0), jnp.asarray(1.0)
    for evaluate in (near_zero, jax.jit(near_zero)):
        _, tangent = jax.jvp(evaluate, (zero,), (one,))
        for actual in (tangent, jax.grad(evaluate)(zero)):
            np.testing.assert_allclose(
                actual, 1 / (3 * 1e-39), rtol=ulps(8, actual.dtype.type(1)), atol=0
            )


def test_ou_exposure_neff_integrates_the_exponential_kernel():
    """Exact-algebra integral checked with float64 quadrature.

    On v=t/T in [0,1], variance reduction is 2*int((1-v)*exp(-T*v/tau)).
    Adaptive host float64 quadrature integrates this positive integrand.
    At u >= 1/8 cancellation amplifies relative errors in expm1 by at
    most 17. Three roundings there plus the ratio and reciprocal give a
    64-eps budget. Below that switch ten Horner steps cost at most 20 eps.
    The zero-exposure derivative is one division and one reciprocal.
    """
    tau = np.array([1.0, 2.0])
    switch = 0.125
    exposures = np.array(
        [
            0,
            1e-8,
            1e-4,
            np.nextafter(switch, 0),
            switch,
            np.nextafter(switch, 1),
            1,
            10,
            1000,
        ]
    )
    u = exposures[None, :] / tau[:, None]

    def reference(ratio):
        value, _ = quad(
            lambda v: 2 * (1 - v) * np.exp(-ratio * v), 0, 1, epsabs=0, epsrel=2e-14
        )
        return 1 / value

    expected = np.vectorize(reference)(u)
    for evaluate in (
        lambda t: ou_exposure_neff(tau, t),
        jax.jit(lambda t: ou_exposure_neff(tau, t)),
    ):
        got = evaluate(exposures)
        np.testing.assert_allclose(
            got, expected, rtol=ulps(64, got.dtype.type(1)), atol=0
        )
    np.testing.assert_array_equal(ou_exposure_neff(tau, 0.0), np.ones(2))
    derivative = jax.grad(lambda t: ou_exposure_neff(2.0, t).sum())(0.0)
    np.testing.assert_allclose(derivative, 1 / 6, rtol=0, atol=ulps(2, derivative))
    with pytest.raises(ValueError, match="positive"):
        ou_exposure_neff(0.0, 1.0)


def test_fitted_knees_have_independent_slopes():
    """Independent fits agree with rebuilding one process per perturbation."""
    proc = _small_process()

    def total(k):
        return eqx.tree_at(lambda p: p.knee_hz, proc, k).autocorrelation(50.0).sum()

    step = 1e-8

    def rebuilt(k):
        return _small_process(knee_hz=k).autocorrelation(50.0).sum()

    reference = [
        (rebuilt(proc.knee_hz + d) - rebuilt(proc.knee_hz - d)) / (2 * step)
        for d in step * jnp.eye(_M)
    ]
    np.testing.assert_allclose(jax.grad(total)(proc.knee_hz), reference, rtol=1e-3)


@pytest.mark.parametrize("exposure", [False, True])
def test_fixed_rms_line_shares(exposure):
    """For two normals the mean shares are proportional to root weights."""
    proc = _small_process(n_freq=2, decades_below=1, decades_above=1)
    f = np.asarray(proc.frequencies_hz())
    root = np.sqrt(np.asarray(proc.line_weights()[0]))
    time = 400.0
    kernel = np.sinc(f * time) ** 2 if exposure else np.cos(2 * np.pi * f * time)
    if exposure:
        got = 1 / proc.exposure_neff(time, renormalized=True)
    else:
        got = proc.autocorrelation(time, renormalized=True)
    np.testing.assert_allclose(got, kernel @ root / root.sum(), atol=1e-6)


@pytest.mark.parametrize("view", ["n_eff", "impropriety"])
def test_dark_band_pair(view):
    """Zero light supplies no independent channels or improper component."""
    cb = _chromatic_process(coherent=False).cross_band_moments()
    dark = jax.tree.map(jnp.zeros_like, cb)
    np.testing.assert_array_equal(getattr(dark, view)(), 0.0)
