"""Analytic anchors for the coating transfer-matrix module."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.testing import ulps

from physicaloptix.coatings import multilayer_response, sellmeier, thickness_kernel
from physicaloptix.elements import DispersiveScreen, ModeBasis
from physicaloptix.linearize import linearize
from physicaloptix.path import OpticalPath, Stage

WL = jnp.linspace(400.0, 700.0, 31)


class TestAnalyticAnchors:
    def test_bare_interface_fresnel(self):
        """No layers: r = (n0 - ns) / (n0 + ns), the Fresnel amplitude.

        Three roundings cover the difference, sum and ratio of the indices.
        """
        r, _ = multilayer_response(WL, [], [], n_substrate=1.5)
        np.testing.assert_allclose(
            r, (1.0 - 1.5) / (1.0 + 1.5), rtol=0, atol=float(ulps(3, abs(r).max()))
        )

    def test_wavelengths_in_micrometers_are_refused(self):
        """Fails if a layer of 100 nm is read as 200 waves thick at 0.5 for 500 nm."""
        with pytest.raises(ValueError, match="not in micrometers"):
            multilayer_response(WL / 1000, [1.4], [100.0], n_substrate=1.5)

    def test_matched_slab_positive_phase(self):
        """THE sign-convention anchor: an index-matched slab is pure
        propagation, r == 0 and t == exp(+i 2 pi n d / lambda) in the
        library's e^{+ikz} convention. The textbook-convention (conjugate)
        matrix fails this with t == exp(-i ...)."""
        n, d = 1.5, 1234.5
        wl = jnp.array([550.0])
        r, t = multilayer_response(wl, [n], [d], n_incident=n, n_substrate=n)
        np.testing.assert_allclose(jnp.abs(r[0]), 0.0, atol=1e-12)
        np.testing.assert_allclose(
            t[0], jnp.exp(1j * 2.0 * jnp.pi * n * d / 550.0), rtol=1e-10
        )

    def test_quarter_wave_layer_closed_form(self):
        """Single quarter-wave layer at wl0: r = (n0 ns - n1^2) / (n0 ns + n1^2).

        At unit incident amplitude allow 16 roundings for the phase, two matrix
        entries, admittance and Fresnel ratio.
        """
        wl0, n1, ns = 550.0, 1.38, 1.5
        d = wl0 / (4.0 * n1)
        r, _ = multilayer_response(jnp.array([wl0]), [n1], [d], n_substrate=ns)
        expected = (1.0 * ns - n1**2) / (1.0 * ns + n1**2)
        np.testing.assert_allclose(
            r[0], expected, rtol=0, atol=float(ulps(16, jnp.ones_like(r[0].real)))
        )

    def test_quarter_wave_stack_peak_reflectance(self):
        """N (high, low) pairs at wl0: R from the admittance closed form.

        Each quarter-wave layer transforms the admittance as Y -> n^2 / Y;
        iterating from the substrate through the (HL)^N stack gives
        Y = (n_h / n_l)^(2N) * ns, and R = ((n0 - Y) / (n0 + Y))^2.

        Each layer contributes phase, trigonometric, admittance and complex multiply-
        add roundings (16 per layer), then the output ratio and square take four.
        """
        wl0, n_h, n_l, ns, pairs = 550.0, 2.35, 1.38, 1.5, 6
        indices, thicknesses = [], []
        for _ in range(pairs):
            indices += [n_h, n_l]
            thicknesses += [wl0 / (4.0 * n_h), wl0 / (4.0 * n_l)]
        r, _ = multilayer_response(
            jnp.array([wl0]), indices, thicknesses, n_substrate=ns
        )
        admittance = (n_h / n_l) ** (2 * pairs) * ns
        expected_r_squared = ((1.0 - admittance) / (1.0 + admittance)) ** 2
        np.testing.assert_allclose(
            jnp.abs(r[0]) ** 2,
            expected_r_squared,
            rtol=0,
            atol=float(
                ulps(16 * len(indices) + 4, r.real.dtype.type(expected_r_squared))
            ),
        )

    def test_energy_conservation_lossless(self):
        """|r|^2 + (ns/n0)|t|^2 == 1 at every wavelength for real indices.

        Budget 16 roundings per layer for phase and transfer matrix, then six for the
        two intensity terms and their sum at unit incident power.
        """
        r, t = multilayer_response(
            WL, [2.35, 1.38, 2.35], [60.0, 95.0, 60.0], n_substrate=1.5
        )
        np.testing.assert_allclose(
            jnp.abs(r) ** 2 + 1.5 * jnp.abs(t) ** 2,
            1.0,
            rtol=0,
            atol=float(ulps(3 * 16 + 6, jnp.ones_like(r[0].real))),
        )


class TestSellmeier:
    def test_fused_silica_at_reference_wavelength(self):
        """Fused silica (Malitson 1965 coefficients): n(587.6 nm) ~= 1.4585."""
        b = jnp.array([0.6961663, 0.4079426, 0.8974794])
        c = jnp.array([0.0684043**2, 0.1162414**2, 9.896161**2])
        n = sellmeier(jnp.array([587.6]), b, c)
        np.testing.assert_allclose(n[0], 1.4585, atol=2e-4)

    def test_sellmeier_layer_composes(self):
        """The intended data path: n(lambda) array feeding a layer index.

        At unit incident power allow 16 operations for one transfer matrix and six
        for the outgoing intensity sum.
        """
        b = jnp.array([0.6961663, 0.4079426, 0.8974794])
        c = jnp.array([0.0684043**2, 0.1162414**2, 9.896161**2])
        n_layer = sellmeier(WL, b, c)  # (w,) array-valued layer index
        r, t = multilayer_response(WL, [n_layer], [100.0], n_substrate=1.5)
        np.testing.assert_allclose(
            jnp.abs(r) ** 2 + 1.5 * jnp.abs(t) ** 2,
            1.0,
            rtol=0,
            atol=float(ulps(16 + 6, jnp.ones_like(r[0].real))),
        )


class TestThicknessKernel:
    @pytest.mark.float64_only(reason="finite differences of the log coating response")
    def test_matches_finite_differences(self):
        wl = jnp.linspace(500.0, 600.0, 5)
        layers, thicknesses = [2.35, 1.38], [60.0, 95.0]
        media = dict(n_incident=1.33, n_substrate=1.5)
        kern = thickness_kernel(wl, layers, thicknesses, layer=0, **media)
        h = 1e-3
        r_plus, _ = multilayer_response(
            wl, layers, [thicknesses[0] + h, thicknesses[1]], **media
        )
        r_minus, _ = multilayer_response(
            wl, layers, [thicknesses[0] - h, thicknesses[1]], **media
        )
        fd = (jnp.log(r_plus) - jnp.log(r_minus)) / (2.0 * h)
        np.testing.assert_allclose(kern, fd, rtol=1e-5)

    def test_matched_slab_kernel_is_opd_law(self):
        """Sign + unit anchor tying the kernel to the OPD law: each nm of
        matched-slab thickness adds n nm of optical path, so
        d(log t)/dd == +i 2 pi n / lambda exactly.

        The derivative and primal each traverse one layer of phase, matrix and
        admittance operations, budgeted at 16 roundings per traversal.
        """
        n = 1.5
        wl = jnp.linspace(500.0, 600.0, 3)
        kern = thickness_kernel(
            wl, [n], [100.0], layer=0, output="t", n_incident=n, n_substrate=n
        )
        np.testing.assert_allclose(
            kern,
            1j * 2.0 * jnp.pi * n / wl,
            rtol=0,
            atol=float(ulps(2 * 16, abs(kern).max())),
        )

    def test_rejects_unknown_output(self):
        """output="R" (or any typo) must raise, not silently fall through to
        the transmission branch and return the wrong kernel."""
        wl = jnp.linspace(500.0, 600.0, 3)
        with pytest.raises(ValueError, match="output must be 'r' or 't'"):
            thickness_kernel(wl, [1.5], [100.0], layer=0, output="R", n_substrate=1.5)


class TestFeedsDispersiveScreen:
    """The coatings -> DispersiveScreen composition seam.

    ``thickness_kernel`` returns a complex ``(w,)`` curve that is by design
    a ``DispersiveScreen`` kernel row (both docstrings name each other);
    this pins the composition, mirroring
    ``test_kernel_feeds_dispersion_for_input_plane_screen`` in
    ``test_linearize.py`` but with a kernel actually produced by
    ``thickness_kernel`` rather than a hand-built table.
    """

    def test_thickness_kernel_feeds_dispersive_screen(
        self, small_path, chromatic_field
    ):
        """Analytic and autodiff fields each contract over both pupil axes, allowing two
        pupil widths of roundoff at the peak derivative.

        Interpolating the node allows four roundings for subtraction, slope,
        multiplication and addition at the kernel scale.

        Args:
            small_path: Pupil stop and native-grid Fraunhofer propagation.
            chromatic_field: Input field at three wavelengths.
        """
        wavelengths = chromatic_field.spectrum.nodes_nm[0]
        kern = thickness_kernel(
            wavelengths, [2.35, 1.38], [60.0, 95.0], layer=0, n_substrate=1.5
        )
        grid = small_path.stages[0].op.grid
        rng = np.random.default_rng(2)
        basis = ModeBasis(
            B=jnp.asarray(rng.standard_normal((1, grid.shape[0], grid.shape[0]))),
            coeffs=jnp.array([0.3]),
        )
        screen = DispersiveScreen(
            basis,
            kern[None, :],
            wavelengths,
            grid,
            wavelength_nm=float(wavelengths[0]),
        )
        # Table nodes sit exactly at the query wavelengths, so interpolation
        # is exact and kernel_at must reproduce the curve.
        np.testing.assert_allclose(
            np.asarray(screen.kernel_at(wavelengths))[0],
            np.asarray(kern),
            rtol=0,
            atol=float(ulps(4, abs(kern).max())),
        )

        path = OpticalPath(stages=(Stage("coating", screen), *small_path.stages))
        lin = linearize(
            path,
            chromatic_field,
            screen.basis,
            wavelengths_nm=wavelengths,
            dispersion=screen.kernel_at(wavelengths),
        )

        def run(coeffs):
            p = eqx.tree_at(lambda q: q.stages[0].op, path, screen.with_command(coeffs))
            out, _ = p.propagate(chromatic_field)
            return out.data

        jac = jax.jacfwd(run)(screen.command)  # (w, y, x, m)
        g_ad = jnp.moveaxis(jac, -1, 1)  # (w, m, y, x)
        np.testing.assert_allclose(
            np.asarray(lin.response.G),
            np.asarray(g_ad),
            rtol=0,
            atol=float(ulps(2 * grid.shape[0], abs(g_ad).max())),
        )
