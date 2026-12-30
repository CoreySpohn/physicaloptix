"""The generic focal-plane mask stage: FFT pair against the dense MFT pair.

The pupil, the mask and the field here are generic (an asymmetric aperture and
a transmission made of a compact core plus regions that run to the window
edge), not any instrument's prescription.
"""

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import TEST_FRAME, mask_window, select_mask_transform
from hwoutils.constants import arcsec2rad, nm2m
from hwoutils.testing import ulps
from optixstuff import Arc, Outline, Segment
from optixstuff.grids import Frame, PixelGrid
from optixstuff.spectral import Band
from scipy.special import j1
from slopes import check_slopes

from physicaloptix.core import Field, PlaneKind
from physicaloptix.core.grid import grid_axis
from physicaloptix.elements import (
    AngularMask,
    BandLimitedRoundMask,
    CorrectedMask,
    FocalPlaneMask,
    MaskRegion,
)
from physicaloptix.elements.focal_mask import RowMask
from physicaloptix.transforms import Fraunhofer, FullBandFraunhofer

CASES = [(15, 2), (16, 2), (16, 3)]


def _pupil_field(npup):
    """An asymmetric aperture with a complex tilted, aberrated field."""
    x = (np.arange(npup) - (npup - 1) / 2) / npup
    xx, yy = np.meshgrid(x, x)
    amp = ((xx**2 + yy**2) <= 0.25).astype(float)
    amp[(np.abs(xx) < 0.05) & (yy > 0)] = 0.0
    phase = 3.0 * xx + 5.0 * xx * yy + 2.0 * yy**3
    return jnp.asarray(amp * np.exp(1j * phase))


def _transmission(window):
    """Compact core, a box and a strip that both reach the window edge."""
    c = grid_axis(window)
    xx, yy = np.meshgrid(c, c)
    t = 1.0 - np.exp(-((xx - 0.3) ** 2 + (yy + 0.2) ** 2) / 2.0)
    t[(xx > 2.0) & (yy > 1.0)] = 0.3
    t[(yy < -0.7 * c.max())] = 0.0
    return jnp.asarray(t)


def _stages(npup, oversample):
    pupil = PixelGrid.pupil(npup)
    window = mask_window(pupil, oversample, frame=TEST_FRAME)
    transmission = _transmission(window)
    return pupil, {
        name: FocalPlaneMask(
            transform=select_mask_transform(pupil, window, oversample, name),
            transmission=transmission,
        )
        for name in ("fft", "mft")
    }


def test_empty_row_plan_binds_the_flat_mask():
    """All focal samples fall in the clipped part of this small occulter."""
    grid = PixelGrid.pupil(8)
    lens = FullBandFraunhofer(grid, Frame(550.0, 1.0, "circumscribed"), 2)
    mask = AngularMask(BandLimitedRoundMask(1000.0), lens)
    field = Field(jnp.ones(grid.shape), grid, PlaneKind.PUPIL)
    planned = mask.planned(Band(500.0, 600.0))
    np.testing.assert_allclose(
        planned.at_wavelength(550.0)(field).data, mask.at_wavelength(550.0)(field).data
    )


class TestFullBandMaskStage:
    """Fails if the half-sample centering ramps, the dx**2 / du**2 weights, the
    adjoint pairing or the pad-and-crop of the FFT pair differ from the MFT
    pair, for odd or even pupil size and integer oversample 2 or 3. The
    forward map and its adjoint are compared by themselves so a conventions
    error cannot cancel in the round trip. Measured (x64): relative residuals
    <= 1e-14.
    """

    @pytest.mark.parametrize(("npup", "oversample"), CASES)
    def test_forward_adjoint_and_stage_output_match_the_mft(self, npup, oversample):
        """The two separable matrix products per direction have npup or nfocal terms;
        use the peak field to bound residuals at nulls.

        Args:
            npup: Pupil samples along one axis.
            oversample: Focal samples per lambda/D.
        """
        n_ops = 2 * npup * (1 + oversample)
        pupil, stages = _stages(npup, oversample)
        assert isinstance(stages["fft"].transform, FullBandFraunhofer)
        assert isinstance(stages["mft"].transform, Fraunhofer)
        field = Field(_pupil_field(npup), pupil, PlaneKind.PUPIL)
        fwd = {k: s.transform.forward(field) for k, s in stages.items()}
        assert fwd["fft"].grid == fwd["mft"].grid
        scale = np.abs(fwd["mft"].data).max()
        np.testing.assert_allclose(
            fwd["fft"].data, fwd["mft"].data, rtol=0, atol=float(ulps(n_ops, scale))
        )
        bwd = {k: s.transform.backward(fwd["mft"]) for k, s in stages.items()}
        np.testing.assert_allclose(
            bwd["fft"].data,
            bwd["mft"].data,
            rtol=0,
            atol=float(ulps(n_ops, np.abs(bwd["mft"].data).max())),
        )
        # The full band is complete, so the round trip is the identity.
        np.testing.assert_allclose(
            bwd["fft"].data,
            field.data,
            rtol=0,
            atol=float(ulps(n_ops, np.abs(field.data).max())),
        )
        out = {k: s(field).data for k, s in stages.items()}
        np.testing.assert_allclose(
            out["fft"],
            out["mft"],
            rtol=0,
            atol=float(ulps(n_ops, np.abs(out["mft"]).max())),
        )
        plane = {k: s.mask_plane(field).data for k, s in stages.items()}
        np.testing.assert_allclose(
            plane["fft"],
            plane["mft"],
            rtol=0,
            atol=float(ulps(n_ops, np.abs(plane["mft"]).max())),
        )

    def test_gradient_matches_the_mft(self):
        """Forward and reverse each traverse two length-15 dots and two length-45 dots
        through the mask stage.
        """
        pupil, stages = _stages(15, 3)
        base = _pupil_field(15)
        weight = jnp.asarray(np.random.default_rng(0).uniform(0.5, 1.5, base.shape))

        def loss(phase, stage):
            field = Field(base * jnp.exp(1j * phase), pupil, PlaneKind.PUPIL)
            return jnp.sum(weight * jnp.abs(stage(field).data) ** 2)

        phase0 = jnp.zeros(base.shape)
        grads = {k: np.asarray(jax.grad(loss)(phase0, s)) for k, s in stages.items()}
        assert np.abs(grads["mft"]).max() > 0
        np.testing.assert_allclose(
            grads["fft"],
            grads["mft"],
            rtol=0,
            atol=float(ulps(4 * (15 + 45), np.abs(grads["mft"]).max())),
        )

    def test_a_planned_mask_refuses_a_mixed_second_derivative(self):
        """Fails if the slope in the field, taken on in the mask, reads one column only.

        Every sample of a mask on the full band adds ``1 / n^2`` of the light at one
        frequency to a sample of the pupil.
        """
        pupil = PixelGrid.pupil(4)
        fft = FullBandFraunhofer(pupil, TEST_FRAME, 1)
        data = jnp.zeros(pupil.shape).at[0, 0].set(1)

        def slope(amplitude, rows):
            mask = jnp.ones_like(data).at[0, 1].set(amplitude)
            stage = FocalPlaneMask(fft, mask, row_plan=rows)

            def out(gain):
                field = Field(data * gain, pupil, PlaneKind.PUPIL)
                return stage(field).data[0, 0].real

            return jax.grad(out)(1.0)

        np.testing.assert_allclose(jax.grad(slope)(1.0, None), 1 / 16, rtol=1e-5)
        with pytest.raises(NotImplementedError, match="leave out the plan"):
            jax.grad(slope)(1.0, [1])

    def test_row_plan_guard_of_an_integer_mask_is_a_float_scalar(self):
        """A binary mask given as integers still gets a float guard, the only kind the
        NaN error mode can poison."""
        pupil = PixelGrid.pupil(16)
        window = mask_window(pupil, 2, frame=TEST_FRAME)
        transform = select_mask_transform(pupil, window, 2, "fft")
        n = window.shape[0]
        values = np.ones((n, n), int)
        values[n // 2 - 2 : n // 2 + 2, n // 2 - 3 : n // 2 + 3] = 0
        rows = np.flatnonzero(np.any(values != values[:, :1], axis=1))
        mask = FocalPlaneMask(transform, jnp.asarray(values), row_plan=rows)
        assert jnp.issubdtype(mask.prepare().guard.dtype, jnp.floating)

    def test_adjoint_takes_a_field_of_the_output_plane(self):
        """The adjoint of a stage whose planes differ consumes the output plane and
        returns the input plane."""
        pupil = PixelGrid.pupil(16)
        window = mask_window(pupil, 2, frame=TEST_FRAME)
        transform = select_mask_transform(pupil, window, 2, "fft")
        mask = FocalPlaneMask(
            transform,
            jnp.ones(window.shape),
            plane_in=PlaneKind.PUPIL,
            plane_out=PlaneKind.INTERMEDIATE,
        )
        field = Field(jnp.ones(pupil.shape, complex), pupil, PlaneKind.PUPIL)
        out = mask(field)
        assert out.plane is PlaneKind.INTERMEDIATE
        assert mask.adjoint(out).plane is PlaneKind.PUPIL
        with pytest.raises(ValueError, match="plane"):
            mask.adjoint(field)

    def test_padded_pupil_uses_its_physical_band(self):
        """Fails if 16 samples spanning two diameters imply a 16 lod band.

        At 49, 98 and 196 samples the reciprocal pitch misses 1 / 4 by roundoff,
        which must not lose the registration with the FFT.
        """
        for n in (49, 98, 196):
            grid = PixelGrid.pupil(n)
            window = mask_window(grid, 4, frame=TEST_FRAME)
            fft = FullBandFraunhofer(grid, TEST_FRAME, window.shape[0] // n)
            assert fft.grid_out.same_registration(window)
        pupil = PixelGrid.regular((16, 16), 1 / 8, "pupil_diameter")
        assert FullBandFraunhofer(pupil, TEST_FRAME, 2).grid_out == PixelGrid.focal(
            32, 0.25, TEST_FRAME
        )

    def test_offset_pupil_has_flat_axial_spectrum(self):
        """Fails if phase ramps ignore the pupil origin. Allow FFT roundoff."""
        n = 6
        grid = PixelGrid.regular((n, n), 1 / n, "pupil_diameter", center=(3, 2))
        fft = FullBandFraunhofer(grid, TEST_FRAME, 2)
        data = jnp.zeros(grid.shape).at[2, 3].set(n**2)
        field = Field(data, grid, PlaneKind.PUPIL)
        out = fft.forward(field)
        tol = float(ulps(64, data.dtype.type(1)))
        np.testing.assert_allclose(out.data, 1, rtol=0, atol=tol)
        flat = Field(jnp.ones_like(out.data), out.grid, out.plane)
        np.testing.assert_allclose(
            fft.backward(flat).data, data, rtol=0, atol=tol * n**2
        )

    def test_fft_refuses_what_it_cannot_transform(self):
        pupil = PixelGrid.pupil(16)
        with pytest.raises(ValueError, match="oversample"):
            FullBandFraunhofer(pupil, TEST_FRAME, 0)
        rectangular = PixelGrid.regular((1, 4), 1, "pupil_diameter")
        with pytest.raises(ValueError, match="square"):
            FullBandFraunhofer(rectangular, TEST_FRAME, 4)


class TestBandLimitedRoundMask:
    """The generic round band-limited profile: defaults carry no instrument number."""

    def test_defaults_are_the_profile_constants(self):
        """The truncation default is the second zero of J1, a mathematical
        constant; no region and no center offset by default. Truth source: the
        Bessel-function zero, exact to float64 evaluation."""
        from scipy.special import jn_zeros

        mask = BandLimitedRoundMask(sigma_per_arcsec=1.0)
        assert mask.clip == pytest.approx(jn_zeros(1, 2)[1], rel=1e-15, abs=0)
        assert mask.regions == ()
        assert mask.center_arcsec == (0.0, 0.0)

    @pytest.mark.float64_only(reason="the widening only shows with x64 enabled")
    def test_transmission_keeps_a_narrowed_mask_precision(self):
        """Detect the lane default widening a float32 mask and float32 positions.

        Mutants: promoting with ``float_dtype()`` returns float64 under x64; a
        Python-float operand of ``where`` or ``clip`` (``jnp.where(origin, 1.0,
        r2)``) puts a float64 value in the traced path.
        """
        from hwoutils.leaves import canonical
        from hwoutils.testing import assert_precision_closed

        narrow = canonical(
            BandLimitedRoundMask(sigma_per_arcsec=2.0), precision="float32"
        )
        x = jnp.linspace(-1.0, 1.0, 5, dtype=jnp.float32)
        assert narrow.transmission(x, jnp.zeros_like(x)).dtype == jnp.float32
        assert_precision_closed(narrow.transmission, x, jnp.zeros_like(x))

    @vv.case("focal-mask-traced-profile", "code-verification", basis="exact-algebra")
    def test_traced_profile_equals_the_host_profile(self, record_property):
        """The traced profile equals the host SciPy profile on a nominal grid,
        center offset included. Fails if the traced Bessel evaluation, the series
        branch or the origin value drifts from the host form. Truth source: the
        closed form t(r) = 1 - (2 J1(s) / s)**2 in float64 SciPy; the bound is
        64 roundings of unity (the Chebyshev degree-24 fit of J1(s) / s measures
        about 32 at float64 and 2.4 at float32)."""
        from scipy.special import j1

        sigma, center = 2.5, (0.013, -0.021)
        mask = BandLimitedRoundMask(sigma_per_arcsec=sigma, center_arcsec=center)
        grid = (np.arange(-48, 48) + 0.5) * 0.0625
        # The grid plus the mask center itself, so t(0) = 0 is on the grid.
        x = np.append(grid, center[0])[None, :]
        y = np.append(grid, center[1])[:, None]
        got = mask.transmission(x, y)
        assert got[-1, -1] == 0.0
        xr, yr = np.broadcast_arrays(x - center[0], y - center[1])
        r = np.hypot(xr, yr)
        s = np.clip(sigma * r, np.finfo(float).tiny, mask.clip)
        want = 1.0 - (2.0 * j1(s) / s) ** 2
        want[r == 0] = 0.0
        error = np.abs(np.asarray(got, dtype=float) - want).max()
        record_property("max_abs_error", float(error))
        assert error <= float(ulps(64, 1.0))

    def test_profile_matches_the_analytic_form(self):
        """t(r) = 1 - (2 J1(s) / s)**2 inside the clip, t(0) = 0, constant
        beyond the truncation. Truth source: the closed form; 64 roundings."""
        from scipy.special import j1

        sigma = 2.5
        mask = BandLimitedRoundMask(sigma_per_arcsec=sigma)
        r = np.array([0.0, 0.01, 0.3, 1.0, 3.0, 5.0])
        got = np.asarray(mask.transmission(r, np.zeros_like(r)), dtype=float)
        s = np.clip(sigma * r, np.finfo(float).tiny, mask.clip)
        want = 1.0 - (2.0 * j1(s) / s) ** 2
        want[0] = 0.0
        np.testing.assert_allclose(got, want, rtol=0, atol=float(ulps(64, 1.0)))
        assert got[-1] == got[-2]
        # Fails if the clipped tail drops the small-argument series.
        # At 1e-4 the first two terms are accurate beyond double precision.
        clip = 1e-4
        tail = BandLimitedRoundMask(sigma, clip).transmission(1.0, 0.0)
        exact = clip**2 / 4 - 5 * clip**4 / 192
        np.testing.assert_allclose(
            tail, exact, atol=ulps(8, tail.dtype.type(exact)), rtol=0
        )

    @vv.case("focal-mask-traced-profile", "code-verification", basis="exact-algebra")
    def test_gradients_in_the_traced_inputs(self):
        """Second order in the coordinates and the region
        amplitude, away from the hard region edge and the origin. Fails if the
        profile detaches a traced input (host constant, stop_gradient) or the
        series and Bessel branches join with a kink. Tolerances: central
        differences at eps 1e-3 against reverse mode, atol 1e-3 for the
        float64 lane's truncation and 5e-2 in float32."""
        mask = BandLimitedRoundMask(
            sigma_per_arcsec=2.5,
            regions=(MaskRegion.box(-300.0, 300.0, 500.0, 1500.0, 0.3),),
        )
        x = jnp.asarray([0.02, 0.4, 0.1, 1.9])  # (0.1, 0.8) is inside the box
        y = jnp.asarray([0.05, -0.3, 0.8, 0.7])

        def loss(x, y, amplitude):
            region = eqx.tree_at(lambda m: m.regions[0].amplitude, mask, amplitude)
            return jnp.sum(region.transmission(x, y) ** 2)

        tol = 1e-3 if x.dtype == jnp.float64 else 5e-2
        # The inside sample takes the region amplitude, so the loss must
        # respond to it: a detached amplitude gives exactly zero.
        d_amplitude = jax.grad(loss, argnums=2)(x, y, jnp.asarray(0.3, dtype=x.dtype))
        assert abs(float(d_amplitude)) > 0.1  # 2 * 0.3 at the one inside sample
        check_slopes(
            loss,
            (x, y, jnp.asarray(0.3, dtype=x.dtype)),
            order=2,
            modes=["rev"],
            eps=1e-3,
            atol=tol,
            rtol=tol,
        )

    def test_hessian_at_the_exact_centre_is_the_series_value(self):
        """Near the centre t = (sigma r)**2 / 4, so the coordinate Hessian at the
        mask centre, offset included, is sigma**2 / 2 on the diagonal and zero off
        it, and the gradient is zero. Truth source: the series of
        1 - (2 J1(s) / s)**2; the diagonal is compared to 1e-10 relative in float64
        (the series is exact there) and 1e-4 in float32 (the working precision
        of the product of a few sigma-squared roundings)."""
        sigma, center = 2.5, (0.013, -0.021)
        mask = BandLimitedRoundMask(sigma_per_arcsec=sigma, center_arcsec=center)

        def profile(point):
            return mask.transmission(point[0], point[1])

        point = jnp.asarray(center)
        hessian = np.asarray(jax.hessian(profile)(point), dtype=float)
        tol = 1e-10 if point.dtype == jnp.float64 else 1e-4
        np.testing.assert_allclose(
            hessian, np.diag([sigma**2 / 2] * 2), rtol=tol, atol=tol
        )
        np.testing.assert_array_equal(jax.grad(profile)(point), 0.0)

    def test_region_amplitude_is_a_traced_leaf_and_edges_are_hard(self):
        """The region amplitude is a pytree leaf and the transmission jits over
        it; a point just inside and just outside a box edge takes the amplitude
        and the profile. Truth source: construction."""
        mask = BandLimitedRoundMask(
            sigma_per_arcsec=2.5,
            regions=(MaskRegion.box(500.0, 900.0, -200.0, 200.0, 0.25),),
        )
        run = jax.jit(lambda m, x, y: m.transmission(x, y))
        x = jnp.asarray([0.499, 0.501, 0.899, 0.901])
        y = jnp.zeros(4)
        got = np.asarray(run(mask, x, y))
        profile = np.asarray(
            BandLimitedRoundMask(sigma_per_arcsec=2.5).transmission(x, y)
        )
        np.testing.assert_allclose(got[[0, 3]], profile[[0, 3]], atol=1e-6)
        np.testing.assert_allclose(got[[1, 2]], 0.25, atol=1e-6)
        assert len(jax.tree_util.tree_leaves(mask)) == 1

    @pytest.mark.float64_only(reason="a long edge needs 64 bits")
    def test_which_side_a_sample_on_an_edge_belongs_to(self):
        """Fails if the edges of a region stop being half open, or if a long edge is
        decided in the 32 bits of the mask. Truth source: construction.

        Two boxes share the edge at 125 mas. The slanted edge runs from (-1e6, 0) to
        (1e6, 1000) mas, and the sample lies 0.03 mas to its left, where 32 bits
        resolve 0.06 mas."""
        boxes = (
            MaskRegion.box(-125.0, 125.0, -125.0, 125.0, 0.25),
            MaskRegion.box(125.0, 375.0, -125.0, 125.0, 0.5),
        )
        x = jnp.array([-0.125, 0.125, 0.375, 0.0, 0.0])
        y = jnp.array([0.0, 0.0, 0.0, -0.125, 0.125])
        for order in (boxes, boxes[::-1]):
            mask = BandLimitedRoundMask(sigma_per_arcsec=20.0, regions=order)
            got = np.asarray(mask.transmission(x, y))
            np.testing.assert_array_equal(got[[0, 1, 3]], [0.25, 0.5, 0.25])
            assert np.all(got[[2, 4]] > 0.6)

        corners = [(-1e6, 0.0), (1e6, 1000.0), (-1e6, 1000.0)]
        loop = [Segment(corners[i], corners[(i + 1) % 3]) for i in range(3)]
        outline = Outline.from_loops([loop], unit="mas", frame="focal_mask")
        single = jnp.asarray(0.25, dtype=jnp.float32)
        mask = BandLimitedRoundMask(2.5, regions=(MaskRegion(outline, single),))
        at = jnp.array([-3e-5, 3e-5], dtype=jnp.float32), jnp.full(2, 0.5, jnp.float32)
        np.testing.assert_array_equal(mask.transmission(*at) == 0.25, [True, False])

    def test_outline_with_a_hole_and_the_window_extent(self):
        """A clockwise inner loop opens a hole in a region; the window extent
        covers the outline support about the mask center. Truth source:
        construction of the loops and the support box."""
        outer = [
            Segment((-800.0, -600.0), (900.0, -600.0)),
            Segment((900.0, -600.0), (900.0, 600.0)),
            Segment((900.0, 600.0), (-800.0, 600.0)),
            Segment((-800.0, 600.0), (-800.0, -600.0)),
        ]
        inner = [
            Segment((-100.0, -100.0), (-100.0, 100.0)),
            Segment((-100.0, 100.0), (100.0, 100.0)),
            Segment((100.0, 100.0), (100.0, -100.0)),
            Segment((100.0, -100.0), (-100.0, -100.0)),
        ]
        outline = Outline.from_loops([outer, inner], unit="mas", frame="focal_mask")
        mask = BandLimitedRoundMask(
            sigma_per_arcsec=2.5,
            regions=(MaskRegion(outline, 0.1),),
            center_arcsec=(0.2, 0.0),
        )
        x, y = np.array([0.2, 0.7, 1.5]), np.zeros(3)
        t = np.asarray(mask.transmission(x, y))
        bare = BandLimitedRoundMask(sigma_per_arcsec=2.5, center_arcsec=(0.2, 0.0))
        assert t[0] == 0.0
        np.testing.assert_allclose(
            t[1:], [0.1, float(bare.transmission(x, y)[2])], atol=1e-6
        )
        assert mask.window_extent_arcsec() == pytest.approx(2.0 * 1.1)
        lod = 0.05
        window = mask_window(
            PixelGrid.regular((8, 8), 1, "pupil_diameter"),
            2,
            frame=TEST_FRAME,
            extent_lod=mask.window_extent_lod(lod),
        )
        assert window.shape[0] / 2 * lod >= mask.window_extent_arcsec() - 1e-12

    @pytest.mark.parametrize(
        "kwargs",
        [{"sigma_per_arcsec": 0.0}, {"sigma_per_arcsec": 1.0, "regions": ((1, 2),)}],
    )
    def test_refuses_bad_parameters(self, kwargs):
        with pytest.raises(ValueError):
            BandLimitedRoundMask(**kwargs)

    def test_refuses_a_pupil_unit_outline(self):
        loop = [
            Segment((0.0, 0.0), (1.0, 0.0)),
            Segment((1.0, 0.0), (0.0, 1.0)),
            Segment((0.0, 1.0), (0.0, 0.0)),
        ]
        outline = Outline.from_loops([loop], unit="m", frame="pupil")
        with pytest.raises(ValueError, match="mas"):
            MaskRegion(outline, 0.5)


def _round_mask_stage(npup=32, oversample=2, *, planned):
    """A NIRCam-like stage: round band-limited core, ND boxes, a holder and a strip."""
    pupil = PixelGrid.pupil(npup)
    window = mask_window(pupil, oversample, frame=TEST_FRAME)
    theta = np.asarray(grid_axis(window)) * 0.1031
    mask = BandLimitedRoundMask(
        7.0156 / 0.8,
        regions=(
            MaskRegion.box(-1e5, 1e5, 1000.0, 1e5, 0.0),
            MaskRegion.box(-1e5, 1e5, -1e5, -1200.0, 0.9),
            MaskRegion.box(-1000.0, -500.0, -900.0, -400.0, 0.1),
        ),
    )
    transmission = mask.transmission(theta[None, :], theta[:, None])
    stage = FocalPlaneMask(
        select_mask_transform(pupil, window, oversample, "fft"), transmission
    )
    rows = stage.varying_rows()
    assert 0 < len(rows) < 3 * window.shape[0] // 4
    if planned:
        stage = FocalPlaneMask(stage.transform, transmission, row_plan=rows)
    return pupil, stage


def _babinet_reference(stage, field):
    """``B[M F E]`` by the full-band transform pair, the stage definition."""
    focal = stage.transform.forward(field)
    masked = Field(focal.data * stage.transmission, focal.grid, focal.plane)
    return stage.transform.backward(masked).data


class TestFullBandStageIsTheTransformPair:
    """Fails if the stage differs from ``B[M F E]`` composed from the transform pair.

    The reference is the padded two-dimensional transform pair (``forward``, the
    transmission, ``backward``). The stage runs one-dimensional passes on the pupil
    columns, with or without a row plan. Both the field and the transmission are
    differentiated.
    """

    @pytest.mark.parametrize("planned", [False, True])
    def test_value_and_gradients_match_the_pair(self, planned):
        pupil, stage = _round_mask_stage(planned=planned)
        base = _pupil_field(32)
        weight = jnp.asarray(np.random.default_rng(1).uniform(0.5, 1.5, base.shape))

        def stage_loss(phase, transmission):
            field = Field(base * jnp.exp(1j * phase), pupil, PlaneKind.PUPIL)
            out = eqx.tree_at(lambda s: s.transmission, stage, transmission)(field)
            return jnp.sum(weight * jnp.abs(out.data) ** 2)

        def pair_loss(phase, transmission):
            field = Field(base * jnp.exp(1j * phase), pupil, PlaneKind.PUPIL)
            ref = eqx.tree_at(lambda s: s.transmission, stage, transmission)
            return jnp.sum(weight * jnp.abs(_babinet_reference(ref, field)) ** 2)

        field = Field(base, pupil, PlaneKind.PUPIL)
        got, want = stage(field).data, _babinet_reference(stage, field)
        peak = np.abs(want).max()
        np.testing.assert_allclose(got, want, rtol=0, atol=float(ulps(256, peak)))
        phase0 = jnp.zeros(base.shape)
        args = (phase0, stage.transmission)
        # The row plan freezes the x-constant rows, so differentiate the mask on the
        # unplanned stage only (a plan's mask gradient is exact and tested elsewhere).
        argnums = (0,) if planned else (0, 1)
        got_g = jax.grad(stage_loss, argnums)(*args)
        want_g = jax.grad(pair_loss, argnums)(*args)
        for g, w in zip(got_g, want_g, strict=True):
            np.testing.assert_allclose(
                g, w, rtol=0, atol=float(ulps(512, np.abs(w).max()))
            )


def test_a_mask_by_its_rows_is_the_whole_mask():
    """Fails if a row that varies is left out, or if a row of one number is wrong.

    A box that leaves the field on one side only varies along x; one across it does not.
    A round spot is wider than its one vertex.
    The slopes are those in the amplitudes of the boxes, inside and outside of the rows.
    """
    pupil = PixelGrid.pupil(64)
    lens = FullBandFraunhofer(pupil, Frame(550.0, 2.4, "circumscribed"), 4)
    far = 1e6
    boxes = (
        (-far, far, 900.0, far, 0.0),
        (-far, far, -far, -850.0, 0.9),
        (-400.0, far, -700.0, -600.0, 0.2),
    )
    band = Band(520.0, 580.0)
    field = Field(_pupil_field(64), pupil, PlaneKind.PUPIL)
    circle = Arc((100.0, 500.0), (100.0, 500.0), (0.0, 500.0))
    spot = Outline.from_loops([[circle]], unit="mas", frame="focal_mask")

    def light(amplitudes, planned, nm):
        regions = tuple(
            MaskRegion.box(*box[:4], a)
            for box, a in zip(boxes, amplitudes, strict=True)
        )
        regions += (MaskRegion(spot, 0.3),)
        mask = AngularMask(BandLimitedRoundMask(40.0, regions=regions), lens)
        stage = (mask.planned(band) if planned else mask).at_wavelength(nm)
        assert isinstance(stage, RowMask) == planned
        out = stage(field).data
        return jnp.sum(jnp.abs(out) ** 2 * jnp.arange(64)), out

    amplitudes = jnp.array([box[4] for box in boxes])
    for nm in (520.0, 551.7, 580.0):
        slope = jax.jit(jax.grad(light, has_aux=True), static_argnums=1)
        (got, out), (want, whole) = (slope(amplitudes, p, nm) for p in (True, False))
        assert float(jnp.max(jnp.abs(out - whole))) < ulps(64, jnp.max(jnp.abs(whole)))
        assert float(jnp.max(jnp.abs(got - want))) < ulps(512, jnp.max(jnp.abs(want)))


def test_planned_mask_receives_the_node_wavelength():
    """A profile may conservatively report more rows than it needs."""

    class Profile:
        def rows_that_vary(self, y, reach, sweep):
            return jnp.abs(y) < 0.05

        def transmission(self, x, y, wavelength_nm=400.0):
            return (wavelength_nm / 800.0) * jnp.ones_like(x + y)

    pupil = PixelGrid.pupil(8)
    lens = FullBandFraunhofer(pupil, Frame(500.0, 1.0, "circumscribed"), 2)
    planned = AngularMask(Profile(), lens).planned(Band(600.0, 600.0))
    field = Field(jnp.ones(pupil.shape), pupil, PlaneKind.PUPIL)
    assert float(planned.at_wavelength(600.0)(field).energy()) == pytest.approx(0.75**2)


def test_leak_and_mix_at_the_ends_and_middle():
    """Fails if the leak vanishes in shadow or the mix changes clear glass."""

    class Ramp(eqx.Module):
        def transmission(self, x_arcsec, y_arcsec, wavelength_nm):
            return x_arcsec * wavelength_nm / 500 + 0 * y_arcsec

        def spectral_breaks_nm(self):
            return [450]

    knots = [400, 600]
    mask = CorrectedMask(Ramp(), knots, [0.2, 0.6], [0j, 0.4j])
    np.testing.assert_array_equal(mask.spectral_breaks_nm(), [400, 450, 600])
    x = jnp.array([0.0, 0.5, 1.0])
    actual = mask.transmission(x, 0.0, 500.0)
    np.testing.assert_allclose(
        actual, [0.2j, 0.6 + 0.1j, 1], rtol=0, atol=ulps(4, x[-1])
    )
    with pytest.raises(ValueError, match="increasing"):
        CorrectedMask(Ramp(), knots[::-1], [0, 0], [0, 0])


def test_relative_map_stops_at_nyquist():
    """Fails if a point on the next lattice node leaks into the central sample."""
    mask = CorrectedMask(
        BandLimitedRoundMask(1.0),
        [400, 600],
        [0, 0],
        [1, 1],
        relative=[[1, 2j, 3]],
        pitch_arcsec=0.5,
        pupil_xy_m=(1.0, 1.0),
    )
    x = jnp.array([[-0.5, 0.0, 0.5]])
    actual = mask.transmission(x, jnp.zeros((1, 1)), 500)
    np.testing.assert_allclose(
        actual, [[2, 1 + 2j, 4]], rtol=0, atol=ulps(8, x.max() * 8)
    )


def test_small_disc_removes_its_area_times_the_passband():
    """Fails if a disc is subtracted before the base or counted as one pixel.

    At the disc center the maximum phase is below 0.001 radian, so replacing
    the cosine by one costs less than 5e-7 of the peak. Allow 2e-6 including
    rounding the disc integral in single precision.
    """
    radius = 1e-5
    profile = CorrectedMask(
        BandLimitedRoundMask(1.0),
        [400, 600],
        [0, 0],
        [0, 0],
        spots_arcsec=[[0, 0, radius]],
        pupil_xy_m=(1.0, 0.5),
    )
    cutoff = arcsec2rad / (500 * nm2m)
    peak = np.pi * radius**2 * (2 * cutoff) * cutoff
    np.testing.assert_allclose(profile.transmission(0, 0, 500), -peak, rtol=2e-6)
    lens = FullBandFraunhofer(PixelGrid.pupil(5), Frame(500.0, 1.0, "circumscribed"), 3)
    stage = AngularMask(profile, lens)
    np.testing.assert_array_equal(stage.spectral_breaks_nm(), [400, 600])
    bound = stage.at_wavelength(500.0)
    np.testing.assert_allclose(bound.transmission[7, 7], -peak, rtol=2e-6)


def test_widest_disc_removes_the_light_that_the_passband_returns():
    """Fails if the nodes inside a disc are too few for the widest that is taken.

    The Fourier transform of a disc is a Bessel function. Its integral over the
    rectangular passband is a second route, with 60 nodes for two waves at most. The
    phase from the middle to the edge is 7.9 radians in the corner of the passband. Each
    route sums up to 60 terms along two axes, so 256 roundings cover both.
    """
    pupil_xy_m, waves = (1.0, 0.5), np.array([[0.3, -1.2, 0.0], [0.4, 2.0, 0.0]])
    cutoff = np.array(pupil_xy_m) * arcsec2rad / (500 * nm2m)
    radius = 7.9 / (2 * np.pi * np.hypot(*cutoff))
    away_x, away_y = waves / cutoff[:, None]
    x, y = 0.2 + away_x, away_y
    node, weight = np.polynomial.legendre.leggauss(60)
    fx, fy = cutoff[0] * node, cutoff[1] * node[:, None]
    f = np.hypot(fx, fy)
    disc = radius * j1(2 * np.pi * radius * f) / f * weight * weight[:, None]
    shift = 2 * np.pi * (fx * away_x[:, None, None] + fy * away_y[:, None, None])
    expected = -np.prod(cutoff) * np.sum(disc * np.cos(shift), axis=(1, 2))

    def mask(radius):
        spots, zero = [[0.2, 0.0, radius]], [0.0, 0.0]
        clear = BandLimitedRoundMask(1.0)
        return CorrectedMask(
            clear, [500, 600], zero, zero, spots_arcsec=spots, pupil_xy_m=pupil_xy_m
        )

    base = BandLimitedRoundMask(1.0).transmission(x, y)
    actual = mask(radius).transmission(x, y, 500.0) - base
    np.testing.assert_allclose(actual, expected, rtol=0, atol=ulps(256, 1.0))
    with pytest.raises(ValueError, match="at most 8 radians"):
        mask(8.1 / 7.9 * radius)
