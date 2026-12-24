"""plot_field: Field bridge, chromatic handling, cut, labels."""

import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

# The base install is deliberately eyepiece-free, so this module is only
# collectible when the viz extra is present.
pytest.importorskip("eyepiece")

from conftest import TEST_FRAME
from optixstuff.grids import PixelGrid
from optixstuff.spectral import Band, Quadrature

from physicaloptix import Field, PlaneKind
from physicaloptix.viz import (
    columns,
    fields,
    plot_field,
    profiles,
    propagation,
    raytrace,
    speckle,
)


def _mono(npix=16):
    grid = PixelGrid.regular((npix, npix), 2.0 / npix, "pupil_diameter")
    rng = np.random.default_rng(0)
    real = rng.normal(size=(npix, npix))
    imag = rng.normal(size=(npix, npix))
    data = jnp.asarray(real + 1j * imag)
    return Field(data=data, grid=grid, plane=PlaneKind.FOCAL)


def _chromatic(npix=16, nlam=3, weights=None):
    grid = PixelGrid.regular((npix, npix), 2.0 / npix, "pupil_diameter")
    rng = np.random.default_rng(1)
    data = jnp.asarray(
        rng.normal(size=(nlam, npix, npix)) + 1j * rng.normal(size=(nlam, npix, npix))
    )
    w = jnp.full((nlam,), 1.0 / nlam) if weights is None else jnp.asarray(weights)
    spec = Quadrature(
        (Band(500.0, 600.0),), jnp.linspace(500.0, 600.0, nlam)[None], (100.0 * w)[None]
    )
    return Field(data=data, grid=grid, plane=PlaneKind.FOCAL, spectrum=spec)


def test_intensity_from_mono_field_labels_and_extent():
    """Fails if an off-center rectangular Field gets a centered square extent."""
    grid = PixelGrid.regular((3, 6), 0.5, "lod", frame=TEST_FRAME, center=(1, 0.5))
    field = Field(jnp.ones(grid.shape), grid, PlaneKind.FOCAL)
    res = plot_field(field)
    assert tuple(res.artists["image"].get_extent()) == (-0.75, 2.25, -0.5, 1.0)
    res.fig.canvas.draw()
    assert "lambda" in res.ax.get_xlabel() or r"\lambda" in res.ax.get_xlabel()
    plt.close(res.fig)


def test_chromatic_intensity_sums_and_channel_selects():
    f = _chromatic()
    summed = plot_field(f)
    single = plot_field(f, channel=1)
    assert summed.artists["image"].get_array().shape == (16, 16)
    assert not np.allclose(
        summed.artists["image"].get_array(), single.artists["image"].get_array()
    )
    plt.close(summed.fig)
    plt.close(single.fig)


def test_chromatic_intensity_pins_to_field_own_weighted_sum():
    # Non-uniform weights: a weighted sum and a plain mean would diverge
    # here, unlike the uniform-1/nlam fixture above, so this actually pins
    # plot_field to Field.intensity().data rather than any average.
    f = _chromatic(weights=[0.1, 0.3, 0.6])
    res = plot_field(f)
    expected = np.clip(np.asarray(f.intensity().data), 1e-20, None)
    assert np.allclose(res.artists["image"].get_array(), expected)
    image_res = plot_field(f.intensity())
    np.testing.assert_array_equal(
        image_res.artists["image"].get_array(), res.artists["image"].get_array()
    )
    plt.close(image_res.fig)
    plt.close(res.fig)


def test_chromatic_complex_requires_channel():
    with pytest.raises(ValueError, match="channel"):
        plot_field(_chromatic(), kind="complex")


def test_complex_delegates_to_2x2():
    res = plot_field(_mono(), kind="complex")
    assert res.axes.shape == (2, 2)
    plt.close(res.fig)


def test_complex_with_ax_raises():
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match="axes="):
        plot_field(_mono(), kind="complex", ax=ax)
    plt.close(fig)


def test_complex_axes_shape_mismatch_raises_naming_expected_and_received():
    fig, axes = plt.subplots(2, 3)
    with pytest.raises(ValueError, match=r"expected axes shape \(2, 2\), got \(2, 3\)"):
        plot_field(_mono(), kind="complex", axes=axes)
    plt.close(fig)


def test_complex_axes_passthrough_draws_into_callers_figure():
    fig, axes = plt.subplots(2, 2)
    res = plot_field(_mono(), kind="complex", axes=axes)
    assert res.fig is fig
    assert res.axes is axes or np.array_equal(res.axes, axes)
    plt.close(fig)


def test_complex_fig_passthrough():
    fig = plt.figure()
    res = plot_field(_mono(), kind="complex", fig=fig)
    assert res.fig is fig
    plt.close(fig)


def test_cut_returns_image_and_cut_pair():
    res = plot_field(_mono(), cut="x")
    assert len(res.axes) == 2  # flat [image, cut]
    assert res.axes[1].get_xlim() == res.axes[0].get_xlim()
    plt.close(res.fig)


def test_cut_axes_order_is_image_then_cut():
    res = plot_field(_mono(), cut="x")
    assert len(res.axes[0].images) > 0
    assert len(res.axes[1].lines) > 0
    plt.close(res.fig)


def test_cut_invalid_for_complex():
    with pytest.raises(ValueError, match="cut"):
        plot_field(_mono(), kind="complex", cut="x")


def test_cut_with_ax_raises_and_points_to_axes():
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match="axes="):
        plot_field(_mono(), cut="x", ax=ax)
    plt.close(fig)


def test_cut_caller_axes_path_uses_exact_axes_no_inset():
    fig, (image_ax, cut_ax) = plt.subplots(2, 1)
    res = plot_field(_mono(), cut="x", axes=(image_ax, cut_ax))
    assert res.axes[0] is image_ax
    assert res.axes[1] is cut_ax
    assert res.fig is fig
    # cut_ax carries the profile curve directly -- no inset carved inside it
    # (only image_ax's own in-slot colorbar inset exists, which imshow_log
    # always draws regardless of cut=)
    assert len(cut_ax.child_axes) == 0
    assert len(image_ax.child_axes) == 1  # the colorbar inset, not a cut inset
    assert cut_ax.get_xlim() == image_ax.get_xlim()
    plt.close(fig)


def test_cut_caller_axes_wrong_length_raises():
    fig, axes = plt.subplots(1, 3)
    with pytest.raises(ValueError, match=r"expected axes shape \(2,\), got \(3,\)"):
        plot_field(_mono(), cut="x", axes=axes)
    plt.close(fig)


def test_cut_caller_axes_2x2_array_raises():
    # A (2, 2) array has len() == 2, which a len()-based guard would wrongly
    # accept -- it must be rejected by shape, not length.
    fig, axes = plt.subplots(2, 2)
    with pytest.raises(ValueError, match=r"expected axes shape \(2,\), got \(2, 2\)"):
        plot_field(_mono(), cut="x", axes=axes)
    plt.close(fig)


def test_cut_caller_axes_bare_axes_raises():
    # A bare Axes has no len() at all -- a len()-based guard raises TypeError
    # instead of the intended ValueError.
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match=r"expected axes shape \(2,\), got \(\)"):
        plot_field(_mono(), cut="x", axes=ax)
    plt.close(fig)


def test_bare_array_needs_no_field():
    img = np.random.default_rng(2).uniform(1e-12, 1e-6, (8, 8))
    res = plot_field(img, extent=(-2, 2, -2, 2))
    assert tuple(res.artists["image"].get_extent()) == (-2, 2, -2, 2)
    plt.close(res.fig)


def test_phase_masks_below_floor_and_labels_focal():
    field = _mono()
    amp = np.abs(np.asarray(field.data))
    peak_amp = float(amp.max())
    # A pixel at 1e-6 of peak AMPLITUDE has intensity ~1e-12 of peak
    # intensity -- well below the 1e-10-of-peak-INTENSITY mask threshold,
    # so this distinguishes an intensity threshold from an (incorrect)
    # amplitude one; an exact zero cannot.
    dim_value = (1e-6 * peak_amp) + 0.0j
    dark_data = field.data.at[0, 0].set(dim_value)
    field = Field(data=dark_data, grid=field.grid, plane=field.plane)
    res = plot_field(field, kind="phase")
    assert "lambda" in res.ax.get_xlabel() or r"\lambda" in res.ax.get_xlabel()
    phase = res.artists["image"].get_array()
    assert np.ma.is_masked(phase[0, 0]) or np.isnan(phase[0, 0])
    plt.close(res.fig)


def test_pupil_plane_gets_distinct_x_y_labels():
    grid = PixelGrid.regular((8, 8), 1.0 / 8, "pupil_diameter")
    data = jnp.ones((8, 8), dtype=complex)
    field = Field(data=data, grid=grid, plane=PlaneKind.PUPIL)
    res = plot_field(field)
    assert res.ax.get_xlabel() != res.ax.get_ylabel()
    assert "[D]" in res.ax.get_xlabel()
    assert "[D]" in res.ax.get_ylabel()
    plt.close(res.fig)


def test_label_plane_delegates_to_eyepiece_label_lod(monkeypatch):
    import eyepiece as ep

    calls = []
    monkeypatch.setattr(ep.plot, "label_lod", lambda ax: calls.append(ax))
    res = plot_field(_mono())
    assert len(calls) == 1
    assert calls[0] is res.ax
    plt.close(res.fig)


def test_unknown_kind_validated_before_any_figure_is_created():
    plt.close("all")
    before = len(plt.get_fignums())
    with pytest.raises(ValueError, match="kind"):
        plot_field(np.zeros((8, 8)), kind="bogus", cut="x")
    assert len(plt.get_fignums()) == before


def test_unknown_kind_on_chromatic_field_names_kind_not_channel():
    with pytest.raises(ValueError, match="kind"):
        plot_field(_chromatic(), kind="bogus")


def test_cut_update_refreshes_image_mark_and_curve():
    field = _mono()
    res = plot_field(field, cut="x")
    line = res.artists["line"]
    old_ydata = np.array(line.get_ydata(), copy=True)

    new_data = field.data * 3.0
    res.update(new_data)

    new_ydata = np.array(line.get_ydata())
    assert not np.allclose(old_ydata, new_ydata)
    expected_image = np.clip(np.abs(np.asarray(new_data)) ** 2, 1e-20, None)
    assert np.allclose(res.artists["image"].get_array(), expected_image)
    plt.close(res.fig)


def test_cut_update_phase_kind_does_not_double_mask():
    # Regression for the N1 bug: _plot_phase's own update wants RAW data
    # (it reapplies _masked_phase itself), while imshow_log's update wants
    # the already-computed intensity array. Passing the already-masked
    # phase array into _plot_phase's update masks it a SECOND time: real
    # input skips the squaring in _intensity_from, np.angle() of a real
    # number collapses to 0 or pi, and the peak-relative threshold then
    # discards most of the image.
    field = _mono()
    res = plot_field(field, kind="phase", cut="x")
    before = np.ma.filled(np.asarray(res.artists["image"].get_array()), np.nan)
    before_finite = np.isfinite(before)
    assert before_finite.sum() > 0

    # A positive real rescale changes neither the phase nor which pixels
    # clear the intensity-mask threshold, so the finite footprint and
    # value spread must be unchanged after a correct update.
    new_data = field.data * 3.0
    res.update(new_data)

    after = np.ma.filled(np.asarray(res.artists["image"].get_array()), np.nan)
    after_finite = np.isfinite(after)
    assert after_finite.sum() == before_finite.sum()
    assert after[after_finite].min() < -0.5
    assert after[after_finite].max() > 0.5
    plt.close(res.fig)


# --- Critical-bug regression: rectangular array, asymmetric extent -------
#
# Every other fixture in this file is a square array on a symmetric
# extent, which cannot distinguish a correct per-direction coordinate
# derivation from one that always reads extent[0:2] (the x range) no
# matter the cut direction -- the bug the reviewer found.


def test_cut_x_direction_on_rectangular_asymmetric_extent():
    img = np.zeros((16, 16))
    res = plot_field(img, extent=(-4, 4, -1, 1), cut="x")
    line = res.artists["line"]
    xdata = np.asarray(line.get_xdata())
    assert xdata.min() >= -4.0
    assert xdata.max() <= 4.0
    assert xdata.min() < -1.0  # would fail if the abscissa were clamped to y

    image_ax = res.axes[0]
    (mark_line,) = [a for a in image_ax.get_lines() if a.get_linestyle() == "--"]
    mark_y = mark_line.get_ydata()[0]
    assert mark_y == pytest.approx(0.0625)  # reviewer's reference value
    plt.close(res.fig)


def test_cut_y_direction_on_rectangular_asymmetric_extent():
    img = np.zeros((16, 16))
    res = plot_field(img, extent=(-4, 4, -1, 1), cut="y")
    line = res.artists["line"]
    coord_data = np.asarray(line.get_ydata())  # transposed: coordinate on y
    assert coord_data.min() >= -1.0
    assert coord_data.max() <= 1.0

    image_ax = res.axes[0]
    (mark_line,) = [a for a in image_ax.get_lines() if a.get_linestyle() == "--"]
    mark_x = mark_line.get_xdata()[0]
    assert mark_x == pytest.approx(0.25)  # reviewer's reference value
    plt.close(res.fig)


def test_cut_x_mark_stays_within_axes_on_nonsquare_array():
    img = np.zeros((8, 16))  # 8 rows (y), 16 cols (x)
    res = plot_field(img, extent=(-4, 4, -1, 1), cut="x")
    image_ax = res.axes[0]
    (mark_line,) = [a for a in image_ax.get_lines() if a.get_linestyle() == "--"]
    mark_y = mark_line.get_ydata()[0]
    assert -1.0 <= mark_y <= 1.0  # was -1.75 (outside the axes) before the fix
    plt.close(res.fig)


def test_contrast_row_shared_single_norm():
    from physicaloptix.viz import contrast_row

    maps = [np.random.default_rng(k).uniform(1e-12, 1e-7, (8, 8)) for k in range(3)]
    res = contrast_row(maps, titles=["a", "b", "c"])
    ims = res.artists["image"]
    assert ims[0].norm is ims[1].norm is ims[2].norm
    plt.close(res.fig)


def test_contrast_row_independent_norms_and_bars():
    from physicaloptix.viz import contrast_row

    maps = [np.random.default_rng(k).uniform(1e-12, 1e-7, (8, 8)) for k in range(2)]
    res = contrast_row(maps, norm_policy="independent")
    ims = res.artists["image"]
    assert ims[0].norm is not ims[1].norm
    assert len(res.artists["cbar"]) == 2
    plt.close(res.fig)


def test_contrast_row_telescope_peak_scales():
    from physicaloptix.viz import contrast_row

    m = np.full((4, 4), 2.0)
    res = contrast_row([m], telescope_peak=4.0)
    array = np.asarray(res.artists["image"][0].get_array())
    assert float(array.max()) == pytest.approx(0.5)
    plt.close(res.fig)


def test_contrast_row_axes_shape_contract():
    from physicaloptix.viz import contrast_row

    fig, axes = plt.subplots(1, 3)
    with pytest.raises(ValueError, match="expected"):
        contrast_row([np.ones((4, 4))], axes=axes)  # 1 map, 3 axes
    plt.close(fig)


def test_contrast_row_mismatched_extents_raises_naming_both():
    from physicaloptix.viz import contrast_row

    grid_a = PixelGrid.focal(8, 4.0, TEST_FRAME)
    grid_b = PixelGrid.focal(8, 5.0, TEST_FRAME)
    rng = np.random.default_rng(0)
    field_a = Field(
        data=jnp.asarray(rng.uniform(1e-12, 1e-7, (8, 8)) + 0j),
        grid=grid_a,
        plane=PlaneKind.FOCAL,
    )
    field_b = Field(
        data=jnp.asarray(rng.uniform(1e-12, 1e-7, (8, 8)) + 0j),
        grid=grid_b,
        plane=PlaneKind.FOCAL,
    )
    extent_a = (-16.0, 16.0, -16.0, 16.0)
    extent_b = (-20.0, 20.0, -20.0, 20.0)
    with pytest.raises(ValueError, match="mismatched extents") as excinfo:
        contrast_row([field_a, field_b])
    message = str(excinfo.value)
    assert str(extent_a) in message
    assert str(extent_b) in message


def test_draw_dark_zone_two_dashed_rings():
    from physicaloptix.viz import draw_dark_zone

    fig, ax = plt.subplots()
    arts = draw_dark_zone(ax, 3.0, 25.0)
    assert set(arts) == {"iwa", "owa"}
    assert arts["iwa"].get_linestyle() in ("--", "dashed")
    plt.close(fig)


def test_contrast_row_field_input_extent_matches_annulus_coordinates():
    from physicaloptix.viz import contrast_row

    field = _mono()
    half = float(field.grid.shape[0] * field.grid.step / 2)
    res = contrast_row([field], annulus=(0.2, 0.7))

    extent = tuple(res.artists["image"][0].get_extent())
    assert extent == (-half, half, -half, half)

    ring = res.artists["annulus"][0]["iwa"]
    assert ring.center == (0.0, 0.0)
    assert extent[0] <= ring.center[0] <= extent[1]
    assert extent[2] <= ring.center[1] <= extent[3]
    plt.close(res.fig)


def test_contrast_row_annulus_on_bare_arrays():
    from physicaloptix.viz import contrast_row

    maps = [np.random.default_rng(k).uniform(1e-12, 1e-7, (8, 8)) for k in range(2)]
    res = contrast_row(maps, annulus=(1.0, 3.0))
    rings = res.artists["annulus"]
    assert len(rings) == 2
    for ring in rings:
        assert set(ring) == {"iwa", "owa"}
        assert ring["iwa"].radius == pytest.approx(1.0)
        assert ring["owa"].radius == pytest.approx(3.0)
    plt.close(res.fig)


def test_draw_dark_zone_resolves_under_every_hwostyle_family():
    import hwostyle

    from physicaloptix.viz import draw_dark_zone

    prev_mode = hwostyle.current_mode()
    families = [
        ("dark", None),
        ("light", None),
        ("paper", None),  # defaults to the "tol" family, which has no "cyan" key
        ("barbie", None),
        ("dark", "spectral"),
        ("light", "biosignature"),
    ]
    with matplotlib.rc_context():
        try:
            for mode, family in families:
                hwostyle.use(mode, family)
                fig, ax = plt.subplots()
                arts = draw_dark_zone(ax, 3.0, 25.0)
                assert arts["iwa"].get_edgecolor() is not None
                plt.close(fig)
        finally:
            hwostyle.use(prev_mode or "dark")


def test_update_by_plane_name():
    """Reordered input preserves the identity of each plane."""
    a = np.ones((4, 4), complex)
    view = columns.field_columns({"pupil": a, "focus": a * 0.1})
    view.update({"focus": a * 0.1, "pupil": a})
    assert view.artists["image"][0].get_array().max() == 1.0


def test_bare_channel():
    """The second requested plane has intensity two."""
    cube = np.arange(1.0, 4.0)[:, None, None] * np.ones((3, 5, 5))
    assert plot_field(cube, channel=1).artists["image"].get_array().max() == 2


def test_phase_hole():
    """Only the missing phase is hidden."""
    data = np.ones((5, 5), complex)
    data[0, 0] = np.nan
    assert np.isfinite(fields._masked_phase(data)).sum() == 24


def test_upper_origin_cut():
    """Row zero lies half a pixel below the upper extent."""
    data = 10.0 ** (np.indices((6, 6))[0] + 1)
    view = plot_field(
        data, extent=(-3, 3, -3, 3), cut="y", imshow_kw={"origin": "upper"}
    )
    assert view.artists["line"].get_ydata()[0] == 2.5


def test_mixed_extents():
    """A bare map has no physical extent to share."""
    field = Field(
        np.ones((8, 8), complex), PixelGrid.focal(8, 0.5, TEST_FRAME), PlaneKind.FOCAL
    )
    with pytest.raises(ValueError, match="pixel indices"):
        fields.contrast_row([field, np.ones((20, 20))])


def test_iterable_floor():
    """One reference curve survives validation."""
    r = np.linspace(1, 3, 5)
    view = profiles.plot_contrast_profile(
        np.ones((16, 16)), pixscale_lod=0.5, floors=iter([(r, r, "a")])
    )
    assert len(view.artists["lines"]) == 1


def test_nested_openings():
    """The inner interval cannot block the outer opening."""
    view = propagation.plot_propagation(
        np.ones((4, 5)),
        np.arange(5.0),
        np.arange(4.0),
        kind="intensity",
        elements=[("screen", 1.0, [(0.5, 3.5), (1.5, 2.0)])],
    )
    assert view.artists["fill"][-1].get_y() == 3.5


def test_phase_darkness():
    """Zero intensity has no phase."""
    view = propagation.plot_propagation(
        np.zeros((4, 5), complex), np.arange(5.0), np.arange(4.0), kind="phase"
    )
    assert np.ma.count(view.artists["image"].get_array()) == 0


def test_endpoint_hit():
    """A plane at the last sample is still intersected."""
    wall = raytrace.Mirror(lambda z, y: z - 40.0, lambda lo, hi, n=2: np.zeros((n, 2)))
    assert raytrace._hit((0.0, 0.0), (1.0, 0.0), wall, 40.0, 4000) == 40.0


def test_partial_histogram_mass():
    """A window containing half the draws carries half the probability."""
    view = speckle.plot_speckle_ensemble(
        np.arange(10.0),
        hist_kw={"range": (0.0, 4.5)},
        i_c=0.0,
        gamma=1.0,
        p=0.0,
        phi_c=0.0,
        normalization=1.0,
        laws=lambda x, _: np.exp(-x),
    )
    assert sum(
        b.get_height() * b.get_width() for b in view.artists["hist"]
    ) == pytest.approx(0.5)
