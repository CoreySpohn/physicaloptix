"""prepare_speckles: the speckle science, computed once, as a prepared Sequence.

Everything scientific about a boiling dark hole -- the star at each instant of a
history, peak referencing, the display bounds, the dark-zone trace -- happens in
preparation. Frames, strips, and animations then only index the prepared storage, so
no renderer ever asks the optic again.
"""

from dataclasses import replace

import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

pytest.importorskip("eyepiece")

from eyepiece.prepared import (
    CurveView,
    ImageView,
    PanelGroup,
    Points,
    Region,
    find_element,
    map_rgba,
)

from physicaloptix.viz import prepare_speckles

# Matches the conftest speckle fixtures' grid.
SPECKLE_NPIX = 16


def _times(n=4):
    return np.linspace(0.0, 3.0, n)


def _cube(times):
    """Frames that change in time and differ along x and y."""
    y, x = np.ogrid[:SPECKLE_NPIX, :SPECKLE_NPIX]
    return np.stack([1e-9 * (1 + 0.5 * np.sin(t)) * (1.0 + x + 3 * y) for t in times])


def _bare(cube, times, **kwargs):
    kwargs.setdefault("sample_kind", "instantaneous")
    kwargs.setdefault("quantity", "total")
    return prepare_speckles(cube, times_s=times, **kwargs)


def _light_by_hand(hole, times):
    """Share of the star's light per pixel, from the arrays of its response.

    The pixels are the middle 16 of 22 samples in each direction, and the times lie
    before the second sample. Between the two the light lies on a line, and not the
    modes.
    """
    response, step_s = hole.response, float(hole.history.times_s[1])
    first, second = (
        jnp.abs(response.field(nm)[0][0]) ** 2 for nm in hole.history.nm[:2]
    )
    part = np.asarray(times)[:, None, None] / step_s
    middle = ((1 - part) * first + part * second)[:, 3:-3, 3:-3]
    return middle * response.grid.pixel_area / float(response.input_energy[0])


def _profile():
    from eyepiece.style import snapshot_profile

    return snapshot_profile()


# --- borrowed storage and fixed bounds -------------------------------------


def test_prepared_cube_is_shared_and_stills_keep_bounds():
    cube = np.arange(1, 25, dtype=np.float32).reshape(4, 2, 3)
    sequence = prepare_speckles(
        cube,
        times_s=np.array([0.0, 1.0, 3.0, 8.0]),
        bounds=(1.0, 24.0),
        sample_kind="instantaneous",
        quantity="total",
    )
    assert np.shares_memory(sequence.frame(2).data, cube)
    assert sequence.frame(2).data.dtype == np.float32
    assert sequence.frame(2).scale.vmax == 24
    assert sequence.strip([0, 1]).views[0].scale.vmax == 24


def test_negative_stride_and_read_only_memmap_keep_storage_and_orientation(tmp_path):
    base = np.arange(1, 1 + 3 * 4 * 5, dtype=np.float32).reshape(3, 4, 5)
    flipped = base[::-1, ::-1, :]
    sequence = _bare(flipped, _times(3), bounds=(1.0, 60.0))
    for index in range(3):
        frame = sequence.frame(index).data
        assert np.shares_memory(frame, base)
        assert frame.strides == flipped[index].strides
        assert np.array_equal(frame, flipped[index])

    path = tmp_path / "cube.npy"
    np.save(path, base)
    mapped = np.load(path, mmap_mode="r")
    assert not mapped.flags.writeable
    sequence = _bare(mapped, _times(3), bounds=(1.0, 60.0))
    frame = sequence.frame(1).data
    assert np.shares_memory(frame, mapped)
    assert frame.dtype == np.float32
    assert np.array_equal(frame, base[1])


def test_a_peak_divides_a_bare_cube_and_keeps_its_precision():
    cube = np.arange(1, 25, dtype=np.float32).reshape(4, 2, 3)
    sequence = _bare(cube, _times(4), peak=2.0)
    for index in range(4):
        data = sequence.frame(index).data
        assert data.dtype == np.float32
        assert np.array_equal(data, cube[index] / 2.0)
    assert sequence.frame(0).quantity == "contrast"


def test_supplied_bounds_bypass_the_percentiles(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("percentile was computed despite bounds=")

    monkeypatch.setattr(np, "percentile", boom)
    cube = np.arange(1, 25, dtype=float).reshape(4, 2, 3)
    sequence = _bare(cube, _times(4), bounds=(2.0, 20.0))
    scale = sequence.frame(0).scale
    assert (scale.kind, scale.vmin, scale.vmax) == ("log", 2.0, 20.0)


def test_default_total_bounds_are_whole_cube_percentiles():
    """A few near-zero pixels must not swallow the shared log norm."""
    cube = _cube(_times(3))
    cube[0, 0, 0] = 1e-19  # four decades below the bulk, as the real data has
    sequence = _bare(cube, _times(3))
    scale = sequence.frame(0).scale
    positive = cube[cube > 0]
    assert scale.vmin == pytest.approx(np.percentile(positive, 1.0))
    assert scale.vmax == pytest.approx(np.percentile(positive, 99.9))
    assert scale.vmin > 1e-12
    assert scale.floor == scale.vmin
    # One scale for every frame and every strip panel.
    assert all(sequence.frame(i).scale is scale for i in range(3))


# --- declared sample semantics ------------------------------------------------


def test_bare_arrays_must_declare_instantaneous_samples():
    cube = np.ones((2, 3, 3))
    with pytest.raises(ValueError, match="sample_kind"):
        prepare_speckles(cube, times_s=_times(2), quantity="total")
    with pytest.raises(ValueError, match="unsupported"):
        prepare_speckles(
            cube, times_s=_times(2), sample_kind="integrated", quantity="total"
        )


def test_bare_arrays_must_declare_total_or_delta():
    cube = np.ones((2, 3, 3))
    with pytest.raises(ValueError, match="quantity"):
        prepare_speckles(cube, times_s=_times(2), sample_kind="instantaneous")
    with pytest.raises(ValueError, match="quantity"):
        prepare_speckles(
            cube, times_s=_times(2), sample_kind="instantaneous", quantity="flux"
        )


def test_a_signed_delta_takes_a_diverging_scale_with_symmetric_bounds():
    cube = _cube(_times(3))
    cube = cube - cube.mean()
    sequence = _bare(cube, _times(3), quantity="delta")
    scale = sequence.frame(0).scale
    assert scale.kind == "symmetric"
    assert scale.cmap_role == "residual"
    assert scale.vmax == pytest.approx(np.max(np.abs(cube)))
    assert scale.vmin == -scale.vmax

    pinned = _bare(cube, _times(3), quantity="delta", bounds=(-5e-9, 5e-9))
    assert (pinned.frame(0).scale.vmin, pinned.frame(0).scale.vmax) == (-5e-9, 5e-9)
    with pytest.raises(ValueError, match="symmetric"):
        _bare(cube, _times(3), quantity="delta", bounds=(-1e-9, 5e-9))


def test_log_bounds_must_be_positive():
    cube = np.ones((2, 3, 3))
    with pytest.raises(ValueError, match="log"):
        _bare(cube, _times(2), bounds=(0.0, 1.0))


# --- validity -------------------------------------------------------------------


def test_one_valid_frame_among_invalid_frames_keeps_a_useful_scale():
    cube = np.full((3, 2, 2), np.nan)
    cube[1] = [[1.0, 10.0], [100.0, 1000.0]]
    sequence = _bare(cube, _times(3))
    scale = sequence.frame(0).scale
    assert scale.vmin == pytest.approx(np.percentile(cube[1], 1.0))
    assert scale.vmax == pytest.approx(np.percentile(cube[1], 99.9))

    profile = _profile()
    invalid = sequence.frame(0)
    rgba = map_rgba(invalid.data, valid=invalid.valid, scale=scale, profile=profile)
    assert np.all(rgba == np.asarray(profile.bad_rgba, dtype=np.uint8))
    valid = sequence.frame(1)
    rgba = map_rgba(valid.data, valid=valid.valid, scale=scale, profile=profile)
    # The clipped-low valid pixel reads as the table's first entry, not "bad".
    lut = profile.colormaps[scale.cmap_role]
    assert np.array_equal(rgba[0, 0], lut[0])
    assert not np.array_equal(rgba[0, 0], np.asarray(profile.bad_rgba))


def test_an_all_invalid_sequence_raises_a_named_error():
    cube = np.full((3, 2, 2), np.nan)
    with pytest.raises(ValueError, match="no positive finite valid sample"):
        _bare(cube, _times(3))
    with pytest.raises(ValueError, match="every frame is invalid"):
        _bare(cube, _times(3), quantity="delta")


def test_an_input_mask_is_captured_and_excluded_from_bounds():
    data = np.arange(1, 1 + 2 * 5 * 5, dtype=float).reshape(2, 5, 5)
    mask = np.zeros(data.shape, dtype=bool)
    mask[1, 4, 4] = True  # the cube's maximum, masked out
    cube = np.ma.masked_array(data, mask=mask)
    sequence = _bare(cube, _times(2))
    frame = sequence.frame(1)
    assert np.shares_memory(frame.data, data)
    assert not frame.valid[4, 4]
    assert frame.valid.sum() == 24
    kept = data[~mask]
    assert frame.scale.vmax == pytest.approx(np.percentile(kept, 99.9))


# --- the companion trace ---------------------------------------------------------


def _annulus_cube():
    """5x5 frames whose four distance-1 pixels average to the center value."""
    cube = np.arange(3 * 25, dtype=float).reshape(3, 5, 5) + 1.0
    cube[1, 1, 2] = np.nan  # one annulus pixel invalid
    cube[2, [1, 2, 2, 3], [2, 1, 3, 2]] = np.nan  # every annulus pixel invalid
    return cube


def test_annulus_trace_is_a_per_frame_masked_mean():
    cube = _annulus_cube()
    sequence = _bare(cube, _times(3), pixscale_lod=1.0, trace=(0.5, 1.2))
    series = find_element(sequence.frame(0), "series").xy[:, 1]
    assert series[0] == pytest.approx(13.0)  # mean of 8, 12, 14, 18
    assert series[1] == pytest.approx((37.0 + 39.0 + 43.0) / 3.0)
    assert np.isnan(series[2])  # no valid annulus pixel: missing, never zero


def test_annulus_trace_honours_an_input_mask():
    data = _annulus_cube()
    mask = np.zeros(data.shape, dtype=bool)
    mask[0, 3, 2] = True  # the 18 in frame 0
    sequence = _bare(
        np.ma.masked_array(data, mask=mask),
        _times(3),
        pixscale_lod=1.0,
        trace=(0.5, 1.2),
    )
    series = find_element(sequence.frame(0), "series").xy[:, 1]
    assert series[0] == pytest.approx((8.0 + 12.0 + 14.0) / 3.0)


def test_annulus_trace_takes_the_pixels_of_the_grid(boiling_hole):
    times = _times(4)
    radius = np.hypot(*map(np.asarray, boiling_hole.view["grid"].coordinates()))
    mask = (radius >= 0.5) & (radius <= 1.5)
    expected = _light_by_hand(boiling_hole, times)[:, mask].mean(axis=1)
    sequence = prepare_speckles(
        boiling_hole.star, times_s=times, **boiling_hole.view, trace=(0.5, 1.5)
    )
    drawn = find_element(sequence.frame(0), "series").xy[:, 1]
    assert np.allclose(drawn, expected, rtol=1e-6)


def test_trace_enabled_output_is_an_image_over_a_curve():
    cube = _annulus_cube()
    sequence = _bare(cube, _times(3), pixscale_lod=1.0, trace=(0.5, 1.2))
    frame = sequence.frame(1)
    assert isinstance(frame, PanelGroup)
    assert frame.direction == "column"
    image, trace = frame.views
    assert isinstance(image, ImageView) and isinstance(trace, CurveView)
    region = find_element(frame, "annulus")
    assert isinstance(region, Region)
    assert (region.inner_radius, region.outer_radius) == (0.5, 1.2)
    assert np.array_equal(region.center, [0.0, 0.0])
    active = find_element(frame, "active")
    assert isinstance(active, Points)
    series = find_element(frame, "series").xy
    assert np.array_equal(active.xy, series[1:2])
    assert trace.axes.aspect == "auto"
    # A missing trace datum is a gap row, not a point at zero.
    gap = find_element(sequence.frame(2), "active").xy
    assert np.all(np.isnan(gap[:, 1]))


def test_trace_disabled_output_is_a_single_image():
    sequence = _bare(np.ones((2, 3, 3)), _times(2), bounds=(0.5, 2.0))
    assert isinstance(sequence.frame(0), ImageView)


def test_a_supplied_series_is_used_as_given():
    series = np.array([1e-9, np.nan, 3e-9])
    sequence = _bare(_annulus_cube(), _times(3), trace=series)
    drawn = find_element(sequence.frame(0), "series").xy[:, 1]
    assert np.array_equal(drawn, series, equal_nan=True)
    with pytest.raises(KeyError):
        find_element(sequence.frame(0), "annulus")
    with pytest.raises(ValueError, match="2 points but 3 frames"):
        _bare(_annulus_cube(), _times(3), trace=np.zeros(2))


def test_an_annulus_needs_a_pixel_scale():
    with pytest.raises(ValueError, match="pixel scale"):
        _bare(_annulus_cube(), _times(3), trace=(0.5, 1.2))


# --- coordinates, time, and labels ---------------------------------------------


def test_pixel_scale_gives_lambda_over_d_pixel_edges():
    cube = np.ones((2, 4, 6))
    sequence = _bare(cube, _times(2), pixscale_lod=0.5, bounds=(0.5, 2.0))
    axes = sequence.frame(0).axes
    assert axes.x_limits == (-1.5, 1.5)
    assert axes.y_limits == (-1.0, 1.0)
    assert "/D" in axes.x_label and "/D" in axes.y_label
    assert axes.show_ticks


def test_without_a_pixel_scale_the_image_keeps_pixel_index_edges():
    cube = np.ones((2, 4, 6))
    axes = _bare(cube, _times(2), bounds=(0.5, 2.0)).frame(0).axes
    assert axes.x_limits == (-0.5, 5.5)
    assert axes.y_limits == (-0.5, 3.5)
    assert not axes.show_ticks


def test_times_are_held_in_a_readable_unit_shared_by_clock_and_trace():
    times_s = np.array([0.0, 86400.0, 172800.0])
    sequence = _bare(np.ones((3, 3, 3)), times_s, bounds=(0.5, 2.0), trace=np.ones(3))
    assert sequence.time_unit == "d"
    assert np.allclose(sequence.times, [0.0, 1.0, 2.0])
    frame = sequence.frame(1)
    assert find_element(frame, "clock").text == "1 d"
    assert find_element(frame, "trace").axes.x_label == "time [d]"
    assert find_element(frame, "active").xy[0, 0] == pytest.approx(1.0)


# --- an optic and its history ---------------------------------------------------


def test_a_frame_is_the_star_at_an_instant(boiling_hole):
    """Fails if the light is per arcsec, of another time, or without its still part."""
    times = np.array([0.0, 2e4, 4e4])
    hole = boiling_hole
    total = prepare_speckles(hole.star, times_s=times, **hole.view)
    expected = _light_by_hand(hole, times)
    seen = np.stack([total.frame(i).data for i in range(3)])
    np.testing.assert_allclose(seen, expected, rtol=1e-9, atol=1e-9 * expected.max())
    assert total.sample_kind == "instantaneous"
    assert total.frame(0).scale.kind == "log"
    assert total.frame(0).quantity == "flux fraction"
    assert total.frame(0).axes.x_limits == (-2.0, 2.0)

    delta = prepare_speckles(hole.star, times_s=times, **hole.view, quantity="delta")
    still = np.abs(hole.response.e_nom[0]) ** 2 * hole.response.grid.pixel_area / 2.0
    np.testing.assert_allclose(
        delta.frame(2).data, expected[2] - still[3:-3, 3:-3], atol=1e-9 * expected.max()
    )
    assert delta.frame(0).scale.kind == "symmetric"
    assert delta.frame(0).quantity == "flux fraction delta"
    contrast = prepare_speckles(hole.star, times_s=times, **hole.view, peak=0.25)
    np.testing.assert_allclose(contrast.frame(1).data, 4 * total.frame(1).data)
    assert contrast.frame(0).quantity == "contrast"


def test_an_optic_needs_its_history_its_pixels_and_a_wavelength(boiling_hole):
    hole = boiling_hole
    with pytest.raises(ValueError, match="history=, grid=, wavelength_nm="):
        prepare_speckles(hole.star, times_s=_times(3))
    with pytest.raises(ValueError, match="the view lasts"):
        prepare_speckles(hole.star, times_s=[0.0, 9e5], **hole.view)
    with pytest.raises(ValueError, match="quantity"):
        prepare_speckles(hole.star, times_s=_times(3), **hole.view, quantity="flux")
    with pytest.raises(ValueError, match="lambda/D"):
        view = hole.view | {"grid": hole.view["grid"].to_arcsec(500.0)}
        prepare_speckles(hole.star, times_s=_times(3), **view)


def test_pixels_that_the_optic_marks_are_not_drawn(boiling_hole):
    """Fails if a mark of the optic is dropped, as where its samples end."""
    hole = boiling_hole
    view = hole.view | {"grid": hole.response.grid}
    valid = prepare_speckles(hole.star, times_s=_times(2), **view).frame(0).valid
    assert valid[3:-3, 3:-3].all() and not valid[0].any() and not valid[:, 0].any()
    beyond = replace(hole.star, reach_nm=1e-3)
    with pytest.raises(ValueError, match="no positive finite valid sample"):
        prepare_speckles(beyond, times_s=_times(2), **hole.view)


@pytest.mark.parametrize(
    ("times_s", "problem"),
    [
        (None, "required"),
        ([], "nonempty"),
        ([[0.0, 1.0]], "1D"),
        ([0.0, float("nan")], "finite"),
        ([0.0, 0.0], "strictly increasing"),
        ([1.0, 0.0], "strictly increasing"),
    ],
)
def test_bad_times_are_refused_by_name(boiling_hole, times_s, problem):
    with pytest.raises(ValueError, match=f"times_s.*{problem}"):
        prepare_speckles(boiling_hole.star, times_s=times_s, **boiling_hole.view)


# --- prepared once ---------------------------------------------------------------


def test_every_view_lives_without_the_optic(boiling_hole, monkeypatch):
    """Fails if a still, a strip or a movie asks the optic again."""
    import eyepiece.mpl as mpl

    sequence = prepare_speckles(
        boiling_hole.star, times_s=_times(4), **boiling_hole.view, trace=(0.5, 1.5)
    )

    def broken(*args, **kwargs):
        raise RuntimeError("the optic was asked after preparation")

    monkeypatch.setattr(type(boiling_hole.star), "columns", broken)

    frame = sequence.frame(2)
    strip = sequence.strip([0, 3])
    result = mpl.render(sequence.frame(0))
    result.update(frame)
    assert np.array_equal(result.view.views[0].data, frame.views[0].data)
    mpl.render(strip)
    anim = mpl.animate(sequence, run_time=0.4, fps=10)
    for index in range(anim.n_frames):
        anim.draw(anim.fig, index)
    plt.close("all")


# --- renderers treat missing trace data as gaps ----------------------------------


def _gappy_sequence():
    series = np.array([2.0, np.nan, 4.0])
    return _bare(np.ones((3, 3, 3)), _times(3), bounds=(0.5, 2.0), trace=series), series


def test_matplotlib_hides_a_missing_trace_datum_without_losing_handles():
    import eyepiece.mpl as mpl

    sequence, _ = _gappy_sequence()
    result = mpl.render(sequence.frame(0))
    marker = result.parts["active"]
    line = result.parts["series"]
    assert np.isnan(line.get_ydata()[1])  # the path breaks at the gap
    result.update(sequence.frame(1))
    assert result.parts["active"] is marker
    assert np.ma.getmaskarray(marker.get_offsets()).all()
    result.update(sequence.frame(2))
    assert not np.ma.getmaskarray(marker.get_offsets()).any()
    assert marker.get_offsets()[0, 1] == pytest.approx(4.0)
    plt.close("all")


# --- the clock format -------------------------------------------------------------


def test_a_clock_format_labels_frames_and_strips_alike():
    times_s = np.array([0.0, 86400.0, 3.2911 * 86400.0])
    sequence = _bare(
        np.ones((3, 3, 3)),
        times_s,
        bounds=(0.5, 2.0),
        clock_fmt="t = {value:.2f} {unit}",
    )
    assert find_element(sequence.frame(0), "clock").text == "t = 0.00 d"
    assert find_element(sequence.frame(2), "clock").text == "t = 3.29 d"
    strip = sequence.strip([2])
    assert find_element(strip, "0/clock").text == "t = 3.29 d"
    with pytest.raises(KeyError):
        find_element(strip, "0/time")  # the clock is the only time label


def test_the_default_clock_format_is_eyepiece_compact_text():
    sequence = _bare(np.ones((2, 3, 3)), np.array([0.0, 7.0]), bounds=(0.5, 2.0))
    assert find_element(sequence.frame(0), "clock").text == "0 s"
    assert find_element(sequence.frame(1), "clock").text == "7 s"


def test_a_bad_clock_format_is_refused(boiling_hole):
    with pytest.raises(ValueError, match="fmt"):
        prepare_speckles(
            boiling_hole.star,
            times_s=_times(3),
            **boiling_hole.view,
            clock_fmt="{epoch}",
        )
