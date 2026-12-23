"""Speckle boiling, prepared once: the science behind every boiling view.

``prepare_speckles`` does all of the scientific work a boiling dark hole
needs -- the star of an optic at each instant of a history, peak referencing,
choosing the shared display bounds, and computing the dark-zone trace --
exactly once, and returns an ``eyepiece`` prepared ``Sequence``. A still
(``sequence.frame(i)``), a strip of epochs (``sequence.strip([...])``), and a
Matplotlib movie (``eyepiece.mpl.animate``) are then all views of that one
prepared storage; none of them asks the optic again.

This module never imports Matplotlib or a renderer.

**One scale across time, always.** The display bounds are resolved once
from the whole sequence (or taken from the caller) and held for every
frame, every strip panel, and every movie frame. Renormalizing per epoch
rescales each frame to fill the same color range, so a dark hole that is
quietly boiling and one that is degrading by an order of magnitude would
render identically. The shared scale is the measurement.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from eyepiece.prepared import (
    ArrayChannel,
    AxisSpec,
    Clock,
    CurveView,
    ImageView,
    Label,
    PanelGroup,
    Path,
    Points,
    Region,
    Scale,
    Sequence,
    resolve_bounds,
)
from hwoutils.constants import d2s
from hwoutils.status import is_unknown
from optixstuff.grids import PixelGrid
from optixstuff.optics import AbstractOptics

# Stable element IDs of a prepared speckle view. The image, its acquisition
# clock, and the dark-zone annulus always sit on one image panel; the trace
# panel (present only when a trace is requested) carries the full series and
# the one-point active datum.
GROUP_ID = "speckles"
IMAGE_ID = "image"
CLOCK_ID = "clock"
ANNULUS_ID = "annulus"
TRACE_ID = "trace"
SERIES_ID = "series"
ACTIVE_ID = "active"

_QUANTITIES = ("total", "delta")
_INSTANTANEOUS = "instantaneous"
_SECONDS = (("d", d2s), ("h", 3600.0), ("min", 60.0), ("s", 1.0))
_LOW_PERCENTILE = 1.0
_HIGH_PERCENTILE = 99.9
_CLOCK_XY = (0.03, 0.97)
_TRACE_MARGIN = 0.05
_LOD_LABELS = ("x [\u03bb/D]", "y [\u03bb/D]")


# --- declared semantics -------------------------------------------------------


def _check_sample_kind(sample_kind, *, is_optic):
    """Accept instantaneous samples only; a bare array must say so.

    Raises:
        ValueError: ``sample_kind`` is anything but ``"instantaneous"``, or a
            bare array leaves it undeclared.
    """
    if sample_kind is None:
        if is_optic:
            return
        msg = (
            "prepare_speckles: a bare array must declare its samples, "
            "sample_kind='instantaneous' (an optic is asked for instants)"
        )
        raise ValueError(msg)
    if sample_kind != _INSTANTANEOUS:
        msg = (
            f"prepare_speckles: sample_kind={sample_kind!r} is unsupported; "
            "prepared speckle sequences hold instantaneous samples only "
            "(exposure-integrated frames need a later contract extension)"
        )
        raise ValueError(msg)


def _output_quantity(quantity, *, is_optic):
    """Whether the prepared frames are a total intensity or a signed delta.

    Raises:
        ValueError: A quantity that is neither, or a bare array without one.
    """
    if is_optic and quantity is None:
        return "total"
    if quantity not in _QUANTITIES:
        msg = (
            "prepare_speckles: a bare array must declare quantity='total' or "
            f"quantity='delta', got {quantity!r}"
        )
        raise ValueError(msg)
    return quantity


# --- the optic: ask for its star at each instant -------------------------------


@eqx.filter_jit
def _instants(optic, history, times_s, wavelength_nm, grid):
    """Return the star per square arcsec at each time ``(t, y, x)``, and its marks."""

    def at(time_s):
        wavefront = None if history is None else history.over(time_s, time_s)
        nodes = wavelength_nm[None]
        star = optic.columns(jnp.zeros(2), jnp.zeros(()), nodes, grid, wavefront)
        return star.data[0], star.status[0]

    return jax.lax.map(at, times_s)


def _optic_cube(optic, times_s, *, history, grid, wavelength_nm, quantity):
    """The share of the star's light in each pixel at each time, and what is known.

    Raises:
        ValueError: No history, grid or wavelength, or a history that does not reach
            all of the times.
    """
    given = {"history": history, "grid": grid, "wavelength_nm": wavelength_nm}
    missing = [f"{name}=" for name, value in given.items() if value is None]
    if missing:
        msg = (
            f"prepare_speckles: an optic needs {', '.join(missing)} too: what the "
            "wavefront did, the pixels in lambda/D, and one wavelength"
        )
        raise ValueError(msg)
    if grid.unit != "lod" or np.ndim(wavelength_nm):
        msg = "prepare_speckles: expected a grid in lambda/D and one wavelength"
        raise ValueError(msg)
    history.require_covers(times_s[0], times_s[-1], "the view")
    seen_by = grid.to_arcsec(float(wavelength_nm))
    nm = jnp.asarray(float(wavelength_nm))
    data, words = _instants(optic, history, jnp.asarray(times_s), nm, seen_by)
    if quantity == "delta":
        still, marks = _instants(optic, None, jnp.zeros(1), nm, seen_by)
        data, words = data - still, words | marks
    valid = ~np.asarray(is_unknown(words))
    return np.asarray(data) * seen_by.pixel_area, None if valid.all() else valid


# --- the bare-array branch: borrow unless a transformation is asked for -----


def _split_mask(values):
    """Plain data and a validity mask (None when the input carries no mask)."""
    mask = np.ma.getmask(values)
    data = np.asarray(np.ma.getdata(values))
    valid = None if mask is np.ma.nomask else ~np.ma.getmaskarray(values)
    return data, valid


def _bare_cube(data, n_times):
    """Check a precomputed cube, whose units are those of whoever built it.

    Raises:
        ValueError: The cube is not a numeric ``(n_t, y, x)`` array, or its
            length does not match ``times_s``.
    """
    if not np.issubdtype(data.dtype, np.number):
        msg = f"boiling: precomputed frames must be numeric, got {data.dtype}"
        raise ValueError(msg)
    if data.ndim != 3:
        msg = f"boiling: precomputed frames must be (n_t, y, x), got {data.shape}"
        raise ValueError(msg)
    if len(data) != n_times:
        msg = f"boiling: {len(data)} precomputed frames but {n_times} times_s"
        raise ValueError(msg)
    return data


# --- display scale -------------------------------------------------------------


def _valid_frames(cube, valid):
    """(data, valid) pairs per frame, for eyepiece's streaming bound resolver."""
    for index in range(len(cube)):
        yield cube[index], None if valid is None else valid[index]


def _log_bounds(cube, valid):
    """The shared log scale's bounds: whole-sequence percentiles.

    A dark hole's total intensity has a long thin tail at both ends -- a few
    pixels within numerical noise of zero, a few pinned speckles far above
    the bulk. Taking the raw min and max hands those outliers the whole
    color range and flattens everything else into the top decade: on a real
    EAC-1 cube the raw minimum sits four decades below the first percentile.
    So the default spans the 1st to 99.9th percentile of every positive,
    finite, valid sample of the WHOLE sequence (still one scale for every
    frame, which is the invariant that matters).

    Raises:
        ValueError: No positive finite valid sample exists, or the
            percentiles coincide (constant input needs explicit bounds).
    """
    keep = np.isfinite(cube) & (cube > 0)
    if valid is not None:
        keep &= valid
    positive = cube[keep]
    if not positive.size:
        msg = (
            "prepare_speckles: cannot resolve display bounds, no positive "
            "finite valid sample in any frame"
        )
        raise ValueError(msg)
    low = float(np.percentile(positive, _LOW_PERCENTILE))
    high = float(np.percentile(positive, _HIGH_PERCENTILE))
    if not low < high:
        msg = (
            f"prepare_speckles: display bounds are degenerate ({low}, {high}) "
            "(constant input); pass bounds="
        )
        raise ValueError(msg)
    return low, high


def _scale(cube, valid, quantity, bounds):
    """One Scale for the whole sequence: log for a total, symmetric for a delta.

    Supplied bounds are validated and used as given, and bypass every
    statistic. Otherwise a total spans whole-sequence percentiles and a
    delta spans the largest valid finite magnitude, symmetric about zero.
    """
    if quantity == "delta":
        low, high = resolve_bounds(
            _valid_frames(cube, valid), kind="symmetric", bounds=bounds
        )
        return Scale("symmetric", low, high, cmap_role="residual")
    if bounds is not None:
        low, high = resolve_bounds((), kind="log", bounds=bounds)
    else:
        low, high = _log_bounds(cube, valid)
    return Scale("log", low, high, cmap_role="intensity", floor=low)


# --- time, coordinates, and the trace ---------------------------------------


def _check_times(times_s):
    """Validate acquisition times before anything is evaluated.

    Raises:
        ValueError: ``times_s`` is None, empty, not 1D, nonfinite, or not
            strictly increasing, naming ``times_s``.
    """
    if times_s is None:
        raise ValueError("times_s is required: one acquisition time per frame")
    times = np.asarray(times_s, dtype=float)
    if times.ndim != 1 or times.size == 0:
        msg = f"times_s must be a nonempty 1D array, got shape {times.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(times)):
        raise ValueError("times_s must be finite")
    if times.size > 1 and not np.all(np.diff(times) > 0):
        raise ValueError("times_s must be strictly increasing")
    return times


def _time_unit(times_s):
    """The largest time unit that keeps the numbers readable, and its divisor."""
    span = float(np.max(np.abs(times_s))) if len(times_s) else 0.0
    return next(((u, d) for u, d in _SECONDS if span >= 2.0 * d), _SECONDS[-1])


def _image_axes(grid, scale, calibrated):
    """Build display axes from the grid's outer edges."""
    x0, x1, y0, y1 = grid.extent()
    labels = _LOD_LABELS if calibrated else ("", "")
    return AxisSpec(
        *labels,
        (x0 * scale, x1 * scale),
        (y0 * scale, y1 * scale),
        show_ticks=calibrated,
    )


def _annulus_series(cube, valid, annulus):
    """The dark-zone mean per frame, over that frame's valid finite pixels.

    A frame with no valid finite pixel in the annulus has no mean: its datum
    is NaN (a missing sample drawn as a gap), never zero.
    """
    series = np.empty(len(cube), dtype=float)
    for index, frame in enumerate(cube):
        keep = annulus & np.isfinite(frame)
        if valid is not None:
            keep &= valid[index]
        series[index] = frame[keep].mean() if np.any(keep) else np.nan
    return series


def _trace_series(trace, cube, valid, grid, scale, calibrated):
    """The companion trace: a supplied series, or a dark-zone mean per frame.

    A TUPLE is read as ``(iwa_lod, owa_lod)`` and the series is computed as
    the mean over that annulus, frame by frame. Anything else is read as an
    already-computed ``(n_t,)`` series, which is how a maintenance loop's
    ``contrast_history`` drops straight in. The tuple-versus-sequence split
    is what keeps a two-frame sequence unambiguous.

    Returns:
        A ``(series, radii)`` pair; ``radii`` is ``(iwa_lod, owa_lod)`` for
        the annulus form and None for a supplied series.

    Raises:
        ValueError: A tuple form with no pixel scale, or a series whose
            length does not match the frame count.
    """
    if isinstance(trace, tuple):
        if not calibrated:
            msg = (
                "boiling: trace=(iwa_lod, owa_lod) needs a pixel scale to "
                "place the annulus; pass a precomputed (n_t,) series instead"
            )
            raise ValueError(msg)
        iwa_lod, owa_lod = (float(v) for v in trace)
        radius = np.asarray(grid.radius()) * scale
        annulus = (radius >= iwa_lod) & (radius <= owa_lod)
        return _annulus_series(cube, valid, annulus), (iwa_lod, owa_lod)

    series = np.asarray(trace, dtype=float).ravel()
    if len(series) != len(cube):
        msg = f"boiling: trace has {len(series)} points but {len(cube)} frames"
        raise ValueError(msg)
    return series, None


def _padded_limits(values):
    """Finite, strictly increasing limits around the finite ``values``."""
    finite = values[np.isfinite(values)]
    if not finite.size:
        return (0.0, 1.0)
    low, high = float(finite.min()), float(finite.max())
    span = high - low
    if span > 0:
        pad = _TRACE_MARGIN * span
    else:
        pad = _TRACE_MARGIN * abs(high) if high else 0.5
    return (low - pad, high + pad)


# --- the prepared sequence -----------------------------------------------------


def prepare_speckles(
    optic_or_cube,
    *,
    times_s,
    history=None,
    grid=None,
    wavelength_nm=None,
    peak=None,
    pixscale_lod=None,
    trace=None,
    bounds=None,
    sample_kind=None,
    quantity=None,
    clock_fmt=None,
):
    """Prepare a boiling dark hole once, as a replayable eyepiece ``Sequence``.

    With an optic each frame is its star at an instant of the history, a point on the
    axis, as the share of the star's light in each pixel::

        history = process.draw(key, times_s)
        star = star_of(process.response, rest, reach_nm=0.5)
        sequence = prepare_speckles(
            star, history=history, times_s=times_s, grid=grid, wavelength_nm=550.0
        )

    Args:
        optic_or_cube: An optic, such as a ``DeliveredStar`` or a ``LiveOptics``; or a
            precomputed ``(n_t, y, x)`` array (a ``numpy.ma.MaskedArray``'s
            mask is captured as validity). An optic is asked once per epoch. A bare
            array is borrowed as given unless ``peak=`` divides it.
        times_s: Acquisition times in seconds, finite and strictly
            increasing, one per frame. The sequence holds them in the
            largest unit that keeps the numbers readable (``"d"``, ``"h"``,
            ``"min"``, or ``"s"``, named by ``sequence.time_unit``), which
            the clock label and the trace axis share.
        history: What the wavefront did, a ``WavefrontHistory`` that reaches all of
            the times. For an optic only, and required there, like the next two.
        grid: Pixels of the frames, a ``PixelGrid`` in lambda/D at the wavelength.
        wavelength_nm: Wavelength of the star.
        peak: The frames are divided by it, which makes them contrast: the share of
            the star's light in the brightest pixel of its image without the mask, on
            the same grid. None leaves flux fractions.
        pixscale_lod: Pixel scale in lambda/D for a bare array. With a pixel scale
            the image has lambda/D pixel-edge extents centered on zero; without one
            it keeps pixel-index edges with no tick labels.
        trace: Optional companion trace under the image. A TUPLE
            ``(iwa_lod, owa_lod)`` computes the dark-zone mean over that
            annulus per frame, from valid finite pixels only (a frame with
            none is a missing datum, never zero); any other value is an
            already-computed ``(n_t,)`` series used as given.
        bounds: Display ``(vmin, vmax)`` in the prepared quantity's units.
            A total needs ``0 < vmin < vmax``; a delta needs symmetric
            bounds, ``vmin == -vmax``. None resolves them from the whole
            sequence: the 1st to 99.9th percentile of the positive valid
            finite samples for a total, the largest valid finite magnitude
            for a delta.
        sample_kind: What each frame samples. Only ``"instantaneous"`` is
            supported. A bare array must say so.
        quantity: ``"total"`` or ``"delta"``. A bare array must declare it. An optic
            gives the total by default, and the delta over its star without a
            history on request.
        clock_fmt: ``str.format`` template for the acquisition-time label,
            using only ``{value}`` (the time, a float, in ``time_unit``)
            and ``{unit}``, e.g. ``"t = {value:.2f} {unit}"``. None uses
            eyepiece's compact default. The frame labels and a strip's
            per-panel time labels share it.

    Returns:
        A ``Sequence``. Without a trace its frames are one ``ImageView``
        (id ``"image"``) carrying a ``"clock"`` label, whose text is the
        acquisition time. With a trace they are a column ``PanelGroup``
        (id ``"speckles"``) of that image, with an ``"annulus"`` ``Region``
        for the annulus form, over a ``CurveView`` (id ``"trace"``) holding
        the full ``"series"`` path and the one-point ``"active"`` datum. A
        total uses a log scale (``"intensity"`` colormap role, display floor
        at ``vmin``); a delta a symmetric one (``"residual"`` role), with a
        quantity label that names it a delta.

    Raises:
        ValueError: Missing, empty, nonfinite, or nonincreasing
            ``times_s`` (checked before any evaluation); undeclared or
            unsupported sample semantics, a missing quantity, an optic without
            its history, grid or wavelength, a history that ends too early, a
            malformed cube or trace, invalid bounds, or a sequence with no valid
            sample to scale.
    """
    is_optic = isinstance(optic_or_cube, AbstractOptics)
    _check_sample_kind(sample_kind, is_optic=is_optic)
    quantity = _output_quantity(quantity, is_optic=is_optic)
    # Validated before any evaluation, like every other argument.
    clock = Clock(CLOCK_ID) if clock_fmt is None else Clock(CLOCK_ID, fmt=clock_fmt)
    times_s = _check_times(times_s)

    if is_optic:
        cube, valid = _optic_cube(
            optic_or_cube,
            times_s,
            history=history,
            grid=grid,
            wavelength_nm=wavelength_nm,
            quantity=quantity,
        )
    else:
        cube, valid = _split_mask(optic_or_cube)
        cube, grid = _bare_cube(cube, len(times_s)), None
    if peak is not None:
        cube = cube / float(peak)

    calibrated = grid is not None or pixscale_lod is not None
    pixel_scale = 1.0
    if grid is None:
        pixel_scale = 1.0 if pixscale_lod is None else float(pixscale_lod)
        center = None if calibrated else (0, 0)
        grid = PixelGrid.regular(cube.shape[-2:], 1, "pixel", center=center)
    axes = _image_axes(grid, pixel_scale, calibrated)
    scale = _scale(cube, valid, quantity, bounds)
    base_label = "contrast" if peak is not None else "flux fraction"
    label = base_label if quantity == "total" else f"{base_label} delta"
    unit, divisor = _time_unit(times_s)
    times = times_s / divisor
    clock_text = clock.fmt.format(value=float(times[0]), unit=unit)

    series = radii = None
    if trace is not None:
        series, radii = _trace_series(trace, cube, valid, grid, pixel_scale, calibrated)

    marks = [Label(CLOCK_ID, clock_text, _CLOCK_XY, space="panel")]
    if radii is not None:
        marks.append(
            Region(
                ANNULUS_ID,
                np.zeros(2),
                outer_radius=radii[1],
                inner_radius=radii[0],
                label="trace annulus",
            )
        )
    image = ImageView(
        IMAGE_ID,
        cube[0],
        axes,
        scale,
        label,
        valid=None if valid is None else valid[0],
        marks=tuple(marks),
    )
    channels = [ArrayChannel(IMAGE_ID, "data", cube), clock]
    if valid is not None:
        channels.append(ArrayChannel(IMAGE_ID, "valid", valid))

    if series is None:
        return Sequence(image, times, unit, tuple(channels))

    trace_xy = np.stack([times, series], axis=1)
    trace_view = CurveView(
        TRACE_ID,
        AxisSpec(
            f"time [{unit}]",
            label,
            _padded_limits(times),
            _padded_limits(series),
            aspect="auto",
        ),
        marks=(
            Path(SERIES_ID, trace_xy, label="dark-zone trace"),
            Points(ACTIVE_ID, trace_xy[:1]),
        ),
    )
    channels.append(ArrayChannel(ACTIVE_ID, "xy", trace_xy[:, None, :]))
    template = PanelGroup(GROUP_ID, (image, trace_view), direction="column")
    return Sequence(template, times, unit, tuple(channels))
