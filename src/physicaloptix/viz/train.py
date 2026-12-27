"""plot_path: the typed optical-train rail + per-stage field panels.

The rail uses ``eyepiece.plot.rail`` for optical glyphs. Every panel goes
through ``fields._resolve`` / ``fields._draw_panel``, the same machinery
as ``plot_field``, to reduce chromatic fields consistently.

``native_dpi`` gives the resolution that renders the pixels of a panel 1:1.
"""

from itertools import pairwise

import eyepiece as ep
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure, SubFigure

from physicaloptix.core import PlaneKind
from physicaloptix.elements import (
    AngularMask,
    FocalPlaneMask,
    MultiScaleVortex,
    PlacedStop,
    SampledOptic,
    WindowMask,
)
from physicaloptix.elements.focal_mask import RowMask
from physicaloptix.system import OpticalSystem
from physicaloptix.transforms import Fraunhofer, FullBandFraunhofer, WindowedFraunhofer
from physicaloptix.viz.fields import (
    _draw_panel,
    _intensity_from,
    _label_plane,
    _resolve,
)

# Optical kind (physicaloptix's vocabulary, from _infer_kind) -> eyepiece's
# rail glyph vocabulary (eyepiece.plot.schematic.GLYPHS).
_GLYPH_FOR_KIND = {
    "source": "source",
    "intermediate": "pupil",
    "pupil": "pupil",
    "focal": "focal",
    "pupil_mask": "mask",
    "lyot_stop": "lyot",
    "apodizer": "apodizer",
    "fpm": "fpm",
    "detector": "detector",
}

_LOG_FLOOR_RATIO = 1e-8
# Passed as the floor= positional arg on the phase path too, but _draw_panel's
# phase branch (-> fields._plot_phase) never reads it -- only the intensity
# branch does. Kept as an explicit placeholder rather than None so the call
# signature stays uniform across both kinds.
_PHASE_FLOOR = 1e-20
_FIG_WIDTH_PER_PANEL_IN = 2.2
_RAIL_HEIGHT_RATIO = 0.6


def _infer_kind(op, name):
    """A display glyph kind for a stage, from its type and name."""
    if isinstance(
        op, (AngularMask, WindowMask, FocalPlaneMask, RowMask, MultiScaleVortex)
    ):
        return "fpm"
    if isinstance(op, (Fraunhofer, FullBandFraunhofer, WindowedFraunhofer)):
        if getattr(op, "plane_out", None) is PlaneKind.PUPIL:
            return "pupil"
        return "detector"
    if isinstance(op, (PlacedStop, SampledOptic)):
        if getattr(op, "plane", None) is PlaneKind.FOCAL:
            return "fpm"
        lowered = name.lower()
        if "lyot" in lowered:
            return "lyot_stop"
        if "apod" in lowered:
            return "apodizer"
        return "pupil_mask"
    if getattr(op, "plane_out", None) in (PlaneKind.FOCAL, PlaneKind.DETECTOR):
        return op.plane_out.value
    return "pupil_mask"


def _planes_for_stages(name_kind_pairs):
    """``(name, glyph)`` rail entries from ``(name, kind)`` pairs.

    The one place the kind -> eyepiece-glyph mapping
    (``_GLYPH_FOR_KIND``) is applied, shared by ``plot_path``'s
    ``_draw_rail`` and ``minimap`` so the two never build a second,
    divergent path from stages to rail entries. A ``kind`` not in
    ``_GLYPH_FOR_KIND`` (e.g. a ``kinds=`` override already spelled in
    eyepiece's own glyph vocabulary, such as ``"focal"`` or ``"pupil"``)
    passes through unchanged rather than raising a bare ``KeyError`` here;
    ``eyepiece.plot.rail`` itself validates the final glyph name and raises a
    ``ValueError`` naming the accepted set for anything still unknown.
    """
    return [(name, _GLYPH_FOR_KIND.get(kind, kind)) for name, kind in name_kind_pairs]


def native_dpi(n_pix, panel_height_in=1.6):
    """The dpi that renders ``n_pix`` pixels 1:1 at a panel this tall.

    Args:
        n_pix: Number of pixels along the panel's side.
        panel_height_in: Panel height in inches.

    Returns:
        The smallest integer dpi at which ``n_pix`` pixels span
        ``panel_height_in`` inches without downsampling.
    """
    return int(np.ceil(n_pix / panel_height_in))


def _validate_fig(fig):
    """Raise if ``fig`` is neither None nor a Figure/SubFigure plot_path owns.

    Raises:
        TypeError: ``fig`` is some other object (e.g. a bare Axes or an
            Axes array) -- named explicitly since a caller who wants to
            embed into an existing layout needs a SubFigure, not an Axes.
    """
    if fig is not None and not isinstance(fig, (Figure, SubFigure)):
        msg = (
            f"plot_path: fig= must be a Figure or SubFigure, got "
            f"{type(fig).__name__}; pass a Figure for plot_path to own, a "
            "SubFigure to embed into (e.g. from fig.subfigures(...)), or "
            "leave fig=None"
        )
        raise TypeError(msg)


def _row_layout(rail, show_phase, panel_height_in):
    """``(rows, height_ratios)`` for the gridspec of one rail+panel block."""
    heights = [panel_height_in]
    if show_phase:
        heights.append(panel_height_in)
    if rail:
        heights = [_RAIL_HEIGHT_RATIO, *heights]
    return len(heights), heights


def _owned_figsize(n_cols, height_ratios):
    width = _FIG_WIDTH_PER_PANEL_IN * max(n_cols, 1)
    height = sum(height_ratios) + 0.8
    return width, height


def _rail_positions(n, rail_kw):
    """X positions for ``n`` rail planes; caller-supplied ``positions`` wins.

    The rail axes spans the SAME gridspec width as the ``n`` panel columns
    below it (``gs[0, :]`` over the same ``n``-column row), so its [0, 1]
    axes-fraction coordinate maps linearly onto that combined width. The
    default is therefore each column's own center, ``(i + 0.5) / n``, so
    every glyph sits directly above its panel; anything
    else (e.g. an even ``linspace`` padded away from the edges) drifts off
    by a growing fraction of a panel width as ``n`` shrinks.
    """
    if rail_kw and "positions" in rail_kw:
        return list(rail_kw["positions"])
    return list((np.arange(n) + 0.5) / n)


def _draw_rail(target, gs, stages, rail_kw, highlight):
    """Draw the rail spanning the top gridspec row, with plane sublabels.

    ``eyepiece.plot.rail`` owns the glyph + label; the ``PlaneKind.value`` text
    under each plane is physicaloptix's own decoration, added post-hoc so it
    lines up with the exact x position each plane was drawn at.
    """
    rail_ax = target.add_subplot(gs[0, :])
    positions = _rail_positions(len(stages), rail_kw)
    rail_kwargs = dict(rail_kw or {})
    rail_kwargs["positions"] = positions
    if highlight is not None:
        rail_kwargs.setdefault("highlight", highlight)
    planes = _planes_for_stages([(name, kind) for name, kind, _ in stages])
    # A focal mask acts at a focus even when its output tap is the relayed
    # pupil. Place the lenses on either side of the mask in that case.
    locations = [
        PlaneKind.FOCAL
        if kind in ("fpm", "phase_mask", "field_stop", "focal")
        else item.plane
        for _, kind, item in stages
    ]
    rail_kwargs.setdefault(
        "gaps",
        [
            "fourier"
            if PlaneKind.PUPIL in (a, b)
            and (PlaneKind.FOCAL in (a, b) or PlaneKind.DETECTOR in (a, b))
            else "none"
            for a, b in pairwise(locations)
        ],
    )
    rail_result = ep.plot.rail(planes, ax=rail_ax, **rail_kwargs)
    for x, location in zip(positions, locations, strict=True):
        rail_ax.text(
            x, -0.06, location.value, ha="center", va="top", fontsize=7, color="0.5"
        )
    return rail_ax, rail_result.artists


def _phase_channel(item, channel):
    """The chromatic channel index a phase panel draws, or None for mono.

    ``channel=None`` (the default) auto-selects the middle band -- a
    chromatic Field has no single phase, so *some* deterministic choice is
    needed for the phase row, and the intensity row already gets the
    physically meaningful chromatic answer (the weight-summed intensity)
    for free. A caller who wants a specific band passes ``channel=``.

    Raises:
        ValueError: ``channel`` is out of range for this Field's band
            count -- named and range-listing, rather than the bare
            ``IndexError`` a raw ``data[channel]`` would raise deeper
            inside ``fields._resolve``.
    """
    data = np.asarray(item.data)
    if data.ndim != 3:
        return None
    nlam = data.shape[0]
    if channel is None:
        return nlam // 2
    if not (0 <= channel < nlam):
        msg = (
            f"plot_path: channel={channel} out of range for a "
            f"{nlam}-band chromatic Field; valid range is 0..{nlam - 1}"
        )
        raise ValueError(msg)
    return channel


def _draw_stage_panel(ax, item, kind_of_panel, override, imshow_kw, channel=None):
    """Draw one panel (intensity or phase) for a tapped Field, via fields.py.

    Args:
        ax: Axes to draw into.
        item: The tapped ``Field``.
        kind_of_panel: "intensity" or "phase".
        override: An optional ``(vmin, vmax)`` pair overriding the default
            per-panel log floor (intensity only; ignored for phase). Either
            entry may be ``None`` to fall back individually: the floor for
            ``vmin``, the panel's own peak for ``vmax``.
        imshow_kw: Extra kwargs forwarded to the underlying ``imshow``.
        channel: Wavelength index for a chromatic Field's phase row
            (ignored for intensity, which always shows the weight-summed
            answer, and for a mono Field). ``None`` auto-selects the middle
            band; see ``_phase_channel``.

    Returns:
        The drawn image artist.
    """
    is_phase = kind_of_panel == "phase"
    resolve_channel = _phase_channel(item, channel) if is_phase else None
    data, extent, plane = _resolve(item, resolve_channel, kind_of_panel)
    vmin = vmax = None
    floor = _PHASE_FLOOR
    if kind_of_panel == "intensity":
        peak = float(_intensity_from(data).max())
        default_floor = peak * _LOG_FLOOR_RATIO
        if override is not None:
            ov_vmin, ov_vmax = override
            vmin = default_floor if ov_vmin is None else ov_vmin
            # ov_vmax=None passes through: imshow_log then derives it itself.
            vmax = ov_vmax
            floor = vmin
        else:
            floor = default_floor
    result, _, _ = _draw_panel(
        ax,
        data,
        kind_of_panel,
        extent,
        None,
        vmin,
        vmax,
        floor,
        False,
        None,
        imshow_kw,
        None,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    _label_plane(result.ax, plane)
    return result.artists["image"]


def _draw_block(
    target,
    stages,
    *,
    rail,
    show_phase,
    panel_norms,
    rail_kw,
    imshow_kw,
    panel_height_in,
    highlight=None,
    channel=None,
    gs=None,
    label=None,
):
    """Draw one rail+panels block (a whole ``OpticalPath``, or one branch row).

    Every axes this draws is added directly to ``target`` (via
    ``target.add_subplot``), so ``axes.figure is target`` for every one of
    them regardless of whether ``target`` is the top-level owned ``Figure``
    or a caller-supplied ``SubFigure`` -- see ``gs``.

    Args:
        target: The Figure or SubFigure every axes is added to.
        stages: ``(name, kind, Field)`` triples, input first, in draw order.
        rail: Whether to draw the schematic rail spanning the top row.
        show_phase: Whether to append a row of phase panels.
        panel_norms: Optional sequence of ``(vmin, vmax)`` overrides, one
            per intensity panel; see ``plot_path``.
        rail_kw: Extra kwargs forwarded to ``eyepiece.plot.rail``.
        imshow_kw: Extra kwargs forwarded to every panel's ``imshow``.
        panel_height_in: Height, in inches, of one panel row.
        highlight: Plane label to draw in the accent color on the rail, or
            None. Must be one of ``stages``' own names -- ``eyepiece.plot.rail``
            raises if it is not.
        channel: Wavelength index for a chromatic Field's phase row; see
            ``plot_path``.
        gs: A pre-built gridspec (or ``SubplotSpec`` gridspec, from
            ``outer_gs[row, 0].subgridspec(...)``) sized ``(rows, len(stages))``
            to draw this block's cells into. ``None`` (the ``OpticalPath``
            case) builds one fresh via ``target.add_gridspec(...)``; an
            ``OpticalSystem`` branch row instead passes its own nested
            subgridspec so every branch's axes still resolve to the ONE
            owned/caller-supplied Figure or SubFigure, never a
            per-branch ``SubFigure`` (whose axes would (a) make
            ``MosaicResult.fig`` unreachable as the actual owned figure
            and (b) have no ``savefig`` of their own).
        label: Optional text identifying this block (e.g. a branch name),
            so a multi-block figure can tell its blocks apart without a
            per-block ``SubFigure``. Always applied -- as the rail axes'
            title when ``rail=True``, or the first panel's title when
            ``rail=False`` (there is then no rail axes to carry it), so a
            ``rail=False`` ``OpticalSystem`` render does not lose branch
            labels entirely.

    Returns:
        An ``ep.MosaicResult`` with flat ``axes`` ``[rail?, panel_0, ...,
        panel_n, phase_0?, ..., phase_n?]`` and ``artists`` with ``"image"``
        (flat list, intensity panels then phase panels) and, when ``rail``
        is True, ``"rail"`` (the rail's own artists dict).
    """
    n = len(stages)
    rows, height_ratios = _row_layout(rail, show_phase, panel_height_in)
    if gs is None:
        gs = target.add_gridspec(rows, n, height_ratios=height_ratios)

    axes = []
    artists = {}
    row = 0
    label_ax = None
    if rail:
        rail_ax, rail_artists = _draw_rail(target, gs, stages, rail_kw, highlight)
        axes.append(rail_ax)
        artists["rail"] = rail_artists
        row = 1
        label_ax = rail_ax

    panel_norms = panel_norms or ()
    images = []
    panel_axes = []
    for col, (_, _, item) in enumerate(stages):
        ax = target.add_subplot(gs[row, col])
        override = panel_norms[col] if col < len(panel_norms) else None
        images.append(_draw_stage_panel(ax, item, "intensity", override, imshow_kw))
        panel_axes.append(ax)
    axes.extend(panel_axes)

    if label is not None:
        # No rail axes to carry the label when rail=False -- fall back to
        # the block's first panel so an OpticalSystem render never loses
        # branch identity just because rail was turned off.
        (label_ax if label_ax is not None else panel_axes[0]).set_title(
            label, fontsize=9, loc="left"
        )

    if show_phase:
        phase_axes = []
        for col, (_, _, item) in enumerate(stages):
            ax = target.add_subplot(gs[row + 1, col])
            images.append(
                _draw_stage_panel(ax, item, "phase", None, imshow_kw, channel)
            )
            phase_axes.append(ax)
        axes.extend(phase_axes)

    artists["image"] = images
    return ep.MosaicResult(axes=np.array(axes, dtype=object), artists=artists)


def _collect_path_stages(path, field, taps, kinds):
    """``(name, kind, Field)`` triples: the input first, then every tap.

    ``taps=None`` means every stage; ``taps=()`` means the input panel only.
    """
    if taps is None:
        taps = tuple(stage.name for stage in path.stages)
    _, tapped = path.propagate(field, taps=taps)
    return [("input", field.plane.value, field), *_tapped_stages(path, tapped, kinds)]


def _tapped_stages(path, tapped, kinds, prefix=""):
    """``(name, kind, Field)`` of the stages of a path that were tapped, in order."""
    named = [(prefix + stage.name, stage) for stage in path.stages]
    return [
        (s.name, (kinds or {}).get(tap, _infer_kind(s.op, s.name)), tapped[tap])
        for tap, s in named
        if tap in tapped
    ]


def _collect_system_stages(system, field, taps, kinds):
    """Per-branch ``(name, kind, Field)`` stage lists, trunk taps shared.

    Each branch's list is ``[input, *trunk taps, *that branch's own taps]``
    -- a self-contained "you are here" train, so ``_draw_block`` can render
    each branch's row without knowing about the others.

    Returns:
        A dict mapping branch name to its stage list, in ``system.branches``
        order.
    """
    paths = {"trunk": system.trunk} | {b.name: b.path for b in system.branches}
    if taps is None:
        taps = tuple(f"{n}/{s.name}" for n, path in paths.items() for s in path.stages)
    _, tapped = system.propagate(field, taps=taps)
    trunk, *branches = (
        _tapped_stages(path, tapped, kinds, f"{name}/") for name, path in paths.items()
    )
    per_branch = {
        branch.name: [("input", field.plane.value, field), *trunk, *stages]
        for branch, stages in zip(system.branches, branches, strict=True)
    }
    last = system.trunk.stages[-1].name if system.trunk.stages else None
    return per_branch, last


def _plot_system(
    system,
    field,
    fig,
    *,
    taps,
    rail,
    show_phase,
    panel_norms,
    panel_height_in,
    kinds,
    rail_kw,
    imshow_kw,
    channel,
):
    """One rail+panel block per branch, stacked as nested-gridspec rows.

    Every branch's axes are added directly to ``fig`` (via nested
    ``SubplotSpec.subgridspec`` cells, never ``fig.add_subfigure(...)``),
    so ``MosaicResult.fig`` (``axes.flat[0].figure``) resolves to the real
    owned/caller-supplied ``fig`` -- a ``SubFigure`` has no ``savefig`` and
    is not accepted by ``plt.close``, so a per-branch ``SubFigure`` would
    make the returned figure unusable for either.
    """
    per_branch, split_name = _collect_system_stages(system, field, taps, kinds)
    branch_names = [branch.name for branch in system.branches]
    n_cols = max(len(per_branch[name]) for name in branch_names)
    rows, height_ratios = _row_layout(rail, show_phase, panel_height_in)

    if fig is None:
        width, block_height = _owned_figsize(n_cols, height_ratios)
        fig = plt.figure(
            layout="constrained", figsize=(width, block_height * len(branch_names))
        )

    outer_gs = fig.add_gridspec(len(branch_names), 1)
    axes = []
    images = []
    rails = {}
    for row_idx, name in enumerate(branch_names):
        stages = per_branch[name]
        # split_name is a candidate (the last REQUESTED trunk stage overall)
        # that this particular branch's own stage list may not contain --
        # e.g. taps= omits it, or omits this branch's downstream taps
        # entirely. eyepiece.plot.rail validates highlight against the planes it
        # is actually given, so passing a name this block never drew raises.
        present = {stage_name for stage_name, _, _ in stages}
        highlight = split_name if split_name in present else None
        inner_gs = outer_gs[row_idx, 0].subgridspec(
            rows, max(len(stages), 1), height_ratios=height_ratios
        )
        block = _draw_block(
            fig,
            stages,
            rail=rail,
            show_phase=show_phase,
            panel_norms=panel_norms,
            rail_kw=rail_kw,
            imshow_kw=imshow_kw,
            panel_height_in=panel_height_in,
            highlight=highlight,
            channel=channel,
            gs=inner_gs,
            label=name,
        )
        axes.extend(block.axes.tolist())
        images.extend(block.artists["image"])
        if rail:
            rails[name] = block.artists["rail"]

    artists = {"image": images}
    if rail:
        artists["rail"] = rails
    return ep.MosaicResult(axes=np.array(axes, dtype=object), artists=artists)


def plot_path(
    path_or_system,
    field,
    *,
    taps=None,
    fig=None,
    rail=True,
    show_phase=False,
    panel_norms=None,
    panel_height_in=1.6,
    kinds=None,
    channel=None,
    rail_kw=None,
    imshow_kw=None,
):
    """Propagate with the requested stages tapped and draw the rail + panels.

    Consumes an ``OpticalPath`` (a single rail+panel block) or an
    ``OpticalSystem`` (one rail+panel block per branch, stacked as nested
    gridspec rows -- taps are namespaced ``"trunk/<stage>"`` /
    ``"<branch>/<stage>"``). Every intensity panel goes through
    ``fields._resolve``, so a chromatic ``Field`` renders its weight-summed
    intensity.

    The returned axes are flat, in this fixed order: the rail (if
    ``rail=True``), then one intensity panel per stage (input first, then
    every tapped stage in path order), then, if ``show_phase=True``, one
    phase panel per stage in the same order. For an ``OpticalSystem``, this
    whole sequence repeats once per branch, branch by branch.

    Args:
        path_or_system: An ``OpticalPath`` or an ``OpticalSystem``.
        field: The input field (must match the first stage's plane).
        taps: Static tuple of stage names (namespaced for an
            ``OpticalSystem``) whose output fields get their own panel.
            ``None`` (default) taps every stage; ``()`` taps none, so only
            the input panel is drawn.
        fig: A ``Figure`` for ``plot_path`` to own, or a ``SubFigure`` to
            embed into (e.g. one cell of ``fig.subfigures(...)``). ``None``
            creates and owns a new ``Figure``. Anything else (a bare Axes,
            an Axes array) raises ``TypeError`` naming ``SubFigure`` as the
            fix.
        rail: Whether to draw the schematic rail spanning the top row.
        show_phase: Append a row of phase panels, NaN-masked below
            ``1e-10`` of each panel's peak intensity (the phase is
            undefined where there is no light).
        panel_norms: Optional sequence of ``(vmin, vmax)`` pairs, one per
            intensity panel column. For an ``OpticalPath``, column order is
            the panel order (input first, then each tapped stage). For an
            ``OpticalSystem``, ``_draw_block`` indexes this same sequence
            by column in every branch row -- column ``i`` is the same
            trunk stage in every branch, so ``panel_norms`` is NOT
            re-consumed per branch; entries past the widest branch's stage
            count are simply never indexed. ``None`` (or a shorter
            sequence) falls back to the default per-panel log floor at
            ``peak * 1e-8``; within a given pair, either entry may
            individually be ``None`` to fall back just that bound (the
            floor for ``vmin``, the panel's own peak for ``vmax``).
        panel_height_in: Height, in inches, of one panel row (also the
            gridspec height ratio unit; the rail row is a fixed ``0.6``).
        kinds: Optional ``{stage_name: glyph_kind}`` overrides (namespaced
            for an ``OpticalSystem``); kinds are otherwise inferred from
            the stage's element type (source, pupil_mask, apodizer, fpm,
            lyot_stop, detector). A
            value already spelled in eyepiece's own glyph vocabulary (e.g.
            ``"focal"``) passes through unchanged.
        channel: Wavelength index selecting which band's phase to draw for
            a chromatic Field's phase row (``show_phase=True`` only; a mono
            Field, or the intensity row of any Field, ignores it -- the
            intensity row always shows the physically meaningful
            weight-summed answer). ``None`` (the default) auto-selects the
            middle band, so ``show_phase=True`` never raises on a chromatic
            Field.
        rail_kw: Extra kwargs forwarded to ``eyepiece.plot.rail`` (e.g.
            ``positions``, ``accent``, ``cap``). By default only a transition
            between pupil and image draws a lens. The rail locates a mask
            where it acts, while the panel shows its output field. Pass
            ``gaps`` to specify the optics between selected taps explicitly.
        imshow_kw: Extra kwargs forwarded to every panel's underlying
            ``imshow`` call.

    Returns:
        An ``eyepiece.MosaicResult`` with the flat axes order described
        above. ``artists["image"]`` is the flat list of image artists in
        the same order as the (non-rail) axes. ``artists["rail"]`` is the
        rail's own artists dict (``OpticalPath``), or a ``{branch_name:
        artists}`` dict (``OpticalSystem``); absent when ``rail=False``.
        ``.fig`` is always the real owned or caller-supplied ``Figure``/
        ``SubFigure`` -- never a per-branch wrapper -- for both input kinds.

    Raises:
        TypeError: ``fig`` is neither ``None`` nor a ``Figure``/``SubFigure``.
    """
    _validate_fig(fig)

    if isinstance(path_or_system, OpticalSystem):
        return _plot_system(
            path_or_system,
            field,
            fig,
            taps=taps,
            rail=rail,
            show_phase=show_phase,
            panel_norms=panel_norms,
            panel_height_in=panel_height_in,
            kinds=kinds,
            rail_kw=rail_kw,
            imshow_kw=imshow_kw,
            channel=channel,
        )

    stages = _collect_path_stages(path_or_system, field, taps, kinds)
    _, height_ratios = _row_layout(rail, show_phase, panel_height_in)
    if fig is None:
        fig = plt.figure(
            layout="constrained", figsize=_owned_figsize(len(stages), height_ratios)
        )
    return _draw_block(
        fig,
        stages,
        rail=rail,
        show_phase=show_phase,
        panel_norms=panel_norms,
        rail_kw=rail_kw,
        imshow_kw=imshow_kw,
        panel_height_in=panel_height_in,
        channel=channel,
    )
