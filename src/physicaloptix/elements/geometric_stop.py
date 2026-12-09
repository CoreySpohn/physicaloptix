"""A pupil stop rendered from its geometry, smooth in a fractional shift.

``GeometricStop.from_sampled`` takes a sampled stop, extracts its 0.5 contour on the
host (marching squares) and stores the signed distance to that contour. At call time
the distance field is shifted by a cubic B-spline and mapped through a C2 edge profile,
so the transmission, and any loss built on it, is twice continuously differentiable in
the shift, including at integer shifts where a bilinearly shifted ``SampledOptic`` has
a kink.
"""

import math

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf, is_concrete
from jaxtyping import Array
from optixstuff import Outline
from optixstuff.grids import PixelGrid

from physicaloptix.core import Field, PlaneKind, validate_field
from physicaloptix.elements.base import (
    Element,
    SampledOptic,
    optional_float_leaf,
)
from physicaloptix.elements.stop_renderer import (
    AbstractStopRenderer,
    meters_per_unit,
    outline_coverage,
)

__all__ = ["GeometricStop", "GeometricStopRenderer", "contour_loops"]

LEVEL = 0.5
# The edge profile is nonzero and below one for |d| < 1.5 samples. Every tap the 4x4
# cubic B-spline reads for such a point lies within 2 sqrt(2) samples of it, so a band
# of at least 1.5 + 2 sqrt(2) samples keeps the clamp of the distance off every tap
# that shapes an edge.
MIN_BAND_PX = 1.5 + 2.0 * math.sqrt(2.0)
DEFAULT_BAND_PX = 5.0
_CHUNK = 2048  # segments per block of the host distance computation


def _contour_segments(transmission, level=LEVEL):
    """The marching-squares segments of the ``level`` contour of a sampled stop.

    A sample is inside when its value is at least ``level``. Each cell edge whose ends
    disagree carries one crossing, placed by linear interpolation along the edge; a
    cell with two crossings gives one segment, and a saddle cell (four crossings) is
    resolved by the mean of its corners.

    Args:
        transmission: Real host array ``(ny, nx)``.
        level: The contour level.

    Returns:
        ``(start, end)``, each ``(k, 2)`` as ``(x, y)`` = (column, row) in samples, each
        segment directed with the inside on its left.
    """
    t = transmission
    inside = t >= level
    a, b, c, d = t[:-1, :-1], t[:-1, 1:], t[1:, 1:], t[1:, :-1]
    ia, ib, ic, id_ = inside[:-1, :-1], inside[:-1, 1:], inside[1:, 1:], inside[1:, :-1]
    rows, cols = np.mgrid[0 : t.shape[0] - 1, 0 : t.shape[1] - 1]

    def frac(p, q):
        # Only read where the ends disagree, so q - p is nonzero there.
        return (level - p) / np.where(p == q, 1.0, q - p)

    pa, pb, pc, pd = (
        np.stack([cols + dx, rows + dy], -1)
        for dx, dy in ((0, 0), (1, 0), (1, 1), (0, 1))
    )

    edges = {
        "top": (np.stack([cols + frac(a, b), rows], -1), ia != ib, ia, pa, pb),
        "right": (np.stack([cols + 1.0, rows + frac(b, c)], -1), ib != ic, ib, pb, pc),
        "bottom": (
            np.stack([cols + frac(d, c), rows + 1.0], -1),
            id_ != ic,
            id_,
            pd,
            pc,
        ),
        "left": (np.stack([cols * 1.0, rows + frac(a, d)], -1), ia != id_, ia, pa, pd),
    }
    count = sum(e[1].astype(int) for e in edges.values())
    pairs = []
    names = list(edges)
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            mask = (count == 2) & edges[first][1] & edges[second][1]
            pairs.append((first, second, mask))
    saddle = count == 4
    joined = ((a + b + c + d) / 4.0 >= level) == ia
    pairs += [
        ("top", "right", saddle & joined),
        ("bottom", "left", saddle & joined),
        ("left", "top", saddle & ~joined),
        ("right", "bottom", saddle & ~joined),
    ]
    start = np.concatenate([edges[p][0][m] for p, _, m in pairs])
    end = np.concatenate([edges[q][0][m] for _, q, m in pairs])
    # Orient every segment with the inside end of its first crossing edge on the left.
    inside_end = np.concatenate(
        [
            np.where(edges[p][2][..., None], edges[p][3], edges[p][4])[m]
            for p, _, m in pairs
        ]
    )
    along, toward = end - start, inside_end - start
    flip = along[:, 0] * toward[:, 1] - along[:, 1] * toward[:, 0] < 0.0
    start, end = (
        np.where(flip[:, None], end, start),
        np.where(flip[:, None], start, end),
    )
    return start, end


def contour_loops(transmission, level=0.5):
    """The closed ``level`` contours of a sampled stop as directed loops.

    The contour is the marching-squares contour that ``GeometricStop.from_sampled``
    stores the distance to, with the same linear edge interpolation and saddle rule. A
    sample is inside when its value is at least ``level``.

    Args:
        transmission: Real host array ``(ny, nx)``. Pad it by one sample of zeros when
            the stop touches the array edge.
        level: The contour level.

    Returns:
        A list of arrays ``(n, 2)`` of ``(x, y)`` = (column, row) vertices in samples,
        one per loop, the first vertex not repeated. Every loop runs with the
        transmitting side on its left in the (column, row) plane.

    Raises:
        ValueError: A contour is open, because the stop touches the array edge.
    """
    start, end = _contour_segments(np.asarray(transmission, dtype=np.float64), level)
    follow = {tuple(p): i for i, p in enumerate(start)}
    if len(follow) != len(start):
        raise ValueError("the contour has a vertex shared by two segments")
    unused = set(range(len(start)))
    loops = []
    while unused:
        first = i = min(unused)
        points = []
        while i in unused:
            unused.remove(i)
            points.append(start[i])
            i = follow.get(tuple(end[i]))
            if i is None:
                raise ValueError(
                    "the contour is open: the stop touches the array edge, pad it"
                )
        if i != first:
            raise ValueError("the contour does not close")
        loops.append(np.asarray(points))
    return loops


def _signed_distance(transmission, start, end, band_px):
    """Exact signed distance (samples) from each sample to the segments, clamped.

    A sample within ``band_px`` of the contour is within ``band_px`` plus half a segment
    (under one sample) of that segment's midpoint, so scanning a square of half-width
    ``ceil(band_px) + 2`` around each midpoint visits every sample the band holds.

    Args:
        transmission: Real host array ``(ny, nx)``.
        start: Segment starts ``(k, 2)`` as ``(x, y)``.
        end: Segment ends ``(k, 2)`` as ``(x, y)``.
        band_px: Clamp of the distance, in samples.

    Returns:
        Host array ``(ny, nx)``: positive inside (value at least ``LEVEL``), negative
        outside, exact within ``band_px`` of the contour and ``+-band_px`` beyond.
    """
    ny, nx = transmission.shape
    distance = np.full(ny * nx, band_px)
    reach = math.ceil(band_px) + 2
    offsets = np.arange(-reach, reach + 1)
    oy, ox = (o.ravel() for o in np.meshgrid(offsets, offsets, indexing="ij"))
    for lo in range(0, len(start), _CHUNK):
        p, q = start[lo : lo + _CHUNK], end[lo : lo + _CHUNK]
        middle = np.floor((p + q) / 2.0).astype(int)
        x = middle[:, :1] + ox
        y = middle[:, 1:] + oy
        seg = q - p
        length2 = np.sum(seg**2, axis=1, keepdims=True)
        along = ((x - p[:, :1]) * seg[:, :1] + (y - p[:, 1:]) * seg[:, 1:]) / np.where(
            length2 > 0, length2, 1.0
        )
        along = np.clip(along, 0.0, 1.0)
        gap = np.hypot(
            x - p[:, :1] - along * seg[:, :1], y - p[:, 1:] - along * seg[:, 1:]
        )
        ok = (x >= 0) & (x < nx) & (y >= 0) & (y < ny)
        np.minimum.at(distance, (y * nx + x)[ok], gap[ok])
    distance = distance.reshape(ny, nx)
    return np.where(transmission >= LEVEL, distance, -distance)


def _shift_axis(values, shift, axis, fill):
    """``values`` moved by ``shift`` samples along ``axis`` with a cubic B-spline.

    The output at index ``i`` is the B-spline approximation at ``i - shift``. The
    weights are C2 in the shift, including across integers, and reproduce linear data
    exactly; an integer shift applies the same weights as a zero shift to rolled taps,
    so it is an exact roll. Taps beyond the array read ``fill``.
    """
    u = -shift
    whole = jnp.floor(u)
    f = u - whole
    weights = (
        (1 - f) ** 3 / 6,
        (3 * f**3 - 6 * f**2 + 4) / 6,
        (-3 * f**3 + 3 * f**2 + 3 * f + 1) / 6,
        f**3 / 6,
    )
    size = values.shape[axis]
    base = jnp.arange(size) + whole.astype(jnp.int32)
    shape = [1] * values.ndim
    shape[axis] = size
    out = jnp.zeros_like(values)
    for offset, weight in zip((-1, 0, 1, 2), weights, strict=True):
        index = base + offset
        valid = ((index >= 0) & (index < size)).reshape(shape)
        taps = jnp.take(values, jnp.clip(index, 0, size - 1), axis=axis)
        out = out + weight * jnp.where(valid, taps, fill)
    return out


def _edge_profile(distance):
    """The integrated quadratic B-spline: a C2 step from 0 to 1 over ``|d| < 1.5``.

    Its derivative, the quadratic B-spline, is a partition of unity at unit spacing, so
    a straight edge passes the same summed transmission at every sub-sample phase.
    """
    a = jnp.clip(distance + 1.5, 0.0, 3.0)
    t = a - 1
    v = a - 2
    rising = a**3 / 6
    middle = 1 / 6 + t / 2 + t**2 / 2 - t**3 / 3
    falling = 5 / 6 + (1 - (1 - v) ** 3) / 6
    return jnp.where(a < 1, rising, jnp.where(a < 2, middle, falling))


class GeometricStop(Element):
    """A real stop rendered from the signed distance to its edge, C2 in its shift.

    For fitting the position of a stop (a Lyot stop) where a bilinearly shifted
    ``SampledOptic`` puts a kink in the loss at every integer shift. The stop is held
    as a signed distance field to its edge and rendered at call time:

    - Construction (``from_sampled``, on the host, NumPy): the 0.5 contour of the
      sampled stop is extracted by marching squares (a sample is inside when its value
      is at least 0.5; crossings are placed by linear interpolation along each cell
      edge; a saddle cell is resolved by the mean of its corners) and the exact
      Euclidean distance from every sample center to that polyline is computed within
      ``band_px`` samples, clamped to ``+-band_px`` beyond, positive inside. It is
      stored as a strong float leaf of the working precision; the module holds no
      NumPy leaf.
    - Call: the distance field is shifted by ``shift_px`` with a uniform cubic
      B-spline along each axis (C2 in the shift, exact for linear data, so a locally
      straight edge moves rigidly; taps beyond the array read ``-band_px``, opaque,
      as the zero fill of ``SampledOptic``) and mapped through the integrated quadratic
      B-spline, a C2 step from 0 to 1 over ``|d| < 1.5`` samples (edge width 3
      samples). Its derivative is a partition of unity, so the summed transmission of
      a straight edge does not ripple with the sub-sample phase; curved edges and
      features a few samples wide ripple slightly (about 1e-4 of the total on a
      64-sample stop with a strut, where edges are a large share of the area).
    - An integer shift is an exact roll of the zero-shift render (the same weights
      on rolled taps), as long as the edge lies more than the shift plus about 4.5
      samples (the reach of the taps and the profile) inside the array border.

    The render is not the sampled stop: three or more samples from the edge it is
    exactly 0 or 1 (every tap is then beyond 1.5 samples, on one side), and across
    the edge it is the C2 profile, not the input grading. A graded (anti-aliased)
    input places the contour, and so the edge, to a fraction of a sample. A binary
    input has its 0.5 crossings at the midpoints between unlike samples, so the
    stored edge is that staircase: the edge position is known only to a sample, and
    the render, while still C2 in the shift, carries the staircase smoothed by the
    profile. Interior values below one (a partially
    transmitting stop) are not kept: the inside renders at one.

    The planner leaves this stop out of an MFT window (it declares no support box), so
    a window rests only on the ``SampledOptic`` stops around it; ``prepare`` renders
    it once and returns the equivalent unshifted ``SampledOptic``.

    Attributes:
        field_linear: Multiplication by the rendered transmission is linear.
        preserves_spectrum: The stage keeps the incident spectrum.
        pointwise: Declared structure: the stage multiplies sample by sample.
        norm_bound: The rendered transmission lies in ``[0, 1]``.
        signed_distance_px: Signed distance to the 0.5 contour in samples, ``(ny, nx)``
            on ``grid``; positive inside, clamped to ``+-band_px``.
        grid: The grid the stop was sampled on.
        plane: The plane the optic acts in.
        shift_px: Optional ``(x, y)`` shift in samples, shape ``(2,)``; ``+x`` moves
            the stop to larger column index and ``+y`` to larger row index, as for
            ``SampledOptic``. ``None`` (default) applies no shift. A fitted stop is
            placed by ``PlacedStop`` and ``GeometricStopRenderer``, the one owner of a
            ``Placement``; this element is geometry and an optional raw shift only.
        band_px: Clamp of the stored distance in samples (static), at least
            ``1.5 + 2 sqrt(2)`` so the clamp never reaches a tap that shapes an edge.
    """

    field_linear = True
    preserves_spectrum = True
    pointwise = True
    norm_bound = 1.0
    signed_distance_px: Array = eqx.field(converter=as_float_leaf)
    grid: PixelGrid
    plane: PlaneKind = eqx.field(static=True)
    shift_px: Array | None = eqx.field(default=None, converter=optional_float_leaf)
    band_px: float = eqx.field(static=True, default=DEFAULT_BAND_PX, kw_only=True)

    def __check_init__(self):
        """Validate the distance grid, the shift shape and the band."""
        if self.signed_distance_px.shape != tuple(self.grid.shape):
            raise ValueError(
                f"signed_distance_px shape {self.signed_distance_px.shape} does not "
                f"match grid {tuple(self.grid.shape)}"
            )
        if self.shift_px is not None and jnp.shape(self.shift_px) != (2,):
            raise ValueError(
                "shift_px must have shape (2,) as (x, y), got "
                f"{jnp.shape(self.shift_px)}"
            )
        if not self.band_px >= MIN_BAND_PX:
            raise ValueError(
                f"band_px must be at least {MIN_BAND_PX:.3f} samples, "
                f"got {self.band_px}"
            )

    @classmethod
    def from_sampled(
        cls,
        transmission,
        grid,
        plane,
        *,
        shift_px=None,
        band_px=DEFAULT_BAND_PX,
    ):
        """Build the stop from a sampled real transmission on the host.

        Args:
            transmission: Concrete real array ``(ny, nx)`` on ``grid`` with values in
                ``[0, 1]`` that cross 0.5 (graded or binary; see the class notes).
            grid: The grid the transmission was sampled on.
            plane: The plane the optic acts in.
            shift_px: Optional ``(x, y)`` shift in samples.
            band_px: Clamp of the stored distance in samples.

        Returns:
            A ``GeometricStop``.

        Raises:
            ValueError: The transmission is traced, complex, not two-dimensional, off
                the grid shape, not finite, outside ``[0, 1]``, or has no 0.5 crossing.
        """
        if not is_concrete(transmission):
            raise ValueError("from_sampled needs a concrete transmission, not a tracer")
        if np.iscomplexobj(transmission):
            raise ValueError("a geometric stop needs a real transmission")
        # Host-side geometry in double precision; the stored leaf takes the working one.
        t = np.asarray(transmission, dtype=np.float64)
        if t.ndim != 2:
            raise ValueError(
                f"transmission must be two-dimensional, got shape {t.shape}"
            )
        if t.shape != tuple(grid.shape):
            raise ValueError(
                f"transmission shape {t.shape} does not match grid {tuple(grid.shape)}"
            )
        if not np.all(np.isfinite(t)):
            raise ValueError("transmission must be finite")
        if t.min() < 0.0 or t.max() > 1.0:
            raise ValueError(
                f"transmission must lie in [0, 1], got [{t.min()}, {t.max()}]"
            )
        inside = t >= LEVEL
        if inside.all() or not inside.any():
            raise ValueError(
                "transmission has no 0.5 crossing: it is everywhere at least 0.5 or "
                "everywhere below it, so it has no edge"
            )
        if not band_px >= MIN_BAND_PX:
            raise ValueError(
                f"band_px must be at least {MIN_BAND_PX:.3f} samples, got {band_px}"
            )
        start, end = _contour_segments(t)
        distance = _signed_distance(t, start, end, float(band_px))
        return cls(
            distance,
            grid,
            plane,
            shift_px,
            band_px=float(band_px),
        )

    def spectral_breaks_nm(self) -> np.ndarray:
        """The fixed spatial transmission has no wavelength breaks.

        Returns:
            Empty array: the transmission is fixed in wavelength.
        """
        return np.empty(0)

    def rendered(self, shift_px):
        """The rendered transmission at an explicit shift in samples.

        Args:
            shift_px: ``(x, y)`` shift in samples, shape ``(2,)``, traced or concrete.

        Returns:
            Real array ``(ny, nx)`` in ``[0, 1]``, in the dtype of the distance field.
        """
        distance = self.signed_distance_px
        fill = jnp.asarray(-self.band_px, distance.dtype)
        shift = jnp.asarray(shift_px).astype(distance.dtype)
        distance = _shift_axis(distance, shift[1], 0, fill)
        distance = _shift_axis(distance, shift[0], 1, fill)
        return _edge_profile(distance)

    def shifted_transmission(self):
        """The rendered transmission at the stop's own shift.

        Returns:
            Real array ``(ny, nx)`` in ``[0, 1]``, in the dtype of the distance field.
        """
        if self.shift_px is not None:
            shift = self.shift_px
        else:
            shift = jnp.zeros(2)
        return self.rendered(shift)

    def prepare(self, name=None):
        """The stop rendered once, as the equivalent unshifted ``SampledOptic``.

        The rendered transmission stays differentiable in ``shift_px``,
        so a fold over many nodes and sources renders the stop once.

        Args:
            name: The stage name in its path (unused: the stop fixes no plan window).

        Returns:
            A ``SampledOptic`` holding the rendered transmission, with no shift.
        """
        return SampledOptic(self.shifted_transmission(), self.grid, self.plane)

    def adjoint(self, field, template=None):
        """The weighted adjoint of ``__call__``: the transmission is real.

        Args:
            field: Field on the grid of the optic, in the optic plane.
            template: Unused; the adjoint is direct.

        Returns:
            Field with the same grid, plane and spectrum, multiplied by the rendered
            transmission.
        """
        return self(field)

    def __call__(self, field):
        """Multiply the field by the rendered transmission.

        Args:
            field: Field on the grid of the optic, in the optic plane.

        Returns:
            Field with the same grid, plane and spectrum, multiplied by the rendered
            transmission at ``shift_px``.
        """
        validate_field(field, plane=self.plane, grid=self.grid, context="GeometricStop")
        return Field(
            data=field.data * self.shifted_transmission(),
            grid=field.grid,
            plane=field.plane,
            spectrum=field.spectrum,
        )


def _translation_pixels(grid, placement, pupil_diameter_m, edge_offset_m):
    """The shift of a translation-only placement in samples of ``grid``.

    For a pure translation the map is ``x = u + t`` at every pivot, so only ``shift_m``
    enters. Any other coordinate (clock, magnification, shear, edge offset) is refused
    (feature-gap): concrete nonzero values raise, traced ones fail at run time through
    ``equinox.error_if`` instead of being ignored.

    Args:
        grid: The pupil grid, in metres or pupil diameters.
        placement: A pupil ``Placement``.
        pupil_diameter_m: Pupil diameter in metres for a pupil-diameter grid.
        edge_offset_m: Edge offset in metres.

    Returns:
        ``(columns, rows)`` shift, shape (2,), differentiable in ``shift_m``.

    Raises:
        ValueError: A coordinate other than the shift is nonzero (concrete), or the
            grid unit is not a pupil unit.
    """
    refused = (
        jnp.abs(placement.clock_rad)
        + jnp.abs(placement.log_magnification)
        + jnp.sum(jnp.abs(placement.shear))
        + jnp.abs(jnp.asarray(edge_offset_m))
    )
    message = (
        "this renderer translates only: clock, log magnification, shear and edge "
        "offset must be zero"
    )
    shift = placement.shift_m
    if is_concrete(refused):
        if float(refused) != 0.0:
            raise ValueError(message)
    else:
        shift = eqx.error_if(shift, refused != 0.0, message)
    return grid.shift_to_pixels(shift / meters_per_unit(grid, pupil_diameter_m))


class GeometricStopRenderer(AbstractStopRenderer):
    """The signed-distance raster behind the renderer interface, translated only.

    The G1 stand-in for a renderer of the outline itself: the stop raster of
    ``GeometricStop``, moved at order 3 by the shift of the placement and refused for
    every other coordinate and for an edge offset. It renders through
    ``GeometricStop.rendered``, so there is one render path. ``from_outline`` rasterizes
    the outline on the grid by area coverage at the nominal placement; the contour of
    that coverage places the edge to a fraction of a sample, and the edge profile is the
    three-sample C2 step of ``GeometricStop``. Later calls must pass the outline the
    raster was built from.

    Attributes:
        qualified: ``shift_x`` and ``shift_y``.
        stop: The raster, with no shift of its own.
        outline_digest: Digest of the outline the raster was built from (static).
        pupil_diameter_m: Pupil diameter in metres for a pupil-diameter grid (static).
    """

    qualified = ("shift_x", "shift_y")
    stop: GeometricStop
    outline_digest: str = eqx.field(static=True)
    pupil_diameter_m: float | None = eqx.field(static=True, default=None)

    def __check_init__(self):
        """Check that the raster carries no displacement of its own."""
        if self.stop.shift_px is not None:
            raise ValueError("the raster must carry no shift_px")

    @classmethod
    def from_outline(
        cls,
        outline: Outline,
        grid,
        *,
        pupil_diameter_m=None,
        oversample=8,
        band_px=DEFAULT_BAND_PX,
    ):
        """Rasterize ``outline`` on ``grid`` by area coverage.

        Args:
            outline: A pupil ``Outline`` in metres.
            grid: The pupil grid.
            pupil_diameter_m: Pupil diameter in metres for a pupil-diameter grid.
            oversample: Coverage sub-samples per axis.
            band_px: Clamp of the stored distance in samples.

        Returns:
            A ``GeometricStopRenderer``.
        """
        coverage = outline_coverage(outline, grid, pupil_diameter_m, oversample)
        stop = GeometricStop.from_sampled(
            coverage, grid, PlaneKind.PUPIL, band_px=band_px
        )
        return cls(stop, outline.digest, pupil_diameter_m)

    def transmission(self, grid, outline, placement, edge_offset_m=0.0):
        """The raster translated by the placement shift.

        Args:
            grid: The pupil grid; must be the grid of the raster.
            outline: The outline the raster was built from.
            placement: A pupil ``Placement``; only ``shift_m`` may be nonzero.
            edge_offset_m: Must be zero.

        Returns:
            Real array ``(ny, nx)`` in ``[0, 1]``.

        Raises:
            ValueError: The grid or outline differs from the raster's, or a refused
                coordinate is nonzero.
        """
        if grid != self.stop.grid:
            raise ValueError("the field grid differs from the grid of the raster")
        if outline.digest != self.outline_digest:
            raise ValueError(
                "the outline differs from the one the raster was built from"
            )
        if placement.frame != outline.frame:
            raise ValueError(
                f"placement frame {placement.frame!r} does not match outline frame "
                f"{outline.frame!r}"
            )
        shift = _translation_pixels(
            grid, placement, self.pupil_diameter_m, edge_offset_m
        )
        return self.stop.rendered(shift)
