"""A pupil stop rendered from its geometry, smooth in where it is placed.

``GeometricStop.from_sampled`` takes a sampled stop, extracts its 0.5 contour on the
host (marching squares) and stores the signed distance to that contour. ``read`` takes
the distance at any places by a cubic B-spline and maps it through a C2 edge profile,
so the transmission, and any loss built on it, is twice continuously differentiable in
the places, including at integer shifts where a bilinearly shifted ``SampledOptic`` has
a kink. The stop holds no placement: a fitted stop is shifted, turned, stretched and
sheared by ``PlacedStop`` through ``GeometricStopRenderer``.
"""

import math

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf, is_concrete
from jaxtyping import Array
from optixstuff import Outline
from optixstuff.grids import PixelGrid
from optixstuff.placement import COORDINATES

from physicaloptix.core import Field, PlaneKind, validate_field
from physicaloptix.elements.base import (
    Element,
    SampledOptic,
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
            np.where(
                edges[p][2][..., None],
                edges[p][3] - edges[p][4],
                edges[p][4] - edges[p][3],
            )[m]
            for p, _, m in pairs
        ]
    )
    along, toward = end - start, inside_end
    flip = along[:, 0] * toward[:, 1] - along[:, 1] * toward[:, 0] < 0.0
    start, end = (
        np.where(flip[:, None], end, start),
        np.where(flip[:, None], start, end),
    )
    distinct = np.any(start != end, axis=1)
    return start[distinct], end[distinct]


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
    distance = np.full(ny * nx, band_px, dtype=float)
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


def _spline_taps(at):
    """Return the first sample below each place, and the weights of the four around it.

    The weights are those of a uniform cubic B-spline. They are C2 in the place, also
    across a sample, and reproduce linear data exactly.
    """
    whole = jnp.floor(at)
    f = at - whole
    weights = (
        (1 - f) ** 3 / 6,
        (3 * f**3 - 6 * f**2 + 4) / 6,
        (-3 * f**3 + 3 * f**2 + 3 * f + 1) / 6,
        f**3 / 6,
    )
    return whole.astype(jnp.int32), weights


def _read_spline(values, rows, columns, fill):
    """Read an array at fractional rows and columns with a cubic B-spline.

    Beyond the array every sample is ``fill``. Places that lie whole samples apart are
    read with the same weights, so a move by whole samples is an exact roll.
    """
    ny, nx = values.shape
    values = jnp.pad(values, 1, constant_values=fill)
    (row, down), (column, along) = _spline_taps(rows), _spline_taps(columns)
    # The four samples begin one before the place, and the rim adds one again.
    across = [jnp.clip(column + j, 0, nx + 1) for j in range(4)]
    out = 0.0
    for i, weight in enumerate(down):
        line = values[jnp.clip(row + i, 0, ny + 1)[..., None], jnp.stack(across, -1)]
        out = out + weight * sum(w * line[..., j] for j, w in enumerate(along))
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
    """A real stop rendered from the signed distance to its edge, C2 in its place.

    The raster behind ``GeometricStopRenderer``, for fitting the position of a stop
    (a Lyot stop) where a bilinearly shifted ``SampledOptic`` puts a kink in the loss
    at every integer shift. The stop is held as a signed distance field to its edge and
    rendered by ``rendered``, at a shift, or by ``read``, at any places:

    - Construction (``from_sampled``, on the host, NumPy): the 0.5 contour of the
      sampled stop is extracted by marching squares (a sample is inside when its value
      is at least 0.5; crossings are placed by linear interpolation along each cell
      edge; a saddle cell is resolved by the mean of its corners) and the exact
      Euclidean distance from every sample center to that polyline is computed within
      ``band_px`` samples, clamped to ``+-band_px`` beyond, positive inside. It is
      stored as a strong float leaf of the working precision; the module holds no
      NumPy leaf.
    - Render: the distance field is read where each sample comes from, with a uniform
      cubic B-spline along each axis (C2 in the place, exact for linear data, so a
      straight edge moves rigidly; taps beyond the array read ``-band_px``, opaque,
      as the zero fill of ``SampledOptic``) and mapped through the integrated quadratic
      B-spline, a C2 step from 0 to 1 over ``|d| < 1.5`` samples (edge width 3
      samples). Its derivative is a partition of unity, so the summed transmission of
      a straight edge does not ripple with the sub-sample phase; curved edges and
      features a few samples wide ripple slightly (about 1e-4 of the total on a
      64-sample stop with a strut, where edges are a large share of the area).
    - The B-spline smooths the field a little, and does not pass through its samples. It
      takes a third of a sample off each sharp corner, wherever the stop is placed. One
      that passed through them would keep the corners, and ripple by 3e-4 with the phase
      in place of 1e-4, which a fit of the placement would follow.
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
    it once at zero shift and returns the equivalent ``SampledOptic``. Calling the
    stage applies that zero-shift render.

    Attributes:
        field_linear: Multiplication by the rendered transmission is linear.
        preserves_spectrum: The stage keeps the incident spectrum.
        pointwise: Declared structure: the stage multiplies sample by sample.
        norm_bound: The rendered transmission lies in ``[0, 1]``.
        signed_distance_px: Signed distance to the 0.5 contour in samples, ``(ny, nx)``
            on ``grid``; positive inside, clamped to ``+-band_px``.
        grid: The grid the stop was sampled on.
        plane: The plane the optic acts in.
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
    band_px: float = eqx.field(static=True, default=DEFAULT_BAND_PX, kw_only=True)

    def __check_init__(self):
        """Validate the distance grid and the band."""
        if self.signed_distance_px.shape != tuple(self.grid.shape):
            raise ValueError(
                f"signed_distance_px shape {self.signed_distance_px.shape} does not "
                f"match grid {tuple(self.grid.shape)}"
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
        band_px=DEFAULT_BAND_PX,
    ):
        """Build the stop from a sampled real transmission on the host.

        Args:
            transmission: Concrete real array ``(ny, nx)`` on ``grid`` with values in
                ``[0, 1]`` that cross 0.5 (graded or binary; see the class notes).
            grid: The grid the transmission was sampled on.
            plane: The plane the optic acts in.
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
        return cls(distance, grid, plane, band_px=float(band_px))

    def spectral_breaks_nm(self) -> np.ndarray:
        """The fixed spatial transmission has no wavelength breaks.

        Returns:
            Empty array: the transmission is fixed in wavelength.
        """
        return np.empty(0)

    def rendered(self, shift_px):
        """The rendered transmission at a shift in samples.

        Args:
            shift_px: ``(x, y)`` shift in samples, shape ``(2,)``, traced or concrete;
                ``+x`` moves the stop to larger column index and ``+y`` to larger row
                index, as for ``SampledOptic``.

        Returns:
            Real array ``(ny, nx)`` in ``[0, 1]``, in the dtype of the distance field.
        """
        shift = jnp.asarray(shift_px).astype(self.signed_distance_px.dtype)
        rows, columns = jnp.indices(self.grid.shape, dtype=shift.dtype)
        return self.read(columns - shift[0], rows - shift[1])

    def read(self, columns, rows, magnification=1.0):
        """The transmission at places given in samples of the stored stop.

        A stop that was moved is read where each of its samples was before the move.

        Args:
            columns: Column of each place, of any shape.
            rows: Row of each place, the same shape.
            magnification: How much longer a distance is on the grid of the result than
                on that of the stop. It keeps the edge three samples wide.

        Returns:
            Real array of that shape in ``[0, 1]``.
        """
        distance = eqx.error_if(
            self.signed_distance_px,
            magnification * self.band_px < 1.5,
            "magnification requires a wider distance band",
        )
        rows, columns = (
            jnp.asarray(at).astype(distance.dtype) for at in (rows, columns)
        )
        return _edge_profile(
            magnification * _read_spline(distance, rows, columns, -self.band_px)
        )

    def prepare(self, name=None):
        """The stop rendered once at zero shift, as the equivalent ``SampledOptic``.

        Args:
            name: The stage name in its path (unused: the stop fixes no plan window).

        Returns:
            A ``SampledOptic`` holding the rendered transmission.
        """
        return SampledOptic(self.rendered(jnp.zeros(2)), self.grid, self.plane)

    def adjoint(self, field, template=None):
        """The weighted adjoint of ``__call__``: the transmission is real.

        Args:
            field: Field on the grid of the optic, in the optic plane.
            template: Unused; the adjoint is direct.

        Returns:
            Field with the same grid, plane and spectrum, multiplied by the zero-shift
            render.
        """
        return self(field)

    def __call__(self, field):
        """Multiply the field by the zero-shift render.

        Args:
            field: Field on the grid of the optic, in the optic plane.

        Returns:
            Field with the same grid, plane and spectrum, multiplied by the zero-shift
            render.
        """
        validate_field(field, plane=self.plane, grid=self.grid, context="GeometricStop")
        return Field(
            data=field.data * self.rendered(jnp.zeros(2)),
            grid=field.grid,
            plane=field.plane,
            spectrum=field.spectrum,
        )


class GeometricStopRenderer(AbstractStopRenderer):
    """The signed distance to the edge of a stop, read where the placement moved it.

    ``from_outline`` rasterizes the outline on the grid by area coverage at the nominal
    placement. The contour of that coverage places the edge to a fraction of a sample.
    A placed stop is the one ``GeometricStop`` read at the inverse of the placement, so
    a shift, a clock, a magnification and a shear go through one render, C2 in all six
    coordinates. Later calls must pass the outline the raster was built from.

    **The edge lies where the placement puts it, for a placement of any size.** Its
    profile is three samples wide in the direction across it. A shear changes that width
    by its own size, because the distance to an edge is stretched differently along the
    two axes. A sample beside the edge is then wrong by up to a quarter of the shear,
    with opposite signs on the two sides, so the light that passes is not.

    An offset of the edge is refused: it changes the part and not its place.

    Attributes:
        qualified: Every coordinate of a ``Placement``.
        stop: The raster.
        outline_digest: Digest of the outline the raster was built from (static).
        pupil_diameter_m: Pupil diameter in metres for a pupil-diameter grid (static).
    """

    qualified = COORDINATES
    stop: GeometricStop
    outline_digest: str = eqx.field(static=True)
    pupil_diameter_m: float | None = eqx.field(static=True, default=None)

    @classmethod
    def from_outline(
        cls,
        outline: Outline,
        grid,
        *,
        pupil_diameter_m=None,
        band_px=DEFAULT_BAND_PX,
    ):
        """Build a signed-distance stop from exact pixel area fractions.

        Args:
            outline: A pupil ``Outline`` in meters.
            grid: A square-pixel pupil grid containing the entire boundary.
            pupil_diameter_m: Pupil diameter in meters for a pupil-diameter grid.
            band_px: Clamp of the stored distance in samples.

        Returns:
            A ``GeometricStopRenderer``.

        Raises:
            ValueError: The outline cannot be rasterized on the grid, the coverage
                has no 0.5 crossing, or the distance band is too narrow.
        """
        coverage = outline_coverage(outline, grid, pupil_diameter_m)
        stop = GeometricStop.from_sampled(
            coverage, grid, PlaneKind.PUPIL, band_px=band_px
        )
        return cls(stop, outline.digest, pupil_diameter_m)

    def transmission(self, grid, outline, placement, edge_offset_m=0.0):
        """The stop where the placement puts it.

        Args:
            grid: The pupil grid; must be the grid of the raster.
            outline: The outline the raster was built from.
            placement: A pupil ``Placement``.
            edge_offset_m: Must be zero.

        Returns:
            Real array ``(ny, nx)`` in ``[0, 1]``.

        Raises:
            ValueError: The grid or outline differs from the raster's, or the edge has
                an offset. A traced one fails at run time.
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
        unit_m = meters_per_unit(grid, self.pupil_diameter_m)
        placed_m = unit_m * jnp.stack(grid.coordinates(), axis=-1)
        placed_m = _without_offset(placed_m, edge_offset_m)
        part = placement.inverse(placed_m) / unit_m
        columns, rows = grid.unit_to_pixel(part[..., 0], part[..., 1])
        return self.stop.read(columns, rows, jnp.exp(placement.log_magnification))


def _without_offset(value, edge_offset_m):
    """Return a value, and refuse an edge that is not where the outline has it."""
    why = "this renderer draws the edge where the outline has it: edge_offset_m is zero"
    moved = jnp.asarray(edge_offset_m) != 0
    if not is_concrete(moved):
        return eqx.error_if(value, moved, why)
    if moved:
        raise ValueError(why)
    return value
