"""Optics described as functions of position, drawn at any sampling.

A drawing stores geometry and coefficients, never a sampled array. Pupil
drawings return their amplitude transmission on pixel-center coordinates given
in units of the pupil diameter; focal drawings build their path stage for a
pupil grid and a mask-plane sampling. Hard edges are rasterized by sub-pixel
area coverage on the host at construction time, as the aperture rasterizers
do; coefficient-weighted sums stay in JAX so they remain differentiable.
"""

import abc

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.precision import float_dtype
from jaxtyping import Array
from optixstuff.grids import PixelGrid

from physicaloptix.core import Field, PlaneKind
from physicaloptix.elements import FocalPlaneMask, MultiScaleVortex
from physicaloptix.transforms import Fraunhofer

# A lattice orbit is kept when its overlap with the aperture exceeds this
# fraction of the pupil raster area.
_ORBIT_OVERLAP_FLOOR = 1e-6  # tol: algorithm, fraction of the raster area


# Intervals per axis of the first pass over every pixel; pixels that pass
# finds cut by an edge, and their neighbors, are then integrated at the
# requested count.
_BASE_SUPERSAMPLE = 8


def _point_sums(inside, px, py, pitch, supersample):
    """Inside count and first-moment sums over the sub-pixel points of pixels."""
    sub = ((np.arange(supersample) + 0.5) / supersample - 0.5) * pitch
    count = np.zeros(np.broadcast_shapes(px.shape, py.shape))
    first_x, first_y = np.zeros_like(count), np.zeros_like(count)
    for dy in sub:
        for dx in sub:
            hit = inside(px + dx, py + dy)
            count += hit
            first_x += hit * dx
            first_y += hit * dy
    return count, first_x, first_y


def _row_sums(inside, breaks, px, py, pitch, supersample):
    """Coverage and covered centroid of pixels, exact along x on sub-rows.

    Each pixel is cut into ``supersample`` rows. On a row the opening is a
    union of intervals between the sorted ``breaks``; their overlap with the
    pixel is integrated in closed form, so only y is sampled.
    """
    sub = ((np.arange(supersample) + 0.5) / supersample - 0.5) * pitch
    rows_y = py[:, None] + sub[None, :]
    edges = np.sort(breaks(rows_y), axis=-1)
    left, right = edges[..., :-1], edges[..., 1:]
    opened = inside((left + right) / 2, rows_y[..., None])
    low = np.maximum(left, (px - pitch / 2)[:, None, None])
    high = np.minimum(right, (px + pitch / 2)[:, None, None])
    opened &= high > low
    length = np.where(opened, high - low, 0.0)
    first = np.where(
        opened, (high**2 - low**2) / 2 - px[:, None, None] * (high - low), 0.0
    )
    area = length.sum(axis=(1, 2))
    filled = np.where(area > 0, area, 1.0)
    coverage = area / (supersample * pitch)
    moment_x = first.sum(axis=(1, 2)) / filled / pitch
    moment_y = (length.sum(axis=2) * sub[None, :]).sum(axis=1) / filled / pitch
    return coverage, moment_x, moment_y


def _coverage_moments(inside, x, y, pitch, supersample, breaks=None):
    """Coverage of each pixel and the centroid of its covered part.

    Pixels an edge cuts, and their neighbors, are found by a first pass of
    sub-pixel point counts. They are then redone at the requested count, by
    point counts, or exactly along x on sub-rows when ``breaks`` gives the
    positions where the opening can start or stop on a row.

    Returns:
        ``(coverage, moment_x, moment_y)``: the fraction of each pixel inside
        the region, and the offset of the centroid of the covered part from
        the pixel center, in pixels (zero for full and empty pixels).
    """
    # The first pass tests a lattice that includes the pixel boundary, so a
    # sliver entering along an edge of the pixel is seen.
    lattice = np.linspace(-0.5, 0.5, _BASE_SUPERSAMPLE + 1) * pitch
    hits = np.zeros(np.broadcast_shapes(x.shape, y.shape))
    for dy in lattice:
        for dx in lattice:
            hits += inside(x + dx, y + dy)
    coverage = np.where(hits == lattice.size**2, 1.0, 0.0)
    cut = (hits > 0) & (coverage < 1)
    near = cut.copy()
    near[1:] |= cut[:-1]
    near[:-1] |= cut[1:]
    near[:, 1:] |= near[:, :-1].copy()
    near[:, :-1] |= near[:, 1:].copy()
    rows, columns = np.nonzero(near)
    moment_x, moment_y = np.zeros_like(coverage), np.zeros_like(coverage)
    if rows.size and breaks is not None:
        exact = _row_sums(
            inside, breaks, x[0][columns], y[:, 0][rows], pitch, supersample
        )
        coverage[rows, columns], moment_x[rows, columns], moment_y[rows, columns] = (
            exact
        )
    elif rows.size:
        count, first_x, first_y = _point_sums(
            inside, x[0][columns], y[:, 0][rows], pitch, supersample
        )
        coverage[rows, columns] = count / supersample**2
        filled = np.maximum(count, 1)
        moment_x[rows, columns] = first_x / filled / pitch
        moment_y[rows, columns] = first_y / filled / pitch
    return coverage, moment_x, moment_y


def _coverage(inside, x, y, pitch, supersample):
    """Fraction of each pixel inside a region, by sub-pixel point counts."""
    return _coverage_moments(inside, x, y, pitch, supersample)[0]


class CentroidStop(eqx.Module):
    """A hard stop that samples the field at the covered centroid of edge pixels.

    A field arriving at a stop is known at pixel centers. On a pixel the stop
    edge cuts, the mean of the stopped field over the pixel is the coverage
    times the field's mean over the covered part, which to first order is the
    field at the centroid of that part. The stop therefore returns
    ``coverage * (E + moment_x dE/dx + moment_y dE/dy)`` with central
    differences in pixels. The field must be smooth across the stop edge on
    the scale of a pixel.

    Attributes:
        coverage: Fraction of each pixel inside the opening, shape (n, n).
        moment_x: Covered-centroid x offset from the pixel center, in pixels.
        moment_y: Covered-centroid y offset from the pixel center, in pixels.
        plane: Plane the stop acts in.
    """

    coverage: Array
    moment_x: Array
    moment_y: Array
    plane: PlaneKind = eqx.field(static=True, default=PlaneKind.PUPIL)

    def __call__(self, field):
        """Apply the stop.

        Args:
            field: Monochromatic field on the stop's raster.

        Returns:
            The stopped field on the same grid.
        """
        data = field.data
        padded = jnp.pad(data, 1, mode="edge")
        slope_x = (padded[1:-1, 2:] - padded[1:-1, :-2]) / 2
        slope_y = (padded[2:, 1:-1] - padded[:-2, 1:-1]) / 2
        moved = data + self.moment_x * slope_x + self.moment_y * slope_y
        return Field(
            data=self.coverage * moved,
            grid=field.grid,
            plane=field.plane,
            spectrum=field.spectrum,
        )


class AbstractPupilDrawing(eqx.Module):
    """An amplitude transmission defined on the pupil plane."""

    @abc.abstractmethod
    def draw(self, x, y, pitch) -> Array:
        """Amplitude transmission on pixel centers.

        Args:
            x: Host x coordinates of pixel centers, shape (1, n), pupil diameters.
            y: Host y coordinates of pixel centers, shape (n, 1), pupil diameters.
            pitch: Pixel pitch in pupil diameters.

        Returns:
            Real transmission, shape (n, n), rows y.
        """


class AbstractFreeDrawing(AbstractPupilDrawing):
    """A pupil drawing that is linear in a coefficient vector.

    Attributes:
        coeffs: The coefficient vector, shape (m,).
    """

    coeffs: eqx.AbstractVar[Array]

    def __check_init__(self):
        """Require coefficients at the working floating precision."""
        if self.coeffs.dtype != float_dtype():
            raise ValueError(
                f"coefficients must be {float_dtype()}; got {self.coeffs.dtype}. "
                "An integer or narrower vector would truncate fitted values."
            )

    @abc.abstractmethod
    def draw(self, x, y, pitch, behind=None) -> Array:
        """Amplitude transmission on pixel centers.

        Args:
            x: Host x coordinates of pixel centers, shape (1, n), pupil diameters.
            y: Host y coordinates of pixel centers, shape (n, 1), pupil diameters.
            pitch: Pixel pitch in pupil diameters.
            behind: Aperture directly in front of this drawing in the same
                plane, or None. A drawing may use it to make the product of
                the two rasters consistent at the aperture's edge pixels.

        Returns:
            Real transmission, shape (n, n), rows y.
        """

    @abc.abstractmethod
    def modes(self, x, y, pitch, behind=None) -> np.ndarray:
        """Host mode stack whose ``coeffs``-weighted sum is ``draw``.

        Args:
            x: Host x coordinates of pixel centers, shape (1, n), pupil diameters.
            y: Host y coordinates of pixel centers, shape (n, 1), pupil diameters.
            pitch: Pixel pitch in pupil diameters.
            behind: Aperture directly in front, as for ``draw``.

        Returns:
            Real host array, shape (m, n, n).
        """


class AbstractFocalDrawing(eqx.Module):
    """A focal-plane element between two pupil planes."""

    @abc.abstractmethod
    def stage_op(self, pupil_grid, frame, mask_samples_per_lod) -> eqx.Module:
        """The pupil-to-pupil path element for one sampling.

        Args:
            pupil_grid: Pupil grid of the incoming field.
            frame: Frame defining lambda/D.
            mask_samples_per_lod: Mask-plane samples per lambda/D.

        Returns:
            A pupil-to-pupil path element.
        """


class AbstractAperture(AbstractPupilDrawing):
    """A hard-edged opening drawn with gray edge pixels.

    Each pixel holds the fraction of its area inside the opening.
    ``quadrature`` says how an edge pixel's fraction is found: ``"points"``
    counts ``supersample`` x ``supersample`` sub-pixel points; ``"rows"``
    cuts the pixel into ``supersample`` rows and integrates each exactly
    along x. Point counts on a regular lattice misjudge a straight edge by
    the same amount all along it, so a strut drawn that way has an area error
    that does not average out; rows do not have it. ``edge`` says how the
    opening acts on a field when it is a stage behind other optics:
    ``"coverage"`` multiplies the field by the coverage; ``"centroid"`` also
    moves each edge pixel's field sample to the centroid of the covered part
    of the pixel, which makes coverage times field the pixel mean of the
    stopped field to first order in the pixel pitch. An entrance aperture is
    always drawn as coverage.

    Attributes:
        supersample: Sub-pixel points per axis, or rows, used for the coverage.
        edge: ``"coverage"`` or ``"centroid"``.
        quadrature: ``"points"`` or ``"rows"``.
    """

    supersample: eqx.AbstractVar[int]
    edge: eqx.AbstractVar[str]
    quadrature: eqx.AbstractVar[str]

    def __check_init__(self):
        """Validate the edge and quadrature rules."""
        if self.edge not in ("coverage", "centroid"):
            raise ValueError(f"edge must be 'coverage' or 'centroid': {self.edge!r}")
        if self.quadrature not in ("points", "rows"):
            raise ValueError(
                f"quadrature must be 'points' or 'rows': {self.quadrature!r}"
            )

    @abc.abstractmethod
    def row_breaks(self, py) -> np.ndarray:
        """Positions along x where the opening can start or stop on a row.

        Args:
            py: Host y positions of rows, any shape, in pupil diameters.

        Returns:
            Host array of shape ``py.shape + (k,)``, in any order; between
            two neighboring positions a row is entirely inside or outside.
        """

    def moments(self, x, y, pitch):
        """Coverage and covered-part centroid of every pixel.

        Args:
            x: Host x coordinates of pixel centers, shape (1, n), pupil diameters.
            y: Host y coordinates of pixel centers, shape (n, 1), pupil diameters.
            pitch: Pixel pitch in pupil diameters.

        Returns:
            ``(coverage, moment_x, moment_y)`` host arrays of shape (n, n);
            the moments are centroid offsets from the pixel center in pixels.
        """
        breaks = self.row_breaks if self.quadrature == "rows" else None
        return _coverage_moments(self.inside, x, y, pitch, self.supersample, breaks)

    @abc.abstractmethod
    def inside(self, px, py) -> np.ndarray:
        """Membership of pupil positions in the opening.

        Args:
            px: Host x positions in pupil diameters.
            py: Host y positions in pupil diameters, broadcastable with ``px``.

        Returns:
            Boolean host array.
        """

    def draw(self, x, y, pitch):
        """Area coverage of the opening on pixel centers.

        Args:
            x: Host x coordinates of pixel centers, shape (1, n), pupil diameters.
            y: Host y coordinates of pixel centers, shape (n, 1), pupil diameters.
            pitch: Pixel pitch in pupil diameters.

        Returns:
            Host coverage in [0, 1], shape (n, n).
        """
        return self.moments(x, y, pitch)[0]


class CircularAperture(AbstractAperture):
    """A circle with an optional central obscuration and X-shaped struts.

    Lengths are in units of the pupil diameter.

    Attributes:
        outer_radius: Outer radius.
        inner_radius: Radius of the central obscuration, 0 for none.
        strut_width: Full width of the two struts at 45 and 135 degrees, 0 for none.
        supersample: Sub-pixel points per axis, or rows, used for the coverage.
        edge: ``"coverage"`` or ``"centroid"``; how a stop acts on a field.
        quadrature: ``"points"`` or ``"rows"``; how edge pixels are integrated.
    """

    outer_radius: float = eqx.field(static=True, default=0.5)
    inner_radius: float = eqx.field(static=True, default=0.0)
    strut_width: float = eqx.field(static=True, default=0.0)
    supersample: int = eqx.field(static=True, default=8)
    edge: str = eqx.field(static=True, default="coverage")
    quadrature: str = eqx.field(static=True, default="points")

    def row_breaks(self, py):
        """Positions along x where the opening can start or stop on a row.

        Args:
            py: Host y positions of rows, any shape, in pupil diameters.

        Returns:
            Host array of shape ``py.shape + (8,)``: the two circles and the
            edges of the two struts.
        """
        outer = np.sqrt(np.clip(self.outer_radius**2 - py**2, 0.0, None))
        inner = np.sqrt(np.clip(self.inner_radius**2 - py**2, 0.0, None))
        reach = self.strut_width / np.sqrt(2)
        return np.stack(
            [
                -outer,
                outer,
                -inner,
                inner,
                py - reach,
                py + reach,
                -py - reach,
                -py + reach,
            ],
            axis=-1,
        )

    def inside(self, px, py):
        """Membership of pupil positions in the opening.

        Args:
            px: Host x positions in pupil diameters.
            py: Host y positions in pupil diameters, broadcastable with ``px``.

        Returns:
            Boolean host array.
        """
        r = np.hypot(px, py)
        keep = (r <= self.outer_radius) & (r >= self.inner_radius)
        if self.strut_width > 0:
            half = self.strut_width / 2
            keep &= ~(
                (np.abs(px - py) / np.sqrt(2) <= half)
                | (np.abs(px + py) / np.sqrt(2) <= half)
            )
        return keep


class SquareAperture(AbstractAperture):
    """An axis-aligned square opening, in units of the pupil diameter.

    Attributes:
        half_width: Half the side length.
        supersample: Sub-pixel points per axis, or rows, used for the coverage.
        edge: ``"coverage"`` or ``"centroid"``; how a stop acts on a field.
        quadrature: ``"points"`` or ``"rows"``; how edge pixels are integrated.
    """

    half_width: float = eqx.field(static=True, default=0.5)
    supersample: int = eqx.field(static=True, default=8)
    edge: str = eqx.field(static=True, default="coverage")
    quadrature: str = eqx.field(static=True, default="points")

    def row_breaks(self, py):
        """Positions along x where the opening can start or stop on a row.

        Args:
            py: Host y positions of rows, any shape, in pupil diameters.

        Returns:
            Host array of shape ``py.shape + (2,)``: the two vertical sides.
        """
        return np.stack(
            np.broadcast_arrays(-self.half_width, self.half_width, py)[:2], -1
        )

    def inside(self, px, py):
        """Membership of pupil positions in the opening.

        Args:
            px: Host x positions in pupil diameters.
            py: Host y positions in pupil diameters, broadcastable with ``px``.

        Returns:
            Boolean host array.
        """
        return (np.abs(px) <= self.half_width) & (np.abs(py) <= self.half_width)


def _lattice_orbits(n_lattice, symmetry):
    """Node-to-orbit index map, shape (n_lattice, n_lattice), and orbit count."""
    if symmetry not in ("d4", "d2", "none"):
        raise ValueError(f"symmetry must be 'd4', 'd2' or 'none', got {symmetry!r}")
    last = n_lattice - 1
    index = np.full((n_lattice, n_lattice), -1)
    count = 0
    for i in range(n_lattice):
        for j in range(n_lattice):
            if index[i, j] >= 0:
                continue
            members = {(i, j)}
            if symmetry != "none":
                members |= {(last - i, j), (i, last - j), (last - i, last - j)}
            if symmetry == "d4":
                members |= {(b, a) for a, b in members}
            for a, b in members:
                index[a, b] = count
            count += 1
    return index, count


def _hat_primitive(s):
    """Integral from -1 of the unit hat ``max(0, 1 - |s|)``."""
    s = np.clip(s, -1.0, 1.0)
    return np.where(s < 0, (s + 1) ** 2 / 2, 0.5 + s - s**2 / 2)


def _hats(n_lattice, axis, width=None):
    """Hat functions of every lattice node on one axis, shape (n_lattice, n).

    With ``width`` None the hats are sampled at the axis points; otherwise
    each value is the exact mean of the hat over a pixel of that width.
    """
    nodes = -0.5 + np.arange(n_lattice) / (n_lattice - 1)
    pitch = 1.0 / (n_lattice - 1)
    offset = (axis[None, :] - nodes[:, None]) / pitch
    if width is None:
        return np.maximum(0.0, 1.0 - np.abs(offset))
    half = width / (2 * pitch)
    return (_hat_primitive(offset + half) - _hat_primitive(offset - half)) / (2 * half)


class LatticeApodizer(AbstractFreeDrawing):
    """A gray apodizer of bilinear hat functions on a square lattice.

    The lattice spans one pupil diameter with ``n_lattice`` nodes per side.
    Hats partition unity, so coefficients in [0, 1] give a transmission in
    [0, 1]. Nodes related by the symmetry group share one coefficient (an
    orbit). ``keep`` freezes which orbits carry a coefficient; every other
    node is opaque. The same coefficients redraw at any sampling: each pixel
    holds the hats at its center (``sampling="center"``) or their exact mean
    over the pixel (``sampling="pixel_mean"``). With
    ``sampling="covered_mean"`` a pixel cut by the edge of the aperture in
    front holds instead the mean over the part of the pixel inside that
    aperture, so that coverage times apodizer is the pixel mean of the
    product of the two continuous functions; every other pixel holds the
    pixel mean.

    Attributes:
        coeffs: One coefficient per kept orbit, shape (m,).
        n_lattice: Lattice nodes per side.
        symmetry: ``"d4"`` (eight images), ``"d2"`` (mirrors in x and y) or ``"none"``.
        keep: One flag per orbit, in row-major first-visit order of the nodes.
        sampling: ``"center"``, ``"pixel_mean"`` or ``"covered_mean"``.
    """

    coeffs: Array = eqx.field(converter=jnp.asarray)
    n_lattice: int = eqx.field(static=True)
    symmetry: str = eqx.field(static=True)
    keep: tuple[bool, ...] = eqx.field(static=True)
    sampling: str = eqx.field(static=True, default="center")

    def __check_init__(self):
        """Validate the orbit flags against the lattice and coefficients."""
        if self.sampling not in ("center", "pixel_mean", "covered_mean"):
            raise ValueError(f"unknown sampling {self.sampling!r}")
        _, count = _lattice_orbits(self.n_lattice, self.symmetry)
        if len(self.keep) != count:
            raise ValueError(
                f"keep has {len(self.keep)} flags; the lattice has {count} orbits"
            )
        if self.coeffs.shape != (sum(self.keep),):
            raise ValueError(
                f"coeffs has shape {self.coeffs.shape}; expected ({sum(self.keep)},)"
            )

    @classmethod
    def covering(cls, aperture, n_lattice, symmetry, n_pupil):
        """A fully transmitting apodizer whose orbits overlap an aperture.

        The orbit set is decided once, on a centered ``n_pupil`` raster of the
        aperture, and is frozen in the returned drawing.

        Args:
            aperture: Pupil drawing the apodizer must cover.
            n_lattice: Lattice nodes per side.
            symmetry: ``"d4"``, ``"d2"`` or ``"none"``.
            n_pupil: Pupil samples used to decide the orbit set.

        Returns:
            The apodizer with every kept coefficient equal to one.
        """
        axis = (np.arange(n_pupil) - (n_pupil - 1) / 2) / n_pupil
        support = aperture.draw(axis[None, :], axis[:, None], 1.0 / n_pupil) > 0
        index, count = _lattice_orbits(n_lattice, symmetry)
        hat = _hats(n_lattice, axis)
        node_overlap = hat @ support @ hat.T
        overlap = np.bincount(index.ravel(), node_overlap.ravel(), minlength=count)
        keep = tuple(bool(v) for v in overlap > _ORBIT_OVERLAP_FLOOR * n_pupil**2)
        return cls(jnp.ones(sum(keep)), n_lattice, symmetry, keep)

    def _axis_hats(self, axis, pitch):
        width = None if self.sampling == "center" else pitch
        return _hats(self.n_lattice, axis, width)

    def _slots(self):
        """Coefficient index of every node (kept orbits), -1 for opaque nodes."""
        index, _ = _lattice_orbits(self.n_lattice, self.symmetry)
        keep = np.asarray(self.keep)
        slot = np.where(keep, np.cumsum(keep) - 1, -1)
        return slot[index]

    def _edge_weights(self, x, y, pitch, behind):
        """Covered-region mean of every node's hat on the aperture's edge pixels.

        Returns:
            ``(rows, columns, weights)``: pixel indices of the K pixels the
            aperture edge cuts, and host weights of shape (K, n_lattice ** 2)
            over the row-major nodes, or None when no pixel is treated.
        """
        if self.sampling != "covered_mean" or behind is None:
            return None
        count = behind.supersample
        cover = behind.draw(x, y, pitch)
        rows, columns = np.nonzero((cover > 0) & (cover < 1))
        if rows.size == 0:
            return None
        sub = ((np.arange(count) + 0.5) / count - 0.5) * pitch
        px = x[0][columns][:, None] + sub[None, :]
        py = y[:, 0][rows][:, None] + sub[None, :]
        inside = behind.inside(px[:, None, :], py[:, :, None])
        hat_x = _hats(self.n_lattice, px.ravel()).T.reshape(*px.shape, -1)
        hat_y = _hats(self.n_lattice, py.ravel()).T.reshape(*py.shape, -1)
        partial = np.einsum("kyx,kxb->kyb", inside, hat_x)
        weights = np.einsum("kya,kyb->kab", hat_y, partial)
        weights /= inside.sum(axis=(1, 2))[:, None, None]
        return rows, columns, weights.reshape(rows.size, -1)

    def draw(self, x, y, pitch, behind=None):
        """Transmission on pixel centers, differentiable in ``coeffs``.

        Args:
            x: Host x coordinates of pixel centers, shape (1, n), pupil diameters.
            y: Host y coordinates of pixel centers, shape (n, 1), pupil diameters.
            pitch: Pixel pitch in pupil diameters.
            behind: Aperture directly in front, used by ``"covered_mean"``.

        Returns:
            Transmission, shape (n, n).
        """
        slots = self._slots()
        nodes = jnp.where(slots >= 0, self.coeffs[np.maximum(slots, 0)], 0.0)
        dtype = self.coeffs.dtype
        hat_y = jnp.asarray(self._axis_hats(y[:, 0], pitch), dtype=dtype)
        hat_x = jnp.asarray(self._axis_hats(x[0], pitch), dtype=dtype)
        drawn = hat_y.T @ nodes @ hat_x
        edge = self._edge_weights(x, y, pitch, behind)
        if edge is None:
            return drawn
        rows, columns, weights = edge
        values = jnp.asarray(weights, dtype=dtype) @ nodes.ravel()
        return drawn.at[rows, columns].set(values)

    def modes(self, x, y, pitch, behind=None):
        """One mode per kept orbit: the sum of its nodes' bilinear hats.

        Args:
            x: Host x coordinates of pixel centers, shape (1, n), pupil diameters.
            y: Host y coordinates of pixel centers, shape (n, 1), pupil diameters.
            pitch: Pixel pitch in pupil diameters.
            behind: Aperture directly in front, used by ``"covered_mean"``.

        Returns:
            Host mode stack, shape (m, n, n).
        """
        slots = self._slots()
        hat_y = self._axis_hats(y[:, 0], pitch)
        hat_x = self._axis_hats(x[0], pitch)
        stack = np.zeros((self.coeffs.shape[0], y.shape[0], x.shape[1]))
        for a, b in zip(*np.nonzero(slots >= 0), strict=True):
            stack[slots[a, b]] += np.outer(hat_y[a], hat_x[b])
        edge = self._edge_weights(x, y, pitch, behind)
        if edge is not None:
            rows, columns, weights = edge
            kept = slots.ravel() >= 0
            member = np.zeros((slots.size, stack.shape[0]))
            member[np.flatnonzero(kept), slots.ravel()[kept]] = 1.0
            stack[:, rows, columns] = (weights @ member).T
        return stack


class StripApodizer(AbstractFreeDrawing):
    """Mirrored vertical strips of constant transmission on a unit-wide pupil.

    Strip ``k`` covers ``k / (2 m) <= |x| < (k + 1) / (2 m)`` in units of the
    pupil diameter, for ``m`` coefficients, at every ``y``. Pixels are drawn
    by their exact one-dimensional overlap with each strip.

    Attributes:
        coeffs: Transmission of each mirrored strip pair, center outward, shape (m,).
    """

    coeffs: Array = eqx.field(converter=jnp.asarray)

    def _edges(self):
        return np.linspace(0.0, 0.5, self.coeffs.shape[0] + 1)

    def _weights(self, x, pitch):
        """Fraction of each pixel column inside each strip pair, shape (m, n)."""
        edges = self._edges()
        low = x[0][None, :] - pitch / 2
        high = x[0][None, :] + pitch / 2

        def overlap(start, stop):
            return np.clip(np.minimum(high, stop) - np.maximum(low, start), 0.0, None)

        right = overlap(edges[:-1, None], edges[1:, None])
        left = overlap(-edges[1:, None], -edges[:-1, None])
        return (right + left) / pitch

    def draw(self, x, y, pitch, behind=None):
        """Transmission on pixel centers, differentiable in ``coeffs``.

        Args:
            x: Host x coordinates of pixel centers, shape (1, n), pupil diameters.
            y: Host y coordinates of pixel centers, shape (n, 1), pupil diameters.
            pitch: Pixel pitch in pupil diameters.
            behind: Unused; strips are drawn by exact overlap.

        Returns:
            Transmission, shape (n, n), constant along y.
        """
        weights = jnp.asarray(self._weights(x, pitch), dtype=self.coeffs.dtype)
        row = self.coeffs @ weights
        return jnp.broadcast_to(row[None, :], (y.shape[0], x.shape[1]))

    def modes(self, x, y, pitch, behind=None):
        """One mode per strip pair.

        Args:
            x: Host x coordinates of pixel centers, shape (1, n), pupil diameters.
            y: Host y coordinates of pixel centers, shape (n, 1), pupil diameters.
            pitch: Pixel pitch in pupil diameters.
            behind: Unused; strips are drawn by exact overlap.

        Returns:
            Host mode stack, shape (m, n, n).
        """
        weights = self._weights(x, pitch)
        return np.broadcast_to(
            weights[:, None, :], (weights.shape[0], y.shape[0], x.shape[1])
        ).copy()

    def cut_intensity_bounds(self, x_min_lod, x_max_lod, step_lod):
        """Bounds on the peak intensity along the image x axis, in closed form.

        For these strips alone on a unit square pupil, the focal field on the
        x axis is the real slit integral
        ``F(u) = sum_k c_k [sin(2 pi u e) / (pi u)]`` taken between the strip
        edges ``e``, in units where the unobscured on-axis field is one and
        ``u`` is in wavelengths per side length. The integral is evaluated
        exactly on a mesh of pitch ``step_lod``; between mesh points the field
        differs from its linear interpolant by at most ``M step^2 / 8`` with
        ``M = (8 pi^2 / 3) sum_k c_k (e_{k+1}^3 - e_k^3)`` bounding ``|F''|``.

        Args:
            x_min_lod: Lower end of the interval, in lambda/D, positive.
            x_max_lod: Upper end of the interval, in lambda/D.
            step_lod: Mesh pitch, in lambda/D.

        Returns:
            ``(lower, upper)`` host floats bracketing the maximum of ``F^2``
            over the closed interval: the largest exact mesh value and the
            interpolation bound.

        Raises:
            ValueError: A coefficient is negative.
        """
        coeffs = np.asarray(self.coeffs)
        if np.any(coeffs < 0):
            raise ValueError("the curvature bound needs non-negative coefficients")
        edges = self._edges()
        count = round((x_max_lod - x_min_lod) / step_lod)
        u = np.linspace(x_min_lod, x_max_lod, count + 1)
        primitive = np.sin(2 * np.pi * u[:, None] * edges) / (np.pi * u[:, None])
        mesh_peak = np.max(np.abs(np.diff(primitive, axis=1) @ coeffs))
        curvature = 8 * np.pi**2 * (np.diff(edges**3) @ coeffs) / 3
        upper = mesh_peak + curvature * (u[1] - u[0]) ** 2 / 8
        return float(mesh_peak**2), float(upper**2)


class DiscOcculter(AbstractFocalDrawing):
    """An opaque hard-edged disc at the focal plane, with gray edge pixels.

    Attributes:
        radius_lod: Disc radius in lambda/D.
        margin_lod: Width of the mask-plane window beyond the disc edge, in lambda/D.
        supersample: Sub-pixel points per axis used for the edge coverage.
    """

    radius_lod: float = eqx.field(static=True)
    margin_lod: float = eqx.field(static=True, default=1.5)
    supersample: int = eqx.field(static=True, default=16)

    def stage_op(self, pupil_grid, frame, mask_samples_per_lod):
        """The occulter as a mask applied on a window around the disc.

        Args:
            pupil_grid: Pupil grid of the incoming field.
            frame: Frame defining lambda/D.
            mask_samples_per_lod: Mask-plane samples per lambda/D.

        Returns:
            The pupil-to-pupil focal-mask element.
        """
        n_mask = 2 * round((self.radius_lod + self.margin_lod) * mask_samples_per_lod)
        pitch = 1.0 / mask_samples_per_lod
        window = PixelGrid.focal(n_mask, pitch, frame)
        axis = (np.arange(n_mask) - (n_mask - 1) / 2) * pitch
        covered = _coverage(
            lambda px, py: np.hypot(px, py) <= self.radius_lod,
            axis[None, :],
            axis[:, None],
            pitch,
            self.supersample,
        )
        return FocalPlaneMask(
            Fraunhofer(pupil_grid, window, on_undersampled="raise"),
            jnp.asarray(1.0 - covered),
        )


class VortexMask(AbstractFocalDrawing):
    """A scalar vortex phase mask at the focal plane.

    The mask is represented on a ladder of nested focal windows whose finest
    sampling is ``finest_samples_per_lod``; the ladder does not depend on the
    plan's mask sampling.

    Attributes:
        charge: Topological charge.
        finest_samples_per_lod: Samples per lambda/D at the innermost window.
        scaling_factor: Sampling ratio between successive windows.
        window_size: Hand-off taper width in finest-window pixels.
    """

    charge: int = eqx.field(static=True)
    finest_samples_per_lod: int = eqx.field(static=True, default=1024)
    scaling_factor: int = eqx.field(static=True, default=4)
    window_size: int = eqx.field(static=True, default=32)

    def stage_op(self, pupil_grid, frame, mask_samples_per_lod):
        """The vortex for one pupil sampling.

        Args:
            pupil_grid: Pupil grid of the incoming field.
            frame: Frame defining lambda/D (unused: the ladder is in lambda/D).
            mask_samples_per_lod: Unused; the ladder sets its own samplings.

        Returns:
            The pupil-to-pupil vortex element.

        Raises:
            ValueError: The pupil raster has guard pixels, which the vortex
                ladder does not support.
        """
        if (
            abs(pupil_grid.shape[0] * pupil_grid.basis[0][0] - 1.0)
            > 0.5 / pupil_grid.shape[0]
        ):
            raise ValueError("VortexMask needs a pupil raster of exactly one diameter")
        return MultiScaleVortex.build(
            charge=self.charge,
            npup=pupil_grid.shape[0],
            q=self.finest_samples_per_lod,
            scaling_factor=self.scaling_factor,
            window_size=self.window_size,
        )
