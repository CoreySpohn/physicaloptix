"""Continuous optics drawn at any sampling.

Pupil and focal outlines are integrated on the host. Coefficient-weighted
sums stay in JAX so that they remain differentiable.
"""

import abc
import math
from typing import ClassVar

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.conversions import arcsec_to_mas
from hwoutils.leaves import as_float_leaf
from hwoutils.precision import float_dtype
from jaxtyping import Array
from optixstuff import Outline
from optixstuff.grids import PixelGrid
from optixstuff.placement import Arc, Segment

from physicaloptix.core import Field, PlaneKind
from physicaloptix.core.grid import grid_axis
from physicaloptix.elements import Element, FocalPlaneMask, MultiScaleVortex
from physicaloptix.elements.stop_renderer import (
    outline_coverage,
    scaled_outline_moments,
)
from physicaloptix.transforms import Fraunhofer

_ORBIT_OVERLAP_FLOOR = 1e-6  # tol: algorithm, fraction of the raster area


def circular_outline(
    outer_radius_m, inner_radius_m=0.0, strut_width_m=0.0, *, frame="pupil"
) -> Outline:
    """A circular pupil with an optional central hole and two diagonal struts.

    Args:
        outer_radius_m: Outer radius in meters.
        inner_radius_m: Radius of the concentric obstruction in meters.
        strut_width_m: Full width in meters of each strut at 45 and 135 degrees.
        frame: Name of the pupil frame.

    Returns:
        An outline in meters with the transmitting side on the left.

    Raises:
        ValueError: The radii are invalid or the struts leave no opening.
    """
    if not 0 <= inner_radius_m < outer_radius_m < math.inf:
        raise ValueError("radii must satisfy 0 <= inner_radius_m < outer_radius_m")
    tip_m = strut_width_m / math.sqrt(2)
    if not 0 <= tip_m < outer_radius_m:
        raise ValueError("strut_width_m must be nonnegative and leave open petals")

    center = (0.0, 0.0)
    if strut_width_m == 0:
        outer = (outer_radius_m, 0.0)
        loops = [[Arc(outer, outer, center)]]
        if inner_radius_m > 0:
            inner = (inner_radius_m, 0.0)
            loops.append([Arc(inner, inner, center, ccw=False)])
        return Outline.from_loops(loops, unit="m", frame=frame)

    # Each petal reaches the hole only if its tip lies inside the hole.
    loops = []
    for axis_rad in (0.0, math.pi / 2, math.pi, -math.pi / 2):
        a, b = _petal_ends(outer_radius_m, strut_width_m, axis_rad)
        if inner_radius_m > tip_m:
            c, d = _petal_ends(inner_radius_m, strut_width_m, axis_rad)
            inner_edges = [Arc(d, c, center, ccw=False)]
        else:
            c = d = (tip_m * math.cos(axis_rad), tip_m * math.sin(axis_rad))
            inner_edges = []
        loops.append([Arc(a, b, center), Segment(b, d), *inner_edges, Segment(c, a)])
    return Outline.from_loops(loops, unit="m", frame=frame)


def _petal_ends(radius_m, strut_width_m, axis_rad):
    """Intersect the circle with the facing edges of the diagonal struts.

    Args:
        radius_m: Circle radius in meters.
        strut_width_m: Full strut width in meters.
        axis_rad: Direction of the petal axis in radians.

    Returns:
        Endpoints in counterclockwise order, in meters.
    """
    half_angle_rad = math.pi / 4 - math.asin(strut_width_m / (2 * radius_m))
    return tuple(
        (radius_m * math.cos(angle), radius_m * math.sin(angle))
        for angle in (axis_rad - half_angle_rad, axis_rad + half_angle_rad)
    )


def square_outline(half_width_m, *, frame="pupil") -> Outline:
    """An axis-aligned square pupil centered at the origin.

    Args:
        half_width_m: Half the side length in meters.
        frame: Name of the pupil frame.

    Returns:
        One counterclockwise loop in meters.

    Raises:
        ValueError: The half width is not finite and positive.
    """
    if not 0 < half_width_m < math.inf:
        raise ValueError("half_width_m must be positive and finite")
    h = half_width_m
    corners = [(-h, -h), (h, -h), (h, h), (-h, h)]
    loop = [Segment(corners[i - 1], point) for i, point in enumerate(corners)]
    return Outline.from_loops([loop], unit="m", frame=frame)


def _shortest_edge_m(outline: Outline) -> float:
    """Measure the shortest straight or curved edge of a pupil outline.

    Args:
        outline: Directed boundary loops in meters.

    Returns:
        Minimum edge length in meters, counting a one-arc loop as a full turn.
    """
    vertices_m = outline.vertices.values
    shortest_m = math.inf
    first = 0
    for size in outline.loop_sizes:
        for index in range(first, first + size):
            start_m = vertices_m[index]
            end_m = vertices_m[first + (index - first + 1) % size]
            direction = outline.kinds[index]
            if direction:
                center_m = outline.centers.values[index]
                x0_m, y0_m = start_m - center_m
                x1_m, y1_m = end_m - center_m
                sweep_rad = math.tau
                if size > 1:
                    start_rad = math.atan2(y0_m, x0_m)
                    end_rad = math.atan2(y1_m, x1_m)
                    sweep_rad = (direction * (end_rad - start_rad)) % math.tau
                length_m = math.hypot(x0_m, y0_m) * sweep_rad
            else:
                length_m = math.dist(start_m, end_m)
            shortest_m = min(shortest_m, length_m)
        first += size
    return shortest_m


class CentroidStop(Element):
    """A hard stop that samples the field at each covered centroid.

    The pixel mean of the stopped field is the coverage times the mean
    field over the opening. Approximate that mean by the field at the
    covered centroid, using central differences in pixels. This is exact
    for affine fields away from the raster boundary.

    Attributes:
        field_linear: The differences are linear in the field.
        preserves_spectrum: Each wavelength is acted on independently.
        pointwise: False because the differences read neighboring samples.
        plane: Pupil plane.
        coverage: Fraction of each pixel inside the opening, shape (ny, nx).
        centroid_x_px: Covered centroid offset in column pixels, shape (ny, nx).
        centroid_y_px: Covered centroid offset in row pixels, shape (ny, nx).
    """

    field_linear = True
    preserves_spectrum = True
    pointwise = False
    plane: ClassVar[PlaneKind] = PlaneKind.PUPIL
    coverage: Array = eqx.field(converter=as_float_leaf)
    centroid_x_px: Array = eqx.field(converter=as_float_leaf)
    centroid_y_px: Array = eqx.field(converter=as_float_leaf)

    @property
    def norm_bound(self):
        """Bound the energy-norm gain by the sum of the three term bounds.

        Each row and column of an edge-replicated central difference has
        absolute sum at most one. Thus ||D||_2 <= sqrt(||D||_1 ||D||_inf) <= 1.

        Returns:
            The sum of the largest absolute multiplier in each term.
        """
        c = self.coverage
        return (
            jnp.max(c)
            + jnp.max(c * jnp.abs(self.centroid_x_px))
            + jnp.max(c * jnp.abs(self.centroid_y_px))
        )

    def spectral_breaks_nm(self) -> np.ndarray:
        """Return the wavelength breaks of the fixed stop.

        Returns:
            An empty array.
        """
        return np.empty(0)

    def __call__(self, field):
        """Apply the stop with edge-replicated central differences.

        Args:
            field: Incident pupil field on the stop raster.

        Returns:
            The stopped field on the same grid at each wavelength.

        Raises:
            ValueError: The field is outside the pupil or on a different raster.
        """
        if field.plane is not self.plane or field.grid.shape != self.coverage.shape:
            raise ValueError("CentroidStop needs a pupil field on the stop raster")
        data = field.data
        padding = [(0, 0)] * (data.ndim - 2) + [(1, 1), (1, 1)]
        padded = jnp.pad(data, padding, mode="edge")
        slope_x = (padded[..., 1:-1, 2:] - padded[..., 1:-1, :-2]) / 2
        slope_y = (padded[..., 2:, 1:-1] - padded[..., :-2, 1:-1]) / 2
        moved = data + self.centroid_x_px * slope_x + self.centroid_y_px * slope_y
        return Field(self.coverage * moved, field.grid, self.plane, field.spectrum)

    def adjoint(self, field, template=None):
        """Transpose the full stencil, including the replicated edge samples.

        Args:
            field: Output-plane pupil field.
            template: Unused because both planes have the same grid and spectrum.

        Returns:
            The weighted adjoint applied to the field.

        Raises:
            ValueError: The field is outside the pupil or on a different raster.
        """
        return super().adjoint(field, template=field)


class AbstractPupilDrawing(eqx.Module):
    """An amplitude transmission defined on the pupil plane."""

    def feature_scale_diam(self) -> float:
        """Give a feature width for checking the pupil sampling.

        Returns:
            Width in pupil diameters. A drawing without a declared scale
            cannot establish resolution at any finite sampling.
        """
        return 0.0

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
        """Require coefficients at the working floating precision.

        Raises:
            ValueError: The coefficient dtype differs from the working dtype.
        """
        if self.coeffs.dtype != float_dtype():
            raise ValueError(
                f"coefficients must be {float_dtype()}; got {self.coeffs.dtype}. "
                "An integer or narrower vector would truncate fitted values."
            )

    @abc.abstractmethod
    def modes(self, x, y, pitch) -> np.ndarray:
        """Host mode stack whose ``coeffs``-weighted sum is ``draw``.

        Args:
            x: Host x coordinates of pixel centers, shape (1, n), pupil diameters.
            y: Host y coordinates of pixel centers, shape (n, 1), pupil diameters.
            pitch: Pixel pitch in pupil diameters.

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


def _lattice_orbits(n_lattice, symmetry):
    """Group lattice nodes related by symmetry.

    Args:
        n_lattice: Nodes per side.
        symmetry: Lattice symmetry group.

    Returns:
        Node-to-orbit index map and orbit count.

    Raises:
        ValueError: The symmetry group is unknown.
    """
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
    """Integrate the unit hat from its left endpoint.

    Args:
        s: Coordinate in lattice pitches relative to a node.

    Returns:
        Integral of ``max(0, 1 - |s|)`` from -1 to each coordinate.
    """
    s = np.clip(s, -1.0, 1.0)
    return np.where(s < 0, (s + 1) ** 2 / 2, 0.5 + s - s**2 / 2)


def _hats(n_lattice, axis, width):
    """Mean of each one-dimensional hat over each pixel.

    Args:
        n_lattice: Nodes per side.
        axis: Pixel centers in pupil diameters.
        width: Pixel width in pupil diameters.

    Returns:
        Host weights of shape (n_lattice, n).
    """
    nodes = -0.5 + np.arange(n_lattice) / (n_lattice - 1)
    pitch = 1.0 / (n_lattice - 1)
    offset = (axis[None, :] - nodes[:, None]) / pitch
    half = width / (2 * pitch)
    return (_hat_primitive(offset + half) - _hat_primitive(offset - half)) / (2 * half)


class LatticeApodizer(AbstractFreeDrawing):
    """A gray apodizer of bilinear hat functions on a square lattice.

    The lattice spans one pupil diameter with ``n_lattice`` nodes per side.
    Hats partition unity, so coefficients in [0, 1] give a transmission in
    [0, 1]. Nodes related by the symmetry group share one coefficient (an
    orbit). ``keep`` freezes which orbits carry a coefficient; every other
    node is opaque. Each pixel holds the exact mean of the bilinear
    function over that pixel.

    Attributes:
        coeffs: One coefficient per kept orbit, shape (m,).
        n_lattice: Lattice nodes per side.
        symmetry: ``"d4"`` (eight images), ``"d2"`` (mirrors in x and y) or ``"none"``.
        keep: One flag per orbit, in row-major first-visit order of the nodes.
    """

    coeffs: Array = eqx.field(converter=jnp.asarray)
    n_lattice: int = eqx.field(static=True)
    symmetry: str = eqx.field(static=True)
    keep: tuple[bool, ...] = eqx.field(static=True)

    def __check_init__(self):
        """Validate the orbit flags against the lattice and coefficients.

        Raises:
            ValueError: The symmetry, flag count or coefficient shape is invalid.
        """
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
    def from_aperture(cls, outline, diameter_m, n_lattice, symmetry, n_pupil):
        """A fully transmitting apodizer whose orbits overlap an aperture.

        The orbit set is decided once, on a centered ``n_pupil`` raster of the
        aperture, and is frozen in the returned drawing.

        Args:
            outline: Entrance outline in meters.
            diameter_m: Pupil diameter in meters.
            n_lattice: Lattice nodes per side.
            symmetry: ``"d4"``, ``"d2"`` or ``"none"``.
            n_pupil: Pupil samples used to decide the orbit set.

        Returns:
            The apodizer with every kept coefficient equal to one.

        Raises:
            ValueError: The outline, sampling or symmetry is invalid.
        """
        grid = PixelGrid.pupil(n_pupil)
        support = outline_coverage(outline, grid, diameter_m) > 0
        index, count = _lattice_orbits(n_lattice, symmetry)
        hat = _hats(n_lattice, grid_axis(grid), grid.step)
        node_overlap = hat @ support @ hat.T
        overlap = np.bincount(index.ravel(), node_overlap.ravel(), minlength=count)
        keep = tuple(bool(v) for v in overlap > _ORBIT_OVERLAP_FLOOR * n_pupil**2)
        return cls(jnp.ones(sum(keep)), n_lattice, symmetry, keep)

    def feature_scale_diam(self) -> float:
        """Width of one linear ramp of a lattice hat.

        Returns:
            Node spacing in pupil diameters, also the full width at half height.
        """
        return 1.0 / (self.n_lattice - 1)

    def _slots(self):
        """Map each lattice node to its coefficient.

        Returns:
            Coefficient indices, with -1 for opaque nodes.
        """
        index, _ = _lattice_orbits(self.n_lattice, self.symmetry)
        keep = np.asarray(self.keep)
        slot = np.where(keep, np.cumsum(keep) - 1, -1)
        return slot[index]

    def draw(self, x, y, pitch):
        """Pixel means of the bilinear transmission, differentiable in ``coeffs``.

        Args:
            x: Host x coordinates of pixel centers, shape (1, n), pupil diameters.
            y: Host y coordinates of pixel centers, shape (n, 1), pupil diameters.
            pitch: Pixel pitch in pupil diameters.

        Returns:
            Transmission, shape (n, n).
        """
        slots = self._slots()
        nodes = jnp.where(slots >= 0, self.coeffs[np.maximum(slots, 0)], 0.0)
        dtype = self.coeffs.dtype
        hat_y = jnp.asarray(_hats(self.n_lattice, y[:, 0], pitch), dtype=dtype)
        hat_x = jnp.asarray(_hats(self.n_lattice, x[0], pitch), dtype=dtype)
        return hat_y.T @ nodes @ hat_x

    def modes(self, x, y, pitch):
        """Pixel means of the sum of bilinear hats in each kept orbit.

        Args:
            x: Host x coordinates of pixel centers, shape (1, n), pupil diameters.
            y: Host y coordinates of pixel centers, shape (n, 1), pupil diameters.
            pitch: Pixel pitch in pupil diameters.

        Returns:
            Host mode stack, shape (m, n, n).
        """
        slots = self._slots()
        hat_y = _hats(self.n_lattice, y[:, 0], pitch)
        hat_x = _hats(self.n_lattice, x[0], pitch)
        stack = np.zeros((self.coeffs.shape[0], y.shape[0], x.shape[1]))
        for a, b in zip(*np.nonzero(slots >= 0), strict=True):
            stack[slots[a, b]] += np.outer(hat_y[a], hat_x[b])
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

    def feature_scale_diam(self) -> float:
        """Width of one strip on either side of the pupil center.

        Returns:
            A half diameter divided among the independent strips.
        """
        return 0.5 / self.coeffs.size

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

    def draw(self, x, y, pitch):
        """Transmission on pixel centers, differentiable in ``coeffs``.

        Args:
            x: Host x coordinates of pixel centers, shape (1, n), pupil diameters.
            y: Host y coordinates of pixel centers, shape (n, 1), pupil diameters.
            pitch: Pixel pitch in pupil diameters.

        Returns:
            Transmission, shape (n, n), constant along y.
        """
        weights = jnp.asarray(self._weights(x, pitch), dtype=self.coeffs.dtype)
        row = self.coeffs @ weights
        return jnp.broadcast_to(row[None, :], (y.shape[0], x.shape[1]))

    def modes(self, x, y, pitch):
        """One mode per strip pair.

        Args:
            x: Host x coordinates of pixel centers, shape (1, n), pupil diameters.
            y: Host y coordinates of pixel centers, shape (n, 1), pupil diameters.
            pitch: Pixel pitch in pupil diameters.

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
    """

    radius_lod: float = eqx.field(static=True)
    margin_lod: float = eqx.field(static=True, default=1.5)

    def feature_scale_lod(self) -> float:
        """Width of the opaque spot, excluding the clear window margin.

        Returns:
            Disc diameter in lambda/D.
        """
        return 2 * self.radius_lod

    def stage_op(self, pupil_grid, frame, mask_samples_per_lod):
        """The occulter as a mask applied on a window around the disc.

        Args:
            pupil_grid: Pupil grid of the incoming field.
            frame: Frame defining lambda/D.
            mask_samples_per_lod: Mask-plane samples per lambda/D.

        Returns:
            The pupil-to-pupil focal-mask element.

        Raises:
            ValueError: The disc or its focal sampling is invalid.
        """
        n_mask = 2 * round((self.radius_lod + self.margin_lod) * mask_samples_per_lod)
        window = PixelGrid.focal(n_mask, 1.0 / mask_samples_per_lod, frame)
        mas_per_lod = arcsec_to_mas(frame.lod_to_arcsec(frame.reference_wavelength_nm))
        start = (self.radius_lod * mas_per_lod, 0.0)
        disc = Outline.from_loops(
            [[Arc(start, start, (0.0, 0.0))]], unit="mas", frame="focal"
        )
        covered = scaled_outline_moments(disc, window, mas_per_lod)[0]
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
