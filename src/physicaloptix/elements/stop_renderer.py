"""Stop renderers: a pupil outline and a placement turned into a transmission.

A stop is held as an ``optixstuff.Outline`` (closed boundary loops in metres) and moved
by an ``optixstuff.Placement`` (an affine chart about a declared pivot). Neither knows a
sample grid. An ``AbstractStopRenderer`` is the one place where they meet the
propagation grid: ``transmission(grid, outline, placement, edge_offset_m)`` returns the
real transmission of the placed stop on the grid.

``PlacedStop`` puts any renderer in an ``OpticalPath``: it holds the outline, the
placement and the edge offset, so the placement is the fitted leaf and the element owns
no displacement of its own. It is the one owner of a stop's placement; the geometry
elements (``GeometricStop``, ``GeometricStopRenderer``) hold none.
"""

import abc
from typing import ClassVar

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf
from jaxtyping import Array
from optixstuff import Outline, Placement
from optixstuff.grids import PixelGrid

from physicaloptix.core import PlaneKind
from physicaloptix.elements.base import Element, SampledOptic

__all__ = [
    "AbstractStopRenderer",
    "PlacedStop",
    "meters_per_unit",
    "outline_coverage",
]


def meters_per_unit(grid, pupil_diameter_m):
    """Metres per unit of a pupil grid.

    Args:
        grid: A pupil-plane grid in metres or pupil diameters.
        pupil_diameter_m: Pupil diameter in metres, needed for a pupil-diameter grid.

    Returns:
        The length of one grid unit in metres.

    Raises:
        ValueError: The grid unit is neither metres nor pupil diameters, or a
            pupil-diameter grid has no declared diameter.
    """
    if grid.unit == "meter":
        return 1.0
    if grid.unit == "pupil_diameter":
        if pupil_diameter_m is None:
            raise ValueError(
                "a pupil-diameter grid needs pupil_diameter_m to place an outline "
                "given in metres"
            )
        return float(pupil_diameter_m)
    raise ValueError(f"a stop lives on a metre or pupil-diameter grid, not {grid.unit}")


def _check_frame(outline, placement):
    if not isinstance(placement, Placement):
        raise TypeError(
            f"a pupil stop takes a Placement in metres, got {type(placement).__name__}"
        )
    if placement.frame != outline.frame or outline.unit != "m":
        raise ValueError(
            f"placement frame {placement.frame!r} does not match outline frame "
            f"{outline.frame!r} in {outline.unit!r}"
        )


def _inside(points, loops):
    """Even-odd inside test of ``(n, 2)`` host points against closed polylines.

    Points are grouped by their ``y`` value; for each group the edges that straddle it
    give their crossing abscissae, and the points left of an odd number of crossings
    are inside. A grid whose basis keeps rows level has few distinct ``y`` values, so
    the cost is rows times edges, not points times edges; any other grid is still
    correct, only slower.
    """
    parity = np.zeros(len(points), dtype=bool)
    order = np.argsort(points[:, 1], kind="stable")
    ys = points[order, 1]
    starts = np.flatnonzero(np.r_[True, ys[1:] != ys[:-1]])
    stops = np.r_[starts[1:], len(ys)]
    for loop in loops:
        px, py = loop[:, 0], loop[:, 1]
        qx, qy = np.roll(px, -1), np.roll(py, -1)
        rise = qy - py
        safe = np.where(rise == 0.0, 1.0, rise)
        for lo, hi in zip(starts, stops, strict=True):
            y = ys[lo]
            hit = (py > y) != (qy > y)
            if not hit.any():
                continue
            cross = np.sort(px[hit] + (y - py[hit]) * (qx[hit] - px[hit]) / safe[hit])
            idx = order[lo:hi]
            # x < cross counts the crossings strictly to the right of the point
            right = len(cross) - np.searchsorted(cross, points[idx, 0], side="right")
            parity[idx] ^= right % 2 == 1
    return parity


def outline_coverage(outline, grid, pupil_diameter_m=None, oversample=8, n_arc=512):
    """Area coverage of an outline on a pupil grid, by supersampling on the host.

    Args:
        outline: A pupil ``Outline`` in metres; its transmitting side is the inside.
        grid: The pupil grid.
        pupil_diameter_m: Pupil diameter in metres for a pupil-diameter grid.
        oversample: Sub-samples per axis in every cell.
        n_arc: Polyline samples per arc edge of the outline boundary.

    Returns:
        Host float64 array ``(ny, nx)`` in ``[0, 1]``: the fraction of each cell inside
        the outline. Arcs are polylines, so a boundary sags under ``r (1 - cos(pi /
        n_arc))`` from the exact circle.
    """
    if outline.unit != "m":
        raise ValueError("a pupil stop outline is in metres")
    scale = meters_per_unit(grid, pupil_diameter_m)
    loops = [
        np.asarray(loop, dtype=np.float64) for loop in outline.boundary(n_arc=n_arc)
    ]
    ny, nx = grid.shape
    offsets = (np.arange(oversample) + 0.5) / oversample - 0.5
    (a, b), (c, d) = grid.basis
    rows = np.arange(ny)[:, None, None, None] + offsets[None, :, None, None]
    cols = np.arange(nx)[None, None, :, None] + offsets[None, None, None, :]
    dx, dy = cols - grid.center_x, rows - grid.center_y
    x = scale * (a * dx + b * dy)
    y = scale * (c * dx + d * dy)
    x, y = np.broadcast_arrays(x, y)
    points = np.stack([x.ravel(), y.ravel()], axis=-1)
    inside = _inside(points, loops).reshape(ny, oversample, nx, oversample)
    return inside.mean(axis=(1, 3))


class AbstractStopRenderer(eqx.Module):
    """A renderer of a placed outline as a real transmission.

    The renderer is stateless in the fit: the outline, placement and edge offset arrive
    on every call, so the placement is the only fitted input. A real multiplier is its
    own weighted adjoint, so ``PlacedStop`` multiplies the field directly.

    Attributes:
        qualified: Names of the placement coordinates the renderer has passed an
            off-nominal reference test at, from ``optixstuff.placement.COORDINATES``.
            ``edge_offset`` names the edge offset when the renderer honours it.
        pupil_diameter_m: Pupil diameter in metres when the grids are in pupil
            diameters, else ``None``.
    """

    qualified: ClassVar[tuple[str, ...]]
    pupil_diameter_m: eqx.AbstractVar[float | None]

    @abc.abstractmethod
    def transmission(self, grid, outline, placement, edge_offset_m=0.0) -> Array:
        """The real transmission of the placed outline on ``grid``.

        Args:
            grid: The pupil grid.
            outline: The stop ``Outline`` in metres.
            placement: A pupil ``Placement`` in the outline frame.
            edge_offset_m: Signed normal displacement of every boundary loop in the
                outline frame, positive outward from the transmitting region, applied
                before the placement.

        Returns:
            Real array ``(ny, nx)`` in ``[0, 1]``.
        """


class PlacedStop(Element):
    """A stop in an optical path, rendered from an outline and a placement.

    The placement is the fitted leaf; the stop holds no displacement of its own.
    ``prepare`` renders the stop once into an unshifted ``SampledOptic``, so a fold over
    many nodes and sources renders the stop once and the transmission stays
    differentiable in the placement.

    Attributes:
        field_linear: The render is a linear map of the field.
        preserves_spectrum: The stage keeps the incident spectrum.
        pointwise: Declared structure when the renderer multiplies.
        norm_bound: The rendered transmission lies in ``[0, 1]``.
        renderer: The renderer.
        outline: The stop outline in metres.
        placement: The pupil ``Placement``.
        grid: The pupil grid the stop acts on.
        edge_offset_m: Edge offset of the manufactured part, in metres.
        plane: The plane the stop acts in (the pupil).
    """

    field_linear = True
    preserves_spectrum = True
    pointwise = True
    norm_bound = 1.0
    renderer: AbstractStopRenderer
    outline: Outline
    placement: Placement
    grid: PixelGrid
    edge_offset_m: Array = eqx.field(default=0.0, converter=as_float_leaf)
    plane: PlaneKind = eqx.field(static=True, default=PlaneKind.PUPIL)

    def __check_init__(self):
        """Check the pupil plane and the frame of the placement (seam)."""
        if self.plane is not PlaneKind.PUPIL:
            raise ValueError("a stop renderer acts in the pupil plane")
        _check_frame(self.outline, self.placement)
        if jnp.shape(self.edge_offset_m) != ():
            raise ValueError("edge_offset_m must be a scalar")

    def spectral_breaks_nm(self) -> np.ndarray:
        """The fixed spatial transmission has no wavelength breaks.

        Returns:
            Empty array.
        """
        return np.empty(0)

    def prepare(self, name=None):
        """The stop rendered once, as an unshifted ``SampledOptic``.

        Args:
            name: The stage name in its path (unused).

        Returns:
            A ``SampledOptic`` holding the rendered transmission.
        """
        t = self.renderer.transmission(
            self.grid, self.outline, self.placement, self.edge_offset_m
        )
        return SampledOptic(t, self.grid, self.plane)

    def __call__(self, field):
        """Multiply the field by the rendered transmission.

        Args:
            field: A pupil-plane field on the grid of the stop.

        Returns:
            The field after the stop.
        """
        return self.prepare()(field)

    def adjoint(self, field, template=None):
        """The weighted adjoint of ``__call__``: the transmission is real.

        Args:
            field: A pupil-plane field on the grid of the stop.
            template: Unused.

        Returns:
            The field on the grid of the stop.
        """
        return self(field)
