"""Stop renderers: a pupil outline and a placement turned into a field operator.

A stop is held as an ``optixstuff.Outline`` (closed boundary loops in metres) and moved
by an ``optixstuff.Placement`` (an affine chart about a declared pivot). Neither knows a
sample grid. An ``AbstractStopRenderer`` is the one place where they meet the
propagation grid: ``apply(field, outline, placement, edge_offset_m)`` returns the field
after the stop and ``adjoint`` the weighted adjoint of that map. Renderers that only
multiply by a real transmission derive from ``AbstractTransmissionRenderer`` and
implement ``transmission``; a renderer that needs the field itself (boundary quadrature
of the transmitted field) derives from the base and implements both methods.

``PlacedStop`` puts any renderer in an ``OpticalPath``: it holds the outline, the
placement and the edge offset, so the placement is the fitted leaf and the element owns
no displacement of its own. It is the one owner of a stop's placement; the geometry
elements (``GeometricStop``, ``RasterStopRenderer``) hold none. The placement may be a
``FittedPlacement`` (the prior-scaled coordinate ``z``), whose free coordinates must be
among the renderer's ``qualified`` names.
"""

import abc
from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf, is_concrete
from jaxtyping import Array
from optixstuff import FittedPlacement, Outline, Placement
from optixstuff.grids import PixelGrid

from physicaloptix.core import Field, PlaneKind
from physicaloptix.elements.base import Element, SampledOptic

__all__ = [
    "AbstractStopRenderer",
    "AbstractTransmissionRenderer",
    "PlacedStop",
    "meters_per_unit",
    "outline_coverage",
    "translation_pixels",
]

_EDGE_BLOCK = 4096  # points per block of the host inside test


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


def translation_pixels(grid, placement, pupil_diameter_m=None, edge_offset_m=0.0):
    """The shift of a translation-only placement in samples of ``grid``.

    For a pure translation the map is ``x = u + t`` at every pivot, so only ``shift_m``
    enters. Any other coordinate (clock, magnification, shear, edge offset) is refused:
    concrete nonzero values raise, traced ones fail at run time through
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
        TypeError: The placement is not a pupil ``Placement``.
    """
    if not isinstance(placement, Placement):
        raise TypeError(
            f"a pupil stop takes a Placement in metres, got {type(placement).__name__}"
        )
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


def _inside(points, loops):
    """Even-odd inside test of ``(n, 2)`` host points against closed polylines."""
    parity = np.zeros(len(points), dtype=bool)
    for loop in loops:
        px, py = loop[:, 0], loop[:, 1]
        qx, qy = np.roll(px, -1), np.roll(py, -1)
        rise = qy - py
        safe = np.where(rise == 0.0, 1.0, rise)
        for lo in range(0, len(points), _EDGE_BLOCK):
            x = points[lo : lo + _EDGE_BLOCK, :1]
            y = points[lo : lo + _EDGE_BLOCK, 1:]
            straddle = (py > y) != (qy > y)
            cross = px + (y - py) * (qx - px) / safe
            parity[lo : lo + _EDGE_BLOCK] ^= (
                np.sum(straddle & (x < cross), axis=1) % 2 == 1
            )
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
    """A renderer of a placed outline as a field operator.

    ``apply`` multiplies, convolves or integrates as the renderer sees fit; ``adjoint``
    is its adjoint under the weighted inner product ``pixel_area * sum(conj(u) * v)`` of
    the field's grid. The renderer is stateless in the fit: the outline, placement and
    edge offset arrive on every call, so the placement is the only fitted input.

    Attributes:
        qualified: Names of the placement coordinates the renderer has passed an
            off-nominal reference test at, from ``optixstuff.placement.COORDINATES``.
            Only these may be freed in a ``FittedPlacement``. ``edge_offset`` names the
            edge offset when the renderer honours it.
        pupil_diameter_m: Pupil diameter in metres when the grids are in pupil
            diameters, else ``None``.
    """

    qualified: ClassVar[tuple[str, ...]]
    pupil_diameter_m: eqx.AbstractVar[float | None]

    @abc.abstractmethod
    def apply(self, field, outline, placement, edge_offset_m=0.0) -> Field:
        """The field after the placed stop.

        Args:
            field: A pupil-plane field.
            outline: The stop ``Outline`` in metres.
            placement: A pupil ``Placement`` in the outline frame.
            edge_offset_m: Signed normal displacement of every boundary loop in the
                outline frame, positive outward from the transmitting region, applied
                before the placement.

        Returns:
            The field with the same grid, plane and spectrum.
        """

    @abc.abstractmethod
    def adjoint(self, field, outline, placement, edge_offset_m=0.0) -> Field:
        """The weighted adjoint of ``apply`` at the same outline and placement.

        Args:
            field: A pupil-plane field on the output grid.
            outline: The stop ``Outline`` in metres.
            placement: A pupil ``Placement`` in the outline frame.
            edge_offset_m: Edge offset as for ``apply``.

        Returns:
            The field on the input grid.
        """


class AbstractTransmissionRenderer(AbstractStopRenderer):
    """A renderer that multiplies the field by a real transmission.

    A real multiplier is its own weighted adjoint, so ``apply`` and ``adjoint`` share
    one body. Subclasses implement ``transmission`` on the grid of the field.
    """

    @abc.abstractmethod
    def transmission(self, grid, outline, placement, edge_offset_m=0.0) -> jax.Array:
        """The real transmission of the placed outline on ``grid``.

        Args:
            grid: The pupil grid.
            outline: The stop ``Outline`` in metres.
            placement: A pupil ``Placement`` in the outline frame.
            edge_offset_m: Edge offset as for ``apply``.

        Returns:
            Real array ``(ny, nx)`` in ``[0, 1]``.
        """

    def _multiply(self, field, outline, placement, edge_offset_m):
        if field.plane is not PlaneKind.PUPIL:
            raise ValueError(
                f"{type(self).__name__} acts in the pupil plane but the field is in "
                f"the {field.plane.value} plane"
            )
        t = self.transmission(field.grid, outline, placement, edge_offset_m)
        return Field(
            data=field.data * t,
            grid=field.grid,
            plane=field.plane,
            spectrum=field.spectrum,
        )

    def apply(self, field, outline, placement, edge_offset_m=0.0) -> Field:
        """The field times the transmission.

        Args:
            field: A pupil-plane field.
            outline: The stop ``Outline`` in metres.
            placement: A pupil ``Placement`` in the outline frame.
            edge_offset_m: Edge offset as for ``AbstractStopRenderer.apply``.

        Returns:
            The field with the same grid, plane and spectrum.
        """
        return self._multiply(field, outline, placement, edge_offset_m)

    def adjoint(self, field, outline, placement, edge_offset_m=0.0) -> Field:
        """The field times the same real transmission.

        Args:
            field: A pupil-plane field.
            outline: The stop ``Outline`` in metres.
            placement: A pupil ``Placement`` in the outline frame.
            edge_offset_m: Edge offset as for ``AbstractStopRenderer.apply``.

        Returns:
            The field with the same grid, plane and spectrum.
        """
        return self._multiply(field, outline, placement, edge_offset_m)


class PlacedStop(Element):
    """A stop in an optical path, rendered from an outline and a placement.

    The placement is the fitted leaf, either a ``Placement`` or a ``FittedPlacement``
    whose coordinate ``z`` is then the leaf; the stop holds no displacement of its own.
    A fitted placement may free only coordinates the renderer qualifies, so a freed
    coordinate the renderer ignores or refuses cannot sit silently at zero gradient.
    ``prepare`` renders a multiplying renderer once into an unshifted ``SampledOptic``,
    so a fold over many nodes and sources
    renders the stop once and the transmission stays differentiable in the placement.

    Attributes:
        field_linear: The render is a linear map of the field.
        preserves_spectrum: The stage keeps the incident spectrum.
        pointwise: Declared structure when the renderer multiplies.
        norm_bound: The rendered transmission lies in ``[0, 1]``.
        renderer: The renderer.
        outline: The stop outline in metres.
        placement: The pupil ``Placement``, or a ``FittedPlacement`` of one.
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
    placement: Placement | FittedPlacement
    grid: PixelGrid
    edge_offset_m: Array = eqx.field(default=0.0, converter=as_float_leaf)
    plane: PlaneKind = eqx.field(static=True, default=PlaneKind.PUPIL)

    def __check_init__(self):
        """Check the pupil plane and the frame of the placement."""
        if self.plane is not PlaneKind.PUPIL:
            raise ValueError("a stop renderer acts in the pupil plane")
        if isinstance(self.placement, FittedPlacement):
            unqualified = [
                name
                for name in self.placement.free
                if name not in self.renderer.qualified
            ]
            if unqualified:
                raise ValueError(
                    f"coordinates {unqualified} are freed but not qualified by "
                    f"{type(self.renderer).__name__}; qualified: "
                    f"{sorted(self.renderer.qualified)}"
                )
        _check_frame(self.outline, self.resolved_placement())
        if jnp.shape(self.edge_offset_m) != ():
            raise ValueError("edge_offset_m must be a scalar")

    def resolved_placement(self):
        """The placement in metres, from the fitted coordinate when there is one.

        Returns:
            The pupil ``Placement``; for a ``FittedPlacement``, the nominal plus the
            scaled increments, differentiable in ``z`` at any ``z`` including zero.
        """
        if isinstance(self.placement, FittedPlacement):
            return self.placement.placement()
        return self.placement

    def spectral_breaks_nm(self) -> np.ndarray:
        """The fixed spatial transmission has no wavelength breaks.

        Returns:
            Empty array.
        """
        return np.empty(0)

    def prepare(self, name=None):
        """The stop rendered once, as an unshifted ``SampledOptic``, when it multiplies.

        Args:
            name: The stage name in its path (unused).

        Returns:
            A ``SampledOptic`` holding the rendered transmission, or this stop when the
            renderer is not a multiplier.
        """
        if not isinstance(self.renderer, AbstractTransmissionRenderer):
            return self
        t = self.renderer.transmission(
            self.grid, self.outline, self.resolved_placement(), self.edge_offset_m
        )
        return SampledOptic(t, self.grid, self.plane)

    def __call__(self, field):
        """Apply the renderer at the held outline, placement and edge offset.

        Args:
            field: A pupil-plane field on the grid of the stop.

        Returns:
            The field after the stop.
        """
        if field.grid != self.grid:
            raise ValueError(
                f"PlacedStop was built on grid {self.grid} but the field is on grid "
                f"{field.grid}"
            )
        return self.renderer.apply(
            field, self.outline, self.resolved_placement(), self.edge_offset_m
        )

    def adjoint(self, field, template=None):
        """The weighted adjoint of ``__call__``.

        Args:
            field: A pupil-plane field on the grid of the stop.
            template: Unused; the renderer supplies the adjoint directly.

        Returns:
            The field on the grid of the stop.
        """
        return self.renderer.adjoint(
            field, self.outline, self.resolved_placement(), self.edge_offset_m
        )
