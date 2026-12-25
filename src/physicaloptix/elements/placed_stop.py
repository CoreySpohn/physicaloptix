"""A mirror or a stop, drawn from its outline where a fit puts it."""

from collections.abc import Mapping

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf
from jaxtyping import Array
from optixstuff import Outline, Placement
from optixstuff.grids import PixelGrid

from physicaloptix.core import Field, PlaneKind
from physicaloptix.elements.base import Element, SampledOptic

__all__ = ["PlacedStop"]


def _offset_leaves(offset):
    """One offset, or offsets by the names of the edges, as leaves."""
    if isinstance(offset, Mapping):
        return {name: as_float_leaf(value) for name, value in offset.items()}
    return as_float_leaf(offset)


class PlacedStop(Element):
    """An outline that lets light through where it is open: a stop, or a mirror.

    It is drawn from the exact share of each sample that lies inside the outline
    (``optixstuff.Outline.shares``), so a gap or a strut that is narrower than a sample
    takes the light that it covers. The placement and the offset of the edges are free
    values for a fit. ``prepare`` draws the stop once, for all wavelengths and sources.

    **The samples are those that give the right image.** An image adds up the samples as
    points, and a share is a mean over a square. That mean alone would take the factor
    ``sinc(u / n)`` off the image, at u lambda/D and with n samples across the pupil,
    which a fit takes for an edge that has moved. So a part of the second difference,
    1/24 of it along each axis, is taken off the shares, which undoes the factor to
    fourth order. It leaves the sum and the center of the light as they are. Beside an
    edge the values go up to 1/24 beyond 0 and 1, and at a corner up to 1/12.

    As the ``entrance`` of ``LiveOptics`` it is the mirror, under even light.

    Attributes:
        field_linear: The render is a linear map of the field.
        preserves_spectrum: The stage keeps the incident spectrum.
        pointwise: Declared structure: the stage multiplies sample by sample.
        norm_bound: No sample lies above 7/6, that of a hole of one sample.
        outline: The outline in meters.
        placement: Where the part stands: shift, clock, magnification and shear.
        grid: The pupil grid the stop acts on.
        edge_offset_m: How far the edges of the part lie outside the drawn ones, away
            from the light that passes, in meters: one number for all edges, or
            numbers by the names of the edges, such as ``{"gap": -1e-3}``. It acts on
            the part, before the placement.
        pupil_diameter_m: Pupil diameter in meters for a pupil-diameter grid.
        plane: The plane the stop acts in (the pupil).
    """

    field_linear = True
    preserves_spectrum = True
    pointwise = True
    norm_bound = 7 / 6
    outline: Outline
    placement: Placement
    grid: PixelGrid
    edge_offset_m: Array | dict[str, Array] = eqx.field(
        default=0.0, converter=_offset_leaves
    )
    pupil_diameter_m: float | None = eqx.field(static=True, default=None, kw_only=True)
    plane: PlaneKind = eqx.field(static=True, default=PlaneKind.PUPIL, kw_only=True)

    def __check_init__(self):
        """Refuse another plane, unit, frame or name than the outline has."""
        if self.plane is not PlaneKind.PUPIL:
            raise ValueError("an outline in meters acts in the pupil plane")
        if self.outline.unit != "m" or self.placement.frame != self.outline.frame:
            raise ValueError(
                f"placement frame {self.placement.frame!r} does not match outline "
                f"frame {self.outline.frame!r} in {self.outline.unit!r}"
            )
        self.outline.edge_offsets(self.edge_offset_m)

    def spectral_breaks_nm(self) -> np.ndarray:
        """The transmission has no wavelength breaks.

        Returns:
            Empty array.
        """
        return np.empty(0)

    def transmission(self) -> Array:
        """Return the samples of the stop, shape ``(ny, nx)``."""
        shares = self.outline.shares(
            self.grid,
            self.placement,
            self.edge_offset_m,
            pupil_diameter_m=self.pupil_diameter_m,
        )
        # What would leave the grid stays in its last sample, so the light is that of
        # the open area.
        out = jnp.pad(shares, 1, mode="edge")
        beside = out[1:-1, 2:] + out[1:-1, :-2] + out[2:, 1:-1] + out[:-2, 1:-1]
        return shares - (beside - 4 * shares) / 24

    def lit(self) -> Field:
        """Return the field behind it under even light of amplitude one."""
        return Field(self.transmission() + 0j, self.grid, self.plane)

    def prepare(self, name=None):
        """The stop drawn once, as a ``SampledOptic``.

        Args:
            name: The stage name in its path (unused).

        Returns:
            A ``SampledOptic`` holding the transmission.
        """
        return SampledOptic(self.transmission(), self.grid, self.plane)

    def __call__(self, field):
        """Multiply the field by the transmission.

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
