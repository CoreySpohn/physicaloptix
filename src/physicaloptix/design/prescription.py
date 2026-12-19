"""The frozen design: an entrance aperture and named stage drawings.

A prescription holds no sampled array. ``draw`` binds it to a sampling plan
and returns the entrance field and the optical path for that plan, so the
same saved coefficients are replayed at any pupil, mask and image sampling.
"""

import dataclasses
import hashlib

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from optixstuff.grids import Frame, PixelGrid

from physicaloptix.core import Field, PlaneKind
from physicaloptix.design.drawings import (
    AbstractAperture,
    AbstractFocalDrawing,
    AbstractFreeDrawing,
    AbstractPupilDrawing,
    CentroidStop,
)
from physicaloptix.elements import SampledOptic
from physicaloptix.path import OpticalPath, Stage
from physicaloptix.transforms import Fraunhofer

# Stands in the digest for drawing behavior that is not a field: hats sampled
# at pixel centers, sub-pixel coverage rasters, strip overlaps.
DRAW_RULE = "draw-v1"

CAMERA_STAGE = "camera"


@dataclasses.dataclass(frozen=True)
class SamplingPlan:
    """One discretization of a prescription.

    Attributes:
        n_pupil: Pupil samples across one diameter.
        mask_samples_per_lod: Focal-mask samples per lambda/D.
        n_image: Image samples per side; an odd count puts a row on each axis.
        image_step_lod: Image pixel pitch in lambda/D.
        pupil_offset_px: ``(x, y)`` offset, in pupil pixels, of every pupil
            drawing relative to the raster. The continuous image intensity
            does not depend on it, provided the raster still contains the
            entrance aperture.
        pupil_guard_px: Extra pixels on every side of the pupil raster, which
            then spans ``(n_pupil + 2 * pupil_guard_px) / n_pupil`` diameters
            at the same pitch. An aperture that fills the diameter needs a
            guard pixel to be drawn with an offset.
    """

    n_pupil: int
    mask_samples_per_lod: float = 8.0
    n_image: int = 160
    image_step_lod: float = 0.25
    pupil_offset_px: tuple[float, float] = (0.0, 0.0)
    pupil_guard_px: int = 0

    @property
    def n_raster(self):
        """Pixels per side of the pupil raster, guard included."""
        return self.n_pupil + 2 * self.pupil_guard_px

    def pupil_axes(self):
        """Host pixel-center coordinates of the drawings, in pupil diameters.

        Returns:
            ``(x, y, pitch)``: x of shape (1, n), y of shape (n, 1), and the pitch.
        """
        base = np.arange(self.n_raster) - (self.n_raster - 1) / 2
        x = (base + self.pupil_offset_px[0]) / self.n_pupil
        y = (base + self.pupil_offset_px[1]) / self.n_pupil
        return x[None, :], y[:, None], 1.0 / self.n_pupil


class Drawn(eqx.Module):
    """A prescription bound to one sampling plan.

    Attributes:
        entrance: On-axis entrance field carrying the aperture transmission.
        path: Optical path from the entrance pupil to the image.
        image_grid: Image grid of the camera stage.
    """

    entrance: Field
    path: OpticalPath
    image_grid: PixelGrid


def _canonical(value, out):
    if isinstance(value, eqx.Module):
        out.append(type(value).__name__)
        for field in dataclasses.fields(value):
            out.append(field.name)
            _canonical(getattr(value, field.name), out)
    elif isinstance(value, tuple | list):
        out.append(f"seq{len(value)}")
        for item in value:
            _canonical(item, out)
    elif isinstance(value, float) and not isinstance(value, bool):
        out.append(repr(float(value)))
    elif isinstance(value, bool | int | str) or value is None:
        out.append(repr(value))
    else:
        array = np.ascontiguousarray(np.asarray(value))
        tag = hashlib.sha256(array.tobytes()).hexdigest()
        out.append(f"array{array.shape}{array.dtype}:{tag}")


def digest_of(*values):
    """Hex sha256 of a canonical description of static values and arrays.

    Args:
        *values: Modules, tuples, scalars, strings or arrays.

    Returns:
        The hex digest.
    """
    out = []
    for value in values:
        _canonical(
            dataclasses.astuple(value)
            if dataclasses.is_dataclass(value) and not isinstance(value, eqx.Module)
            else value,
            out,
        )
    return hashlib.sha256("|".join(out).encode()).hexdigest()


class Prescription(eqx.Module):
    """An entrance aperture and the ordered optics behind it.

    Attributes:
        entrance: Drawing of the entrance aperture.
        stages: Ordered ``(name, drawing)`` pairs between the entrance and the
            camera; pupil drawings and focal drawings.
        wavelength_nm: Design wavelength in nm.
        diameter_m: Telescope diameter in meters, in ``diameter_convention``.
        diameter_convention: ``"circumscribed"`` or ``"inscribed"``; names the
            diameter that one pupil raster width, and one lambda/D, refer to.
    """

    entrance: AbstractPupilDrawing
    stages: tuple
    wavelength_nm: float = eqx.field(static=True)
    diameter_m: float = eqx.field(static=True)
    diameter_convention: str = eqx.field(static=True, default="circumscribed")

    def __check_init__(self):
        """Validate stage names and drawing types."""
        names = [name for name, _ in self.stages]
        if len(set(names)) != len(names) or CAMERA_STAGE in names:
            raise ValueError(f"stage names must be unique and not 'camera': {names}")
        for name, drawing in self.stages:
            if not isinstance(drawing, AbstractPupilDrawing | AbstractFocalDrawing):
                raise ValueError(f"stage {name!r} is not a drawing")

    def frame(self):
        """The lambda/D definition of this prescription.

        Returns:
            The Frame at the design wavelength and declared diameter.
        """
        return Frame(self.wavelength_nm, self.diameter_m, self.diameter_convention)

    def stage(self, name):
        """The drawing of the stage called ``name``.

        Args:
            name: Stage name.

        Returns:
            The drawing.

        Raises:
            KeyError: No stage has that name.
        """
        for stage_name, drawing in self.stages:
            if stage_name == name:
                return drawing
        raise KeyError(f"no stage named {name!r}")

    def aperture_in_front(self, name):
        """The entrance aperture, when the named stage shares its plane.

        Args:
            name: Stage name.

        Returns:
            The entrance drawing if it is an aperture and no focal drawing
            lies between it and the named stage; otherwise None.
        """
        if not isinstance(self.entrance, AbstractAperture):
            return None
        for stage_name, drawing in self.stages:
            if stage_name == name:
                return self.entrance
            if isinstance(drawing, AbstractFocalDrawing):
                return None
        raise KeyError(f"no stage named {name!r}")

    def digest(self):
        """Identity of the design: entrance, stages, frame and draw rule.

        Returns:
            Hex sha256 digest.
        """
        return digest_of(
            DRAW_RULE,
            self.entrance,
            self.stages,
            self.wavelength_nm,
            self.diameter_m,
            self.diameter_convention,
        )

    def draw(self, plan, *, omit=()):
        """Bind the prescription to a sampling plan.

        Args:
            plan: The sampling plan.
            omit: Names of stages to leave out of the path (the free stage of
                a solve, whose modes are injected at the entrance instead).

        Returns:
            The drawn entrance field, path and image grid.

        Raises:
            ValueError: The pupil raster of the plan clips the entrance aperture.
        """
        x, y, pitch = plan.pupil_axes()
        grid = PixelGrid.regular(
            (plan.n_raster, plan.n_raster), pitch, "pupil_diameter"
        )
        frame = self.frame()
        if isinstance(self.entrance, AbstractAperture):
            # One more pixel on every side must be empty, or the raster clips
            # the aperture and the drawn design is not the prescribed one.
            wide = dataclasses.replace(plan, pupil_guard_px=plan.pupil_guard_px + 1)
            outer_x, outer_y, _ = wide.pupil_axes()
            ring = self.entrance.draw(outer_x, outer_y, pitch)
            ring[1:-1, 1:-1] = 0.0
            if ring.any():
                raise ValueError(
                    "the pupil raster clips the entrance aperture; add "
                    "pupil_guard_px or remove the pupil offset"
                )
        aperture = jnp.asarray(self.entrance.draw(x, y, pitch))
        entrance = Field(aperture + 0j, grid, PlaneKind.PUPIL)
        stages = []
        for name, drawing in self.stages:
            if name in omit:
                continue
            if isinstance(drawing, AbstractFreeDrawing):
                behind = self.aperture_in_front(name)
                values = drawing.draw(x, y, pitch, behind=behind)
                op = SampledOptic(jnp.asarray(values), grid, PlaneKind.PUPIL)
            elif isinstance(drawing, AbstractAperture) and drawing.edge == "centroid":
                moments = drawing.moments(x, y, pitch)
                op = CentroidStop(*(jnp.asarray(m) for m in moments))
            elif isinstance(drawing, AbstractPupilDrawing):
                op = SampledOptic(
                    jnp.asarray(drawing.draw(x, y, pitch)), grid, PlaneKind.PUPIL
                )
            else:
                op = drawing.stage_op(grid, frame, plan.mask_samples_per_lod)
            stages.append(Stage(name, op))
        image_grid = PixelGrid.focal(plan.n_image, plan.image_step_lod, frame)
        stages.append(
            Stage(CAMERA_STAGE, Fraunhofer(grid, image_grid, on_undersampled="raise"))
        )
        return Drawn(entrance, OpticalPath(tuple(stages)), image_grid)

    def with_coeffs(self, name, coeffs):
        """A copy with the coefficients of one free stage replaced.

        Args:
            name: Name of a stage whose drawing has ``coeffs``.
            coeffs: New coefficient vector, same shape.

        Returns:
            The new prescription.
        """
        index = [stage_name for stage_name, _ in self.stages].index(name)
        old = self.stages[index][1].coeffs
        new = jnp.asarray(coeffs, dtype=old.dtype)
        if new.shape != old.shape:
            raise ValueError(f"coeffs shape {new.shape} must be {old.shape}")
        return eqx.tree_at(lambda p: p.stages[index][1].coeffs, self, new)
