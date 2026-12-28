"""The frozen design: an entrance aperture and named stage drawings.

A prescription holds no sampled array. ``draw`` binds it to a sampling plan
and returns the entrance field and the optical path for that plan, so the
same saved coefficients are replayed at any pupil and mask sampling.
"""

import dataclasses

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.provenance import stamp_tree
from optixstuff import Outline
from optixstuff.grids import Frame, PixelGrid

from physicaloptix._moments import outline_moments
from physicaloptix.core import Field, PlaneKind
from physicaloptix.design._failure import (
    PUPIL_CLIPPED,
    TERMINAL_SUPPORT,
    MeasurementError,
)
from physicaloptix.design._geometry import outline_scales_m
from physicaloptix.design.drawings import (
    AbstractFocalDrawing,
    AbstractPupilDrawing,
    CentroidStop,
    DiscOcculter,
)
from physicaloptix.elements import FocalPlaneMask, SampledOptic, WindowMask
from physicaloptix.path import OpticalPath, Stage

# Include the rasterization rule in the identity of an unsampled design.
DRAW_RULE = "draw-v3"
PUPIL_AXIS = "n_pupil"
MASK_AXIS = "mask_samples_per_lod"


@dataclasses.dataclass(frozen=True)
class SamplingPlan:
    """One discretization of a prescription.

    Attributes:
        n_pupil: Pupil samples across one diameter.
        mask_samples_per_lod: Focal-mask samples per lambda/D.
        pupil_offset_px: ``(x, y)`` added to the drawing coordinates in pixels.
            A positive offset moves the drawing toward smaller pixel indices.
            The propagation grid remains centered.
        pupil_guard_px: Extra pixels on every side of the pupil raster, which
            then spans ``(n_pupil + 2 * pupil_guard_px) / n_pupil`` diameters
            at the same pitch. An aperture that fills the diameter needs a
            guard pixel to be drawn with an offset.
    """

    n_pupil: int
    mask_samples_per_lod: float = 8.0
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
        path: Optical path to the final pupil.
    """

    entrance: Field
    path: OpticalPath

    def over_band(self) -> "Drawn":
        """Return the same drawing with occulters that act at any wavelength.

        ``Prescription.draw`` gives the occulter at the design wavelength. Here its
        pixels keep their size on the sky, as ``LiveOptics`` needs. Pupil stages and a
        vortex already hold at every wavelength and stay as they are.
        """
        stages = tuple(
            Stage(stage.name, WindowMask(stage.op))
            if isinstance(stage.op, FocalPlaneMask)
            else stage
            for stage in self.path.stages
        )
        return Drawn(self.entrance, OpticalPath(stages))


def _pupil_moments(outline, grid, diameter_m, name):
    """Rasterize a pupil outline and identify a clipped optic by name.

    Args:
        outline: Pupil outline in meters.
        grid: Drawing grid including the pupil offset.
        diameter_m: Pupil diameter in meters.
        name: Optic to identify in the clipping error.

    Returns:
        Coverage and both covered-centroid offsets in pixels.

    Raises:
        MeasurementError: The boundary leaves the raster.
        ValueError: The outline or grid is invalid.
    """
    try:
        return outline_moments(outline, grid, diameter_m)
    except ValueError as exc:
        # The renderer has one exception type. Retry with only the clip
        # check disabled so malformed outlines still raise their own error.
        outline_moments(outline, grid, diameter_m, clip=True)
        error = MeasurementError(
            PUPIL_CLIPPED,
            {
                "n_raster": grid.shape[0],
                "center_x_px": grid.center_x,
                "center_y_px": grid.center_y,
            },
        )
        error.add_note(
            f"the pupil raster clips {name}; give a diameter_m that holds it, add "
            "pupil_guard_px or remove the pupil offset"
        )
        raise error from exc


class Prescription(eqx.Module):
    """An entrance aperture and the ordered optics behind it.

    Attributes:
        entrance: Entrance outline in meters.
        stages: Ordered ``(name, drawing)`` pairs between the entrance and the
            camera. Hard stops are outlines in meters following a focal drawing.
        wavelength_nm: Design wavelength in nm.
        diameter_m: Telescope diameter in meters, in ``diameter_convention``.
        diameter_convention: ``"circumscribed"`` or ``"inscribed"``; names the
            diameter that one pupil raster width, and one lambda/D, refer to. A
            square may be drawn on its side, but a yield input package needs the
            circle around the mirror, for a square its diagonal.
    """

    entrance: Outline
    stages: tuple
    wavelength_nm: float = eqx.field(static=True)
    diameter_m: float = eqx.field(static=True)
    diameter_convention: str = eqx.field(static=True, default="circumscribed")

    def __check_init__(self):
        """Validate the pupil units, stage names and ordering of hard stops.

        Raises:
            ValueError: The entrance or stages are invalid, or a hard stop
                shares the entrance plane.
        """
        if not isinstance(self.entrance, Outline) or self.entrance.unit != "m":
            raise ValueError("the entrance must be an Outline in meters")
        names = [name for name, _ in self.stages]
        if len(set(names)) != len(names):
            raise ValueError(f"stage names must be unique: {names}")
        after_focal = False
        for name, drawing in self.stages:
            if isinstance(drawing, AbstractFocalDrawing):
                after_focal = True
            elif isinstance(drawing, Outline):
                if drawing.unit != "m":
                    raise ValueError(f"stop {name!r} must be an Outline in meters")
                if not after_focal:
                    raise ValueError(
                        f"stop {name!r} shares the entrance plane; put that stop "
                        "into the entrance outline"
                    )
            elif not isinstance(drawing, AbstractPupilDrawing):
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

    def stamp(self):
        """Identity of the entrance, stages, frame and drawing rule.

        Returns:
            Typed tree stamp of the prescription and drawing rule.
        """
        return stamp_tree((DRAW_RULE, self), label="prescription")

    def numerical_axes(self) -> tuple[str, ...]:
        """Identify the sampling parameters that refine the pupil propagation.

        Returns:
            Pupil sampling and, for a nonempty disc, mask sampling. A vortex
            sets its own window densities independently of the sampling plan.
        """
        if any(
            type(drawing) is DiscOcculter and drawing.radius_lod > 0
            for _, drawing in self.stages
        ):
            return (PUPIL_AXIS, MASK_AXIS)
        return (PUPIL_AXIS,)

    def feature_scale_diam(self) -> float:
        """Find the smallest pupil feature across the entrance and all stages.

        Returns:
            Shortest edge, boundary separation or apodizer width in diameters.
        """
        _, scale_m = outline_scales_m(self.entrance)
        scale_diam = scale_m / self.diameter_m
        for _, drawing in self.stages:
            if isinstance(drawing, Outline):
                _, width_m = outline_scales_m(drawing)
                scale_diam = min(scale_diam, width_m / self.diameter_m)
            elif isinstance(drawing, AbstractPupilDrawing):
                scale_diam = min(scale_diam, drawing.feature_scale_diam())
        return scale_diam

    def check_terminal_support(self) -> None:
        """Require a finite physical opening after focal propagation.

        Raises:
            MeasurementError: A focal relay lacks a hard stop before the
                next relay, or the path ends without a final hard stop.
        """
        end = len(self.stages)
        for index in reversed(range(len(self.stages))):
            if isinstance(self.stages[index][1], AbstractFocalDrawing):
                if isinstance(self.stages[end - 1][1], Outline) or (
                    end < len(self.stages)
                    and any(
                        isinstance(op, Outline)
                        for _, op in self.stages[index + 1 : end]
                    )
                ):
                    end = index
                    continue
                raise MeasurementError(
                    TERMINAL_SUPPORT,
                    {
                        "last_focal_index": index,
                        "last_stage_index": end - 1,
                    },
                )

    def draw(self, plan, *, omit=()) -> Drawn:
        """Bind the prescription to a sampling plan.

        Args:
            plan: The sampling plan.
            omit: Names of stages to leave out of the path (the free stage of
                a solve, whose modes are injected at the entrance instead).

        Returns:
            The entrance field and optical path ending at the final pupil.

        Raises:
            ValueError: The plan clips a pupil outline or has invalid sampling.
        """
        x, y, pitch = plan.pupil_axes()
        grid = PixelGrid.regular(
            (plan.n_raster, plan.n_raster), pitch, "pupil_diameter"
        )
        frame = self.frame()
        dx_px, dy_px = plan.pupil_offset_px
        drawing_grid = dataclasses.replace(
            grid, center_x=grid.center_x - dx_px, center_y=grid.center_y - dy_px
        )
        coverage = _pupil_moments(
            self.entrance, drawing_grid, self.diameter_m, "the entrance aperture"
        )[0]
        entrance = Field(jnp.asarray(coverage) + 0j, grid, PlaneKind.PUPIL)
        stages = []
        for name, drawing in self.stages:
            if name in omit:
                continue
            if isinstance(drawing, Outline):
                moments = _pupil_moments(
                    drawing, drawing_grid, self.diameter_m, f"stop {name!r}"
                )
                op = CentroidStop(*moments)
            elif isinstance(drawing, AbstractPupilDrawing):
                op = SampledOptic(
                    jnp.asarray(drawing.draw(x, y, pitch)), grid, PlaneKind.PUPIL
                )
            else:
                op = drawing.stage_op(grid, frame, plan.mask_samples_per_lod)
            stages.append(Stage(name, op))
        return Drawn(entrance, OpticalPath(tuple(stages)))

    def with_coeffs(self, name, coeffs):
        """A copy with the coefficients of one free stage replaced.

        Args:
            name: Name of a stage whose drawing has ``coeffs``.
            coeffs: New coefficient vector, same shape.

        Returns:
            The new prescription.

        Raises:
            ValueError: The stage is missing or the coefficient shape differs.
        """
        index = [stage_name for stage_name, _ in self.stages].index(name)
        old = self.stages[index][1].coeffs
        new = jnp.asarray(coeffs, dtype=old.dtype)
        if new.shape != old.shape:
            raise ValueError(f"coeffs shape {new.shape} must be {old.shape}")
        return eqx.tree_at(lambda p: p.stages[index][1].coeffs, self, new)
