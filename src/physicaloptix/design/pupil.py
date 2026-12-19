"""Replay a sampled pupil and check the prerequisites for image measurements."""

import math

import jax.numpy as jnp
import numpy as np
from hwoutils.precision import require_float64

from physicaloptix.core.grid import grid_axis
from physicaloptix.design.camera import FinalPupil
from physicaloptix.design.drawings import AbstractFocalDrawing, DiscOcculter, VortexMask
from physicaloptix.design.problem import AnnulusRegion, RectangleRegion
from physicaloptix.sources import point_source
from physicaloptix.transforms import cmft_fwd

_Failure = tuple[str, dict[str, float]]


def _image_samples(field, pupil_grid, image_grid, frame):
    """Evaluate the pupil sum on an explicit square of sky positions.

    Args:
        field: Pupil amplitudes, optionally with a leading mode index.
        pupil_grid: Centered pupil grid in diameters.
        image_grid: Centered square in lambda/D.
        frame: Required wavelength and aperture convention.

    Returns:
        Complex field values with the same leading dimensions.

    Raises:
        ValueError: Incompatible grids or frame.
        hwoutils.PrecisionError: Pupil samples are below double precision.
    """
    require_float64("image samples", field)
    if image_grid.unit != "lod" or image_grid.frame != frame:
        raise ValueError("image grid must use the prescription's lambda/D frame")
    return cmft_fwd(field, grid_axis(pupil_grid), grid_axis(image_grid))


def entrance_peak(drawn, frame):
    """On-axis peak intensity of the entrance aperture alone.

    The on-axis field of a pupil is its integral, so the peak is
    ``|sum(T) dx^2|^2`` for pupil pixels of side ``dx`` in diameters.

    Args:
        drawn: The drawn prescription.
        frame: Frame defining lambda/D (unused: the pupil is in diameters).

    Returns:
        The peak intensity density as a float.
    """
    integral = jnp.sum(drawn.entrance.data) * drawn.entrance.grid.pixel_area
    return float(jnp.abs(integral) ** 2)


def region_reach_gate(
    region: RectangleRegion | AnnulusRegion, n_min: int
) -> _Failure | None:
    """Check the farthest point of a closed sky region against the pupil period.

    Args:
        region: Rectangle or annulus in lambda/D.
        n_min: Coarsest pupil samples per diameter.

    Returns:
        The region reach and limit on failure, or None through equality.
    """
    if isinstance(region, AnnulusRegion):
        center_lod = math.hypot(region.center_x_lod, region.center_y_lod)
        reach_lod = center_lod + region.outer_lod
    else:
        left_lod, right_lod, bottom_lod, top_lod = region.bounding_box_lod()
        reach_lod = math.hypot(
            max(abs(left_lod), abs(right_lod)), max(abs(bottom_lod), abs(top_lod))
        )
    if reach_lod <= n_min / 4:
        return None
    return "region_reach", {"reach_lod": reach_lod, "limit_lod": n_min / 4}


def source_reach_gate(
    source_lod: tuple[float, float], core_radius_lod: float, n_min: int
) -> _Failure | None:
    """Check the entire core disc, including its outermost point.

    Args:
        source_lod: Source position (x, y) in lambda/D.
        core_radius_lod: Core aperture radius in lambda/D.
        n_min: Coarsest pupil samples per diameter.

    Returns:
        The core reach and limit on failure, or None through equality.
    """
    reach_lod = math.hypot(*source_lod) + core_radius_lod
    if reach_lod <= n_min / 4:
        return None
    return "source_reach", {"reach_lod": reach_lod, "limit_lod": n_min / 4}


def resolution_gate(
    prescription, n_min: int, mask_samples_per_lod: float
) -> _Failure | None:
    """Require at least one pixel across each pupil and focal feature.

    Args:
        prescription: Frozen pupil and mask drawings.
        n_min: Coarsest pupil samples per diameter.
        mask_samples_per_lod: Coarsest focal mask samples per lambda/D.

    Returns:
        The first unresolved feature and sampling, or None if resolved.
    """
    scale_diam = prescription.feature_scale_diam()
    if not 1 <= scale_diam * n_min < math.inf:
        return "pupil_resolution", {"feature_scale_diam": scale_diam, "n_min": n_min}
    for index, (_, drawing) in enumerate(prescription.stages):
        if isinstance(drawing, DiscOcculter) and drawing.radius_lod != 0:
            scale_lod = drawing.feature_scale_lod()
            if not 1 <= scale_lod * mask_samples_per_lod < math.inf:
                return "mask_resolution", {
                    "stage_index": index,
                    "feature_scale_lod": scale_lod,
                    "mask_samples_per_lod": mask_samples_per_lod,
                }
    return None


def terminal_support_gate(prescription) -> _Failure | None:
    """Check for physical truncation of the last inverse focal transform.

    Args:
        prescription: Ordered optical drawings.

    Returns:
        The unbounded focal stage and last stage indices, or None.
    """
    try:
        prescription.check_terminal_support()
    except ValueError:
        last_focal = max(
            index
            for index, (_, drawing) in enumerate(prescription.stages)
            if isinstance(drawing, AbstractFocalDrawing)
        )
        return "terminal_support", {
            "last_focal_index": last_focal,
            "last_stage_index": len(prescription.stages) - 1,
        }
    return None


def unsupported_path_gate(prescription) -> _Failure | None:
    """Identify a vortex whose internal window ladder cannot be refined.

    Args:
        prescription: Optical drawings with a hard entrance outline.

    Returns:
        The first unsupported vortex index and charge, or None.
    """
    for index, (_, drawing) in enumerate(prescription.stages):
        if isinstance(drawing, VortexMask):
            return "unsupported_vortex", {
                "stage_index": index,
                "charge": drawing.charge,
            }
    return None


def normalization_gate(peak: float, entering_energy_diam2: float) -> _Failure | None:
    """Require finite positive denominators for leakage and core throughput.

    Args:
        peak: On-axis intensity of the entrance aperture alone.
        entering_energy_diam2: Incident power in square pupil diameters.

    Returns:
        Both denominators on failure, or None.
    """
    if 0 < peak < math.inf and 0 < entering_energy_diam2 < math.inf:
        return None
    return "invalid_normalization", {
        "entrance_peak": peak,
        "entering_energy_diam2": entering_energy_diam2,
    }


def final_pupil(prescription, plan, *, source_lod=(0.0, 0.0)) -> FinalPupil:
    """Propagate a tilted entrance field to the last pupil of one sampling plan.

    The drawing offset moves the optics across the pixels. Both the source
    tilt and camera kernel use the centered grid including its guard pixels.
    The hard entrance transmits unit power over the covered part of a pixel,
    so its power integral uses the coverage once.

    Args:
        prescription: Frozen optical drawings.
        plan: Sampling for this replay.
        source_lod: Source position (x, y) in lambda/D.

    Returns:
        Complex host raster, kernel coordinates, support and entrance scales.

    Raises:
        hwoutils.PrecisionError: The replay requires double precision.
        ValueError: Unsupported path, invalid sampling, field or normalization.
    """
    require_float64("final pupil")
    failure = unsupported_path_gate(prescription) or terminal_support_gate(prescription)
    if failure:
        raise ValueError(*failure)
    drawn = prescription.draw(plan)
    require_float64("final pupil", drawn.entrance.data)
    peak = entrance_peak(drawn, prescription.frame())
    coverage = np.asarray(drawn.entrance.data).real
    energy_diam2 = float(coverage.sum() * drawn.entrance.grid.pixel_area)
    failure = normalization_gate(peak, energy_diam2)
    if failure:
        raise ValueError(*failure)

    source = point_source(drawn.entrance, position_lod=source_lod)
    pupil, _ = drawn.path.propagate(source)
    field = np.asarray(pupil.data)
    axis_diam = grid_axis(pupil.grid)
    occupied = np.any(field, axis=0) | np.any(field, axis=1)
    radius_diam = float(np.max(abs(axis_diam[occupied]), initial=0.0))
    mask_shapes = tuple(
        (name, drawn.path.stage(name).transmission.shape)
        for name, drawing in prescription.stages
        if isinstance(drawing, DiscOcculter) and drawing.radius_lod > 0
    )
    return FinalPupil(
        field, axis_diam, pupil.grid.step, radius_diam, peak, energy_diam2, mask_shapes
    )
