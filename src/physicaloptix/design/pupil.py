"""Replay a sampled pupil and check the prerequisites for image measurements."""

import math

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.precision import require_float64

from physicaloptix.core.grid import grid_axis
from physicaloptix.design._failure import (
    INVALID_NORMALIZATION,
    MASK_RESOLUTION,
    NONFINITE,
    NONPASSIVE_PUPIL,
    PUPIL_RESOLUTION,
    REGION_REACH,
    SOURCE_REACH,
    UNSUPPORTED_FOCAL,
    UNSUPPORTED_VORTEX,
    Failure,
    MeasurementError,
)
from physicaloptix.design.camera import FinalPupil
from physicaloptix.design.drawings import AbstractFocalDrawing, DiscOcculter, VortexMask
from physicaloptix.design.problem import AnnulusRegion, RectangleRegion
from physicaloptix.elements import SampledOptic
from physicaloptix.sources import point_source
from physicaloptix.transforms import cmft_fwd

# A pixel mean is a difference of antiderivatives divided by the pixel
# width, so its rounding grows with the samples across the raster. Allow
# this many roundings at unit amplitude plus one per sample.
_PASSIVE_ULPS = 64


def image_samples(field, pupil_grid, image_grid, frame):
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


def entrance_peak(drawn):
    """On-axis peak intensity of the entrance aperture alone.

    The on-axis field of a pupil is its integral, so the peak is
    ``|sum(T) dx^2|^2`` for pupil pixels of side ``dx`` in diameters.

    Args:
        drawn: The drawn prescription.

    Returns:
        The peak intensity density as a float.
    """
    integral = jnp.sum(drawn.entrance.data) * drawn.entrance.grid.pixel_area
    return float(jnp.abs(integral) ** 2)


def region_reach_gate(
    region: RectangleRegion | AnnulusRegion, n_min: int
) -> Failure | None:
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
    return Failure(REGION_REACH, {"reach_lod": reach_lod, "limit_lod": n_min / 4})


def source_reach_gate(
    source_lod: tuple[float, float], core_radius_lod: float, n_min: int
) -> Failure | None:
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
    return Failure(SOURCE_REACH, {"reach_lod": reach_lod, "limit_lod": n_min / 4})


def resolution_gate(
    prescription, n_min: int, mask_samples_per_lod: float
) -> Failure | None:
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
        return Failure(
            PUPIL_RESOLUTION, {"feature_scale_diam": scale_diam, "n_min": n_min}
        )
    for index, (_, drawing) in enumerate(prescription.stages):
        if type(drawing) is DiscOcculter and drawing.radius_lod != 0:
            scale_lod = drawing.feature_scale_lod()
            if not 1 <= scale_lod * mask_samples_per_lod < math.inf:
                return Failure(
                    MASK_RESOLUTION,
                    {
                        "stage_index": index,
                        "feature_scale_lod": scale_lod,
                        "mask_samples_per_lod": mask_samples_per_lod,
                    },
                )
    return None


def terminal_support_gate(prescription) -> Failure | None:
    """Check for physical truncation of the last inverse focal transform.

    Args:
        prescription: Ordered optical drawings.

    Returns:
        The unbounded focal stage and last stage indices, or None.
    """
    try:
        prescription.check_terminal_support()
    except MeasurementError as exc:
        return Failure(exc.token, exc.detail)
    return None


def unsupported_path_gate(prescription) -> Failure | None:
    """Identify focal drawings without a supported refinement rule.

    Args:
        prescription: Optical drawings with a hard entrance outline.

    Returns:
        The first unsupported stage index and any vortex charge, or None.
    """
    for index, (_, drawing) in enumerate(prescription.stages):
        if type(drawing) is VortexMask:
            return Failure(
                UNSUPPORTED_VORTEX,
                {
                    "stage_index": index,
                    "charge": drawing.charge,
                },
            )
        if (
            isinstance(drawing, AbstractFocalDrawing)
            and type(drawing) is not DiscOcculter
        ):
            return Failure(UNSUPPORTED_FOCAL, {"stage_index": index})
    return None


def passivity_gate(drawn) -> Failure | None:
    """Check the modulus of each drawn pupil transmission before propagation.

    Args:
        drawn: Sampled optical path with its pupil transmissions.

    Returns:
        Index and peak modulus of the first invalid drawing, or None.

    Raises:
        hwoutils.PrecisionError: A transmission uses insufficient precision.
    """
    for index, stage in enumerate(drawn.path.stages):
        if isinstance(stage.op, SampledOptic):
            transmission = stage.op.transmission
            require_float64("pupil transmission", transmission)
            modulus = float(np.max(np.abs(np.asarray(transmission))))
            if not math.isfinite(modulus):
                return Failure(NONFINITE, {"stage_index": index})
            roundings = _PASSIVE_ULPS + max(transmission.shape)
            if modulus > 1.0 + roundings * np.finfo(np.float64).eps:
                return Failure(
                    NONPASSIVE_PUPIL, {"stage_index": index, "modulus": modulus}
                )
    return None


def normalization_gate(peak: float, entering_energy_diam2: float) -> Failure | None:
    """Require finite positive denominators for leakage and core throughput.

    Args:
        peak: On-axis intensity of the entrance aperture alone.
        entering_energy_diam2: Incident power in square pupil diameters.

    Returns:
        Both denominators on failure, or None.
    """
    if 0 < peak < math.inf and 0 < entering_energy_diam2 < math.inf:
        return None
    return Failure(
        INVALID_NORMALIZATION,
        {
            "entrance_peak": peak,
            "entering_energy_diam2": entering_energy_diam2,
        },
    )


@eqx.filter_jit
def _propagate(drawn, source_lod):
    """Compile the existing source and path together for each raster geometry.

    Args:
        drawn: Sampled optics.
        source_lod: Array of two source coordinates in lambda/D.

    Returns:
        Field in the last pupil.
    """
    source = point_source(drawn.entrance, position_lod=source_lod)
    return drawn.path.propagate(source)[0]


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
        ValueError: Malformed sampling or optics.
        MeasurementError: Unsupported path, active pupil or invalid normalization.
    """
    return replay_pupil(prepare_pupil(prescription, plan), source_lod=source_lod)


def prepare_pupil(prescription, plan):
    """Draw and validate the source-independent optics for one plan.

    Args:
        prescription: Frozen optical drawings.
        plan: Pupil and mask sampling.

    Returns:
        Drawn optics, entrance peak, entering energy and realized mask shapes.

    Raises:
        MeasurementError: Unsupported path, active pupil or invalid normalization.
    """
    require_float64("final pupil")
    failure = unsupported_path_gate(prescription) or terminal_support_gate(prescription)
    if failure:
        raise MeasurementError(*failure)
    drawn = prescription.draw(plan)
    require_float64("final pupil", drawn.entrance.data)
    peak = entrance_peak(drawn)
    coverage = np.asarray(drawn.entrance.data).real
    energy_diam2 = float(coverage.sum() * drawn.entrance.grid.pixel_area)
    failure = normalization_gate(peak, energy_diam2) or passivity_gate(drawn)
    if failure:
        raise MeasurementError(*failure)

    mask_shapes = tuple(
        (name, drawn.path.stage(name).transmission.shape)
        for name, drawing in prescription.stages
        if type(drawing) is DiscOcculter and drawing.radius_lod > 0
    )
    return drawn, peak, energy_diam2, mask_shapes


def replay_pupil(prepared, *, source_lod) -> FinalPupil:
    """Propagate one source and measure the support of its final field.

    Args:
        prepared: Sampled optics and entrance scales from prepare_pupil.
        source_lod: Source position (x, y) in lambda/D.

    Returns:
        Final pupil with its source-dependent support radius.
    """
    drawn, peak, energy_diam2, mask_shapes = prepared
    pupil = _propagate(drawn, np.asarray(source_lod, dtype=np.float64))
    field = np.asarray(pupil.data)
    axis_diam = grid_axis(pupil.grid)
    occupied = np.any(field, axis=0) | np.any(field, axis=1)
    radius_diam = float(np.max(abs(axis_diam[occupied]), initial=0.0))
    return FinalPupil(
        field, axis_diam, pupil.grid.step, radius_diam, peak, energy_diam2, mask_shapes
    )
