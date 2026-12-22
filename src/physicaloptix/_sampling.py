"""Stage sampling checks shared by the wavelength-dependent paths."""

import numpy as np

from physicaloptix.core import ChromaticTable
from physicaloptix.elements.angular_mask import AngularMask, WindowMask
from physicaloptix.elements.focal_mask import FocalPlaneMask
from physicaloptix.elements.stop_renderer import PlacedStop
from physicaloptix.transforms import (
    Fraunhofer,
    Fresnel,
    FullBandFraunhofer,
    WindowedFraunhofer,
)


def _built_wavelength_nm(op):
    """The wavelength in nanometers a bound stage is built for, or ``None``.

    A transform onto a lambda/D grid is built for the wavelength of the grid's frame,
    and a sampled focal mask for that of its transform. A grid without a frame gives
    NaN, which matches no node.
    """
    if isinstance(op, FocalPlaneMask):
        op = op.transform
    if isinstance(op, Fresnel):
        return op.wavelength_nm
    if not isinstance(op, (Fraunhofer, FullBandFraunhofer, WindowedFraunhofer)):
        return None
    if getattr(op, "reference_wavelength_nm", None) is not None:
        return op.reference_wavelength_nm
    frame = op.grid_out.frame or op.grid_in.frame
    return np.nan if frame is None else frame.reference_wavelength_nm


def _check_focal_stage(name, op, diameter_m, band):
    """Check the unbound stage before a traced table lookup stacks its leaves."""
    if isinstance(op, ChromaticTable):
        for entry in op.ops:
            _check_focal_stage(name, entry, diameter_m, band)
        return

    built_nm = _built_wavelength_nm(op)
    if built_nm is not None:
        advice = (
            "use AngularMask to sample the profile at each wavelength, or WindowMask "
            "to keep these pixels"
            if isinstance(op, FocalPlaneMask)
            else "use a stage that accepts a traced wavelength"
        )
        raise ValueError(
            f"stage {name!r} uses a {type(op).__name__} fixed at {built_nm:g} nm, "
            f"which focal_field cannot reuse across wavelengths. {advice}"
        )

    if isinstance(op, WindowMask) and not op.resolves(band.low_nm):
        raise ValueError(
            f"stage {name!r} is drawn too coarsely, or its window is too wide, for "
            f"{band.low_nm:g} nm; draw it with more samples of the mask or the pupil"
        )

    if isinstance(op, AngularMask):
        diameter = op.transform.frame.diameter_m
    elif isinstance(op, PlacedStop):
        diameter = op.renderer.pupil_diameter_m
    else:
        diameter = getattr(op, "pupil_diameter_m", getattr(op, "diameter_m", None))
    if diameter is not None and diameter != diameter_m:
        raise ValueError(
            f"stage {name!r} has pupil diameter {diameter} m, "
            f"but focal_field received diameter_m={diameter_m}"
        )
