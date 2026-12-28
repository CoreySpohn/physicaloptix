"""Stage sampling checks shared by the wavelength-dependent paths."""

import numpy as np
from hwoutils.leaves import is_concrete
from optixstuff.spectral import same_wavelength

from physicaloptix.core import AbstractChromaticOp, ChromaticTable
from physicaloptix.elements.angular_mask import AngularMask, WindowMask
from physicaloptix.elements.focal_mask import FocalPlaneMask
from physicaloptix.transforms import (
    Fraunhofer,
    Fresnel,
    FullBandFraunhofer,
    WindowedFraunhofer,
)


def _built_wavelength_nm(op):
    """The wavelength in nanometers a bound stage is built for, or ``None``.

    A transform between fixed grids is built for the wavelength that it was given, or
    else for its reference. One onto a lambda/D grid is built for the wavelength of the
    grid's frame, and a sampled focal mask for that of its transform. A grid without a
    frame gives NaN, which matches no node.
    """
    if isinstance(op, FocalPlaneMask):
        op = op.transform
    if not isinstance(op, (Fraunhofer, FullBandFraunhofer, WindowedFraunhofer)):
        return None
    for name in ("wavelength_nm", "reference_wavelength_nm"):
        if getattr(op, name, None) is not None:
            return getattr(op, name)
    frame = op.grid_out.frame or op.grid_in.frame
    return np.nan if frame is None else frame.reference_wavelength_nm


def _named(wavelength_nm):
    """Name a wavelength in a message, also one that is traced."""
    return f"{wavelength_nm:g} nm" if is_concrete(wavelength_nm) else "one wavelength"


def _check_nodes(path, nodes_nm):
    """Refuse a stage that is built for another wavelength than one of the nodes.

    A stage that is bound to each node follows the wavelength by itself. The entries of
    a ``ChromaticTable`` were built by hand, each for one node. A traced wavelength was
    checked when it was concrete.
    """
    for node_nm in nodes_nm:
        bound = path.at_wavelength(node_nm)
        for stage, at_node in zip(path.stages, bound.stages, strict=True):
            table = isinstance(stage.op, ChromaticTable)
            if isinstance(stage.op, AbstractChromaticOp) and not table:
                continue
            built_nm = _built_wavelength_nm(at_node.op)
            if (
                built_nm is None
                or not is_concrete(built_nm)
                or same_wavelength(built_nm, node_nm)
            ):
                continue
            raise ValueError(
                f"stage {stage.name!r} uses a {type(at_node.op).__name__} fixed at "
                f"{built_nm:g} nm on the path node at {node_nm:g} nm; "
                "use a ChromaticTable with one stage per wavelength, each built "
                "in the frame of its node"
            )


def _check_focal_stage(name, op, diameter_m, band):
    """Check the unbound stage before a traced table lookup stacks its leaves."""
    if isinstance(op, ChromaticTable):
        for entry in op.ops:
            _check_focal_stage(name, entry, diameter_m, band)
        return

    if isinstance(op, Fresnel):
        op.check_sampling(band.high_nm)

    built_nm = _built_wavelength_nm(op)
    if built_nm is not None:
        advice = (
            "Prescription.draw(plan).over_band() has the occulter of a design for "
            "every wavelength. In a path of your own use AngularMask to sample the "
            "profile at each wavelength, or WindowMask to keep these pixels"
            if isinstance(op, FocalPlaneMask)
            else "use a stage that accepts a traced wavelength"
        )
        raise ValueError(
            f"stage {name!r} uses a {type(op).__name__} fixed at {_named(built_nm)}, "
            f"which focal_field cannot reuse across wavelengths. {advice}"
        )

    if isinstance(op, WindowMask) and not op.resolves(band.low_nm):
        raise ValueError(
            f"stage {name!r} is drawn too coarsely, or its window is too wide, for "
            f"{band.low_nm:g} nm; draw it with more samples of the mask or the pupil"
        )

    if isinstance(op, AngularMask):
        diameter = op.transform.frame.diameter_m
    else:
        diameter = getattr(op, "pupil_diameter_m", getattr(op, "diameter_m", None))
    if diameter is not None and diameter != diameter_m:
        raise ValueError(
            f"stage {name!r} has pupil diameter {diameter} m, "
            f"but focal_field received diameter_m={diameter_m}"
        )
