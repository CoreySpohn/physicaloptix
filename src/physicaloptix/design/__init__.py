"""Coronagraph design: frozen prescriptions, one solve, independent verification.

A ``Prescription`` is an entrance aperture and the optics behind it, stored
as geometry and coefficients and drawn at any sampling. ``evaluate`` measures
it at one sampling plan under a stated rule, ``solve`` sets the coefficients
of one free pupil stage by a linear program, and ``verify`` replays the
frozen design on a sampling ladder and returns pass, fail, unresolved or
unknown for each requirement with the evidence behind it. ``field_products``
returns the complex image field and its derivatives for field-space models.

The design functions need float64 and refuse to run without it.
"""

from physicaloptix.design.drawings import (
    AbstractFocalDrawing,
    AbstractFreeDrawing,
    AbstractPupilDrawing,
    CentroidStop,
    DiscOcculter,
    LatticeApodizer,
    StripApodizer,
    VortexMask,
    circular_outline,
    square_outline,
)
from physicaloptix.design.measure import (
    CORE_RADIUS_LOD,
    LEGACY_RULE,
    core_throughput,
    evaluate,
    half_far_crossing,
    normalized_image,
)
from physicaloptix.design.prescription import Drawn, Prescription, SamplingPlan
from physicaloptix.design.problem import (
    AnnulusRegion,
    BandRegion,
    LeakageCap,
    Problem,
    ThroughputFloor,
)
from physicaloptix.design.products import FieldProducts, Perturbation, field_products
from physicaloptix.design.record import (
    Bracket,
    Measurement,
    RequirementVerdict,
    SolveRecord,
    VerifyRecord,
)
from physicaloptix.design.solve import solve
from physicaloptix.design.verify import Ladder, verify

__all__ = [
    "CORE_RADIUS_LOD",
    "LEGACY_RULE",
    "AbstractFocalDrawing",
    "AbstractFreeDrawing",
    "AbstractPupilDrawing",
    "AnnulusRegion",
    "BandRegion",
    "Bracket",
    "CentroidStop",
    "DiscOcculter",
    "Drawn",
    "FieldProducts",
    "Ladder",
    "LatticeApodizer",
    "LeakageCap",
    "Measurement",
    "Perturbation",
    "Prescription",
    "Problem",
    "RequirementVerdict",
    "SamplingPlan",
    "SolveRecord",
    "StripApodizer",
    "ThroughputFloor",
    "VerifyRecord",
    "VortexMask",
    "circular_outline",
    "core_throughput",
    "evaluate",
    "field_products",
    "half_far_crossing",
    "normalized_image",
    "solve",
    "square_outline",
    "verify",
]
