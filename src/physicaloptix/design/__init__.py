"""Fit and verify coronagraph prescriptions.

A solve fits a free pupil drawing on closed sky regions. Verification independently
replays the frozen optics in double precision. Each plan measures leakage
over closed sky regions and throughput over circular cores directly from
the last pupil. Refinement of those intervals gives a pass, fail, unresolved
or unknown decision for each requirement. Field products supply complex
samples and derivatives for field-space models.
"""

from physicaloptix.design.camera import (
    CameraPolicy,
    CameraRecord,
    FinalPupil,
    ImageInterpolant,
    ImageStatistic,
    build_interpolants,
    evaluate_interpolant,
)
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
from physicaloptix.design.integrate import core_throughput, region_mean
from physicaloptix.design.judgment import AxisError, Interval, refinement_error
from physicaloptix.design.maximum import region_maximum
from physicaloptix.design.measure import evaluate, half_far_crossing, normalized_image
from physicaloptix.design.prescription import Drawn, Prescription, SamplingPlan
from physicaloptix.design.problem import (
    AnnulusRegion,
    LeakageCap,
    MaximumChart,
    Problem,
    QuadratureRule,
    RectangleRegion,
    ThroughputFloor,
)
from physicaloptix.design.products import FieldProducts, Perturbation, field_products
from physicaloptix.design.pupil import final_pupil
from physicaloptix.design.record import Measurement, SolveRecord, Verdict, VerifyRecord
from physicaloptix.design.solve import FitPolicy, field_margin, solve
from physicaloptix.design.verify import Ladder, verify

__all__ = [
    "AbstractFocalDrawing",
    "AbstractFreeDrawing",
    "AbstractPupilDrawing",
    "AnnulusRegion",
    "AxisError",
    "CameraPolicy",
    "CameraRecord",
    "CentroidStop",
    "DiscOcculter",
    "Drawn",
    "FieldProducts",
    "FinalPupil",
    "FitPolicy",
    "ImageInterpolant",
    "ImageStatistic",
    "Interval",
    "Ladder",
    "LatticeApodizer",
    "LeakageCap",
    "MaximumChart",
    "Measurement",
    "Perturbation",
    "Prescription",
    "Problem",
    "QuadratureRule",
    "RectangleRegion",
    "SamplingPlan",
    "SolveRecord",
    "StripApodizer",
    "ThroughputFloor",
    "Verdict",
    "VerifyRecord",
    "VortexMask",
    "build_interpolants",
    "circular_outline",
    "core_throughput",
    "evaluate",
    "evaluate_interpolant",
    "field_margin",
    "field_products",
    "final_pupil",
    "half_far_crossing",
    "normalized_image",
    "refinement_error",
    "region_maximum",
    "region_mean",
    "solve",
    "square_outline",
    "verify",
]
