"""Fit and verify coronagraph prescriptions.

Give a prescription and a problem to ``evaluate`` for measurements on one
sampling plan without a status, ``solve`` for a single fit that never awards
a pass, or ``verify`` for a status per requirement on a refinement ladder.
``score_at_samplings`` gives any other score of a design, such as an exposure
time, on several drawings of it. Use it after every optimization.
The interval calculations run on the host in float64 because the intervals
are meant to enclose the measured quantities.

Refinement supports two sampling axes, pupil and focal mask, on square
pupil rasters. Requirements are leakage caps and core throughput floors
with the floor source on the +x axis. A vortex mask cannot be judged.
``solve`` raises ``MeasurementError`` when its fit plan cannot enclose a
cap; ``evaluate`` and ``verify`` record the same token and detail instead.
"""

from physicaloptix.design._failure import MeasurementError
from physicaloptix.design.camera import (
    CameraPolicy,
    CameraRecord,
    ImageStatistic,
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
from physicaloptix.design.judgment import AxisError, Interval
from physicaloptix.design.measure import evaluate, half_far_crossing, normalized_image
from physicaloptix.design.prescription import Drawn, Prescription, SamplingPlan
from physicaloptix.design.problem import (
    AnnulusRegion,
    LeakageCap,
    Problem,
    RectangleRegion,
    ThroughputFloor,
)
from physicaloptix.design.products import FieldProducts, Perturbation, field_products
from physicaloptix.design.record import Measurement, SolveRecord, Verdict, VerifyRecord
from physicaloptix.design.samplings import score_at_samplings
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
    "FitPolicy",
    "ImageStatistic",
    "Interval",
    "Ladder",
    "LatticeApodizer",
    "LeakageCap",
    "Measurement",
    "MeasurementError",
    "Perturbation",
    "Prescription",
    "Problem",
    "RectangleRegion",
    "SamplingPlan",
    "SolveRecord",
    "StripApodizer",
    "ThroughputFloor",
    "Verdict",
    "VerifyRecord",
    "VortexMask",
    "circular_outline",
    "evaluate",
    "field_margin",
    "field_products",
    "half_far_crossing",
    "normalized_image",
    "score_at_samplings",
    "solve",
    "square_outline",
    "verify",
]
