"""Reasons a valid measurement request has no numerical enclosure."""

from typing import NamedTuple

COLLAPSED_BOX = "collapsed_box"
DEGREE_EXHAUSTED = "degree_exhausted"
INVALID_NORMALIZATION = "invalid_normalization"
INVALID_WEIGHTS = "invalid_weights"
MASK_RESOLUTION = "mask_resolution"
MISSING = "missing"
NONFINITE = "nonfinite"
NONPASSIVE_PUPIL = "nonpassive_pupil"
NO_WITNESS = "no_witness"
ORDERS_DISAGREE = "orders_disagree"
ORDER_EXHAUSTED = "order_exhausted"
PADDING_EXHAUSTED = "padding_exhausted"
PROBE_EXCEEDED = "probe_exceeded"
PUPIL_CLIPPED = "pupil_clipped"
PUPIL_RESOLUTION = "pupil_resolution"
REGION_REACH = "region_reach"
SOURCE_REACH = "source_reach"
TERMINAL_SUPPORT = "terminal_support"
UNSUPPORTED_FOCAL = "unsupported_focal"
UNSUPPORTED_VORTEX = "unsupported_vortex"


class Failure(NamedTuple):
    """A failed gate and the numbers that decided it.

    Attributes:
        token: Stable failure code.
        detail: Numeric diagnostics at the gate.
    """

    token: str
    detail: dict[str, float]


class MeasurementError(ValueError):
    """A requirement cannot be measured on this replay."""

    def __init__(self, token: str, detail: dict[str, float]):
        """Keep the reason independent of any human-readable error notes.

        Args:
            token: Stable failure code.
            detail: Numeric diagnostics at the point of failure.
        """
        self.token = token
        self.detail = detail
        super().__init__(token, detail)
