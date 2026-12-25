"""Reasons a valid measurement request has no numerical enclosure."""

import math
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


def _advice(token: str, detail: dict[str, float]) -> str | None:
    """Say what to change, for the reasons that lie in the caller's numbers.

    Args:
        token: Stable failure code.
        detail: Numeric diagnostics at the point of failure.

    Returns:
        One sentence, or None for a reason without an obvious remedy.
    """
    if token == PUPIL_RESOLUTION:
        width, samples = detail["feature_scale_diam"], detail["n_min"]
        if not 0 < width < math.inf:
            return "a part of the design states no width, so no sampling resolves it"
        enough = math.ceil(1 / width)
        enough += enough * width < 1  # 49 * (1 / 49) rounds to less than 1
        return (
            f"the narrowest part of the design is {width:.3g} of the diameter wide, "
            f"less than one of the {samples} pupil samples. Take an n_pupil of at "
            f"least {enough}, or widen the part (a gap, a strut)"
        )
    if token == MASK_RESOLUTION:
        return (
            f"the occulter is {detail['feature_scale_lod']:.3g} lambda/D wide, less "
            "than one mask sample. Raise mask_samples_per_lod"
        )
    if token in (REGION_REACH, SOURCE_REACH):
        what = "a region" if token == REGION_REACH else "the core of a source"
        return (
            f"{what} reaches {detail['reach_lod']:.3g} lambda/D, and the pupil "
            f"samples serve up to {detail['limit_lod']:.3g}, a quarter of their "
            f"number. Take an n_pupil of at least {math.ceil(4 * detail['reach_lod'])}"
        )
    if token == TERMINAL_SUPPORT:
        return (
            "behind each mask, before the next one and at the end, the light needs a "
            "hard stop: a stage that is an outline"
        )
    if token == UNSUPPORTED_VORTEX:
        return (
            "a design with a vortex cannot be solved or judged here. Use a "
            "DiscOcculter, or score drawings of it with score_at_samplings"
        )
    return None


class MeasurementError(ValueError):
    """A requirement cannot be measured on this replay.

    Attributes:
        token: Stable failure code, such as ``"pupil_resolution"``.
        detail: The numbers that decided it.
    """

    def __init__(self, token: str, detail: dict[str, float]):
        """Keep the reason independent of any human-readable error notes.

        Args:
            token: Stable failure code.
            detail: Numeric diagnostics at the point of failure.
        """
        self.token = token
        self.detail = detail
        super().__init__(token, detail)

    def __str__(self) -> str:
        """Return the code, what to change if that is known, and the numbers."""
        parts = (self.token, _advice(self.token, self.detail), str(self.detail))
        return ": ".join(part for part in parts if part)
