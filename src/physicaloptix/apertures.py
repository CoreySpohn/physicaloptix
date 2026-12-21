"""Bundled segmented pupil geometry for EAC-1."""

from pathlib import Path

import yaml
from optixstuff import SegmentedPupil

_EAC1_YAML = Path(__file__).parent / "data" / "eac1_pupil.yaml"


def eac1_pupil():
    """Load the EAC-1 aperture geometry.

    Returns:
        A segmented pupil with the package's design dimensions in meters.
    """
    with open(_EAC1_YAML, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    segmentation = config["segmentation"]
    if segmentation.get("type") != "hexagonal":
        raise ValueError(
            "only hexagonal segmentation is supported, got "
            f"{segmentation.get('type')!r}"
        )
    n_rings = int(segmentation["n_rings"])
    return SegmentedPupil(
        n_rings=n_rings,
        segment_gap_m=float(segmentation["gap_m"]),
        segment_point_to_point_m=float(segmentation["segment_point_to_point_m"]),
    )
