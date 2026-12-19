"""What a design must achieve: regions, requirements and the problem.

Regions are functions of sky angle in lambda/D. They live here provisionally;
a shared region type belongs with the grid library.
"""

import dataclasses

import numpy as np

# Largest allowance, as a fraction of the limit, a requirement may declare.
MAX_ALLOWANCE_FRACTION = 0.1


@dataclasses.dataclass(frozen=True)
class AnnulusRegion:
    """Sky angles with ``inner_lod <= r <= outer_lod``.

    Attributes:
        inner_lod: Inner radius in lambda/D.
        outer_lod: Outer radius in lambda/D.
    """

    inner_lod: float
    outer_lod: float

    def contains(self, x_lod, y_lod):
        """Membership of sky positions.

        Args:
            x_lod: Host x positions in lambda/D.
            y_lod: Host y positions in lambda/D.

        Returns:
            Boolean host array.
        """
        r = np.hypot(x_lod, y_lod)
        return (r >= self.inner_lod) & (r <= self.outer_lod)


@dataclasses.dataclass(frozen=True)
class BandRegion:
    """Sky angles with ``x_min_lod <= x <= x_max_lod`` and ``|y| <= half_height_lod``.

    With a half height below half an image pixel this is the cut along the x
    axis, which exists only on an image grid with an odd pixel count.

    Attributes:
        x_min_lod: Lower x bound in lambda/D.
        x_max_lod: Upper x bound in lambda/D.
        half_height_lod: Half height in lambda/D.
    """

    x_min_lod: float
    x_max_lod: float
    half_height_lod: float

    def contains(self, x_lod, y_lod):
        """Membership of sky positions.

        Args:
            x_lod: Host x positions in lambda/D.
            y_lod: Host y positions in lambda/D.

        Returns:
            Boolean host array.
        """
        return (
            (x_lod >= self.x_min_lod)
            & (x_lod <= self.x_max_lod)
            & (np.abs(y_lod) <= self.half_height_lod)
        )


def _check_allowance(limit, allowance):
    if not 0 <= allowance <= MAX_ALLOWANCE_FRACTION * abs(limit):
        raise ValueError(
            f"allowance {allowance} must lie in [0, {MAX_ALLOWANCE_FRACTION} * limit]"
        )


@dataclasses.dataclass(frozen=True)
class LeakageCap:
    """An upper limit on on-axis starlight in a region.

    The statistic is taken over image pixels whose centers lie in the region,
    of intensity normalized by the on-axis peak of the entrance aperture alone.

    Attributes:
        name: Requirement name, unique within a problem.
        statistic: ``"mean"`` or ``"max"``.
        region: Region of the sky.
        limit: Upper limit on the statistic.
        allowance: Largest numerical error under which the limit may be called
            met, in the same units; at most a tenth of the limit.
    """

    name: str
    statistic: str
    region: AnnulusRegion | BandRegion
    limit: float
    allowance: float

    def __post_init__(self):
        """Validate the statistic and allowance."""
        if self.statistic not in ("mean", "max"):
            raise ValueError(f"statistic must be 'mean' or 'max': {self.statistic!r}")
        _check_allowance(self.limit, self.allowance)


@dataclasses.dataclass(frozen=True)
class ThroughputFloor:
    """A lower limit on core throughput of a point source on the +x axis.

    Attributes:
        name: Requirement name, unique within a problem.
        separation_lod: Source separation in lambda/D.
        minimum: Lower limit on the core throughput.
        allowance: Largest numerical error under which the limit may be called
            met; at most a tenth of the minimum.
    """

    name: str
    separation_lod: float
    minimum: float
    allowance: float

    def __post_init__(self):
        """Validate the allowance."""
        _check_allowance(self.minimum, self.allowance)

    @property
    def limit(self):
        """The limit, under the name shared with caps."""
        return self.minimum


@dataclasses.dataclass(frozen=True)
class Problem:
    """Requirements on a design and the stage a solve may change.

    Attributes:
        requirements: Leakage caps and throughput floors.
        free_stage: Name of the prescription stage whose coefficients a solve
            sets, or None for a problem that is only measured.
    """

    requirements: tuple
    free_stage: str | None = None

    def __post_init__(self):
        """Reject duplicate requirement names."""
        names = [r.name for r in self.requirements]
        if len(set(names)) != len(names):
            raise ValueError(f"requirement names must be unique: {names}")
