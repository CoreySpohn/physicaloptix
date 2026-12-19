"""One measurement of a prescription at one sampling plan.

The rule implemented here is a labeled legacy rule kept for continuity with
earlier design studies; it is not the photometry of the performance-curve
code. Normalized intensity is image intensity over the on-axis peak of the
entrance aperture alone. Leakage statistics are the plain mean and maximum
over image pixels whose centers lie in the region. Core throughput counts
whole pixels whose centers lie within ``CORE_RADIUS_LOD`` of a point source on
the +x axis, over the energy entering the aperture. The inner working angle
is the linear crossing of half the mean throughput at far separations.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.precision import require_float64
from hwoutils.provenance import stamp_tree

from physicaloptix.design.problem import LeakageCap, ThroughputFloor
from physicaloptix.design.record import Measurement
from physicaloptix.sources import point_source

LEGACY_RULE = "legacy-whole-pixel-v1"
CORE_RADIUS_LOD = 0.7
FAR_RANGE_LOD = (14.0, 16.0)


@eqx.filter_jit
def _propagate(path, field):
    return path.propagate(field)[0].data


def image_axes(image_grid):
    """Host pixel-center coordinates of a square image grid, in lambda/D.

    Args:
        image_grid: The image grid.

    Returns:
        ``(x, y)`` of shapes (1, n) and (n, 1).
    """
    axis = np.asarray(image_grid.coordinates().x[0])
    return axis[None, :], axis[:, None]


def entrance_peak(drawn, frame):
    """On-axis peak intensity of the entrance aperture alone.

    The on-axis field of a pupil is its integral, so the peak is
    ``|sum(T) dx^2|^2`` for pupil pixels of side ``dx`` in diameters.

    Args:
        drawn: The drawn prescription.
        frame: Frame defining lambda/D (unused: the pupil is in diameters).

    Returns:
        The peak intensity density as a float.
    """
    integral = jnp.sum(drawn.entrance.data) * drawn.entrance.grid.pixel_area
    return float(jnp.abs(integral) ** 2)


def normalized_field(drawn, frame):
    """On-axis complex image field over the root of the entrance-aperture peak.

    Args:
        drawn: The drawn prescription.
        frame: Frame defining lambda/D.

    Returns:
        Complex host array of shape (n, n); its squared modulus is the
        normalized intensity.
    """
    peak = entrance_peak(drawn, frame)
    return np.asarray(_propagate(drawn.path, drawn.entrance)) / np.sqrt(peak)


def normalized_image(drawn, frame):
    """On-axis image intensity over the entrance-aperture peak.

    Args:
        drawn: The drawn prescription.
        frame: Frame defining lambda/D.

    Returns:
        ``(image, peak)``: host array of shape (n, n) and the peak used.
    """
    peak = entrance_peak(drawn, frame)
    field = np.asarray(_propagate(drawn.path, drawn.entrance))
    return np.abs(field) ** 2 / peak, peak


def core_throughput(drawn, separation_lod):
    """Whole-pixel core throughput of a point source on the +x axis.

    Args:
        drawn: The drawn prescription.
        separation_lod: Source separation in lambda/D.

    Returns:
        Energy in pixels whose centers lie within ``CORE_RADIUS_LOD`` of the
        source position, over the energy entering the aperture.
    """
    x, y = image_axes(drawn.image_grid)
    source = point_source(drawn.entrance, separation_lod=float(separation_lod))
    image = np.abs(np.asarray(_propagate(drawn.path, source))) ** 2
    core = np.hypot(x - separation_lod, y) <= CORE_RADIUS_LOD
    area = float(drawn.image_grid.pixel_area)
    return float(image[core].sum() * area / float(drawn.entrance.energy()))


def half_far_crossing(separations_lod, throughputs, far_range_lod=FAR_RANGE_LOD):
    """Smallest separation where throughput reaches half its far mean.

    Args:
        separations_lod: Increasing separations in lambda/D.
        throughputs: Core throughput at each separation.
        far_range_lod: Closed separation interval defining the far mean.

    Returns:
        ``(separation, far_mean)``; the separation is linearly interpolated
        between the bracketing samples and is NaN when the curve never
        reaches half the far mean.
    """
    seps = np.asarray(separations_lod)
    thr = np.asarray(throughputs)
    far = thr[(seps >= far_range_lod[0]) & (seps <= far_range_lod[1])].mean()
    above = np.flatnonzero(thr >= 0.5 * far)
    if above.size == 0:
        return float("nan"), float(far)
    i = above[0]
    if i == 0:
        return float(seps[0]), float(far)
    slope = (thr[i] - thr[i - 1]) / (seps[i] - seps[i - 1])
    return float(seps[i - 1] + (0.5 * far - thr[i - 1]) / slope), float(far)


def region_statistic(image, mask, statistic):
    """Mean or maximum of an image over a pixel mask.

    Args:
        image: Host image, shape (n, n).
        mask: Boolean host mask, shape (n, n).
        statistic: ``"mean"`` or ``"max"``.

    Returns:
        The statistic, or None when the mask is empty.
    """
    if not mask.any():
        return None
    values = image[mask]
    return float(values.mean() if statistic == "mean" else values.max())


def evaluate(prescription, problem, plan):
    """Measure every requirement of a problem at one sampling plan.

    Args:
        prescription: The design.
        problem: The requirements.
        plan: The sampling plan.

    Returns:
        The measurement under the legacy whole-pixel rule.

    Raises:
        hwoutils.PrecisionError: Not running in float64.
    """
    require_float64("design evaluation")
    drawn = prescription.draw(plan)
    require_float64("design evaluation", drawn.entrance.data)
    frame = prescription.frame()
    image, peak = normalized_image(drawn, frame)
    x, y = image_axes(drawn.image_grid)
    values = {}
    for requirement in problem.requirements:
        if isinstance(requirement, LeakageCap):
            mask = requirement.region.contains(x, y)
            values[requirement.name] = region_statistic(
                image, mask, requirement.statistic
            )
        elif isinstance(requirement, ThroughputFloor):
            values[requirement.name] = core_throughput(
                drawn, requirement.separation_lod
            )
        else:
            values[requirement.name] = None
    return Measurement(
        prescription_digest=prescription.digest(),
        drawn_digest=stamp_tree(tuple(jax.tree_util.tree_leaves(drawn)), label="drawn"),
        plan=plan,
        rule=LEGACY_RULE,
        values=values,
        telescope_peak=peak,
    )
