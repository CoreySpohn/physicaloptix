"""Sky positions and linear field responses for a pupil coefficient fit."""

import math

import jax
import jax.numpy as jnp
import numpy as np
from hwoutils import PrecisionError
from hwoutils.precision import require_float64

from physicaloptix.core.grid import grid_axis
from physicaloptix.design.camera import camera_transform
from physicaloptix.design.drawings import CentroidStop
from physicaloptix.design.problem import AnnulusRegion, RectangleRegion
from physicaloptix.design.pupil import entrance_peak
from physicaloptix.elements import ModeBasis, SampledOptic
from physicaloptix.linearize import linearize


def _circle_nodes(region, radius_lod, pitch_lod):
    """Space angles uniformly, rounding boundary points into the ring.

    Args:
        region: Annulus or disc.
        radius_lod: Inner or outer radius.
        pitch_lod: Maximum arc length.

    Returns:
        Pairs of sky coordinates in lambda/D.
    """
    count = max(1, math.ceil(math.tau * radius_lod / pitch_lod))
    angles_rad = np.linspace(0.0, math.tau, count, endpoint=False)
    center_lod = np.array([region.center_x_lod, region.center_y_lod])
    directions = np.column_stack((np.cos(angles_rad), np.sin(angles_rad)))
    points = center_lod + radius_lod * directions
    outside = ~region.contains(*points.T)
    if np.any(outside):
        # Translation and the norm can round to the wrong side of a circle.
        scale_lod = max(np.max(abs(center_lod)), region.outer_lod)
        half_lod = (region.outer_lod - region.inner_lod) / 2
        step_lod = min(4 * math.ulp(scale_lod), half_lod)
        if radius_lod == region.outer_lod:
            step_lod = -step_lod
        points[outside] = center_lod + (radius_lod + step_lod) * directions[outside]
    return map(tuple, points)


def fit_nodes(region, pitch_lod):
    """Cover the closed region with a sky lattice and all its boundaries.

    Args:
        region: Rectangle or annulus in lambda/D.
        pitch_lod: Maximum edge or arc gap and Cartesian lattice spacing.

    Returns:
        Distinct (x, y) positions in lambda/D, shape (nodes, 2).

    Raises:
        ValueError: Unsupported geometry or unrepresentable boundary.
    """
    left, right, bottom, top = region.bounding_box_lod()
    x_lod = pitch_lod * np.arange(
        math.ceil(left / pitch_lod), math.floor(right / pitch_lod) + 1
    )
    y_lod = pitch_lod * np.arange(
        math.ceil(bottom / pitch_lod), math.floor(top / pitch_lod) + 1
    )
    rows, cols = np.nonzero(region.contains(x_lod, y_lod[:, None]))
    points = list(zip(x_lod[cols], y_lod[rows], strict=True))
    if isinstance(region, RectangleRegion):
        nx = math.ceil((right - left) / pitch_lod)
        ny = math.ceil((top - bottom) / pitch_lod)
        for x in np.linspace(left, right, nx + 1):
            points.extend(((x, bottom), (x, top)))
        for y in np.linspace(bottom, top, ny + 1)[1:-1]:
            points.extend(((left, y), (right, y)))
    elif isinstance(region, AnnulusRegion):
        for radius_lod in (region.inner_lod, region.outer_lod):
            points.extend(_circle_nodes(region, radius_lod, pitch_lod))
    else:
        raise ValueError("fit region must be a rectangle or annulus")
    nodes = np.asarray(list(dict.fromkeys(points)), dtype=np.float64)
    if not np.all(region.contains(*nodes.T)):
        raise ValueError("cannot represent fit nodes inside the region")
    return nodes


def mode_pupils(start, free_stage, plan, chunk_size):
    """Propagate the amplitude basis once, retaining the last pupil per mode.

    Args:
        start: Input prescription.
        free_stage: Name of the apodizer acting on the entrance.
        plan: Sampling of pupil and mask.
        chunk_size: Modes per propagation batch.

    Returns:
        Complex mode rasters, centered pupil axis, peak amplitude and
        objective weights normalized to unit free transmission.

    Raises:
        PrecisionError: A drawing or mode uses insufficient precision.
        ValueError: Invalid basis, entrance, pupil stop, response or objective.
    """
    free = start.stage(free_stage)
    core = start.draw(plan, omit=(free_stage,))
    require_float64("design solve", core.entrance.data, free.coeffs)
    peak = entrance_peak(core)
    if not 0 < peak < math.inf:
        raise ValueError("empty or nonfinite entrance aperture")
    modes = np.asarray(free.modes(*plan.pupil_axes()))
    if modes.dtype != np.float64:
        raise PrecisionError("free modes require real float64 samples")
    if not np.all(np.isfinite(modes)) or np.any(modes < 0):
        raise ValueError("free modes must be finite and nonnegative")
    if not len(modes):
        raise ValueError("empty objective weight vector")

    # Only the proxy uses geometric overlap. The response includes the
    # focal propagation and the displacement to each covered centroid.
    stops = np.asarray(core.entrance.data).real
    for stage in core.path.stages:
        if isinstance(stage.op, CentroidStop):
            transmission = np.asarray(stage.op.coverage)
        elif isinstance(stage.op, SampledOptic):
            transmission = np.asarray(stage.op.transmission)
        else:
            continue
        require_float64("pupil stop", transmission)
        if not np.isrealobj(transmission) or not np.all(
            (transmission >= 0) & np.isfinite(transmission)
        ):
            raise ValueError("pupil stops must be finite, real and nonnegative")
        if not np.any(transmission):
            raise ValueError("opaque downstream stop gives zero response")
        stops = stops * transmission
    weights = np.einsum("kij,ij->k", modes, stops)
    total = float(weights.sum())
    if not 0 < total < math.inf:
        raise ValueError("zero or nonfinite objective weight vector")

    basis = ModeBasis(
        B=jnp.asarray(modes), coeffs=jnp.zeros(len(modes)), kind="amplitude"
    )
    linear = linearize(
        core.path,
        core.entrance,
        basis,
        wavelength_nm=start.wavelength_nm,
        chunk_size=chunk_size,
        remainder=None,
    )
    require_float64("mode propagation", linear.response.G[0])
    if not _valid_response(linear.response.G[0]):
        raise ValueError("zero or nonfinite field response")
    return (
        linear.response.G[0],
        grid_axis(core.entrance.grid),
        math.sqrt(peak),
        weights / total,
    )


@jax.jit
def _valid_response(fields):
    """Check all mode pupils before transferring any samples to the host."""
    return jnp.all(jnp.isfinite(fields)) & jnp.any(fields != 0)


@jax.jit
def _paired_samples(fields, axis_diam, y_lod, x_lod):
    """Return only the requested pairs from the Cartesian transform."""
    values = camera_transform(fields, axis_diam, y_lod, x_lod)
    return jnp.diagonal(values, axis1=1, axis2=2).T


def point_sum(fields, axis_diam, nodes_lod, normalization):
    """Evaluate paired coordinates without a sampled image or interpolation.

    The transform accepts independent row and column lists. Reuse the row
    kernel along each lattice line, and take the diagonal of small batches
    for isolated positions on curved edges or at new witnesses.

    Args:
        fields: Complex final pupils with leading mode index.
        axis_diam: Centered pixel coordinates in diameters.
        nodes_lod: Paired (x, y) positions in lambda/D.
        normalization: Positive entrance peak amplitude.

    Returns:
        Normalized complex response of shape (nodes, modes).

    Raises:
        PrecisionError: Input fields are below double precision.
    """
    require_float64("fit response", fields, axis_diam)
    x_lod, y_lod = nodes_lod.T
    result = np.empty((len(nodes_lod), len(fields)), dtype=np.complex128)
    order = np.argsort(y_lod)
    lines = np.split(order, np.flatnonzero(np.diff(y_lod[order])) + 1)
    scattered = []
    width = max(map(len, lines))
    for indices in lines:
        if len(indices) < 4:
            scattered.extend(indices)
            continue
        # Repeating a coordinate keeps one transform shape for ragged rows.
        columns = np.resize(x_lod[indices], width)
        values = camera_transform(fields, axis_diam, y_lod[indices[:1]], columns)
        result[indices] = np.asarray(values)[:, 0, : len(indices)].T
    batch = min(32, len(scattered))
    for start in range(0, len(scattered), 32):
        indices = scattered[start : start + batch]
        padded = np.resize(indices, batch)
        pairs = _paired_samples(fields, axis_diam, y_lod[padded], x_lod[padded])
        result[indices] = np.asarray(pairs)[: len(indices)]
    return result / normalization


def polygon_rows(response, radius, polygon_m):
    """Project the complex field on the normals of an inscribed polygon.

    Opposite sides share an absolute-value row. The apothem is smaller
    than the circumradius by cos(pi / (2 m)), putting every vertex on the
    allowed circle regardless of the phase of an individual response.

    Args:
        response: Complex node-by-mode matrix.
        radius: Allowed normalized field magnitude at these nodes.
        polygon_m: Number of distinct normal directions modulo pi.

    Returns:
        Real rows with unit absolute bound.

    Raises:
        ValueError: The apothem underflowed or is nonfinite.
    """
    apothem = radius * math.cos(math.pi / (2 * polygon_m))
    if not 0 < apothem < math.inf:
        raise ValueError("field bound must be finite and positive")
    rows = np.empty((polygon_m, *response.shape), dtype=np.float64)
    with np.errstate(over="ignore"):
        for i, row in enumerate(rows):
            angle_rad = i * math.pi / polygon_m
            if 2 * i == polygon_m:
                row[:] = response.imag
            else:
                row[:] = (
                    math.cos(angle_rad) * response.real
                    + math.sin(angle_rad) * response.imag
                )
            row /= apothem
    return rows.reshape(-1, response.shape[1])
