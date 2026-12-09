"""A second ``AbstractStopRenderer`` for tests: a soft-edged analytic outline.

``SoftEdgeStopRenderer`` evaluates the signed distance from every sample to the placed,
offset boundary (``Outline.boundary`` with the placement and edge offset), then maps it
through a fixed-width C2 smooth step. Because the boundary itself moves with the
placement, the render is differentiable in every placement coordinate and in the edge
offset, which the translation-only raster adapter refuses. It exists so tests can
differentiate a clock and a magnification; it never enters a fit.
"""

import equinox as eqx
import jax.numpy as jnp
from hwoutils.precision import float_dtype
from optixstuff import Outline
from optixstuff.placement import Arc, Segment

from physicaloptix.elements import AbstractTransmissionRenderer
from physicaloptix.elements.stop_renderer import meters_per_unit

N = 48  # pupil samples per axis of the shared fixture
D = 6.0  # pupil diameter, metres
FRAME = "pupil"
PENTAGON = ((2.4, 0.0), (0.9, 2.3), (-1.8, 1.7), (-2.2, -1.1), (0.3, -2.5))
HOLE = (0.6, -0.4, 0.7)  # centre x, y and radius, metres
_TINY = 1e-30  # keeps the square root off its zero-distance singularity


def demo_outline():
    """An asymmetric part: a convex pentagon with a circular hole, in metres."""
    edges = [Segment(PENTAGON[i], PENTAGON[(i + 1) % 5]) for i in range(5)]
    start = (HOLE[0] + HOLE[2], HOLE[1])
    hole = Arc(start, start, (HOLE[0], HOLE[1]), ccw=False)
    return Outline.from_loops([edges, [hole]], unit="m", frame=FRAME)


def _smootherstep(t):
    t = jnp.clip(t, 0.0, 1.0)
    return t**3 * (t * (6.0 * t - 15.0) + 10.0)


class SoftEdgeStopRenderer(AbstractTransmissionRenderer):
    """Transmission ``smootherstep(d / width + 1/2)`` of the signed distance ``d``.

    Attributes:
        qualified: Every placement coordinate and the edge offset.
        width_m: Full width of the smooth edge in metres (static).
        n_arc: Polyline samples per arc edge of the boundary (static).
        pupil_diameter_m: Pupil diameter in metres for a pupil-diameter grid (static).
    """

    qualified = (
        "shift_x",
        "shift_y",
        "clock",
        "log_magnification",
        "shear_xx",
        "shear_xy",
        "edge_offset",
    )
    width_m: float = eqx.field(static=True)
    n_arc: int = eqx.field(static=True, default=96)
    pupil_diameter_m: float | None = eqx.field(static=True, default=None)

    def transmission(self, grid, outline, placement, edge_offset_m=0.0):
        """The soft-edged transmission of the placed outline on ``grid``."""
        dtype = float_dtype()
        scale = meters_per_unit(grid, self.pupil_diameter_m)
        x, y = grid.coordinates(dtype=dtype)
        points = jnp.stack([x.ravel(), y.ravel()], axis=-1) * scale
        loops = outline.boundary(placement, edge_offset_m, self.n_arc)
        best = jnp.full(points.shape[0], jnp.inf, dtype=dtype)
        parity = jnp.zeros(points.shape[0], dtype=jnp.int32)
        for loop in loops:
            p, q = loop, jnp.roll(loop, -1, axis=0)
            seg = q - p
            length2 = jnp.sum(seg**2, axis=1)
            rel = points[:, None, :] - p[None, :, :]
            along = jnp.clip(
                jnp.sum(rel * seg[None], axis=-1)
                / jnp.where(length2 > 0, length2, 1.0),
                0.0,
                1.0,
            )
            gap = rel - along[..., None] * seg[None]
            best = jnp.minimum(best, jnp.min(jnp.sum(gap**2, axis=-1), axis=1))
            py, qy = p[:, 1][None], q[:, 1][None]
            straddle = (py > points[:, 1:]) != (qy > points[:, 1:])
            safe = jnp.where(seg[:, 1] == 0.0, 1.0, seg[:, 1])[None]
            cross = p[:, 0][None] + (points[:, 1:] - py) * seg[:, 0][None] / safe
            parity = parity + jnp.sum(straddle & (points[:, :1] < cross), axis=1)
        distance = jnp.sqrt(best + _TINY)
        signed = jnp.where(parity % 2 == 1, distance, -distance)
        return _smootherstep(signed / self.width_m + 0.5).reshape(grid.shape)
