"""A stop, or a mirror, that is drawn from its outline where a fit puts it.

The drawing itself is tested where it lives, in optixstuff. Here a stop has to pass its
placement and its offset on, act as an element of a path, and refuse what does not fit.
"""

import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.numerics import sum_roundoff
from hwoutils.testing import ulps
from optixstuff import Outline, Placement, Segment
from optixstuff.grids import PixelGrid
from test_support_outline import FRAME, HOLE, PENTAGON, D, N, demo_outline

from physicaloptix.core import Field, PlaneKind
from physicaloptix.elements import PlacedStop, SampledOptic
from physicaloptix.path import OpticalPath, Stage

GRID = PixelGrid.pupil(N)
PITCH = D / N
SHIFT_M = (2.3 * PITCH, -1.4 * PITCH)


def _stop(shift_m=SHIFT_M, clock=0.05, offset=0.03, outline=None):
    placement = Placement(shift_m=shift_m, clock_rad=clock, frame=FRAME)
    return PlacedStop(
        outline or demo_outline(), placement, GRID, offset, pupil_diameter_m=D
    )


def _field(seed=0):
    rng = np.random.default_rng(seed)
    data = rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))
    return Field(jnp.asarray(data), GRID, PlaneKind.PUPIL)


@vv.case("placed-stop", "code-verification", basis="exact-algebra")
def test_a_stop_has_the_light_and_the_slopes_of_its_figure():
    """Fails if a stop drops or turns over its shift, its clock or its offset.

    The light that passes is the area of the pentagon and of its hole with every edge
    moved out by d: A + L d + d**2 times the sum of tan(b / 2) for the turns b, less a
    circle of radius r - d. Its slope in the offset is the length of the edges. The
    center of the light of the pentagon alone lies where the clock and the shift take
    its centroid.
    """
    p = np.array(PENTAGON)
    way = np.roll(p, -1, axis=0) - p
    step = np.hypot(*way.T)
    before = np.roll(way, 1, axis=0)
    turn = np.arctan2(
        before[:, 0] * way[:, 1] - before[:, 1] * way[:, 0], np.sum(before * way, 1)
    )
    cross = (
        p[:, 0] * np.roll(p, -1, axis=0)[:, 1] - p[:, 1] * np.roll(p, -1, axis=0)[:, 0]
    )
    d, r = 0.03, HOLE[2]
    area = cross.sum() / 2 + step.sum() * d + np.tan(turn / 2).sum() * d**2

    def light(offset):
        return jnp.sum(_stop(offset=offset).transmission()) * PITCH**2

    tol = float(ulps(2000, jnp.asarray(area)))
    found, slope = jax.value_and_grad(light)(jnp.asarray(d))
    assert abs(float(found) - (area - np.pi * (r - d) ** 2)) < tol
    length = step.sum() + 2 * np.tan(turn / 2).sum() * d + 2 * np.pi * (r - d)
    assert abs(float(slope) - length) < tol

    edges = [
        Segment(tuple(a), tuple(b)) for a, b in zip(p, np.roll(p, -1, 0), strict=True)
    ]
    alone = Outline.from_loops([edges], unit="m", frame=FRAME)
    center = ((p + np.roll(p, -1, axis=0)) * cross[:, None]).sum(0) / 3 / cross.sum()
    cos, sin = np.cos(0.05), np.sin(0.05)
    want = np.array([[cos, -sin], [sin, cos]]) @ center + SHIFT_M
    t = np.asarray(_stop(offset=0.0, outline=alone).transmission(), dtype=float)
    x, y = (np.asarray(axis) * D for axis in GRID.coordinates())
    # A sample counts at its middle, which moves the center by far less than a sample.
    seen = np.array([(t * x).sum(), (t * y).sum()]) / t.sum()
    np.testing.assert_allclose(seen, want, atol=2e-3 * PITCH)


@vv.case("placed-stop", "code-verification", basis="spike")
@pytest.mark.parametrize("n", [48, 96])
@pytest.mark.float64_only(reason="digits beyond those of 32 bits")
def test_the_image_of_a_stop_is_the_transform_of_its_figure(n):
    """Fails if the mean over a sample is taken for its value, or corrected twice.

    The transform of the pentagon follows from its edges alone. At 6 lambda/D in eight
    directions the samples were off by 9e-5 of the open area at 48 samples and by 1.3e-5
    at 96, and the bare shares by 7e-4 and 2e-4.
    """
    p = np.array(PENTAGON)
    edges = [
        Segment(*ends)
        for ends in zip(PENTAGON, PENTAGON[1:] + PENTAGON[:1], strict=True)
    ]
    outline = Outline.from_loops([edges], unit="m", frame=FRAME)
    grid = PixelGrid.pupil(n)
    stop = PlacedStop(outline, Placement(frame=FRAME), grid, pupil_diameter_m=D)
    angle = 2 * np.pi * np.arange(8) / 8 + 0.2
    k = 6 / D * np.stack((np.cos(angle), np.sin(angle)), axis=1)
    way = np.roll(p, -1, axis=0) - p
    a, b = p @ k.T, way @ k.T
    side = np.outer(way[:, 0], k[:, 1]) - np.outer(way[:, 1], k[:, 0])
    want = np.sum(side * np.exp(-2j * np.pi * (a + b / 2)) * np.sinc(b), axis=0)
    want = want / (2j * np.pi * np.sum(k * k, axis=1))
    x = np.asarray(grid.regular_axes().x) * D
    waves = [np.exp(-2j * np.pi * np.outer(k[:, i], x)) for i in (0, 1)]

    def miss(samples):
        seen = np.einsum("ki,ij,kj->k", waves[1], np.asarray(samples), waves[0])
        return np.abs(seen * (D / n) ** 2 - want).max() / samples.sum() / (D / n) ** 2

    right, bare = (
        miss(stop.transmission()),
        miss(outline.shares(grid, pupil_diameter_m=D)),
    )
    assert right < 2e-4 * (48 / n) ** 2.5
    assert bare > 5 * right


@vv.case("placed-stop", "code-verification", basis="exact-algebra")
def test_a_stop_in_a_path_multiplies_the_field(record_property):
    """Fails if a stage differs from its drawing, or is not its own adjoint.

    ``<A x, y>`` and ``<x, A^T y>`` agree to the rounding of the two sums. The adjoint
    of a stop one sample away misses by more than ten times that.
    """
    stop, x, y = _stop(), _field(0), _field(1)
    out = OpticalPath((Stage("stop", stop),)).propagate(x)[0]
    prepared = stop.prepare()
    assert isinstance(prepared, SampledOptic)
    np.testing.assert_array_equal(out.data, x.data * prepared.transmission)
    np.testing.assert_array_equal(stop.lit().data, prepared.transmission + 0j)

    def pair(u, v):
        return GRID.pixel_area * jnp.sum(jnp.conj(u.data) * v.data)

    lhs = pair(y, stop(x))
    l1 = GRID.pixel_area * jnp.sum(jnp.abs(y.data) * jnp.abs(out.data))
    tol = float(ulps(4, l1) + sum_roundoff(l1, N * N))
    record_property("defect", float(jnp.abs(lhs - pair(stop.adjoint(y), x))))
    assert float(jnp.abs(lhs - pair(stop.adjoint(y), x))) <= tol
    beside = _stop((SHIFT_M[0] + PITCH, SHIFT_M[1]))
    assert float(jnp.abs(lhs - pair(beside.adjoint(y), x))) > 10 * tol


def test_a_stop_refuses_what_does_not_fit_its_outline():
    """Fails if a placement in another frame, a plane, a unit or a name is accepted."""
    outline, here = demo_outline(), Placement(frame=FRAME)
    with pytest.raises(ValueError, match="frame"):
        PlacedStop(outline, Placement(frame="elsewhere"), GRID)
    with pytest.raises(ValueError, match="pupil plane"):
        PlacedStop(outline, here, GRID, plane=PlaneKind.FOCAL)
    with pytest.raises(ValueError, match="'gap'"):
        PlacedStop(outline, here, GRID, {"gap": 1e-3})
    corners = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]
    ends = zip(corners, corners[1:] + corners[:1], strict=True)
    in_mas = Outline.from_loops([[Segment(*e) for e in ends]], unit="mas", frame=FRAME)
    with pytest.raises(ValueError, match="'mas'"):
        PlacedStop(in_mas, here, GRID)
