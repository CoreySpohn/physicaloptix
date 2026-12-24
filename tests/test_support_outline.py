"""An asymmetric part that the tests of a placed stop share."""

from optixstuff import Outline
from optixstuff.placement import Arc, Segment

N = 48  # pupil samples per axis of the shared fixture
D = 6.0  # pupil diameter, metres
FRAME = "pupil"
PENTAGON = ((2.4, 0.0), (0.9, 2.3), (-1.8, 1.7), (-2.2, -1.1), (0.3, -2.5))
HOLE = (0.6, -0.4, 0.7)  # centre x, y and radius, metres


def demo_outline():
    """An asymmetric part: a convex pentagon with a circular hole, in metres."""
    edges = [Segment(PENTAGON[i], PENTAGON[(i + 1) % 5]) for i in range(5)]
    start = (HOLE[0] + HOLE[2], HOLE[1])
    hole = Arc(start, start, (HOLE[0], HOLE[1]), ccw=False)
    return Outline.from_loops([edges, [hole]], unit="m", frame=FRAME)
