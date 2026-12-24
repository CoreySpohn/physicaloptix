"""Tests for the pupil YAML loader and the drawing of the bundled pupil."""

import numpy as np
import pytest
from hwoutils.leaves import canonical
from hwoutils.testing import ulps
from optixstuff import SegmentedPupil
from optixstuff.grids import PixelGrid

from physicaloptix._moments import outline_moments
from physicaloptix.apertures import eac1_pupil
from physicaloptix.core import Field, PlaneKind


class TestYamlLoader:
    def test_bundled_eac1_geometry(self):
        """Fails for rounded supplied diameters; hexagon geometry at 8 float64 eps."""
        primary = eac1_pupil()
        assert isinstance(primary, SegmentedPupil)
        assert primary.n_rings == 2
        assert primary.n_segments == 19
        a = 1.65 / 2
        pitch = np.sqrt(3) * a + 0.004
        circ = 2 * np.hypot(np.sqrt(3) * pitch + a, pitch)
        insc = 2 * np.hypot(np.sqrt(3) * pitch + a / 2, np.sqrt(3) * a / 2)
        for kind, expected in (("circumscribed", circ), ("inscribed", insc)):
            got = primary.diameter(kind)
            np.testing.assert_allclose(
                got, expected, rtol=8 * float(np.finfo(np.float64).eps)
            )
        np.testing.assert_allclose(primary.segment_point_to_point_m, 1.65)
        np.testing.assert_allclose(primary.segment_gap_m, 0.004)

    def test_area_is_derived_from_geometry(self):
        primary = eac1_pupil()
        hex_area = 3.0 * np.sqrt(3.0) / 8.0 * 1.65**2
        area = primary.collecting_area_m2
        np.testing.assert_allclose(
            area, 19 * hex_area, rtol=max(1e-12, 4 * float(np.finfo(area.dtype).eps))
        )


def test_a_segment_needs_a_size():
    with pytest.raises(ValueError, match="segment size"):
        SegmentedPupil(n_rings=2, segment_point_to_point_m=0.0)


@pytest.mark.float64_only(reason="narrows a float64 pupil to float32")
def test_a_narrowed_pupil_is_drawn_from_the_same_geometry():
    """Fails if the drawing reads the segment geometry at leaf precision.

    The segment size, gap and diameters of a pupil are static float64 values that
    ``canonical`` does not touch, so the bundled pupil narrowed to float32 is drawn
    from the same outline, and only its shares are rounded.
    """
    primary, grid = eac1_pupil(), PixelGrid.pupil(64)
    narrowed = canonical(primary, precision="float32").amplitude(grid)
    want = np.asarray(primary.amplitude(grid), dtype=np.float32)
    np.testing.assert_array_equal(np.asarray(narrowed), want)


def _clip(polygon, axis, bound, keep_below):
    """Clip a convex polygon (list of (x, y)) to one side of a coordinate line."""
    clipped = []
    for previous, current in zip(polygon[-1:] + polygon[:-1], polygon, strict=True):
        inside_prev = (previous[axis] <= bound) == keep_below or previous[axis] == bound
        inside_curr = (current[axis] <= bound) == keep_below or current[axis] == bound
        if inside_prev != inside_curr:
            t = (bound - previous[axis]) / (current[axis] - previous[axis])
            clipped.append(
                tuple(a + t * (b - a) for a, b in zip(previous, current, strict=True))
            )
        if inside_curr:
            clipped.append(current)
    return clipped


def _area(polygon):
    """Shoelace area of a simple polygon."""
    if len(polygon) < 3:
        return 0.0
    x, y = np.array(polygon).T
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _exact_pupil(primary, npix):
    """Exact open fraction of every pixel.

    Each segment is the flat-top hexagon with vertices at 0, 60, ..., 300 deg
    from its centre at the circumradius (a vertex on the x axis, flat edges on
    top and bottom), in pixel units on the centred grid. Pixel squares are
    clipped against it exactly.
    """
    delta = float(primary.diameter("circumscribed")) / npix
    centre = (npix - 1) / 2
    radius = float(primary.segment_point_to_point_m) / 2 / delta
    angles = np.radians(np.arange(6) * 60.0)
    fraction = np.zeros((npix, npix))
    for cx, cy in np.asarray(primary.segment_centers_m, dtype=float) / delta:
        hexagon = [
            (cx + centre + radius * np.cos(t), cy + centre + radius * np.sin(t))
            for t in angles
        ]
        xs, ys = zip(*hexagon, strict=True)
        for i in range(max(0, int(min(ys))), min(npix, int(max(ys)) + 2)):
            for j in range(max(0, int(min(xs))), min(npix, int(max(xs)) + 2)):
                polygon = hexagon
                for axis, bound, below in (
                    (0, j - 0.5, False),
                    (0, j + 0.5, True),
                    (1, i - 0.5, False),
                    (1, i + 0.5, True),
                ):
                    polygon = _clip(polygon, axis, bound, below)
                fraction[i, j] += _area(polygon)
    return fraction


def test_the_bundled_pupil_is_its_clipped_hexagons():
    """Fails if either drawing departs from the stated segment geometry.

    A pupil is drawn by ``SegmentedPupil.amplitude``, which a fit can move, and on the
    host by ``outline_moments``. Truth: the flat-top hexagons built from their vertices,
    with each pixel square clipped against them. They sum to the hexagon area. The
    truth has the rounding of its products of two coordinates, which reach 64 squared.
    """
    primary = eac1_pupil()
    npix = 64
    grid, fraction = PixelGrid.pupil(npix), _exact_pupil(primary, npix)
    delta = float(primary.diameter("circumscribed")) / npix
    size = float(primary.segment_point_to_point_m)
    area = primary.n_segments * 3 * np.sqrt(3) / 8 * size**2
    np.testing.assert_allclose(fraction.sum(), area / delta**2, rtol=1e-12)
    drawn = primary.amplitude(grid)
    rounding = float(ulps(4, np.asarray(npix**2, drawn.dtype)))
    np.testing.assert_allclose(drawn, fraction, atol=rounding, rtol=0)
    held = outline_moments(primary.outline, grid, primary.circumscribed_diameter_m)[0]
    np.testing.assert_allclose(held, fraction, atol=4e-12, rtol=0)


class TestNormalization:
    def test_unit_energy(self):
        primary = eac1_pupil()
        pupil = np.asarray(primary.amplitude(PixelGrid.pupil(96)))
        delta = 7.2 / 96
        grid = PixelGrid.regular(pupil.shape, delta, "meter")
        field = Field(pupil, grid, PlaneKind.PUPIL)
        normalized = field.normalized(field.energy())
        energy = (np.asarray(normalized.data.real, dtype=float) ** 2).sum() * delta**2
        np.testing.assert_allclose(energy, 1.0, rtol=0, atol=ulps(4, field.energy()))
        with pytest.raises(ValueError, match="reference_energy"):
            field.normalized(0)
