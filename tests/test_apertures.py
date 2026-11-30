"""Tests for the pupil YAML loader and the segmented rasterizer."""

import numpy as np
import pytest
from hwoutils.leaves import canonical
from optixstuff import SegmentedPupil
from optixstuff.grids import PixelGrid

from physicaloptix.apertures import (
    eac1_pupil,
    load_pupil_yaml,
    normalize_unit_energy,
    rasterize_pupil,
    rasterize_segments,
)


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

    def test_loader_reads_an_explicit_path(self, tmp_path):
        text = (
            "name: tiny\n"
            "segmentation:\n"
            "  type: hexagonal\n"
            "  n_rings: 1\n"
            "  segment_point_to_point_m: 1.0\n"
            "  gap_m: 0.01\n"
        )
        path = tmp_path / "tiny.yaml"
        path.write_text(text)
        primary = load_pupil_yaml(path)
        assert primary.n_segments == 7
        got = primary.diameter("inscribed")
        np.testing.assert_allclose(
            got,
            np.sqrt(3) * (np.sqrt(3) / 2 + 0.01) + 0.5,
            rtol=8 * float(np.finfo(np.float64).eps),
        )

    def test_loader_rejects_unknown_segmentation(self, tmp_path):
        path = tmp_path / "bad.yaml"
        path.write_text(
            "segmentation:\n"
            "  type: keystone\n"
            "  n_rings: 1\n"
            "  segment_point_to_point_m: 1.0\n"
            "  gap_m: 0.01\n"
        )
        with pytest.raises(ValueError, match="hexagonal"):
            load_pupil_yaml(path)


@pytest.fixture(scope="module")
def raster():
    primary = eac1_pupil()
    return primary, rasterize_pupil(primary, 192, supersample=4)


class TestRasterizer:
    def test_values_are_gray_levels(self, raster):
        _, pupil = raster
        assert pupil.shape == (192, 192)
        assert pupil.min() >= 0.0
        assert pupil.max() <= 1.0
        assert pupil.max() == 1.0  # interior pixels are fully open

    def test_coverage_matches_collecting_area(self, raster):
        primary, pupil = raster
        cell = (primary.diameter("circumscribed") / 192) ** 2
        np.testing.assert_allclose(
            pupil.sum() * cell, float(primary.collecting_area_m2), rtol=2e-3
        )

    def test_layout_symmetries(self, raster):
        _, pupil = raster
        np.testing.assert_array_equal(pupil, np.flipud(pupil))
        np.testing.assert_array_equal(pupil, np.fliplr(pupil))

    def test_gaps_are_open(self, raster):
        """The mid-gap between the center and a ring-1 segment is dark."""
        primary, pupil = raster
        pitch = float(primary.segment_pitch_m)
        delta = primary.diameter("circumscribed") / 192
        coords = (np.arange(192) - 96 + 0.5) * delta
        # Mid-gap point along the +x lattice direction (flat-top: 30 deg).
        gx = pitch / 2.0 * np.sqrt(3.0) / 2.0
        gy = pitch / 2.0 * 0.5
        ix = int(np.argmin(np.abs(coords - gx)))
        iy = int(np.argmin(np.abs(coords - gy)))
        assert pupil[iy, ix] < 1.0

    def test_requires_exact_segment_size(self):
        with pytest.raises(ValueError, match="segment size"):
            SegmentedPupil(n_rings=2, segment_point_to_point_m=0.0)


class TestSegmentRasterizer:
    def test_stack_sums_to_the_full_pupil(self):
        primary = eac1_pupil()
        npix = 96
        stack = rasterize_segments(primary, npix, supersample=4)
        full = rasterize_pupil(primary, npix, supersample=4)
        assert stack.shape == (primary.n_segments, npix, npix)
        np.testing.assert_allclose(stack.sum(axis=0), full, rtol=1e-12)

    def test_no_pixel_is_over_illuminated(self):
        """The masks partition the pupil at the subpixel level (the hexagons
        are gap-separated), so summed coverage never exceeds a full pixel."""
        primary = eac1_pupil()
        stack = rasterize_segments(primary, 96, supersample=4)
        assert stack.sum(axis=0).max() <= 1.0 + 1e-12

    def test_centre_segment_is_localized(self):
        """A segment mask is confined to its own hexagon, so a segment-local
        mode built on it cannot leak into the rest of the pupil."""
        primary = eac1_pupil()
        npix = 96
        stack = rasterize_segments(primary, npix, supersample=4)
        delta = primary.diameter("circumscribed") / npix
        coords = (np.arange(npix) - npix / 2 + 0.5) * delta
        xx, yy = np.meshgrid(coords, coords)
        radius = np.sqrt(xx**2 + yy**2)
        bound = primary.segment_point_to_point_m / 2 + delta
        assert np.all(stack[0][radius > bound] == 0.0)

    def test_each_segment_is_a_gray_mask(self):
        primary = eac1_pupil()
        stack = rasterize_segments(primary, 96, supersample=4)
        assert stack.min() >= 0.0
        assert stack.max() <= 1.0
        # Every segment covers some pixels.
        assert np.all(stack.sum(axis=(1, 2)) > 0.0)

    def test_requires_exact_segment_size(self):
        with pytest.raises(ValueError, match="segment size"):
            SegmentedPupil(n_rings=2, segment_point_to_point_m=0.0)

    @pytest.mark.float64_only(reason="narrows a float64 pupil to float32")
    def test_narrowing_the_pupil_leaves_the_segment_masks_unchanged(self):
        """Fails if the rasterizer reads the segment geometry at leaf precision.

        Truth: the segment size, gap and diameters of a pupil are static
        float64 values that ``canonical`` does not touch, so the masks of the
        bundled pupil narrowed to float32 equal those of the float64 pupil.
        Basis: exact, bitwise, and mutation for the sampling. A geometry read
        from float32 leaves rounds the size, gap and diameter by 4e-9 to 5e-8
        relative; at 176 pixels with 4 by 4 subsamples that flips the coverage
        of 4 pixels, while a coarser sampling (96 pixels, 4 by 4) happens to
        see no flip, so this sampling is the one that discriminates.
        """
        primary = eac1_pupil()
        narrowed = canonical(primary, precision="float32")
        np.testing.assert_array_equal(
            rasterize_segments(narrowed, 176, supersample=4),
            rasterize_segments(primary, 176, supersample=4),
        )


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


def _crosses(edge, j, i):
    """Whether a segment passes through the open square of pixel (row i, column j)."""
    (x0, y0), (x1, y1) = edge
    t0, t1 = 0.0, 1.0
    for p, q in (
        (x0 - x1, x0 - (j - 0.5)),
        (x1 - x0, (j + 0.5) - x0),
        (y0 - y1, y0 - (i - 0.5)),
        (y1 - y0, (i + 0.5) - y0),
    ):
        if p == 0:
            if q <= 0:
                return False
        elif p < 0:
            t0 = max(t0, q / p)
        else:
            t1 = min(t1, q / p)
    return t1 - t0 > 1e-12


def _exact_pupil(primary, npix):
    """Exact open fraction, edge crossings and centre test of every pixel.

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
    crossings = np.zeros((npix, npix), dtype=int)
    inside = np.zeros((npix, npix), dtype=bool)
    margin = np.inf
    rows, columns = np.indices((npix, npix))
    for cx, cy in np.asarray(primary.segment_centers_m, dtype=float) / delta:
        hexagon = [
            (cx + centre + radius * np.cos(t), cy + centre + radius * np.sin(t))
            for t in angles
        ]
        edges = list(zip(hexagon[-1:] + hexagon[:-1], hexagon, strict=True))
        # Centre test from the vertices: left of every counterclockwise edge.
        side = np.full((npix, npix), np.inf)
        for (x0, y0), (x1, y1) in edges:
            length = np.hypot(x1 - x0, y1 - y0)
            cross = ((x1 - x0) * (rows - y0) - (y1 - y0) * (columns - x0)) / length
            side = np.minimum(side, cross)
        inside |= side >= 0
        margin = min(margin, np.abs(side).min())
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
                crossings[i, j] += sum(_crosses(edge, j, i) for edge in edges)
    return fraction, crossings, inside, margin


def test_relay_and_all_in_one_pupils_match_the_exact_hexagons():
    """Fails if either pupil sampling departs from the stated segment geometry.

    The relay entrance field samples ``SegmentedPupil.amplitude`` at pixel
    centres; the all-in-one builds use ``rasterize_pupil``. Truth: the flat-top
    hexagons built from their vertices (independently of either rasterizer's
    half-plane normals) from the stored segment values read in float64, as
    both samplers read them, with each pixel square clipped exactly against
    them.
    (1) The binary pupil is the centre-in-hexagon test, exactly; no centre lies
    within 1e-6 pixel of an edge (asserted), far above round-off. (2) One
    subsample per pixel of the gray raster is that same test, exactly. (3) At
    16 subsamples, a pixel no edge crosses is exactly open or dark, and a
    crossed pixel is within 1/32 of its exact open fraction per crossing edge:
    the midpoint count of each of the 16 subsample columns rounds by at most
    half a sample per boundary crossing, exact in the column for a straight
    edge (a spike found at most 0.73 of the bound, at junctions and vertices).
    The clipped fractions sum to the hexagon-area formula to round-off.
    """
    primary = eac1_pupil()
    npix = 64
    fraction, crossings, inside, margin = _exact_pupil(primary, npix)
    delta = float(primary.diameter("circumscribed")) / npix
    size = float(primary.segment_point_to_point_m)
    area = primary.n_segments * 3 * np.sqrt(3) / 8 * size**2
    np.testing.assert_allclose(fraction.sum(), area / delta**2, rtol=1e-12)
    assert margin > 1e-6
    binary = np.asarray(primary.amplitude(PixelGrid.pupil(npix)), dtype=float)
    np.testing.assert_array_equal(binary, inside.astype(float))
    np.testing.assert_array_equal(rasterize_pupil(primary, npix, supersample=1), binary)
    gray = rasterize_pupil(primary, npix, supersample=16)
    crossed = crossings > 0
    np.testing.assert_array_equal(gray[~crossed], fraction[~crossed])
    assert set(np.unique(fraction[~crossed])) == {0.0, 1.0}
    error = np.abs(gray - fraction)[crossed]
    assert np.all(error <= crossings[crossed] / 32)
    assert 0 < crossed.sum() < npix**2 // 4


class TestNormalization:
    def test_unit_energy(self):
        primary = eac1_pupil()
        pupil = rasterize_pupil(primary, 96, supersample=2)
        delta = 7.2 / 96
        normalized = normalize_unit_energy(pupil, delta)
        energy = (normalized**2).sum() * delta**2
        np.testing.assert_allclose(energy, 1.0, rtol=1e-12)
