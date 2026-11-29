"""Tests for the pupil YAML loader and the segmented rasterizer."""

import ineedvalidation as vv
import numpy as np
import pytest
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
        """Fails for rounded supplied diameters; hexagon geometry at 8-eps floor."""
        primary = eac1_pupil()
        assert isinstance(primary, SegmentedPupil)
        assert primary.n_rings == 2
        assert primary.n_segments == 19
        a = 1.65 / 2
        pitch = np.sqrt(3) * a + 0.004
        circ = 2 * np.hypot(np.sqrt(3) * pitch + a, pitch)
        insc = 2 * np.hypot(np.sqrt(3) * pitch + a / 2, np.sqrt(3) * a / 2)
        np.testing.assert_allclose(
            primary.diameter("circumscribed"), circ, rtol=8 * np.finfo(float).eps
        )
        np.testing.assert_allclose(
            primary.diameter("inscribed"), insc, rtol=8 * np.finfo(float).eps
        )
        np.testing.assert_allclose(primary.segment_point_to_point_m, 1.65)
        np.testing.assert_allclose(primary.segment_gap_m, 0.004)

    def test_area_is_derived_from_geometry(self):
        primary = eac1_pupil()
        hex_area = 3.0 * np.sqrt(3.0) / 8.0 * 1.65**2
        np.testing.assert_allclose(
            primary.collecting_area_m2, 19 * hex_area, rtol=1e-12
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
        np.testing.assert_allclose(
            primary.diameter("inscribed"),
            np.sqrt(3) * (np.sqrt(3) / 2 + 0.01) + 0.5,
            rtol=8 * np.finfo(float).eps,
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


def _edge_band(primary, npix):
    """Pixels whose footprint may touch a segment edge, and the closest centre.

    A pixel is interior when, for every segment, the hexagon function
    ``max_k |n_k . p| - apothem`` at its centre exceeds the half-diagonal in
    magnitude: its whole footprint then lies inside one hexagon or outside
    every hexagon, so every point sample in it agrees.
    """
    delta = primary.diameter("circumscribed") / npix
    coords = (np.arange(npix) - (npix - 1) / 2) * delta
    x, y = np.meshgrid(coords, coords)
    apothem = np.sqrt(3) / 2 * primary.segment_point_to_point_m / 2
    half_diagonal = delta / np.sqrt(2)
    band = np.zeros((npix, npix), dtype=bool)
    closest = np.inf
    for cx, cy in np.asarray(primary.segment_centers_m, dtype=float):
        h = np.full((npix, npix), -np.inf)
        for theta in np.pi / 2 + np.arange(3) * np.pi / 3:
            projection = np.cos(theta) * (x - cx) + np.sin(theta) * (y - cy)
            h = np.maximum(h, np.abs(projection) - apothem)
        band |= np.abs(h) <= half_diagonal
        closest = min(closest, np.abs(h).min() / delta)
    return band, closest


@vv.seam("optixstuff.SegmentedPupil.amplitude", "physicaloptix.rasterize_pupil")
def test_relay_and_all_in_one_pupils_agree_off_the_edge_band():
    """Fails if the relay's binary pupil and the gray raster disagree in geometry.

    The relay entrance field samples ``SegmentedPupil.amplitude`` at pixel
    centres; the all-in-one builds use ``rasterize_pupil``. Truth sources:
    (1) with one subsample per pixel the gray raster is the same point test at
    the same centres, so the two are equal exactly; no pixel centre lies
    within 1e-6 pixel of an edge on this lattice (asserted), far above round
    off, so the boolean decisions cannot differ; (2) at 16 subsamples, every
    pixel off the edge band is fully open or fully dark in both, exactly;
    (3) the transmitted area against the hexagon formula: each binary edge
    pixel is wrong by at most one pixel, so the binary total is within the
    edge-pixel count, and the 16 x 16 midpoint lattice miscounts each edge
    crossing of a subpixel column by at most one subsample, so a gray edge
    pixel (at most two crossings, the two sides of a gap) is within 1/8.
    """
    primary = eac1_pupil()
    npix = 64
    binary = np.asarray(primary.amplitude(PixelGrid.pupil(npix)), dtype=float)
    band, closest = _edge_band(primary, npix)
    assert closest > 1e-6
    np.testing.assert_array_equal(rasterize_pupil(primary, npix, supersample=1), binary)
    gray = rasterize_pupil(primary, npix, supersample=16)
    interior = ~band
    np.testing.assert_array_equal(gray[interior], binary[interior])
    assert set(np.unique(binary[interior])) == {0.0, 1.0}
    n_edge = int(band.sum())
    delta = primary.diameter("circumscribed") / npix
    area = primary.n_segments * 3 * np.sqrt(3) / 8 * primary.segment_point_to_point_m**2
    area_pix = area / delta**2
    assert abs(binary.sum() - area_pix) <= n_edge
    assert abs(gray.sum() - area_pix) <= n_edge / 8
    assert 0 < n_edge < npix**2 // 4


class TestNormalization:
    def test_unit_energy(self):
        primary = eac1_pupil()
        pupil = rasterize_pupil(primary, 96, supersample=2)
        delta = 7.2 / 96
        normalized = normalize_unit_energy(pupil, delta)
        energy = (normalized**2).sum() * delta**2
        np.testing.assert_allclose(energy, 1.0, rtol=1e-12)
