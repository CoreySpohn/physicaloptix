"""Tests for the pupil YAML loader and the segmented rasterizer."""

import numpy as np
import pytest
from optixstuff import SegmentedPupil

from physicaloptix.apertures import (
    eac1_pupil,
    load_pupil_yaml,
    normalize_unit_energy,
    rasterize_pupil,
    rasterize_segments,
)


class TestYamlLoader:
    def test_bundled_eac1_geometry(self):
        """Fails for rounded supplied diameters; hexagon geometry at 8 working eps."""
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
                got, expected, rtol=8 * float(np.finfo(got.dtype).eps)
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
            rtol=8 * float(np.finfo(got.dtype).eps),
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


class TestNormalization:
    def test_unit_energy(self):
        primary = eac1_pupil()
        pupil = rasterize_pupil(primary, 96, supersample=2)
        delta = 7.2 / 96
        normalized = normalize_unit_energy(pupil, delta)
        energy = (normalized**2).sum() * delta**2
        np.testing.assert_allclose(energy, 1.0, rtol=1e-12)
