"""plot_zernike_pyramid: layout, support and labels."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

# The base install is deliberately eyepiece-free, so this module is only
# collectible when the viz extra is present.
pytest.importorskip("eyepiece")


def test_zernike_pyramid_places_modes_by_radial_and_azimuthal_order():
    from optixstuff.grids import PixelGrid

    from physicaloptix.elements.modes import zernike_basis
    from physicaloptix.viz import plot_zernike_pyramid

    basis = zernike_basis(PixelGrid.pupil(32), 10)
    result = plot_zernike_pyramid(basis, labels="nm")
    images = result.artists["image"]
    assert result.axes.shape == (4, 7)
    # defocus (j=4) is (2, 0): row 2, the center column
    assert "j=4" in result.axes[2, 3].get_title()
    assert images[2][3] is not None
    # tip (j=2, m=+1) and tilt (j=3, m=-1) mirror about the center
    assert "j=2" in result.axes[1, 4].get_title()
    assert "j=3" in result.axes[1, 2].get_title()
    # the gaps between members of one order stay empty
    assert images[0][0] is None and images[1][3] is None
    norms = {id(im.norm) for row in images for im in row if im is not None}
    assert len(norms) == 1
    vmin, vmax = next(im for im in images[3] if im is not None).get_clim()
    assert vmin == pytest.approx(-vmax)
    plt.close(result.fig)


def test_zernike_pyramid_is_blank_where_the_pupil_is_dark():
    """Fails if the far part of a mode is drawn or sets the scale of the colors."""
    from optixstuff.grids import PixelGrid

    from physicaloptix.elements.modes import zernike_basis
    from physicaloptix.viz import plot_zernike_pyramid

    grid = PixelGrid.regular((48, 48), 1.5 / 48, "pupil_diameter")
    x, y = np.meshgrid(*grid.regular_axes())
    ring = (np.hypot(x, y) <= 0.5) & (np.hypot(x, y) >= 0.1)
    for case, amplitude, lit in (
        (PixelGrid.pupil(32), None, None),
        (grid, ring.astype(float), ring),
    ):
        basis = zernike_basis(case, 10)
        result = plot_zernike_pyramid(basis, amplitude=amplitude, labels=None)
        image = result.artists["image"][3][0]
        shown = ~np.ma.getmaskarray(np.ma.masked_invalid(image.get_array()))
        if lit is None:
            x, y = np.meshgrid(*case.regular_axes())
            lit = np.hypot(x, y) <= 0.5
        np.testing.assert_array_equal(shown, lit)
        assert image.get_clim()[1] < 3.0
        plt.close(result.fig)


def test_zernike_pyramid_rejects_unknown_labels():
    from physicaloptix.viz import plot_zernike_pyramid

    with pytest.raises(ValueError, match="labels must be"):
        plot_zernike_pyramid(np.ones((3, 8, 8)), labels="bogus")
