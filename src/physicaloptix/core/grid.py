"""Geometry extraction for square separable propagation kernels."""


def grid_axis(grid):
    """Host x coordinates for a centered square, isotropic separable grid.

    Sampling decisions use host coordinates. Propagation imports this axis
    at the field precision when it builds a Fourier kernel. General affine
    grids are resampled at image boundaries.

    Args:
        grid: A centered square ``PixelGrid`` with equal steps on both axes.

    Returns:
        The host x coordinates, a NumPy array of ``grid.shape[1]`` samples.

    Raises:
        ValueError: The grid is not a centered square.
    """
    if grid.shape[0] != grid.shape[1] or (
        grid.center_x != (grid.shape[1] - 1) / 2
        or grid.center_y != (grid.shape[0] - 1) / 2
    ):
        raise ValueError("separable propagation requires a centered square grid")
    return grid.centered_axes().x * grid.step
