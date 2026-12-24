"""Uniform illumination by an incoherent ensemble of complex pupil screens."""

import jax.numpy as jnp
import numpy as np
from hwoutils.conversions import lambda_d_to_arcsec


def optical_cutoff_cycles_per_sample(grid, wavelength_nm, pupil_diameter_m):
    """Per-axis optical cutoff of a diffraction-limited image on ``grid``.

    The intensity of an image formed from a field confined to the pupil has no power
    beyond the spatial frequency ``D / lambda``. Along each sample axis the step is the
    length of the matching basis column, so the cutoff is that length times
    ``D / lambda``. It sets the ``cutoff_cycles_per_sample`` of every band-limited
    image built here.

    Args:
        grid: The image grid, in arcseconds or in lambda/D of its frame.
        wavelength_nm: Wavelength in nanometers; the shortest of a band gives the
            largest cutoff.
        pupil_diameter_m: Pupil diameter in meters.

    Returns:
        ``(x, y)`` cutoffs in cycles per sample.
    """
    if grid.unit != "arcsec":
        grid = grid.to_arcsec(grid.frame.reference_wavelength_nm)
    steps = np.linalg.norm(np.asarray(grid.basis, dtype=np.float64), axis=0)
    cutoff = steps / lambda_d_to_arcsec(1.0, wavelength_nm, pupil_diameter_m)
    return tuple(float(c) for c in cutoff)


def entrance_energy(field):
    """Collect the band-averaged power over the entire entrance field.

    Args:
        field: Entrance field, mono (y, x) or chromatic (wavelength, y, x), on any
            sampled grid.

    Returns:
        Total power in the field, taken over the whole sample rectangle with the
        spectral weighting of the field, in field-power units times grid-unit area (a
        scalar).
    """
    if field.spectrum is None:
        return field.energy()
    intensity = field.intensity()
    area = intensity.grid.cell_area(intensity.measure.area)
    return jnp.sum(intensity.data, axis=(-2, -1)) * area


def unit_energy(field):
    """Normalize to unit entrance power, weighted over the build spectrum.

    Args:
        field: Entrance field to normalize.

    Returns:
        Field with the same grid, plane and spectrum whose data are divided by the
        square root of its entrance power, so that its entrance power is one.
    """
    return field.normalized(entrance_energy(field))
