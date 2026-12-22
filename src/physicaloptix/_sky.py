"""Uniform illumination by an incoherent ensemble of complex pupil screens."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.conversions import lambda_d_to_arcsec
from hwoutils.numerics import COARSEST
from hwoutils.precision import like
from optixstuff.grids import Image, Measure
from optixstuff.spectral import Band, Quadrature

from physicaloptix.core import Field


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


@eqx.filter_jit
def _screen_sum(core_path, science, base, key, n_screens, band):
    """Sum the focal intensity of the screens, one propagation held at a time."""
    grid = base.grid

    @jax.checkpoint
    def add(total, index):
        k_screen, k_wavelength = jax.random.split(jax.random.fold_in(key, index))
        # Draw at one precision, so a seed gives the same screens at any other.
        real, imag = jax.random.normal(k_screen, (2, *grid.shape), COARSEST)
        data = base.data * like(jax.lax.complex(real, imag), base.data)
        spectrum = base.spectrum
        if band is not None:
            ends = COARSEST(0), COARSEST(1)
            fraction = jax.random.uniform(k_wavelength, (), COARSEST, *ends)
            wavelength = band.low_nm + band.width_nm * like(fraction, base.data)
            # Each Monte Carlo draw estimates the mean over the same static band.
            spectrum = Quadrature(
                (band,),
                wavelength[None, None],
                like([[band.width_nm or 1.0]], base.data),
            )
            data = data[None] * (wavelength / science.reference_wavelength_nm)
        lyot, _ = core_path.propagate(Field(data, grid, base.plane, spectrum))
        return total + science.forward(lyot).intensity().data, None

    zero = jnp.zeros(science.grid_out.shape, dtype=base.data.real.dtype)
    return jax.lax.scan(add, zero, jnp.arange(n_screens))[0]


def _require_inside_pupil_nyquist(grid, input_field, *, low_nm=None):
    """Refuse a focal product grid that reaches past the pupil Nyquist radius.

    The entrance sampling carries angles up to ``0.5 / step`` in lambda/D; a
    product beyond that holds an alias of the field, not light the model
    computes. At a wavelength below the grid reference the bound shrinks in
    the reference lambda/D by the ratio of the wavelengths (``low_nm``).
    """
    nyquist = 0.5 / input_field.grid.step
    scale = 1.0
    if low_nm is not None and grid.frame.reference_wavelength_nm:
        scale = grid.frame.reference_wavelength_nm / float(low_nm)
    x0, x1, y0, y1 = grid.extent()
    reach = scale * max(abs(x0), abs(x1), abs(y0), abs(y1))
    if reach > nyquist:
        raise ValueError(
            f"product grid reaches {reach:.4g} lambda/D, past the pupil Nyquist "
            f"radius {nyquist:.4g} lambda/D of the entrance sampling; "
            "refine the entrance grid or shrink the product grid"
        )


def uniform_sky_image(core_path, science, base, *, n_screens, seed, sky_band_nm=None):
    """Propagate independent Gaussian screens through a unit-energy pupil.

    A live model uses its entrance field and quadrature at every draw. On
    a fixed angular YIP grid each draw selects a wavelength in sky_band_nm
    and scales its field by lambda/lambda_ref for uniform surface brightness.
    Both use the same seeded screen sequence and open-pupil normalization. The
    screens are drawn inside a scan, so neither the compiled program nor the memory
    of a read or its gradient grows with their number.

    Args:
        core_path: Optical path from the entrance field to the Lyot pupil plane.
        science: Fraunhofer propagator from the Lyot pupil grid to the focal product
            grid. Its reference wavelength scales the sky draws and its output grid is
            the grid of the result.
        base: Unit-energy entrance field, mono (y, x) or chromatic (wavelength, y, x);
            each screen multiplies its data.
        n_screens: Number of independent complex Gaussian screens, at least 1.
        seed: Seed of the random key that draws the screens and the wavelength
            fractions. The draw does not depend on the working precision, and a
            larger ``n_screens`` extends the same sequence.
        sky_band_nm: Optional (low, high) wavelength interval in nanometers. When given,
            each draw selects one wavelength in the interval; when None, the spectrum of
            base is used as it stands.

    Returns:
        Dimensionless intensive transmission image of uniform sky on the output grid of
        science, averaged over the screens.
    """
    if n_screens < 1:
        raise ValueError("n_screens must be positive")
    band = None if sky_band_nm is None else Band(*sky_band_nm)
    sky = _screen_sum(core_path, science, base, jax.random.key(seed), n_screens, band)
    return Image(
        sky / (2.0 * n_screens * base.grid.pixel_area),
        science.grid_out,
        (),
        Measure.intensive(),
        "transmission",
        reconstruction="linear",
    )
