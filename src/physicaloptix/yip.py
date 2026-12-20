"""The yield-input-package (YIP) emitter: freeze a path to YIP tables.

Emits the standard coronagraph yield data package -- ``stellar_intens`` (band
images versus stellar angular diameter), ``offax_psf`` (band images versus
source offset), and ``sky_trans`` (extended-source transmission) -- in the
FITS layout the table-backed readers consume. Recipes follow the design-survey
reference implementation exactly:

- Band images are the quadrature-weighted mean of per-wavelength intensities on ONE
  fixed angular grid (native reference-wavelength lambda/D; the files state it
  in build-centre lambda/D).
- A stellar diameter is a weighted set of pointings over the stellar disk,
  each applied as a fixed-angle 2D tilt and incoherently averaged. The
  default is a deterministic product rule (Gauss-Legendre in the squared
  radius times equispaced azimuths; see ``disk_product_rule``). The survey's
  50 seeded area-uniform draws (radius ``sqrt(U)/2`` in diameter units,
  uniform azimuth, seeded per diameter) remain available as
  ``disk_rule="seeded"`` to reproduce existing products.
- Sky transmission is stochastic: complex-Gaussian pupil screens at uniform
  random in-band wavelengths, the field scaled by ``lambda / lambda_ref``,
  intensities accumulated and normalized by ``npix^2 / n_screens / 2`` --
  which makes an open telescope transmit exactly one.

The native science grid samples sky angle in reference-wavelength lambda/D.
The emitter normalizes the entrance field to unit energy and returns point
densities for the star and off-axis PSFs. The FITS encoding multiplies each
density by the native pixel area. A caller requesting an explicit detector
grid from the table reader or the live adapter receives a flux integral over
each pixel, including at native pitch. Sky transmission is dimensionless.
A YIP freezes the train on disk. The live adapter keeps a calibration snapshot
for its performance and sky products. After editing the train, call
``recalibrated()`` to obtain an adapter with a refreshed snapshot.
"""

import math
from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from optixstuff.grids import Frame, Image, Measure
from yippy import write_yip
from yippy.writer import yip_header

from physicaloptix._sky import (
    _require_inside_pupil_nyquist,
    optical_cutoff_cycles_per_sample,
    uniform_sky_image,
    unit_energy,
)
from physicaloptix.sources import _fixed_angle_camera, point_source

DEFAULT_STELLAR_DIAMETERS = np.concatenate([[0.0], np.logspace(-3, 0, 11)])

# (largest diameter in reference lambda/D, radial nodes, azimuths). A diameter
# uses the first row that covers it. Product-rule counts (14, 33, 33, 60 nodes)
# that met a 1 percent target on the band-averaged dark-hole mean and on every
# dark-hole pixel for charge-2 and charge-6 vortex models, uniform and
# limb-darkened disks.
DISK_PRODUCT_TABLE = (
    (0.5, 2, 7),
    (1.0, 3, 11),
    (2.0, 3, 11),
    (4.0, 4, 15),
)
SEEDED_POINTINGS = 50


def disk_product_counts(diameter_lod):
    """Radial and azimuthal node counts of the disk product rule.

    The counts come from ``DISK_PRODUCT_TABLE``, rounding the diameter up to
    the next entry. Above the last entry (4 lambda/D) the rule extends
    conservatively: the pointing response is analytic with a bandwidth fixed by
    the pupil, so the exact polynomial degree must grow in proportion to the
    diameter. That gives ``ceil(diameter)`` radial nodes and ``4 * radial - 1``
    azimuths, which keeps the table's ratio at 4 lambda/D (4 by 15). This
    extension is untested against an optical model.

    Args:
        diameter_lod: Stellar angular diameter, positive, in reference
            lambda/D.

    Returns:
        ``(n_radial, n_azimuth)``.
    """
    for largest, n_radial, n_azimuth in DISK_PRODUCT_TABLE:
        if diameter_lod <= largest:
            return n_radial, n_azimuth
    n_radial = int(np.ceil(diameter_lod))
    return n_radial, 4 * n_radial - 1


def disk_product_rule(diameter_lod):
    """Weighted pointings for a uniformly bright stellar disk.

    A radial Gauss-Legendre rule in the squared radius ``u`` (the area measure
    of the disk, as in Stroud, Approximate Calculation of Multiple Integrals,
    1971, and Abramowitz and Stegun 25.4.29) times equispaced azimuths from
    zero. The weights sum to one. A polynomial in the pointing of degree
    ``min(n_azimuth - 1, 4 * n_radial - 1)`` is integrated exactly.

    Args:
        diameter_lod: Stellar angular diameter, positive, in reference
            lambda/D.

    Returns:
        ``(positions, weights)``: pointing offsets ``(n, 2)`` in reference
        lambda/D and normalized weights ``(n,)``.
    """
    n_radial, n_azimuth = disk_product_counts(diameter_lod)
    z, w = np.polynomial.legendre.leggauss(n_radial)
    radius = np.sqrt((z + 1) / 2) * diameter_lod / 2
    angle = 2 * np.pi * np.arange(n_azimuth) / n_azimuth
    radius = np.repeat(radius, n_azimuth)
    angle = np.tile(angle, n_radial)
    positions = np.column_stack((radius * np.cos(angle), radius * np.sin(angle)))
    weights = np.repeat(w / 2, n_azimuth) / n_azimuth
    return positions, weights


def _seeded_disk_rule(diameter_lod, n_pointings, seed):
    """The survey's seeded area-uniform draws, with equal unit weights."""
    rng = np.random.default_rng(seed)  # per-diameter, as the survey does
    radius = np.sqrt(rng.uniform(0, 1, n_pointings)) / 2
    theta = rng.uniform(0, 2 * np.pi, n_pointings)
    positions = np.column_stack(
        (radius * np.cos(theta) * diameter_lod, radius * np.sin(theta) * diameter_lod)
    )
    return positions, np.ones(n_pointings)


def _band_image(core_path, science, source):
    """Area-scaled point intensity on the fixed angular science grid.

    The YIP encodes each pointing as a center sample times cell area,
    before the incoherent average over a finite star's pointings.
    """
    lyot, _ = core_path.propagate(source)
    return science.forward(lyot).intensity().integrated().data


@eqx.filter_jit
def _disk_mean(core_path, science, base, spectrum, samples, count, weight_sum):
    """Integrate the active (x, y, weight) rows in quadrature order."""

    def add(index, total):
        sample = samples[index]
        source = point_source(
            base,
            spectrum=spectrum,
            position_lod=sample[:2],
            reference_wavelength_nm=science.reference_wavelength_nm,
        )
        band = _band_image(core_path, science, source)
        return total + sample[2] * band

    zero = jnp.zeros(science.grid_out.shape, dtype=samples.dtype)
    return jax.lax.fori_loop(0, count, add, zero) / weight_sum


def emit_yip(
    output_dir,
    core_path,
    input_field,
    *,
    science_grid,
    spectrum,
    reference_wavelength_nm,
    offsets_x_lod,
    diameter_m,
    stellar_diameters_lod=None,
    disk_rule="product",
    n_pointings=None,
    n_sky_screens=1000,
    sky_band_nm=None,
    seed=0,
    inscribed_diameter_m=None,
    obscured=0.0,
    design_name="physicaloptix",
    time_multiplier_detection=1.0,
    time_multiplier_characterization=1.0,
):
    """Freeze a coronagraph path to a yield data package on disk.

    Args:
        output_dir: Directory to write the package into (created if needed).
        core_path: ``OpticalPath`` from entrance pupil to Lyot plane.
        input_field: The entrance-pupil field (normalized internally to unit
            pre-coronagraph energy).
        science_grid: The fixed angular science grid, in
            reference-wavelength lambda/D.
        spectrum: A one-band Quadrature, for example
            ``Quadrature.build((band,), core_path, order=4)``. Its dimensional
            weights define the mean; an explicit midpoint rule reproduces the
            survey sampling.
        reference_wavelength_nm: Wavelength defining the input grid and source
            angles in lambda/D, in nanometers.
        offsets_x_lod: 1D array of off-axis source offsets along +x, in
            reference lambda/D.
        diameter_m: Circumscribed telescope diameter (header metadata).
        stellar_diameters_lod: Stellar angular diameters in reference lambda/D;
            defaults to the survey list ``[0] + logspace(-3, 0, 11)``.
        disk_rule: ``"product"`` (default) averages each resolved diameter over
            the deterministic weighted rule of ``disk_product_rule``.
            ``"seeded"`` reproduces the survey's random area-uniform draws.
        n_pointings: Point sources per resolved diameter for
            ``disk_rule="seeded"`` (default 50); not allowed with the product
            rule, whose counts follow the diameter. The header records the
            count of the largest requested diameter.
        n_sky_screens: Stochastic screens for the sky transmission map.
        sky_band_nm: ``(min, max)`` wavelength range the sky screens draw
            from. The survey convention draws over the FULL band
            (``center * (1 +- bandwidth / 2)``), which is wider than the
            midpoint-sampled spectrum; defaults to the spectrum's range.
        seed: Seed for the seeded pointing draws and the screen draws.
        inscribed_diameter_m: Inscribed diameter (header; defaults to
            ``diameter_m``).
        obscured: Obscured aperture-area fraction (header).
        design_name: Design name (header).
        time_multiplier_detection: Header metadata.
        time_multiplier_characterization: Header metadata.

    Returns:
        Point densities, transmission and sample axes in build-centre lambda/D
        under the YIPPackage names.

    Raises:
        ValueError: The quadrature has more than one band, the science grid
            extends beyond the pupil Nyquist radius at the shortest active node,
            ``disk_rule`` is unknown, or ``n_pointings`` is given with the
            product rule.
    """
    science_grid = replace(
        science_grid, frame=Frame(reference_wavelength_nm, diameter_m, "circumscribed")
    )

    if disk_rule not in ("product", "seeded"):
        raise ValueError(f"disk_rule must be 'product' or 'seeded', not {disk_rule!r}")
    if disk_rule == "product" and n_pointings is not None:
        raise ValueError("n_pointings applies only to disk_rule='seeded'")
    if n_pointings is None:
        n_pointings = SEEDED_POINTINGS

    if stellar_diameters_lod is None:
        stellar_diameters_lod = DEFAULT_STELLAR_DIAMETERS
    stellar_diameters_lod = np.asarray(stellar_diameters_lod, dtype=float)
    offsets_x_lod = np.asarray(offsets_x_lod, dtype=float)

    if len(spectrum.bands) != 1:
        raise ValueError("a yield package requires a one-band quadrature")
    active = np.asarray(spectrum.active[0])
    nodes_nm = np.asarray(spectrum.nodes_nm[0])[active]
    base = unit_energy(input_field)
    low_nm = float(nodes_nm.min())
    _require_inside_pupil_nyquist(science_grid, base, low_nm=low_nm)
    science, place = _fixed_angle_camera(
        base,
        science_grid,
        spectrum=spectrum,
        reference_wavelength_nm=reference_wavelength_nm,
        low_nm=low_nm,
    )

    # -- off-axis PSFs ------------------------------------------------------
    offax = np.stack(
        [
            np.asarray(_band_image(core_path, science, place((offset, 0.0))))
            for offset in offsets_x_lod
        ]
    )

    # -- stellar intensity vs angular diameter ------------------------------
    stellar = []
    header_pointings = n_pointings
    if disk_rule == "product":
        header_pointings = max(
            (math.prod(disk_product_counts(d)) for d in stellar_diameters_lod if d),
            default=1,
        )
    for diameter in stellar_diameters_lod:
        if diameter == 0.0:
            stellar.append(
                np.asarray(_band_image(core_path, science, place((0.0, 0.0))))
            )
            continue
        if disk_rule == "product":
            positions, weights = disk_product_rule(diameter)
        else:
            positions, weights = _seeded_disk_rule(diameter, n_pointings, seed)
        # One shape per package. A dynamic bound skips the padding without
        # tracing a second propagation for the first pointing.
        count = len(weights)
        samples = np.zeros((header_pointings, 3), dtype=offax.dtype)
        samples[:count, :2] = positions
        samples[:count, 2] = weights
        image = _disk_mean(
            core_path,
            science,
            base,
            spectrum,
            samples,
            np.asarray(count, dtype=np.int32),
            np.asarray(weights.sum(), dtype=offax.dtype),
        )
        stellar.append(np.asarray(image))
    stellar = np.stack(stellar)

    # -- stochastic sky transmission ----------------------------------------
    band = spectrum.bands[0]
    science_band_nm = (band.low_nm, band.high_nm)
    sky_band_nm = science_band_nm if sky_band_nm is None else sky_band_nm
    sky = uniform_sky_image(
        core_path,
        science,
        base,
        n_screens=n_sky_screens,
        seed=seed,
        sky_band_nm=sky_band_nm,
    )

    # -- write the package ---------------------------------------------------
    product_grid = science_grid
    scale = reference_wavelength_nm / band.center_nm
    if scale != 1.0:
        frame = replace(science_grid.frame, reference_wavelength_nm=band.center_nm)
        product_grid = science_grid.to_arcsec(reference_wavelength_nm).to_lod(
            band.center_nm, frame
        )
        stellar_diameters_lod = stellar_diameters_lod * scale
        offsets_x_lod = offsets_x_lod * scale
        sky = replace(sky, grid=product_grid)

    cutoff = optical_cutoff_cycles_per_sample(science_grid, low_nm, diameter_m)
    products = {
        "stellar_intensity": Image(
            stellar,
            product_grid,
            ("stellar_diameter",),
            Measure.integral(),
            "stellar_flux_fraction",
            reconstruction="band_limited",
            cutoff_cycles_per_sample=cutoff,
        ).density("grid"),
        "stellar_diameters_lod": stellar_diameters_lod,
        "offaxis_psfs": Image(
            offax,
            product_grid,
            ("source",),
            Measure.integral(),
            "stellar_flux_fraction",
            reconstruction="band_limited",
            cutoff_cycles_per_sample=cutoff,
        ).density("grid"),
        "offsets_xy_lod": np.column_stack(
            (offsets_x_lod, np.zeros_like(offsets_x_lod))
        ),
        "sky_transmission": sky,
    }

    def product_header(band_nm, n_wavelengths):
        return yip_header(
            product_grid,
            design=design_name,
            inscribed_diameter_m=diameter_m
            if inscribed_diameter_m is None
            else inscribed_diameter_m,
            low_nm=band_nm[0],
            high_nm=band_nm[1],
            obscured=obscured,
            jitter_mas=0.0,
            n_wavelengths=n_wavelengths,
            n_pointings=header_pointings,
            time_multiplier_detection=time_multiplier_detection,
            time_multiplier_characterization=time_multiplier_characterization,
        )

    headers = dict.fromkeys(products, product_header(science_band_nm, nodes_nm.size))
    headers["sky_transmission"] = product_header(sky_band_nm, n_sky_screens)
    # Keep the original area-scaled samples on disk. Re-encoding the native
    # density after averaging resolved-star pointings can round a second time.
    write_yip(
        output_dir,
        {
            **products,
            "stellar_intensity": stellar,
            "offaxis_psfs": offax,
            "headers": headers,
            "sample_kind": "point",
        },
    )
    return products
