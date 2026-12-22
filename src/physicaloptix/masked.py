"""Monochromatic masked propagation with a traced wavelength."""

import equinox as eqx
import jax.numpy as jnp
from hwoutils.conversions import arcsec_to_lambda_d, lambda_d_to_arcsec
from hwoutils.precision import like, require_float64
from jaxtyping import Array
from optixstuff.grids import Frame, PixelGrid
from optixstuff.spectral import Band

from physicaloptix._sky import (
    _require_inside_pupil_nyquist,
    optical_cutoff_cycles_per_sample,
)
from physicaloptix.core import Field, PlaneKind, validate_field
from physicaloptix.core.grid import grid_axis
from physicaloptix.elements import (
    BandLimitedRoundMask,
    CoordinateInversion,
    FocalPlaneMask,
    ModeBasis,
    MultiScaleVortex,
    SampledOptic,
)
from physicaloptix.sources import point_source
from physicaloptix.transforms import FullBandFraunhofer, cmft_fwd


class MaskedPath(eqx.Module):
    """A masked pupil relay evaluated on one angular grid throughout a band.

    The mask grid stays fixed in lambda/D. For a round mask the full conjugate
    band is sampled at mask_oversample points per lambda/D. Its angular pitch
    grows with wavelength, so choose the oversampling to resolve the mask at
    the red edge. A vortex supplies its own scale-free ladder.

    The science grid stays fixed in arcsec. Its pitch and extent must resolve
    the intensity and stay within the pupil Nyquist band at the blue edge,
    where both conditions are tightest. No wavelength nodes are stored.

    Attributes:
        entrance: Illuminated pupil including the entrance stop.
        mask: Angular mask or multiscale vortex, with live transmission leaves.
        lyot: Exit pupil stop.
        grid: Angular grid shared by all output fields.
        band: Inclusive wavelength limits.
        diameter_m: Width of the pupil raster in meters.
        transform: Full-band FFT pair for an angular mask, otherwise None.
        inversion: Optional pupil reflection before the mask.
    """

    entrance: Field
    mask: BandLimitedRoundMask | MultiScaleVortex
    lyot: SampledOptic
    grid: PixelGrid
    band: Band = eqx.field(static=True)
    diameter_m: float = eqx.field(static=True)
    transform: FullBandFraunhofer | None
    inversion: CoordinateInversion | None

    def __init__(
        self,
        entrance: Field,
        mask: BandLimitedRoundMask | MultiScaleVortex,
        lyot: SampledOptic,
        grid: PixelGrid,
        band: Band,
        diameter_m: float,
        *,
        mask_oversample: int | None = None,
        inversion: CoordinateInversion | None = None,
    ):
        """Plan the relay at fixed spatial sizes.

        Args:
            entrance: Illuminated monochromatic pupil spanning one diameter.
                Its energy sets the normalization, including any apodization.
            mask: Round angular transmission or multiscale vortex.
            lyot: Sampled exit pupil stop.
            grid: Diagonal science grid in arcsec.
            band: Inclusive wavelength interval in nm.
            diameter_m: Physical width of the pupil raster in meters.
            mask_oversample: Required for the round mask only.
            inversion: Pupil reflection before the mask, if present.
        """
        require_float64("MaskedPath", entrance, mask, lyot)
        pupil = entrance.grid
        n = pupil.shape[0]
        if entrance.spectrum is not None or n < 2 or pupil != PixelGrid.pupil(n):
            raise ValueError("expected a mono entrance on PixelGrid.pupil(n), n >= 2")
        validate_field(entrance, plane=PlaneKind.PUPIL, grid=pupil, context="entrance")
        validate_field(entrance, plane=lyot.plane, grid=lyot.grid, context="Lyot stop")
        if inversion is not None:
            validate_field(
                entrance,
                plane=inversion.plane,
                grid=inversion.grid,
                context="inversion",
            )
        frame = Frame(band.low_nm, diameter_m, "circumscribed")
        blue = grid.to_lod(band.low_nm, frame)
        _require_inside_pupil_nyquist(blue, entrance)
        if max(optical_cutoff_cycles_per_sample(grid, band.low_nm, diameter_m)) > 0.5:
            raise ValueError("science grid undersamples intensity at the blue edge")

        if isinstance(mask, MultiScaleVortex):
            if mask_oversample is not None or mask.grid != pupil:
                raise ValueError("use the vortex ladder on its own pupil grid")
            self.transform = None
        elif isinstance(mask, BandLimitedRoundMask) and mask_oversample is not None:
            self.transform = FullBandFraunhofer(pupil, frame, mask_oversample)
        else:
            raise ValueError("expected a round mask with mask_oversample or a vortex")
        self.entrance = entrance
        self.mask = mask
        self.lyot = lyot
        self.grid = grid
        self.band = band
        self.diameter_m = frame.diameter_m
        self.inversion = inversion

    def __call__(
        self, modes: ModeBasis, offset_arcsec: Array, wavelength_nm: Array
    ) -> Field:
        """Propagate one source at one node, suitable for vmap or lax.map.

        Args:
            modes: Entrance OPD modes giving a surface in nm.
            offset_arcsec: Detector-frame source offset (x, y) in arcsec.
            wavelength_nm: Scalar wavelength inside the planned band.

        Returns:
            Complex focal field whose squared magnitude is power per square
            arcsecond. Map over the data for a stack of monochromatic fields.
        """
        require_float64("MaskedPath", self, modes, offset_arcsec, wavelength_nm)
        pupil = self.entrance.grid
        if modes.kind != "opd" or modes.grid_shape != pupil.shape:
            raise ValueError("expected OPD modes sampled on the entrance pupil")
        if jnp.shape(offset_arcsec) != (2,) or jnp.shape(wavelength_nm) != ():
            raise ValueError("expected one (x, y) offset and a scalar wavelength")
        nm = jnp.asarray(wavelength_nm)
        nm = eqx.error_if(
            nm,
            ~((nm >= self.band.low_nm) & (nm <= self.band.high_nm)),
            f"wavelength outside [{self.band.low_nm}, {self.band.high_nm}] nm",
        )
        tilt = arcsec_to_lambda_d(jnp.asarray(offset_arcsec), nm, self.diameter_m)
        tilt = eqx.error_if(
            tilt,
            ~jnp.all(jnp.abs(tilt) < 0.5 / pupil.step),
            "source offset outside the pupil Nyquist band",
        )
        if self.inversion is not None:
            tilt = tilt.at[0 if self.inversion.axis == "x" else 1].multiply(-1)
        field = point_source(
            self.entrance,
            position_lod=tilt,
            reference_wavelength_nm=nm,
            opd_nm=modes.opd(),
        )
        if self.inversion is not None:
            field = self.inversion(field)

        lod = lambda_d_to_arcsec(1.0, nm, self.diameter_m)
        if isinstance(self.mask, MultiScaleVortex):
            field = self.mask(field)
        else:
            assert self.transform is not None
            theta = like(grid_axis(self.transform.grid_out), field.data) * lod
            transmission = self.mask.transmission(theta[None, :], theta[:, None])
            field = FocalPlaneMask(self.transform, transmission)(field)
        field = self.lyot(field)

        # Convert both angular coordinates and the amplitude density.
        x, y = self.grid.regular_axes()
        focal = cmft_fwd(field.data, grid_axis(pupil), y / lod, x / lod)
        return Field(focal / lod, self.grid, PlaneKind.FOCAL)
