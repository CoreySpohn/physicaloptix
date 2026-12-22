"""Angular focal masks sampled at the wavelength of the incident field."""

import inspect
from typing import ClassVar

import jax.numpy as jnp
import numpy as np
from optixstuff.grids import PixelGrid

from physicaloptix.core import AbstractChromaticOp, PlaneKind
from physicaloptix.core.grid import grid_axis
from physicaloptix.elements.focal_mask import FocalPlaneMask
from physicaloptix.transforms import FullBandFraunhofer


class AngularMask(AbstractChromaticOp):
    """Sample an angular amplitude profile on the full Fourier band at each node.

    The FFT pitch is fixed in lambda/D and grows in arcsec with wavelength.
    Two samples per lambda/D suffice for a smooth, band-limited profile
    resolved at the red edge. Check sharp features against a finer grid at
    several wavelengths including both band edges. Even four samples can
    miss the on-axis leak of a hard square by 13 percent. The edge snaps to
    a grid that moves with wavelength, mimicking a change of stellar color.

    Attributes:
        profile: Object with a JAX-compatible transmission(x_arcsec, y_arcsec)
            returning real or complex amplitudes on broadcast coordinates.
            A profile that declares a wavelength_nm parameter receives the
            traced node as a keyword. Its optional spectral_breaks_nm() gives
            the integration breaks. Coordinates use the clocked pupil axes.
        transform: Full-band FFT pair on a unit-diameter pupil. Its frame
            sets the physical diameter and its oversample must be at least 2.
        plane_in: Incident pupil.
        plane_out: Relayed pupil.
    """

    profile: object
    transform: FullBandFraunhofer
    plane_in: ClassVar[PlaneKind] = PlaneKind.PUPIL
    plane_out: ClassVar[PlaneKind] = PlaneKind.PUPIL

    def __check_init__(self):
        """Require a unit-diameter pupil and a resolved Fourier grid."""
        self._check_sampling()

    def _check_sampling(self):
        pupil = self.transform.grid_in
        if pupil != PixelGrid.pupil(pupil.shape[0]):
            raise ValueError("AngularMask requires PixelGrid.pupil(n)")
        if self.transform.oversample < 2:
            raise ValueError("AngularMask needs at least 2 samples per lambda/D")

    def spectral_breaks_nm(self):
        """Include any transmission breaks declared by the profile."""
        if hasattr(self.profile, "spectral_breaks_nm"):
            return self.profile.spectral_breaks_nm()
        return np.empty(0)

    def at_wavelength(self, wavelength_nm):
        """Bind the profile on the angular grid at this wavelength.

        Args:
            wavelength_nm: Scalar wavelength in nm, possibly traced.

        Returns:
            A monochromatic full-band focal-plane mask.
        """
        # Replacing the transform with tree_at bypasses construction checks.
        self._check_sampling()
        grid = self.transform.grid_out
        theta = jnp.asarray(grid_axis(grid)) * self.transform.frame.lod_to_arcsec(
            wavelength_nm
        )
        transmission = self.profile.transmission
        kwargs = {}
        if "wavelength_nm" in inspect.signature(transmission).parameters:
            kwargs["wavelength_nm"] = wavelength_nm
        amplitude = transmission(theta[None, :], theta[:, None], **kwargs)
        return FocalPlaneMask(self.transform, jnp.broadcast_to(amplitude, grid.shape))
