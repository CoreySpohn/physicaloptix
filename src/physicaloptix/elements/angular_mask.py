"""Focal masks that have a fixed size on the sky, at any wavelength in a band."""

import inspect
from dataclasses import replace
from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from optixstuff.grids import PixelGrid

from physicaloptix.core import AbstractChromaticOp, PlaneKind
from physicaloptix.core.grid import grid_axis
from physicaloptix.diagnostics import mft_sampling_parameter
from physicaloptix.elements.focal_mask import FocalPlaneMask, RowMask
from physicaloptix.transforms import Fraunhofer, FullBandFraunhofer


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
        runs: Runs of rows ``(first, last + 1)`` that may vary along x at some
            wavelength of a band, from :meth:`planned`, or None for all rows.
        plane_in: Incident pupil.
        plane_out: Relayed pupil.
    """

    profile: object
    transform: FullBandFraunhofer
    runs: tuple[tuple[int, int], ...] | None = eqx.field(static=True, default=None)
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

    def planned(self, band):
        """Return the mask for one band, with the rows that vary at some wavelength.

        Where the profile says in which rows it is one number along x, those rows need
        neither a drawing nor a transform along x. Nothing changes for a profile that
        does not say it, or that varies in more than half of the rows.

        Args:
            band: The band. The mask may then be bound to its wavelengths only.
        """
        says = getattr(self.profile, "rows_that_vary", None)
        if says is None:
            return self
        axis = grid_axis(self.transform.grid_out)
        with jax.ensure_compile_time_eval():
            # Each row sweeps an interval. Even a very narrow override can
            # intersect it without touching any finite grid of wavelengths.
            ends_nm = np.array([band.low_nm, band.high_nm])
            pitch = np.asarray(self.transform.frame.lod_to_arcsec(ends_nm))
            theta = pitch.mean() * axis
            kwargs = {}
            if band.width_nm:
                if "half_span_arcsec" not in inspect.signature(says).parameters:
                    return replace(self, runs=None)
                kwargs["half_span_arcsec"] = np.ptp(pitch) * np.abs(axis) / 2
            varies = np.asarray(says(theta, pitch.max() * axis.max(), **kwargs))
        ends = np.flatnonzero(np.diff(varies.astype(int), prepend=0, append=0))
        runs = tuple(map(tuple, ends.reshape(-1, 2).tolist()))
        if runs and 2 * varies.sum() < axis.size:
            return replace(self, runs=runs)
        return replace(self, runs=None) if self.runs is not None else self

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
        if self.runs is not None:
            rows = jnp.concatenate([theta[a:b] for a, b in self.runs])
            values = transmission(theta[None, :], rows[:, None], **kwargs)
            column = transmission(theta[:1], theta, **kwargs)
            return RowMask(self.transform, column, self.runs, values)
        amplitude = transmission(theta[None, :], theta[:, None], **kwargs)
        return FocalPlaneMask(self.transform, jnp.broadcast_to(amplitude, grid.shape))


class WindowMask(AbstractChromaticOp):
    """A mask drawn once, whose pixels keep their size on the sky at every wavelength.

    A small mask such as an occulter is drawn on a window of pixels for one wavelength.
    At another one the same pixels are other steps in lambda/D, and only the kernel of
    the Fourier transform follows. So an edge that is drawn with gray pixels stays where
    it is, and no leak changes with the wavelength because an edge moved from one sample
    to the next. ``AngularMask`` instead samples a profile again at each wavelength, on
    the full Fourier band, and suits a mask that does not end inside a window.

    At a wavelength w the window has ``w / w0`` times the samples per lambda/D that it
    has at the wavelength w0 of the drawing, fewest at the blue edge. For four discs of
    2 to 3.2 lambda/D and s samples there, the field behind the mask was off by at most
    ``0.15 / s**2`` of the open field with gray edge pixels, and by up to
    ``0.2 / s**1.5`` with a hard edge. ``LiveOptics`` and ``OpticalPath.focal_field``
    refuse a band whose blue edge the window or the pupil no longer samples.

    Attributes:
        mask: The mask as drawn, on a window around everything that is not clear.
        plane_in: Incident pupil.
        plane_out: Relayed pupil.
    """

    mask: FocalPlaneMask
    plane_in: ClassVar[PlaneKind] = PlaneKind.PUPIL
    plane_out: ClassVar[PlaneKind] = PlaneKind.PUPIL

    def __check_init__(self):
        """Require a window in lambda/D whose frame gives its size on the sky."""
        transform = self.mask.transform
        if not isinstance(transform, Fraunhofer) or transform.grid_out.frame is None:
            raise ValueError(
                "expected a mask on a window in lambda/D with a frame; a mask on the "
                "full band follows the wavelength as an AngularMask"
            )
        if (self.mask.plane_in, self.mask.plane_out) != (PlaneKind.PUPIL,) * 2:
            raise ValueError("expected a mask from pupil to pupil")

    @property
    def grid(self) -> PixelGrid:
        """The pupil grid that the mask was drawn for."""
        return self.mask.transform.grid_in

    @property
    def diameter_m(self) -> float:
        """The diameter in meters that defines the size of the window on the sky."""
        return self.mask.transform.grid_out.frame.diameter_m

    def spectral_breaks_nm(self) -> np.ndarray:
        """Return the wavelength breaks of the mask as drawn.

        Returns:
            Wavelength breaks in nanometers.
        """
        return self.mask.spectral_breaks_nm()

    def resolves(self, low_nm) -> bool:
        """Whether the window is sampled well enough down to a wavelength.

        Toward the blue its pixels grow in lambda/D, and it can reach beyond the
        Fourier band of the pupil samples. The gate is that of ``Fraunhofer``.

        Args:
            low_nm: Shortest wavelength in nm.

        Returns:
            True if both the window and the pupil sample the kernel.
        """
        transform = self.mask.transform
        window = transform.grid_out
        ratio = window.frame.reference_wavelength_nm / low_nm
        pupil = grid_axis(transform.grid_in)
        return mft_sampling_parameter(pupil, ratio * grid_axis(window)) >= 1

    def at_wavelength(self, wavelength_nm):
        """Bind the kernel of the window to a wavelength.

        Args:
            wavelength_nm: Scalar wavelength in nm, possibly traced.

        Returns:
            The mask at that wavelength.
        """
        drawn = self.mask.transform
        transform = Fraunhofer(
            drawn.grid_in,
            drawn.grid_out,
            on_undersampled="record",
            reference_wavelength_nm=drawn.grid_out.frame.reference_wavelength_nm,
            wavelength_nm=wavelength_nm,
            matmul_precision=drawn.matmul_precision,
        )
        return FocalPlaneMask(transform, self.mask.transmission)
