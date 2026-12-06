"""The Babinet-form focal-plane mask and its full-band FFT selection.

``FocalPlaneMask`` is a pupil -> focal-plane mask -> pupil stage for any
sampled amplitude transmission. ``mask_window`` builds the mask-plane window
grid (by default the pupil raster's full Nyquist band) and
``select_mask_transform`` picks the transform pair that carries the pupil field
to it: the zero-padded FFT (``FullBandFraunhofer``) on the full band, the dense
MFT (``Fraunhofer``) on any other window.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.precision import like
from jax.custom_derivatives import SymbolicZero
from jaxtyping import Array
from optixstuff.grids import PixelGrid

from physicaloptix.core import Field, PlaneKind, validate_field
from physicaloptix.transforms import Fraunhofer, FullBandFraunhofer
from physicaloptix.transforms.fullband import ramps

__all__ = [
    "BandLimitedRoundMask",
    "FocalPlaneMask",
    "mask_window",
    "select_mask_transform",
]

# Second positive zero of the Bessel function J1: the round band-limited
# profile is truncated there, after its first sidelobe.
J1_SECOND_ZERO = 7.015586669815619


def mask_window(pupil_grid, oversample, *, frame, extent_lod=None):
    """The mask-plane window grid for a pupil grid.

    Args:
        pupil_grid: The pupil grid (``npix`` samples spanning ``npix * dx``).
        oversample: Window samples per lambda/D (a pitch of ``1 / oversample``).
        frame: Primary frame defining the mask-plane lambda/D unit.
        extent_lod: Full window width in lambda/D; ``None`` is the pupil
            raster's full Nyquist band, ``pupil_grid.shape[0]`` lambda/D.

    Returns:
        The focal ``PixelGrid`` of the window.

    Raises:
        ValueError: The window holds no sample.
    """
    extent = pupil_grid.shape[0] if extent_lod is None else extent_lod
    n_mask = round(extent * oversample)
    if n_mask < 1:
        raise ValueError(
            f"mask-plane window of {extent} lambda/D at {oversample} "
            "samples per lambda/D holds no sample"
        )
    return PixelGrid.focal(n_mask, 1.0 / oversample, frame)


def select_mask_transform(
    pupil_grid, window, oversample, mask_transform="auto", dtype=None
):
    """The transform pair from the pupil grid to the mask-plane window.

    Args:
        pupil_grid: The pupil grid.
        window: The window grid from ``mask_window``.
        oversample: The window samples per lambda/D used to build it.
        mask_transform: ``"auto"`` (FFT on the full band, MFT otherwise),
            ``"fft"`` (full band only) or ``"mft"`` (any window).
        dtype: Real working precision of the MFT kernel (``Fraunhofer``); ``None``
            is the active float precision. Unused by the FFT.

    Returns:
        A ``FullBandFraunhofer`` or a ``Fraunhofer`` (sampling gate "raise").

    Raises:
        ValueError: ``mask_transform`` is unknown, or ``"fft"`` is requested
            for a window that is not the full band or an oversample that is
            not an integer.
    """
    if mask_transform not in ("auto", "fft", "mft"):
        raise ValueError(
            f"mask_transform must be auto, fft or mft, got {mask_transform!r}"
        )
    full_band = window.shape[0] == pupil_grid.shape[0] * oversample
    integer = float(oversample).is_integer()
    if mask_transform == "fft" and not (full_band and integer):
        raise ValueError(
            "mask_transform='fft' needs the full-band window (extent "
            f"{pupil_grid.shape[0]} lambda/D) and an integer oversample, got a "
            f"window of {window.shape[0]} samples at oversample {oversample}"
        )
    if mask_transform == "fft" or (mask_transform == "auto" and full_band and integer):
        return FullBandFraunhofer(pupil_grid, window.frame, int(oversample))
    return Fraunhofer(pupil_grid, window, on_undersampled="raise", dtype=dtype)


def _varying_rows(transmission):
    """Rows that differ along x, or ``None`` for a traced transmission."""
    if isinstance(transmission, jax.core.Tracer):
        return None
    values = np.asarray(transmission)
    return np.flatnonzero(np.any(values != values[:, :1], axis=1))


def _pruned_core(g, mask, rows):
    """``B[M F g]`` on the full band with the x passes only on the rows listed."""
    n = g.shape[-1]
    n_full = mask.shape[-1]
    tall = jnp.fft.fft(g, n=n_full, axis=0)
    z = mask[:, :1] * tall
    if rows.shape[0]:
        x_pass = jnp.fft.fft(tall[rows], n=n_full, axis=1)
        x_pass = jnp.fft.ifft(x_pass * mask[rows], axis=1)[:, :n]
        z = z.at[rows].set(x_pass, unique_indices=True, indices_are_sorted=True)
    return jnp.fft.ifft(z, axis=0)[:n]


@jax.custom_jvp
def _pruned_apply(g, mask, rows):
    """The pruned operator, exact to differentiate with respect to ``mask``.

    The primal is the pruned form. The operator is linear in ``g`` and in ``mask``,
    so the tangent is the pruned form on the ``g`` tangent plus the unpruned form
    (every row, no constant-row shortcut) on the ``mask`` tangent. The shortcut
    reads only the first column of a constant row, so differentiating through it
    would drop the other entries of those rows. The unpruned term is built only
    when the mask is a differentiated input.
    """
    return _pruned_core(g, mask, rows)


def _pruned_apply_jvp(primals, tangents):
    g, mask, rows = primals
    dg, dmask, _ = tangents
    out = _pruned_core(g, mask, rows)
    tangent = jnp.zeros_like(out)
    if not isinstance(dg, SymbolicZero):
        tangent = tangent + _pruned_core(dg, mask, rows)
    if not isinstance(dmask, SymbolicZero):
        dense = jnp.arange(mask.shape[-1], dtype=rows.dtype)
        tangent = tangent + _pruned_core(g, dmask, dense)
    return out, tangent


_pruned_apply.defjvp(_pruned_apply_jvp, symbolic_zeros=True)


class FocalPlaneMask(eqx.Module):
    """Pupil -> focal-plane mask -> Lyot pupil, in the Babinet form.

    ``__call__`` returns ``E + B[(M - 1) F E]``: ``F`` / ``B`` are the
    continuous-FT pair between the pupil grid and the mask-plane window
    (``transform``: the MFT ``Fraunhofer``, or ``FullBandFraunhofer`` on the full
    band), ``M`` the amplitude transmission sampled on the window.
    The unperturbed field passes through exactly on any window, and only
    ``(M - 1)`` outside the window is dropped, so a narrower window is exact
    only for a compactly supported perturbation (not for masks with extended
    regions such as a holder half-plane). On the full Nyquist band of the
    pupil raster (window of ``npup`` lambda/D) ``B F`` is the identity and the
    result equals ``B[M F E]``. A composite pupil-to-pupil
    stage, so it carries ``plane_in`` / ``plane_out`` like a propagator.

    Attributes:
        transform: The Fraunhofer (MFT) or FullBandFraunhofer (FFT) pair, pupil grid ->
            mask-plane window.
        transmission: Mask amplitude transmission on the window, (n, n), rows y; sampled
            at one wavelength, so the stage is monochromatic.
        plane_in: Plane of the incoming field (default pupil).
        plane_out: Plane of the returned field (default pupil).
        row_plan: Indices of the mask rows that vary along x, classified at
            construction when the transmission is concrete and the transform is the
            full-band FFT; ``None`` otherwise (the Babinet form on every row). Valid
            only for the transmission it was classified on: build a new mask with
            ``with_transmission`` to change it.
    """

    transform: Fraunhofer | FullBandFraunhofer
    transmission: Array
    plane_in: PlaneKind = eqx.field(static=True)
    plane_out: PlaneKind = eqx.field(static=True)
    row_plan: Array | None

    def __init__(
        self,
        transform,
        transmission,
        plane_in=PlaneKind.PUPIL,
        plane_out=PlaneKind.PUPIL,
    ):
        """Build the mask and, on the full-band FFT, classify its rows.

        On the full-band FFT a concrete transmission is tested once, by exact
        equality, for rows that are constant along x. On such a row the x transform
        pair is the identity times that constant, so ``__call__`` transforms along y,
        scales those rows, and runs the x FFT, mask and inverse FFT only on the rows
        that vary. The result equals the Babinet form to round-off and ``mask_plane``
        is unchanged. A traced transmission (a mask built inside ``jit``) or a
        non-FFT transform keeps the Babinet form. Differentiating with
        respect to the transmission is exact: the tangent uses the unpruned form.

        Args:
            transform: The Fraunhofer (MFT) or FullBandFraunhofer (FFT) pair.
            transmission: Mask amplitude transmission on the window, (n, n).
            plane_in: Plane of the incoming field.
            plane_out: Plane of the returned field.
        """
        self.transform = transform
        self.transmission = transmission
        self.plane_in = plane_in
        self.plane_out = plane_out
        self.row_plan = None
        if isinstance(transform, FullBandFraunhofer):
            varying = _varying_rows(transmission)
            if varying is not None:
                self.row_plan = jnp.asarray(varying, dtype=jnp.int32)

    def with_transmission(self, transmission):
        """The mask with a new transmission, its rows classified again.

        Replacing ``transmission`` with ``eqx.tree_at`` keeps the old row plan;
        ``__call__`` raises when a concrete transmission then has a varying row the
        plan omits. Inside ``jit`` the transmission is traced and the check cannot
        run, so rebuild the mask before tracing.

        Args:
            transmission: Mask amplitude transmission on the window, (n, n).

        Returns:
            A new ``FocalPlaneMask`` with the same transform and planes.
        """
        return FocalPlaneMask(
            self.transform, transmission, self.plane_in, self.plane_out
        )

    def spectral_breaks_nm(self) -> np.ndarray:
        """The sampled mask is fixed; its transform supplies any breaks.

        Returns:
            Wavelength breaks in nanometers declared by the transform.
        """
        return self.transform.spectral_breaks_nm()

    def __check_init__(self):
        """Validate that the transmission matches the window grid."""
        npix = self.transform.grid_out.shape[0]
        if self.transmission.shape != (npix, npix):
            raise ValueError(
                f"transmission shape {self.transmission.shape} does not match "
                f"the mask-plane window ({npix}, {npix})"
            )
        if self.row_plan is not None and not isinstance(
            self.transform, FullBandFraunhofer
        ):
            raise ValueError(
                "a row plan needs the full-band FFT transform, "
                f"got {type(self.transform).__name__}"
            )

    def _check_mono(self, field):
        if field.spectrum is not None:
            raise ValueError(
                "FocalPlaneMask is sampled at one wavelength; propagate each "
                "wavelength through its own path"
            )

    def varying_rows(self):
        """Number of mask rows that vary along x (``None`` when not pruned).

        Returns:
            The row count of ``row_plan``, or ``None``.
        """
        return None if self.row_plan is None else int(self.row_plan.shape[0])

    def _check_plan(self):
        """Raise when a concrete transmission has a varying row the plan omits.

        The plan is valid while every row outside it is constant along x; it may list
        rows that have since become constant (for example after a cast to a lower
        precision), which only costs time.
        """
        if isinstance(self.transmission, jax.core.Tracer) or isinstance(
            self.row_plan, jax.core.Tracer
        ):
            return
        missing = np.setdiff1d(
            _varying_rows(self.transmission), np.asarray(self.row_plan)
        )
        if missing.size:
            raise ValueError(
                f"rows {missing[:5].tolist()} of the transmission vary along x but are "
                "not in the row plan (the transmission was replaced after "
                "construction); build the mask again with with_transmission"
            )

    def _direct(self, field):
        """``B[M F E]`` on the full band, with the x passes only on varying rows."""
        transform = self.transform
        validate_field(
            field,
            plane=transform.plane_in,
            grid=transform.grid_in,
            context="FocalPlaneMask",
        )
        self._check_plan()
        n = field.data.shape[-1]
        n_full = self.transmission.shape[-1]
        pre = jnp.asarray(ramps(n, n_full)[0], dtype=field.data.dtype)
        g = field.data * pre[:, None] * pre[None, :]
        mask = like(self.transmission, field.data)
        out = _pruned_apply(g, mask, self.row_plan)
        return Field(
            data=jnp.conj(pre)[:, None] * jnp.conj(pre)[None, :] * out,
            grid=field.grid,
            plane=self.plane_out,
            spectrum=field.spectrum,
        )

    def mask_plane(self, field):
        """The field just after the mask, on the mask-plane window (focal).

        Args:
            field: Monochromatic pupil field on the pupil grid of the transform.

        Returns:
            Field on the mask-plane window, in the focal plane, multiplied by the
            transmission.
        """
        self._check_mono(field)
        focal = self.transform.forward(field)
        return Field(
            data=focal.data * self.transmission,
            grid=focal.grid,
            plane=focal.plane,
            spectrum=focal.spectrum,
        )

    def adjoint(self, field):
        """The weighted adjoint of ``__call__``: the mask with a conjugate transmission.

        ``__call__`` is ``B[M F E]`` on the full band and ``E + B[(M - 1) F E]`` in
        general, with ``B`` the adjoint of ``F``, so the adjoint swaps ``M`` for its
        conjugate. The conjugate has the same constant rows, so the row plan
        stays valid.

        Args:
            field: Monochromatic pupil field on the pupil grid of the transform.

        Returns:
            Field on the same pupil grid, in the plane_in plane.
        """
        conjugate = eqx.tree_at(
            lambda mask: mask.transmission, self, jnp.conj(self.transmission)
        )
        out = conjugate(field)
        return Field(
            data=out.data, grid=out.grid, plane=self.plane_in, spectrum=out.spectrum
        )

    def __call__(self, field):
        """Return the field arriving at the Lyot plane (same pupil grid).

        Args:
            field: Monochromatic pupil field on the pupil grid of the transform.

        Returns:
            Field at the Lyot plane on the same pupil grid, in the plane_out plane.
        """
        self._check_mono(field)
        if self.row_plan is not None:
            return self._direct(field)
        focal = self.transform.forward(field)
        perturbation = Field(
            data=focal.data * (self.transmission - like(1.0, focal.data)),
            grid=focal.grid,
            plane=focal.plane,
            spectrum=focal.spectrum,
        )
        returned = self.transform.backward(perturbation)
        return Field(
            data=field.data + returned.data,
            grid=field.grid,
            plane=self.plane_out,
            spectrum=field.spectrum,
        )


class BandLimitedRoundMask(eqx.Module):
    """A round band-limited occulter with an optional layout of override regions.

    Amplitude (electric-field) transmission, real and non-negative, after
    Krist et al.'s band-limited design, truncated at ``clip``::

        t(r) = 1 - (2 J1(s) / s)**2,  s = clip(sigma * r, tiny, clip),  t(0) = 0

    (Krist et al. give the intensity transmission; the amplitude lacks the
    outer square.) ``regions`` are then applied in order, each an open box
    ``(x_lo, x_hi, y_lo, y_hi, amplitude)`` in arcsec relative to the mask
    center, ``None`` meaning unbounded on that side: for example neutral
    density squares and opaque or glass edges. Later regions override earlier
    ones. Coordinates are in the mask-plane frame (x right, y up).

    Attributes:
        sigma_per_arcsec: Band-limit parameter sigma in 1/arcsec.
        clip: Value of ``sigma * r`` at which the profile is truncated
            (default: the second zero of J1).
        regions: Rectangular override regions, in application order.
        center_arcsec: ``(x, y)`` mask center in arcsec.
    """

    sigma_per_arcsec: float = eqx.field(static=True)
    clip: float = eqx.field(static=True, default=J1_SECOND_ZERO)
    regions: tuple = eqx.field(static=True, default=(), converter=tuple)
    center_arcsec: tuple[float, float] = eqx.field(
        static=True, default=(0.0, 0.0), converter=tuple
    )

    def __check_init__(self):
        """Validate the profile parameters and region layout."""
        if not self.sigma_per_arcsec > 0 or not self.clip > 0:
            raise ValueError(
                "sigma_per_arcsec and clip must be positive, got "
                f"{self.sigma_per_arcsec} and {self.clip}"
            )
        if len(self.center_arcsec) != 2:
            raise ValueError(f"center_arcsec must be (x, y), got {self.center_arcsec}")
        for region in self.regions:
            if len(region) != 5:
                raise ValueError(
                    "each region must be (x_lo, x_hi, y_lo, y_hi, amplitude), "
                    f"got {region}"
                )

    def transmission(self, x_arcsec, y_arcsec):
        """Amplitude transmission at mask-plane positions (host-side NumPy).

        Args:
            x_arcsec: x positions in arcsec (broadcast against ``y_arcsec``).
            y_arcsec: y positions in arcsec.

        Returns:
            The real amplitude transmission, float64, broadcast shape.
        """
        from scipy.special import j1

        xr = np.asarray(x_arcsec, dtype=float) - self.center_arcsec[0]
        yr = np.asarray(y_arcsec, dtype=float) - self.center_arcsec[1]
        xr, yr = np.broadcast_arrays(xr, yr)
        r = np.sqrt(xr**2 + yr**2)
        s = np.clip(self.sigma_per_arcsec * r, np.finfo(float).tiny, self.clip)
        t = np.array(1.0 - (2.0 * j1(s) / s) ** 2)
        t[r == 0] = 0.0
        for x_lo, x_hi, y_lo, y_hi, amplitude in self.regions:
            inside = np.ones(t.shape, dtype=bool)
            for value, lo, hi in ((xr, x_lo, x_hi), (yr, y_lo, y_hi)):
                if lo is not None:
                    inside &= value > lo
                if hi is not None:
                    inside &= value < hi
            t[inside] = amplitude
        return t
