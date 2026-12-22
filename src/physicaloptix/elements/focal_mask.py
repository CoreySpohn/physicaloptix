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
from hwoutils import leaves
from hwoutils.constants import arcsec2mas, mas2arcsec
from hwoutils.kernels import cardinal_cubic
from hwoutils.leaves import as_float_leaf, optional
from hwoutils.precision import float_dtype, like, precision_of
from jax.custom_derivatives import SymbolicZero
from jaxtyping import Array
from optixstuff import Outline, Segment
from optixstuff.grids import PixelGrid

from physicaloptix.core import (
    AbstractChromaticOp,
    ChromaticTable,
    Field,
    LinearStage,
    PlaneKind,
    validate_field,
)
from physicaloptix.core.stage import is_field_linear, stage_norm_bound
from physicaloptix.elements.base import any_by_rows, stage_label
from physicaloptix.phasors import opd_phasor
from physicaloptix.transforms import Fraunhofer, FullBandFraunhofer
from physicaloptix.transforms.fullband import ramps

__all__ = [
    "BandLimitedRoundMask",
    "FocalPlaneMask",
    "MaskBasis",
    "MaskModes",
    "MaskRegion",
    "ParametricFocalMask",
    "mask_basis",
    "mask_window",
    "select_mask_transform",
]

# Second positive zero of the Bessel function J1: the round band-limited
# profile is truncated there, after its first sidelobe.
J1_SECOND_ZERO = 7.015586669815619
# Chebyshev fit of J1(s) / s used by the traced profile: range and degree.
_J1_FIT_MAX = 8.0
_J1_FIT_DEGREE = 24


def mask_window(pupil_grid, oversample, *, frame, extent_lod=None):
    """The mask-plane window grid for a pupil grid.

    Args:
        pupil_grid: The pupil grid (``npix`` samples spanning ``npix * dx``).
        oversample: Window samples per lambda/D (a pitch of ``1 / oversample``).
        frame: Primary frame defining the mask-plane lambda/D unit.
        extent_lod: Full window width in lambda/D; ``None`` is the pupil
            raster's full Nyquist band, ``1 / pupil_grid.step`` lambda/D.

    Returns:
        The focal ``PixelGrid`` of the window.

    Raises:
        ValueError: The window holds fewer than two samples along an axis.
    """
    extent = 1.0 / pupil_grid.step if extent_lod is None else extent_lod
    n_mask = round(extent * oversample)
    if n_mask < 2:
        raise ValueError(
            f"mask-plane window of {extent} lambda/D at {oversample} "
            "samples per lambda/D holds fewer than two samples"
        )
    return PixelGrid.focal(n_mask, 1.0 / oversample, frame)


def select_mask_transform(pupil_grid, window, oversample, mask_transform="auto"):
    """The transform pair from the pupil grid to the mask-plane window.

    Args:
        pupil_grid: The pupil grid.
        window: The window grid from ``mask_window``.
        oversample: The window samples per lambda/D used to build it.
        mask_transform: ``"auto"`` (FFT on the full band, MFT otherwise),
            ``"fft"`` (full band only) or ``"mft"`` (any window).

    Returns:
        A ``FullBandFraunhofer`` or a ``Fraunhofer`` (sampling gate "raise").

    Raises:
        ValueError: ``mask_transform`` is unknown, or ``"fft"`` is requested
            for a window that does not match an integer-padded full band.
    """
    if mask_transform not in ("auto", "fft", "mft"):
        raise ValueError(
            f"mask_transform must be auto, fft or mft, got {mask_transform!r}"
        )
    padding, remainder = divmod(window.shape[0], pupil_grid.shape[0])
    if mask_transform != "mft" and padding and not remainder:
        fft = FullBandFraunhofer(pupil_grid, window.frame, padding)
        # The reciprocal pitch of an ordinary pupil size carries roundoff.
        if fft.grid_out.same_registration(window):
            return fft
    if mask_transform == "fft":
        raise ValueError(
            "mask_transform='fft' needs the full-band window with integer "
            f"pupil padding; use 'mft' for this window at oversample {oversample}"
        )
    return Fraunhofer(pupil_grid, window, on_undersampled="raise")


def _varying_rows(transmission):
    """Rows that differ along x, or ``None`` for a traced transmission."""
    if isinstance(transmission, jax.core.Tracer):
        return None
    values = np.asarray(transmission)
    return np.flatnonzero(np.any(values != values[:, :1], axis=1))


def _pruned_core(g, mask, rows):
    """``B[M F g]`` on the full band with the x passes only on the rows listed.

    The transforms run along the last axis, which is contiguous in memory, on the
    transposed pupil field: the y transform of the ``n`` pupil columns, the mask, and
    the inverse y transform. A row of the mask that is constant along x multiplies its
    y frequency by a scalar and needs no x transform; the rows listed get the x pair
    (the zero-padded transform, the mask row, the inverse). ``rows=None`` lists every
    row.
    """
    n = g.shape[-1]
    n_full = mask.shape[-1]
    tall = jnp.fft.fft(g.T, n=n_full, axis=-1)
    if rows is None:
        wide = jnp.fft.fft(tall, n=n_full, axis=0)
        z = jnp.fft.ifft(wide * mask.T, axis=0)[:n]
    else:
        z = tall * mask[:, 0]
        x_pass = jnp.fft.fft(tall[:, rows].T, n=n_full, axis=-1)
        x_pass = jnp.fft.ifft(x_pass * mask[rows], axis=-1)[:, :n]
        z = z.at[:, rows].set(x_pass.T, unique_indices=True, indices_are_sorted=True)
    return jnp.fft.ifft(z, axis=-1)[:, :n].T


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
        tangent = tangent + _pruned_core(g, dmask, None)
    return out, tangent


_pruned_apply.defjvp(_pruned_apply_jvp, symbolic_zeros=True)


class FocalPlaneMask(LinearStage):
    """Pupil -> focal-plane mask -> Lyot pupil, in the Babinet form.

    ``__call__`` returns ``E + B[(M - 1) F E]``: ``F`` / ``B`` are the
    continuous-FT pair between the pupil grid and the mask-plane window
    (``transform``: the MFT ``Fraunhofer``, or ``FullBandFraunhofer`` on the full
    band), ``M`` the amplitude transmission sampled on the window.
    Only ``(M - 1)`` outside the window is dropped, so a narrower window is exact
    only for a compactly supported perturbation (not for masks with extended
    regions such as a holder half-plane). On the full Nyquist band of the
    pupil raster (window of ``npup`` lambda/D) ``B F`` is the identity and the
    result equals ``B[M F E]``, evaluated by two FFTs. A transparent full-band
    mask therefore returns the input to round-off, about 7e-7 relative in
    complex64, not bit for bit. A composite pupil-to-pupil
    stage, so it carries ``plane_in`` / ``plane_out`` like a propagator.

    The Babinet form is the definition. On the full band it is evaluated as ``B[M F E]``
    by one-dimensional FFT passes over the pupil columns, without the zero-padded
    two-dimensional transform. ``plan`` can set ``row_plan``, a mode that runs the x
    passes only on the rows that vary along x (the declared structure ``varying_rows``)
    and multiplies the constant rows by their scalar; the result equals the Babinet form
    to round-off, and differentiating with respect to the transmission is exact.

    Attributes:
        field_linear: The mask and both transforms are linear in the field.
        preserves_spectrum: The stage keeps the incident spectrum.
        transform: The Fraunhofer (MFT) or FullBandFraunhofer (FFT) pair, pupil grid ->
            mask-plane window.
        transmission: Mask amplitude transmission on the window, (n, n), rows y; sampled
            at one wavelength, so the stage is monochromatic.
        plane_in: Plane of the incoming field (default pupil).
        plane_out: Plane of the returned field (default pupil).
        row_plan: Mode set by ``plan`` on the full-band FFT: indices of the mask rows
            that vary along x; ``None`` (default) is the Babinet form on every row. Rows
            outside the plan must stay constant along x: ``prepare`` raises when a row
            outside it varies.
        guard: Set by ``prepare``: a float scalar that is zero when the row plan
            holds. It is added to the output, so the check is evaluated before the
            result is used, and an error mode that returns NaN instead of raising
            poisons the result.
    """

    field_linear = True
    preserves_spectrum = True
    transform: Fraunhofer | FullBandFraunhofer
    transmission: Array
    plane_in: PlaneKind = eqx.field(static=True)
    plane_out: PlaneKind = eqx.field(static=True)
    row_plan: Array | None
    guard: Array | None

    def _field_linearity_valid(self):
        """Both directions of the built-in Fourier pair are field-linear."""
        return type(self.transform) in (Fraunhofer, FullBandFraunhofer) and (
            self.guard is None
            or (
                not isinstance(self.guard, jax.core.Tracer)
                and self.guard.shape == ()
                and self.guard.item() == 0
            )
        )

    @property
    def norm_bound(self):
        """Energy gain bound for the masked full band or the Babinet sum."""
        if not is_field_linear(self):
            return None
        transmission = self.transmission
        magnitude = jnp.max(
            jnp.abs(transmission.astype(jnp.result_type(transmission, 0.0)))
        )
        if type(self.transform) is FullBandFraunhofer:
            return magnitude
        gain = stage_norm_bound(self.transform)
        # For C = F / sqrt(p), [sqrt(I-C* C), C] is an isometry.
        # Compressing diag(I, M) by it gives I+C*(M-I)C. The Babinet map
        # is p times this compression plus (1-p)I.
        p = jnp.maximum(1.0, gain**2)
        compression = p * jnp.maximum(1.0, magnitude)
        babinet = 1.0 + gain**2 * jnp.max(jnp.abs(self.transmission - 1.0))
        return jnp.minimum(compression + (p - 1.0), babinet)

    def __init__(
        self,
        transform,
        transmission,
        plane_in=PlaneKind.PUPIL,
        plane_out=PlaneKind.PUPIL,
        row_plan=None,
        guard=None,
    ):
        """Build the mask.

        Args:
            transform: The Fraunhofer (MFT) or FullBandFraunhofer (FFT) pair.
            transmission: Mask amplitude transmission on the window, (n, n).
            plane_in: Plane of the incoming field.
            plane_out: Plane of the returned field.
            row_plan: Indices of the rows that vary along x (full-band FFT only), or
                ``None`` for the Babinet form.
            guard: The check scalar ``prepare`` sets; leave unset.
        """
        self.transform = transform
        self.transmission = transmission
        self.plane_in = plane_in
        self.plane_out = plane_out
        self.row_plan = None if row_plan is None else jnp.asarray(row_plan, jnp.int32)
        self.guard = None if guard is None else jnp.asarray(guard)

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
        """Declared structure: the rows of the transmission that vary along x.

        Returns:
            Row indices, or ``None`` for a traced transmission or a transform other
            than the full-band FFT.
        """
        if not isinstance(self.transform, FullBandFraunhofer):
            return None
        return _varying_rows(self.transmission)

    def prepare(self, name=None):
        """The mask with its row plan checked, for repeated calls.

        Runs inside ``jit`` and under ``grad``: when a row outside the plan varies along
        x the error is raised by ``eqx.error_if`` at run time.

        Args:
            name: The stage name in its path, so an error names the stage to declare
                free.

        Returns:
            The mask with ``guard`` set from the check (a scalar, so no per-node copy
            of the transmission is made).
        """
        if self.row_plan is None:
            return self
        rows = jnp.zeros(self.transmission.shape[0], bool).at[self.row_plan].set(True)
        outside = any_by_rows(
            lambda idx, t: jnp.any(t != t[:, :1], axis=1) & ~rows[idx],
            self.transmission,
        )
        guard = eqx.error_if(
            as_float_leaf(0.0),
            outside,
            "a mask row outside the row plan varies along x (the transmission "
            f"changed after planning); plan again with {stage_label(name)} declared "
            "free",
        )
        return FocalPlaneMask(
            self.transform,
            self.transmission,
            self.plane_in,
            self.plane_out,
            self.row_plan,
            guard,
        )

    def _direct(self, field):
        """``B[M F E]`` on the full band, with the x passes only on the planned rows."""
        transform = self.transform
        validate_field(
            field,
            plane=transform.plane_in,
            grid=transform.grid_in,
            context="FocalPlaneMask",
        )
        n = field.data.shape[-1]
        n_full = self.transmission.shape[-1]
        pre = jnp.asarray(ramps(n, n_full)[0], dtype=field.data.dtype)
        g = field.data * pre[:, None] * pre[None, :]
        mask = like(self.transmission, field.data)
        out = _pruned_apply(g, mask, self.row_plan)
        if self.guard is not None:
            out = out + self.guard.astype(out.real.dtype)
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

    def adjoint(self, field, template=None):
        """The weighted adjoint of ``__call__``: the mask with a conjugate transmission.

        ``__call__`` is ``B[M F E]`` on the full band and ``E + B[(M - 1) F E]`` in
        general, with ``B`` the adjoint of ``F``, so the adjoint swaps ``M`` for its
        conjugate. The conjugate has the same constant rows, so a row plan stays valid.

        Args:
            field: Monochromatic pupil field on the pupil grid of the transform.
            template: Unused; the adjoint is direct.

        Returns:
            Field on the same pupil grid, in the plane_in plane.
        """
        validate_field(
            field,
            plane=self.plane_out,
            grid=self.transform.grid_in,
            context="FocalPlaneMask.adjoint",
        )
        conjugate = eqx.tree_at(
            lambda mask: mask.transmission, self, jnp.conj(self.transmission)
        )
        entering = Field(
            data=field.data,
            grid=field.grid,
            plane=self.transform.plane_in,
            spectrum=field.spectrum,
        )
        out = conjugate(entering)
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
        if type(self.transform) is FullBandFraunhofer:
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


def _j1_over_s_table():
    """Chebyshev coefficients of ``J1(s) / s`` on ``[0, _J1_FIT_MAX]`` (host)."""
    from numpy.polynomial import chebyshev
    from scipy.special import j1

    def target(u):
        s = 0.5 * _J1_FIT_MAX * (u + 1.0)
        return np.where(s == 0.0, 0.5, j1(s) / np.where(s == 0.0, 1.0, s))

    return chebyshev.chebinterpolate(target, _J1_FIT_DEGREE)


_J1_COEFFS = _j1_over_s_table()
_SERIES_MAX_S = 0.2  # series of 1 - (2 J1(s) / s)**2 in s**2; first dropped term 1e-16


def _j1_over_s(s):
    """``J1(s) / s`` for ``0 <= s <= _J1_FIT_MAX``, traced (Clenshaw recurrence).

    A fixed Chebyshev fit, so value and every derivative are smooth polynomials
    at the working precision: ``bessel_jn`` overflows in float32, returns NaN at
    tiny arguments and has a wrong second derivative below about 0.5.
    """
    coeffs = like(_J1_COEFFS, s)
    u = (2.0 / _J1_FIT_MAX) * s - 1.0
    b1 = jnp.zeros_like(s)
    b2 = jnp.zeros_like(s)
    for k in range(len(_J1_COEFFS) - 1, 0, -1):
        b1, b2 = 2.0 * u * b1 - b2 + coeffs[k], b1
    return u * b1 - b2 + coeffs[0]


def _winding(x, y, loops):
    """Winding number of closed polygonal loops about each point (traced).

    Counterclockwise loops count +1 and clockwise loops -1, so an outline with
    a hole winds zero inside the hole. Edges that cross the row of a point to its
    right are counted with their sign (Sunday 2001), in 64 bits where the process has
    them, because edges can be far longer than the distance of a point to them.
    A loop holds the points on its left and lower edges and not those on its right
    and upper ones, so loops that share an edge neither overlap nor leave a gap.
    """
    wide = float_dtype()
    x, y = x.astype(wide), y.astype(wide)

    def step(total, edge):
        (x0, y0), (x1, y1) = edge
        left = (x1 - x0) * (y - y0) - (x - x0) * (y1 - y0)
        up = (y0 <= y) & (y < y1) & (left > 0)
        down = (y1 <= y) & (y < y0) & (left < 0)
        return total + up.astype(jnp.int32) - down.astype(jnp.int32), None

    total = jnp.zeros(x.shape, jnp.int32)
    for loop in loops:
        loop = loop.astype(wide)
        total, _ = jax.lax.scan(step, total, (loop, jnp.roll(loop, -1, axis=0)))
    return total


class MaskRegion(eqx.Module):
    """A region of the focal-plane mask with one amplitude, bounded by an outline.

    The region covers the transmitting side of the outline, so a counterclockwise
    outer loop with clockwise inner loops is a region with holes. Edges are hard:
    the traced profile is piecewise constant across them, with no derivative
    in the coordinates there. A loop holds its left and lower edges and not its right
    and upper ones, so a sample on one edge of a box can differ from its mirror image.

    Attributes:
        outline: Boundary loops in mas, relative to the mask centre.
        amplitude: Amplitude transmission inside the outline (a traced leaf).
    """

    outline: Outline
    amplitude: Array = eqx.field(converter=as_float_leaf)

    def __check_init__(self):
        """Require a focal outline in mas."""
        if self.outline.unit != "mas":
            raise ValueError(
                f"a mask region needs an outline in mas, got {self.outline.unit!r}"
            )

    @classmethod
    def box(
        cls, x_lo_mas, x_hi_mas, y_lo_mas, y_hi_mas, amplitude, *, frame="focal_mask"
    ):
        """A rectangle (mas, relative to the mask centre) as a counterclockwise outline.

        Args:
            x_lo_mas: Left edge in mas.
            x_hi_mas: Right edge in mas.
            y_lo_mas: Lower edge in mas.
            y_hi_mas: Upper edge in mas.
            amplitude: Amplitude transmission inside.
            frame: Frame name of the outline.

        Returns:
            The region.
        """
        corners = (
            (x_lo_mas, y_lo_mas),
            (x_hi_mas, y_lo_mas),
            (x_hi_mas, y_hi_mas),
            (x_lo_mas, y_hi_mas),
        )
        loop = [Segment(corners[i], corners[(i + 1) % 4]) for i in range(4)]
        outline = Outline.from_loops([loop], unit="mas", frame=frame)
        return cls(outline=outline, amplitude=amplitude)


class BandLimitedRoundMask(eqx.Module):
    """A round band-limited occulter with an optional layout of override regions.

    Amplitude (electric-field) transmission, real and non-negative, after
    Krist et al.'s band-limited design, truncated at ``clip``::

        t(r) = 1 - (2 J1(s) / s)**2,  s = clip(sigma * r, tiny, clip),  t(0) = 0

    (Krist et al. give the intensity transmission; the amplitude lacks the
    outer square.) ``regions`` are then applied in order, each a
    ``MaskRegion`` (an outline in mas relative to the mask center and one
    amplitude): for example neutral density squares and opaque or glass
    edges. Later regions override earlier ones. Coordinates are in the
    mask-plane frame (x right, y up). The profile is traced: it is evaluated by
    JAX at continuous coordinates, differentiable in them and in the region
    amplitudes. The center is static; the star-to-mask offset is pointing's.

    Attributes:
        sigma_per_arcsec: Band-limit parameter sigma in 1/arcsec.
        clip: Value of ``sigma * r`` at which the profile is truncated
            (default: the second zero of J1).
        regions: Override regions, in application order.
        center_arcsec: ``(x, y)`` mask center in arcsec.
    """

    sigma_per_arcsec: float = eqx.field(static=True)
    clip: float = eqx.field(static=True, default=J1_SECOND_ZERO)
    regions: tuple = eqx.field(default=(), converter=tuple)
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
        if self.clip > _J1_FIT_MAX:
            raise ValueError(f"clip must not exceed {_J1_FIT_MAX}, got {self.clip}")
        if len(self.center_arcsec) != 2:
            raise ValueError(f"center_arcsec must be (x, y), got {self.center_arcsec}")
        for region in self.regions:
            if not isinstance(region, MaskRegion):
                raise ValueError(f"each region must be a MaskRegion, got {region!r}")

    def transmission(self, x_arcsec, y_arcsec):
        """Amplitude transmission at mask-plane positions (traced JAX).

        Args:
            x_arcsec: x positions in arcsec (broadcast against ``y_arcsec``).
            y_arcsec: y positions in arcsec.

        Returns:
            The real amplitude transmission at the working precision, broadcast
            shape.
        """
        x = jnp.asarray(x_arcsec)
        y = jnp.asarray(y_arcsec)
        dtype = precision_of((self, x, y))
        xr = x.astype(dtype) - self.center_arcsec[0]
        yr = y.astype(dtype) - self.center_arcsec[1]
        xr, yr = jnp.broadcast_arrays(xr, yr)
        r2 = xr**2 + yr**2
        origin = r2 == 0
        r = jnp.sqrt(jnp.where(origin, jnp.ones((), dtype), r2))
        s = jnp.clip(
            self.sigma_per_arcsec * r,
            jnp.finfo(dtype).tiny,
            jnp.asarray(self.clip, dtype),
        )
        bessel = 1.0 - (2.0 * _j1_over_s(s)) ** 2
        # Near the centre the profile is a smooth series in s**2 = sigma**2 r2
        # (no square root), so value, gradient and Hessian are exact there,
        # including the Hessian sigma**2 / 2 times the identity at the centre.
        s2 = (self.sigma_per_arcsec * self.sigma_per_arcsec) * r2
        series = s2 * (
            0.25
            - s2
            * (
                5.0 / 192.0
                - s2 * (7.0 / 4608.0 - s2 * (7.0 / 122880.0 - s2 * (11.0 / 7372800.0)))
            )
        )
        small = s2 < min(_SERIES_MAX_S, self.clip) ** 2
        t = jnp.where(small, series, bessel)
        for region in self.regions:
            loops = region.outline.boundary()
            # Only the side of an edge is decided in 64 bits. The amplitude keeps dtype.
            mas = [axis.astype(float_dtype()) * arcsec2mas for axis in (xr, yr)]
            inside = _winding(*mas, loops) > 0
            t = jnp.where(inside, region.amplitude.astype(dtype), t)
        return t

    def window_extent_arcsec(self):
        """Full width of a square mask-plane window that covers every region.

        The window is centered on the optical axis, the mask on ``center_arcsec``.
        A Babinet window narrower than this drops part of a region, silently
        leaving it at the unit transmission.

        Returns:
            The full window width in arcsec (zero without regions).
        """
        half = 0.0
        for region in self.regions:
            (x0, x1), (y0, y1) = np.asarray(region.outline.support.values)
            for edge, c in ((x0, 0), (x1, 0), (y0, 1), (y1, 1)):
                half = max(half, abs(edge * mas2arcsec + self.center_arcsec[c]))
        return 2.0 * half

    def window_extent_lod(self, lambda_over_d_arcsec):
        """``window_extent_arcsec`` in lambda/D, the ``extent_lod`` of ``mask_window``.

        Args:
            lambda_over_d_arcsec: One lambda/D in arcsec at the mask-plane scale.

        Returns:
            The full window width in lambda/D.
        """
        return self.window_extent_arcsec() / lambda_over_d_arcsec


class MaskModes(eqx.Module):
    """Compact angular basis for fractional amplitude and optical path difference.

    Attributes:
        half_width_arcsec: Half width of the square support about the mask center.
        radial: Number of even radial cubic splines.
        tensor_per_axis: Number of cubic splines on each Cartesian axis.
        radial_extent_arcsec: Outer radius of the radial modes. Defaults to the
            half width of the square.
        opd: Include an optical path difference in nanometers.
    """

    half_width_arcsec: float = eqx.field(static=True, converter=float)
    radial: int = eqx.field(static=True, default=8)
    tensor_per_axis: int = eqx.field(static=True, default=10)
    radial_extent_arcsec: float | None = eqx.field(
        static=True, default=None, converter=lambda v: None if v is None else float(v)
    )
    opd: bool = eqx.field(static=True, default=False, converter=bool)

    def __check_init__(self):
        """Require nonnegative counts, nonempty support and a contained radial disk."""
        for name in ("radial", "tensor_per_axis"):
            count = getattr(self, name)
            if not isinstance(count, (int, np.integer)) or count < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.radial == self.tensor_per_axis == 0:
            raise ValueError("at least one mask mode is required")
        if not (np.isfinite(self.half_width_arcsec) and self.half_width_arcsec > 0):
            raise ValueError("half_width_arcsec must be finite and positive")
        if self.radial_extent_arcsec is not None and not (
            0 < self.radial_extent_arcsec <= self.half_width_arcsec
        ):
            raise ValueError("radial_extent_arcsec must lie in (0, half_width_arcsec]")


class MaskBasis(eqx.Module):
    """Fixed angular modes sampled independently on each wavelength grid.

    The first radial coefficients multiply the circular modes. Tensor index
    ``radial + ky * tensor_per_axis + kx`` pairs row spline ``ky`` with column
    spline ``kx``. Each underlying continuous spline has unit peak. Immutable
    host tables keep all samples outside the differentiable pytree leaves.

    Attributes:
        modes: Choice of angular functions.
        center_arcsec: Mask center in (x, y) order.
        wavelengths_nm: Wavelength of each sampling grid in nanometers.
        rows: Sorted row indices on which any mode has nonzero support per node.
    """

    modes: MaskModes = eqx.field(static=True)
    center_arcsec: tuple[float, float] = eqx.field(static=True)
    wavelengths_nm: tuple[float, ...] = eqx.field(static=True)
    _radial: "leaves.HostTable" = eqx.field(static=True)
    _tensor_y: "leaves.HostTable" = eqx.field(static=True)
    _tensor_x: "leaves.HostTable" = eqx.field(static=True)
    rows: tuple[tuple[int, ...], ...] = eqx.field(static=True)

    def __init__(
        self, modes, center_arcsec, wavelengths_nm, radial, tensor_y, tensor_x, rows
    ):
        """Store fixed samples and declared support for a set of angular grids.

        Args:
            modes: Basis definition shared by all nodes.
            center_arcsec: Mask center in (x, y) order.
            wavelengths_nm: Wavelength of each grid in nanometers.
            radial: Radial maps with axes (node, mode, row, column).
            tensor_y: Row factors with axes (node, mode, row).
            tensor_x: Column factors with axes (node, mode, column).
            rows: Indices of rows with any nonzero mode at each node.
        """
        self.modes = modes
        self.center_arcsec = tuple(center_arcsec)
        self.wavelengths_nm = tuple(wavelengths_nm)
        self._radial = leaves.HostTable(radial)
        self._tensor_y = leaves.HostTable(tensor_y)
        self._tensor_x = leaves.HostTable(tensor_x)
        self.rows = tuple(tuple(indices) for indices in rows)

    def __check_init__(self):
        """Validate the table axes and the declared support of the stored samples."""
        wavelengths = self.wavelengths_nm
        if not all(np.isfinite(w) and w > 0 for w in wavelengths):
            raise ValueError("wavelengths_nm must be finite and positive")
        radial, tensor_y, tensor_x = self.radial, self.tensor_y, self.tensor_x
        for name, samples, ndim, count in (
            ("radial", radial, 4, self.modes.radial),
            ("tensor_y", tensor_y, 3, self.modes.tensor_per_axis),
            ("tensor_x", tensor_x, 3, self.modes.tensor_per_axis),
        ):
            if samples.ndim != ndim:
                raise ValueError(f"{name} sample shape must have {ndim} dimensions")
            if samples.shape[0] != len(wavelengths):
                raise ValueError(f"{name} node count must match wavelengths_nm")
            if samples.shape[1] != count:
                raise ValueError(f"{name} mode count must match MaskModes")
        n = radial.shape[-1]
        if not radial.shape[-2] == tensor_y.shape[-1] == tensor_x.shape[-1] == n:
            raise ValueError("radial and tensor samples must share a square window")
        if len(self.rows) != len(wavelengths):
            raise ValueError("rows must have one entry per node")
        for q, (declared, active) in enumerate(
            zip(self.rows, _sampled_rows(radial, tensor_y, tensor_x), strict=True)
        ):
            if any(
                isinstance(i, bool)
                or not isinstance(i, (int, np.integer))
                or not 0 <= i < n
                for i in declared
            ):
                raise ValueError(f"rows for node {q} must contain in-range integers")
            if tuple(sorted(set(declared))) != declared:
                raise ValueError(f"rows for node {q} must be sorted and unique")
            missing = set(active).difference(declared)
            if missing:
                raise ValueError(
                    f"rows for node {q} miss active rows {sorted(missing)}"
                )

    @property
    def radial(self) -> np.ndarray:
        """Read-only host radial samples with axes (node, mode, row, column)."""
        return self._radial.values.view()

    @property
    def tensor_y(self) -> np.ndarray:
        """Read-only host row spline samples with axes (node, mode, row)."""
        return self._tensor_y.values.view()

    @property
    def tensor_x(self) -> np.ndarray:
        """Read-only host column spline samples with axes (node, mode, column)."""
        return self._tensor_x.values.view()

    @property
    def size(self) -> int:
        """Number of coefficients in one angular map."""
        return self.modes.radial + self.modes.tensor_per_axis**2

    def map(self, coeffs, node: int) -> Array:
        """Evaluate a coefficient-weighted map on a node.

        Args:
            coeffs: Radial and row-major tensor coefficients.
            node: Concrete Python int indexing the wavelength tuple.

        Returns:
            Weighted samples in (row, column) order.

        Raises:
            TypeError: The node index is not a concrete Python int.
        """
        if type(node) is not int:
            raise TypeError("node must be a concrete Python int")
        coeffs = jnp.asarray(coeffs)
        nr = self.modes.radial
        nt = self.modes.tensor_per_axis
        if nr:
            radial = jnp.einsum(
                "r,ryx->yx", coeffs[:nr], like(self.radial[node], coeffs)
            )
            if not nt:
                return radial
        weights = coeffs[nr:].reshape(nt, nt)
        by_row = jnp.einsum("ij,jx->ix", weights, like(self.tensor_x[node], coeffs))
        tensor = jnp.einsum("iy,ix->yx", like(self.tensor_y[node], coeffs), by_row)
        return radial + tensor if nr else tensor


def _sampled_rows(radial, tensor_y, tensor_x):
    """Rows with a nonzero radial sample or a nonzero tensor product per node."""
    support = np.any(radial != 0, axis=(1, 3))
    support |= (
        np.any(tensor_y != 0, axis=1) & np.any(tensor_x != 0, axis=(1, 2))[:, None]
    )
    return tuple(tuple(np.flatnonzero(row).tolist()) for row in support)


def mask_basis(
    modes, axes_arcsec, wavelengths_nm, *, center_arcsec=(0.0, 0.0), dtype=None
) -> MaskBasis:
    """Sample fixed splines at the pixel centers of each angular grid on the host.

    Args:
        modes: Angular basis definition.
        axes_arcsec: One square grid axis per wavelength, in arcseconds.
        wavelengths_nm: Wavelengths of the grids in nanometers.
        center_arcsec: Mask center in (x, y) order, in arcseconds.
        dtype: Float32 or float64 for the stored samples. Defaults to the
            current working precision. Spline evaluation uses host float64.

    Returns:
        Sampled basis with separable Cartesian factors and declared support rows.
    """
    try:
        dtype = float_dtype() if dtype is None else jnp.dtype(dtype)
    except TypeError as error:
        raise ValueError("dtype must be float32 or float64") from error
    if dtype not in (np.float32, np.float64):
        raise ValueError("dtype must be float32 or float64")
    wavelengths = tuple(float(w) for w in wavelengths_nm)
    axes = np.asarray(axes_arcsec, dtype=np.float64)
    if axes.ndim != 2 or len(axes) != len(wavelengths) or not axes.size:
        raise ValueError("need one nonempty 1D axis of equal length per wavelength")
    center = tuple(float(v) for v in center_arcsec)
    if len(center) != 2:
        raise ValueError("center_arcsec must contain (x, y)")
    h = modes.half_width_arcsec
    nr, nt = modes.radial, modes.tensor_per_axis
    step = 2 * h / (nt + 3)
    centers = -h + (2 + np.arange(nt)) * step

    def factors(axis):
        samples = (3 / 2) * cardinal_cubic(
            (axis[:, None, :] - centers[None, :, None]) / step, xp=np
        )
        return np.where(np.abs(axis[:, None, :]) < h, samples, 0).astype(dtype)

    x = axes - center[0]
    y = axes - center[1]
    bx, by = factors(x), factors(y)
    q, n = axes.shape
    radial = np.empty((q, nr, n, n), dtype=dtype)
    if nr:
        extent = modes.radial_extent_arcsec or h
        s = extent / (nr + 1)
        for node in range(q):
            r = np.hypot(x[node], y[node, :, None])
            for j in range(nr):
                values = (3 / 2) * cardinal_cubic(r / s - j, xp=np)
                # Only the first off-center spline has a reflected tail at r >= 0.
                if j == 1:
                    values += (3 / 2) * cardinal_cubic(r / s + j, xp=np)
                radial[node, j] = np.where(r < extent, values, 0)
    rows = _sampled_rows(radial, by, bx)
    return MaskBasis(modes, center, wavelengths, radial, by, bx, rows)


_DEFAULT_OPD = object()


class ParametricFocalMask(AbstractChromaticOp):
    """Chromatic design transmission with shared angular gain and phase modes.

    Attributes:
        design: One sampled focal-plane mask per wavelength.
        basis: Fixed mode samples on the design grids.
        amplitude: Fractional field-amplitude coefficients.
        opd_nm: Optical path coefficients in nanometers when phase modes are enabled.
    """

    design: ChromaticTable
    basis: MaskBasis
    amplitude: Array = eqx.field(converter=as_float_leaf)
    opd_nm: Array | None = eqx.field(converter=optional(as_float_leaf))

    def __init__(self, design, basis, amplitude=None, opd_nm=_DEFAULT_OPD):
        """Build a stage with zero initial perturbation by default.

        Args:
            design: Table of focal-plane masks.
            basis: Angular modes sampled on the corresponding grids.
            amplitude: Optional initial fractional amplitude coefficients.
            opd_nm: Optional initial optical path coefficients, in nanometers.
                Omission initializes zeros when enabled and None otherwise.
        """
        self.design = design
        self.basis = basis
        if amplitude is None:
            amplitude = jnp.zeros(basis.size, dtype=basis._radial.dtype)
        self.amplitude = amplitude
        if opd_nm is _DEFAULT_OPD:
            opd_nm = (
                jnp.zeros(basis.size, dtype=basis._radial.dtype)
                if basis.modes.opd
                else None
            )
        self.opd_nm = opd_nm

    def __check_init__(self):
        """Require matching wavelength nodes, mask windows and coefficient vectors."""
        if self.basis.wavelengths_nm != self.design.wavelengths_nm:
            raise ValueError("basis and design wavelengths must match in order")
        if not all(isinstance(op, FocalPlaneMask) for op in self.design.ops):
            raise ValueError("every design op must be a FocalPlaneMask")
        if any(jnp.iscomplexobj(op.transmission) for op in self.design.ops):
            raise ValueError("design masks must have real transmission")
        if any(
            op.transmission.shape != self.basis._radial.shape[-2:]
            for op in self.design.ops
        ):
            raise ValueError("basis and design mask window shapes must match")
        shape = (self.basis.size,)
        if self.amplitude.shape != shape:
            raise ValueError(f"amplitude must have shape {shape}")
        if (self.opd_nm is not None) != self.basis.modes.opd:
            raise ValueError(
                "opd_nm must be present exactly when opd modes are enabled"
            )
        if self.opd_nm is not None and self.opd_nm.shape != shape:
            raise ValueError(f"opd_nm must have shape {shape}")

    @property
    def plane_in(self):
        """Input plane of the design masks."""
        return self.design.plane_in

    @property
    def plane_out(self):
        """Output plane of the design masks."""
        return self.design.plane_out

    def transmission(self, node: int) -> Array:
        """Evaluate the perturbed field transmission.

        Args:
            node: Wavelength node index.

        Returns:
            Design transmission times fractional gain and optional phase factor.
        """
        gain = 1 + self.basis.map(self.amplitude, node)
        t = self.design.ops[node].transmission * gain
        if self.opd_nm is None:
            return t
        w = self.basis.map(self.opd_nm, node)
        return t * opd_phasor(w, like(self.basis.wavelengths_nm[node], w))

    def at_wavelength(self, wavelength_nm):
        """Bind the mask to an exact design wavelength.

        Args:
            wavelength_nm: Wavelength in nanometers.

        Returns:
            Evaluated mask with the design transform, planes and row plan.
        """
        op = self.design.at_wavelength(wavelength_nm)
        node = self.basis.wavelengths_nm.index(wavelength_nm)
        return FocalPlaneMask(
            op.transform,
            self.transmission(node),
            op.plane_in,
            op.plane_out,
            op.row_plan,
        )

    def prepare(self, name=None) -> ChromaticTable:
        """Evaluate every node and check its row plan.

        Args:
            name: Stage name to include in a failed row-plan guard.

        Returns:
            Table of prepared monochromatic masks.
        """
        wavelengths = self.design.wavelengths_nm
        return ChromaticTable(
            tuple(self.at_wavelength(w) for w in wavelengths), wavelengths
        ).prepare(name)

    def varying_rows(self) -> tuple[tuple[int, ...], ...] | None:
        """Rows that may vary along x at every node, for any coefficient value.

        Returns:
            Per node, the sorted union of the design rows and the mode support, or
            ``None`` when a design node cannot declare its rows.
        """
        rows = []
        for op, support in zip(self.design.ops, self.basis.rows, strict=True):
            design_rows = op.varying_rows()
            if design_rows is None:
                return None
            rows.append(tuple(sorted(set(design_rows.tolist()).union(support))))
        return tuple(rows)

    def node_norm_bound(self) -> Array:
        """Largest per-node peak, with a unit floor for Babinet windows.

        Returns:
            A scalar bound on the operator norm of every node's mask stage.
        """
        peaks = []
        for q, op in enumerate(self.design.ops):
            peak = jnp.max(jnp.abs(self.transmission(q)))
            if not isinstance(op.transform, FullBandFraunhofer):
                peak = jnp.maximum(1, peak)
            peaks.append(peak)
        return jnp.max(jnp.stack(peaks))
