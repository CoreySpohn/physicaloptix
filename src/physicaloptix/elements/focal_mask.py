"""The Babinet-form focal-plane mask and its full-band FFT selection.

``FocalPlaneMask`` is a pupil -> focal-plane mask -> pupil stage for any
sampled amplitude transmission. The window is a focal ``PixelGrid``; the zero-padded
FFT (``FullBandFraunhofer``) carries the pupil field to the pupil raster's full
Nyquist band, and the dense MFT (``Fraunhofer``) to any other window.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import arcsec2mas, mas2arcsec
from hwoutils.leaves import as_float_leaf
from hwoutils.precision import float_dtype, like, precision_of
from jax.custom_derivatives import SymbolicZero
from jaxtyping import Array
from optixstuff import Outline, Segment

from physicaloptix.core import (
    Field,
    LinearStage,
    PlaneKind,
    refuse_spectrum,
    validate_field,
)
from physicaloptix.core.stage import is_field_linear, stage_norm_bound
from physicaloptix.elements.base import any_by_rows, passed, stage_label
from physicaloptix.transforms import Fraunhofer, FullBandFraunhofer
from physicaloptix.transforms.fullband import masked_fft, ramps

__all__ = [
    "BandLimitedRoundMask",
    "FocalPlaneMask",
    "MaskRegion",
]

# Second positive zero of the Bessel function J1: the round band-limited
# profile is truncated there, after its first sidelobe.
J1_SECOND_ZERO = 7.015586669815619
# Chebyshev fit of J1(s) / s used by the traced profile: range and degree.
_J1_FIT_MAX = 8.0
_J1_FIT_DEGREE = 24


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
    if rows is None:
        return masked_fft(g, mask, n_full)
    tall = jnp.fft.fft(g.T, n=n_full, axis=-1)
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
    when the mask is a differentiated input. For the same reason the first tangent
    cannot be differentiated again with respect to the mask, and it says so.
    """
    return _pruned_core(g, mask, rows)


@jax.custom_jvp
def _fixed(mask):
    """Return a mask that nothing may differentiate."""
    return mask


@_fixed.defjvp
def _fixed_jvp(primals, tangents):
    raise NotImplementedError(
        "a second derivative in the field and in the mask needs every row of the mask: "
        "leave out the plan of the path"
    )


def _pruned_apply_jvp(primals, tangents):
    g, mask, rows = primals
    dg, dmask, _ = tangents
    out = _pruned_core(g, mask, rows)
    tangent = jnp.zeros_like(out)
    if not isinstance(dg, SymbolicZero):
        held = mask if rows is None else _fixed(mask)
        tangent = tangent + _pruned_core(dg, held, rows)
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
        known = type(self.transform) in (Fraunhofer, FullBandFraunhofer)
        return known and passed(self.guard)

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
        refuse_spectrum(field, "FocalPlaneMask")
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
        refuse_spectrum(field, "FocalPlaneMask")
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


def _pass_runs(g, column, values, runs):
    """``B[M F g]`` as in ``_pruned_core``, for a mask varying in runs of rows.

    ``column`` is the first sample of every row, ``values`` are the rows in the runs.
    """
    n, n_full = g.shape[-1], column.size
    tall = jnp.fft.fft(g.T, n=n_full, axis=-1)
    x_pass = jnp.concatenate([tall[:, a:b] for a, b in runs], axis=1).T
    x_pass = jnp.fft.ifft(jnp.fft.fft(x_pass, n=n_full, axis=-1) * values, axis=-1)
    x_pass, z = x_pass[:, :n].T, tall * column
    parts, done, at = [], 0, 0
    for a, b in runs:
        parts += [z[:, done:a], x_pass[:, at : at + b - a]]
        done, at = b, at + b - a
    z = jnp.concatenate([*parts, z[:, done:]], axis=1)
    return jnp.fft.ifft(z, axis=-1)[:, :n].T


class RowMask(LinearStage):
    """A mask on the full band that is one number along most of its rows.

    It is a ``FocalPlaneMask`` on ``FullBandFraunhofer`` with a plan of its rows, of
    which nobody draws or transforms more than the rows that vary.

    Attributes:
        field_linear: The mask and both transforms are linear in the field.
        preserves_spectrum: The stage keeps the incident spectrum.
        transform: The pair of transforms, pupil grid -> full band.
        column: Transmission in the first sample of each row, ``(n,)``.
        runs: First and last (exclusive) row of each run in which rows may vary.
        values: Transmission in these rows, one run after the other.
        plane_in: Plane of the incoming field.
        plane_out: Plane of the returned field.
    """

    field_linear = True
    preserves_spectrum = True
    transform: FullBandFraunhofer
    column: Array
    runs: tuple[tuple[int, int], ...] = eqx.field(static=True)
    values: Array
    plane_in: PlaneKind = eqx.field(static=True, default=PlaneKind.PUPIL)
    plane_out: PlaneKind = eqx.field(static=True, default=PlaneKind.PUPIL)

    def __call__(self, field):
        """Return the field arriving at the Lyot plane, on the same pupil grid."""
        validate_field(
            field, plane=self.plane_in, grid=self.transform.grid_in, context="RowMask"
        )
        refuse_spectrum(field, "RowMask")
        pre = jnp.asarray(ramps(field.data.shape[-1], self.column.size)[0])
        pre = pre.astype(field.data.dtype)
        g = field.data * pre[:, None] * pre
        column, values = like(self.column, g), like(self.values, g)
        out = _pass_runs(g, column, values, self.runs)
        data = jnp.conj(pre)[:, None] * jnp.conj(pre) * out
        return Field(data, field.grid, self.plane_out, field.spectrum)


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
        # Unrolled, the few edges of a box are one pass over the points on a GPU.
        edges = loop, jnp.roll(loop, -1, axis=0)
        total, _ = jax.lax.scan(step, total, edges, unroll=8)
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
        s2 = jnp.minimum(self.sigma_per_arcsec**2 * r2, self.clip**2)
        series = s2 * (
            0.25
            - s2
            * (
                5.0 / 192.0
                - s2 * (7.0 / 4608.0 - s2 * (7.0 / 122880.0 - s2 * (11.0 / 7372800.0)))
            )
        )
        small = s2 < _SERIES_MAX_S**2
        t = jnp.where(small, series, bessel)
        for region in self.regions:
            loops = region.outline.boundary()
            # Only the side of an edge is decided in 64 bits. The amplitude keeps dtype.
            mas = [axis.astype(float_dtype()) * arcsec2mas for axis in (xr, yr)]
            inside = _winding(*mas, loops) > 0
            t = jnp.where(inside, region.amplitude.astype(dtype), t)
        return t

    def rows_that_vary(self, y_arcsec, reach_arcsec, *, half_span_arcsec=0.0):
        """Say at which heights the transmission changes along x.

        Elsewhere it is one number for all ``|x| <= reach_arcsec``: beyond the profile
        and beside all regions, and inside of a box that is wider than that.

        Args:
            y_arcsec: Heights in the mask plane.
            reach_arcsec: Farthest x that is asked for.
            half_span_arcsec: How far each row moves either way across the band.
        """
        edge = 1e-9 * jnp.max(jnp.abs(y_arcsec))  # tol: algorithm, of a sample
        edge = edge + half_span_arcsec
        y = y_arcsec - self.center_arcsec[1]
        varies = jnp.abs(y) <= self.clip / self.sigma_per_arcsec + edge
        for region in self.regions:
            outline = region.outline
            corners = np.asarray(outline.vertices.values)
            # An arc reaches beyond its two ends.
            (x0, x1), (y0, y1) = outline._bounding_box() * mas2arcsec
            box = len(corners) == 4 and all(len(set(c)) == 2 for c in corners.T)
            box = box and not any(outline.kinds)
            wide = box & (max(x0, -x1) < -reach_arcsec - abs(self.center_arcsec[0]))
            varies = jnp.where(
                wide,
                varies & ~((y > y0 + edge) & (y < y1 - edge)),
                varies | ((y >= y0 - edge) & (y <= y1 + edge)),
            )
        return varies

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
        """``window_extent_arcsec`` in lambda/D.

        Args:
            lambda_over_d_arcsec: One lambda/D in arcsec at the mask-plane scale.

        Returns:
            The full window width in lambda/D.
        """
        return self.window_extent_arcsec() / lambda_over_d_arcsec
