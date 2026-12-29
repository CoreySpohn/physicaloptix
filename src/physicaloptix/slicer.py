"""Image individual facets, then diffract the entire virtual slit together."""

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.constants import arcsec2rad, nm2m, two_pi
from hwoutils.leaves import as_float64, refuse_if, require_range
from hwoutils.precision import require_float64
from hwoutils.short_read import ShortRead
from jaxtyping import Array, ArrayLike

from physicaloptix.phasors import opd_phasor, tilt_phasor
from physicaloptix.transforms.cmft import cmft_fwd_kernels


class SlicerRelay(eqx.Module):
    """A telecentric relay with one rectangular pupil mirror per facet.

    Project all pupil lengths onto the primary in meters, x then y. Give
    full mirror widths, mirror centers and outgoing pupil displacements
    (walk_m) as (strips, 2). The grating has one fixed pair of full widths.

    Add the common (2, K) and individual (strips, 2, K) optical paths
    in nm on uniform knots spanning each grating axis. Continue the end
    slopes to the mirror edges. A positive slope moves the focus toward
    increasing coordinate. A positive walk moves the illumination toward
    increasing grating coordinate. All paths include reflection.

    Keep the piston (strips,) separate. A constant in either profile is
    indistinguishable from a piston. Fix one path and remove constant
    profile terms when fitting. Coherent propagation requires float64.
    """

    stop_m: Array = eqx.field(converter=as_float64)
    stop_center_m: Array = eqx.field(converter=as_float64)
    walk_m: Array = eqx.field(converter=as_float64)
    grating_m: tuple[float, float] = eqx.field(
        static=True, converter=lambda widths: tuple(map(float, widths))
    )
    common_nm: Array = eqx.field(converter=as_float64)
    strip_nm: Array = eqx.field(converter=as_float64)
    path_nm: Array = eqx.field(converter=as_float64)

    def __check_init__(self):
        """Require two axes and matching paths on all mirrors."""
        n = self.path_nm.size
        if not n or self.path_nm.shape != (n,) or len(self.grating_m) != 2:
            raise ValueError("give one path per mirror and two grating widths")
        for name in ("stop_m", "stop_center_m", "walk_m"):
            if getattr(self, name).shape != (n, 2):
                raise ValueError(f"{name} needs a pair per mirror")
        if (
            self.common_nm.ndim != 2
            or self.common_nm.shape[0] != 2
            or self.common_nm.shape[1] < 2
            or self.strip_nm.shape != (n, *self.common_nm.shape)
        ):
            raise ValueError("give matching x and y profiles with at least two knots")
        for name in ("stop_m", "grating_m"):
            require_range(name, getattr(self, name), 0, open_low=True)
        for name in ("common_nm", "strip_nm", "path_nm", "walk_m", "stop_center_m"):
            require_range(name, getattr(self, name))

    def phase(self, wavelength_nm: ArrayLike) -> Array:
        """Return the unit multiplier of each piston."""
        require_float64("slicer phase", self)
        return opd_phasor(self.path_nm, wavelength_nm)

    def _intervals(self):
        """Clip the linear pieces to each actual mirror, before the slit."""
        profile = self.common_nm + self.strip_nm
        width = jnp.asarray(self.grating_m)[:, None]
        knots = width * jnp.linspace(-0.5, 0.5, profile.shape[-1])
        low = (self.stop_center_m - self.stop_m / 2)[..., None]
        high = (self.stop_center_m + self.stop_m / 2)[..., None]
        edges = jnp.concatenate((low, jnp.clip(knots[:, 1:-1], low, high), high), -1)
        slope = jnp.diff(profile) / jnp.diff(knots)
        center = (edges[..., 1:] + edges[..., :-1]) / 2
        path = profile[..., :-1] + (center - knots[:, :-1]) * slope
        return center, jnp.diff(edges), path, slope

    def delay_span_nm(self, size_arcsec: Array) -> Array:
        """Bound the differential delay including both ends of every ramp."""
        _, span, path, slope = self._intervals()
        change = abs(slope) * span / 2
        walk = (abs(self.walk_m) * size_arcsec).sum(1) * arcsec2rad / (2 * nm2m)
        high = self.path_nm + (path + change).max(-1).sum(1) + walk
        low = self.path_nm + (path - change).min(-1).sum(1) - walk
        return high.max() - low.min()

    def mirror_kernel(self, axis: int, delta_arcsec: Array, wavelength_nm: ArrayLike):
        """Integrate a mirror exactly at output minus input, shape (S, out, in).

        Returning to the pupil has positive Fourier sign. The negative
        focus sign gives the midpoint phase and the span gives the sinc.
        """
        require_float64("mirror diffraction", self, delta_arcsec)
        if axis not in (0, 1):
            raise ValueError("axis must be 0 or 1")
        scale = arcsec2rad / (nm2m * wavelength_nm)
        offset = -delta_arcsec * scale
        pieces = tuple(v[:, axis].T[..., None, None] for v in self._intervals())

        # A dense stack grows as mirrors * output * input * path knots.
        # Recompute a ramp on the reverse pass instead of saving that stack.
        def add(total, piece):
            center, span, path, slope = piece
            waves = center * offset + path / wavelength_nm
            envelope = jnp.sinc(span * (offset + slope / wavelength_nm))
            return total + span * envelope * jnp.exp(1j * two_pi * waves), None

        zero = jnp.zeros_like(offset + pieces[0][0]) * 1j
        return scale * jax.lax.scan(jax.checkpoint(add), zero, pieces)[0]

    def reimage(self, incident: Array, facets: tuple, slits: tuple, wavelength_nm):
        """Return piston-free slit fields, shape (strips, copies, along, across).

        Each plane supplies local x and y axes in arcsec, one row per
        strip, and square roots of quadrature areas. The input and output
        fields both include the square root of area. Thus their squared
        moduli sum directly to powers. Only evaluate inside each opening.
        """
        incident = refuse_if(self.stop_m <= 0, incident, "nonpositive mirror width")
        kernels = [
            self.mirror_kernel(
                k, slits[k][:, :, None] - facets[k][:, None], wavelength_nm
            )
            for k in (0, 1)
        ]
        wave = jax.vmap(cmft_fwd_kernels, (0, 0, 0, None))(
            incident * facets[2][:, None], kernels[1], kernels[0], 1.0
        )
        return wave * slits[2][:, None]

    def _source(self, images, slits, scale):
        """Weight slit fields for integration and apply pupil displacement."""
        u, v, root = slits
        if images.shape[:1] + images.shape[2:] != root.shape or len(images) != len(
            self.path_nm
        ):
            raise ValueError("give one field per slit on its quadrature grid")
        images = refuse_if(~jnp.isfinite(images), images, "nonfinite slit field")
        walk = -self.walk_m.T[:, :, None, None] * scale
        phase = tilt_phasor((u[:, None], v[:, :, None]), tuple(walk))
        return images * (root * phase)[:, None]

    def grating_grid(
        self,
        image: Array,
        slits: tuple,
        registration: tuple,
        wavelength_nm: ArrayLike,
        shape: tuple[int, int],
        pitch_arcsec: tuple[float, float],
        stencil: ShortRead,
    ) -> Array:
        """Complex field of one point on a shared regular grating image.

        Give the weighted slit field (strips, along, across) before
        piston, the nodes and the same registration as in diffract.
        Shape is rows, columns. Pitch is x, y. Index size // 2 is zero.
        The interpolation stencil must hold each registered slit around
        its midpoint and resolve the field bandwidth on both axes.

        Deposit by the transpose of band-limited interpolation. The
        kernel is sampled at every signed lag on a doubled axis, so
        distant slits interfere without periodic copies of their wings.
        """
        require_float64("grating grid", self, image)
        scale = arcsec2rad / (nm2m * wavelength_nm)
        fx, fy = jnp.asarray(self.grating_m) * scale
        dx, dy = pitch_arcsec
        x, y, stretch = registration
        source = self._source(image[:, None], slits, scale)[:, 0]
        source *= stretch * self.phase(wavelength_nm)[:, None, None]
        origin = []
        local = []
        for axis, place in enumerate((y / dy, x / dx)):
            mid = (place.min((1, 2)) + place.max((1, 2))) / 2
            low = jnp.rint(mid).astype(jnp.int32) - stencil.count[axis] // 2
            local.append(place - low[:, None, None])
            origin.append(low + shape[axis] // 2)
        bad = ~(
            (0 < dx)
            & (0 < dy)
            & (fx * dx <= 2 * stencil.cycles[1])
            & (fy * dy <= 2 * stencil.cycles[0])
        )
        for low, size, n in zip(origin, stencil.count, shape, strict=True):
            bad |= jnp.any((low < 0) | (low + size > n))
        source = refuse_if(
            bad | ~stencil.holds(local[1], local[0]),
            source,
            "enlarge or refine the grating grid",
        )
        blocks = jax.lax.map(
            lambda args: stencil.deposit(*args), (source, local[1], local[0])
        )
        rows, cols = (
            start[:, None] + jnp.arange(n, dtype=jnp.int32)
            for start, n in zip(origin, stencil.count, strict=True)
        )
        wave = (
            jnp.zeros(shape, source.dtype)
            .at[rows[:, :, None], cols[:, None]]
            .add(blocks)
        )
        for n, step, freq in ((shape[1], dx, fx), (shape[0], dy, fy)):
            lag = jnp.arange(2 * n, dtype=jnp.int32)
            kernel = freq * jnp.sinc(freq * step * jnp.minimum(lag, 2 * n - lag))
            padded = jnp.fft.fft(wave, n=2 * n) * jnp.fft.fft(kernel)
            wave = jnp.fft.ifft(padded)[:, :n].T
        return wave

    def diffract(
        self,
        images: Array,
        slits: tuple,
        centers_arcsec: Array,
        x_arcsec: Array,
        y_arcsec: Array,
        wavelength_nm: ArrayLike,
        *,
        registration: tuple[Array, Array, Array] | None = None,
    ) -> Array:
        """Apply one grating convolution to the registered slit plane.

        Supply the common inverse image coordinates as x rows (H,W)
        or one repeated row (1,W), and y (H,). Return contributions
        (strips, copies, H, W). Multiply by phase and add across strips
        before squaring. For curved images supply two full coordinate
        arrays and registration (slit x, slit y, square root of area
        magnification) at each node. Both planes must share one frame.
        """
        require_float64("grating diffraction", self, images)
        u, v, _ = slits
        scale = arcsec2rad / (nm2m * wavelength_nm)
        fx, fy = jnp.asarray(self.grating_m) * scale
        source = self._source(images, slits, scale)
        if registration is not None:
            sx, sy, stretch = registration
            source = (source * stretch[:, None]).reshape(*images.shape[:2], -1)

            # The slit and pixel coordinates are both nonseparable. Bound
            # temporary storage by a few pixels, independent of tile size.
            def focus_at(point):
                x, y = point
                kernel = fx * jnp.sinc(fx * (x - sx)) * fy * jnp.sinc(fy * (y - sy))
                return jnp.einsum("scn,sn->sc", source, kernel.reshape(len(sx), -1))

            points = (x_arcsec.ravel(), y_arcsec.ravel())
            out = jax.lax.map(jax.checkpoint(focus_at), points, batch_size=8)
            return out.transpose(1, 2, 0).reshape(*images.shape[:2], *x_arcsec.shape)
        x, y = centers_arcsec.T[:, :, None]
        ky = fy * jnp.sinc(fy * ((y_arcsec[:, None] - y[:, None]) - v[:, None]))
        lines = ky[:, None] @ source

        def across(row):
            return fx * jnp.sinc(fx * ((row - x[:, :, None]) - u[:, :, None]))

        if x_arcsec.shape[0] == 1:
            return lines @ across(x_arcsec[0])[:, None]

        def focus(args):
            row, line = args
            return line @ across(row)

        rows = jax.lax.map(focus, (x_arcsec, jnp.moveaxis(lines, 2, 0)))
        return jnp.moveaxis(rows, 0, 2)
