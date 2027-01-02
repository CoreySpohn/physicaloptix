"""Image individual facets, then diffract the entire virtual slit together."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import two_pi
from hwoutils.conversions import arcsec_to_lambda_d
from hwoutils.leaves import as_float64, refuse_if, require_range
from hwoutils.numerics import eps
from hwoutils.precision import require_float64
from hwoutils.quadrature import gauss_legendre_rule
from hwoutils.short_read import ShortRead
from jaxtyping import Array, ArrayLike

from physicaloptix.phasors import opd_phasor, tilt_phasor
from physicaloptix.transforms.cmft import cmft_fwd_kernels


class SlicerRelay(eqx.Module):
    """A rectangular pupil mirror for each slice, lengths projected onto the primary.

    Give widths, centers and outgoing displacements (walk) in meters as
    (slices, 2), x first. Positive walk moves the pupil toward increasing
    grating coordinate. The path in nm behind slice i is
    ``numpy.polynomial.legendre.legval2d(x, y, slice_path_nm[i])``, with x and
    y from -1 to 1 across its mirror. Shape (slices, 1, 1) is a clear mirror.
    The path belongs to the mirror, so one array serves every grating. A
    positive slope moves the focus toward increasing coordinate. The piston
    in nm includes reflection and replaces the constant term of the path,
    which must be zero. Hold one piston fixed in a fit.
    """

    mirror_width_m: Array = eqx.field(converter=as_float64)
    mirror_center_m: Array = eqx.field(converter=as_float64)
    walk_m: Array = eqx.field(converter=as_float64)
    slice_path_nm: Array = eqx.field(converter=as_float64)
    slice_piston_nm: Array = eqx.field(converter=as_float64)

    def __check_init__(self):
        """Require two axes per mirror and a finite path without a constant."""
        n = self.slice_piston_nm.size
        if not n or self.slice_piston_nm.shape != (n,):
            raise ValueError("give one piston per slice")
        path = self.slice_path_nm
        if path.ndim != 3 or len(path) != n or not path.size:
            raise ValueError("slice_path_nm needs Legendre terms in x and y per slice")
        for name in ("mirror_width_m", "mirror_center_m", "walk_m"):
            if getattr(self, name).shape != (n, 2):
                raise ValueError(f"{name} needs a pair per mirror")
        require_range("mirror width", self.mirror_width_m, 0, open_low=True)
        require_range("constant path (use slice_piston_nm)", path[:, 0, 0], 0, 0)
        for leaf in jax.tree.leaves(self):
            require_range("mirror", leaf)

    def _mirror_kernel(self, axis, delta_arcsec, wavelength_nm):
        """Integrate the clear mirror along one axis at output minus input."""
        cycles_per_m_arcsec = arcsec_to_lambda_d(1, wavelength_nm, 1)
        offset = -delta_arcsec * cycles_per_m_arcsec
        width = self.mirror_width_m[:, axis, None, None]
        waves = self.mirror_center_m[:, axis, None, None] * offset
        kernel = width * jnp.sinc(width * offset) * jnp.exp(1j * two_pi * waves)
        return cycles_per_m_arcsec * kernel

    def _path_wave(self, incident, entrance_rule, exit_rule, wavelength_nm):
        """Field that the path adds to that of clear mirrors.

        The phasor minus one is integrated over the mirror, so a path of
        zero adds exactly zero. The Gauss rule of the exit opening serves the
        mirror too: both integrals span mirror width times opening in cycles.
        """
        cycles_per_m_arcsec = arcsec_to_lambda_d(1, wavelength_nm, 1)
        size = abs(self.slice_path_nm)
        inward, outward, terms, bad = [], [], [], False
        for k in (0, 1):
            source, image = entrance_rule[k], exit_rule[k]
            n, degree = image.shape[1], self.slice_path_nm.shape[k + 1] - 1
            t, weight = gauss_legendre_rule(-1, 1, n)
            half = self.mirror_width_m[:, k, None] / 2
            waves = (self.mirror_center_m[:, k, None] + half * t) * cycles_per_m_arcsec
            into = jnp.exp(1j * two_pi * waves[:, :, None] * source[:, None])
            inward.append((half * weight)[:, :, None] * into)
            outward.append(jnp.exp(-1j * two_pi * image[:, :, None] * waves[:, None]))
            terms.append(np.polynomial.legendre.legvander(t, degree))
            # On the ellipse with half axes cosh(1) and sinh(1), a Legendre
            # polynomial is largest at its real end. Gauss error falls as
            # exp(-2n) times the largest integrand there.
            ends = np.polynomial.legendre.legvander(np.cosh(1.0), degree)[0]
            swing = (jnp.moveaxis(size, k + 1, 2) @ ends).sum(1) / wavelength_nm
            reach = jnp.maximum(
                image.max(1) - source.min(1), source.max(1) - image.min(1)
            )
            turns = np.sinh(1.0) * half[:, 0] * reach * cycles_per_m_arcsec + swing
            bad |= jnp.any(two_pi * turns - 2 * n + np.log(8) > np.log(eps(size)))
        path = jnp.einsum("sjk,xj,yk->syx", self.slice_path_nm, *terms)
        path = refuse_if(bad, path, "increase slit quadrature for the slice path")
        bend = jnp.expm1(1j * two_pi * path / wavelength_nm)

        def one(fields, bend, into_x, into_y, out_x, out_y):
            pupil = bend * (into_y @ fields @ into_x.T)
            return out_y @ pupil @ out_x.T

        wave = jax.vmap(one)(incident, bend, *inward, *outward)
        return cycles_per_m_arcsec**2 * wave

    def reimage(
        self, incident: Array, entrance_rule: tuple, exit_rule: tuple, wavelength_nm
    ):
        """Return piston-free slit fields, shape (slices, copies, along, across).

        Each plane supplies local x and y axes in arcsec, one row per
        slice, and square roots of quadrature areas. The input and output
        fields both include the square root of area. Thus their squared
        moduli sum directly to powers. Only evaluate inside each opening.
        """
        require_float64("mirror diffraction", self, incident)
        incident = refuse_if(
            self.mirror_width_m <= 0, incident, "nonpositive mirror width"
        )
        kernels = [
            self._mirror_kernel(
                k, exit_rule[k][:, :, None] - entrance_rule[k][:, None], wavelength_nm
            )
            for k in (0, 1)
        ]
        incident = incident * entrance_rule[2][:, None]
        wave = jax.vmap(cmft_fwd_kernels, (0, 0, 0, None))(
            incident, kernels[1], kernels[0], 1.0
        )
        if self.slice_path_nm.shape[1:] != (1, 1):
            wave += self._path_wave(incident, entrance_rule, exit_rule, wavelength_nm)
        return wave * exit_rule[2][:, None]

    def _source(self, images, exit_rule, cycles_per_m_arcsec):
        """Weight slit fields for integration and apply pupil displacement."""
        u, v, root = exit_rule
        if images.shape[:1] + images.shape[2:] != root.shape or len(images) != len(
            self.slice_piston_nm
        ):
            raise ValueError("give one field per slit on its quadrature grid")
        images = refuse_if(~jnp.isfinite(images), images, "nonfinite slit field")
        walk = -self.walk_m.T[:, :, None, None] * cycles_per_m_arcsec
        phase = tilt_phasor((u[:, None], v[:, :, None]), tuple(walk))
        return images * (root * phase)[:, None]

    def grating_field(
        self,
        image: Array,
        exit_rule: tuple,
        registration: tuple,
        wavelength_nm: ArrayLike,
        grating_width_m: Array,
        shape: tuple[int, int],
        pitch_arcsec: tuple[float, float],
        stencil: ShortRead,
        *,
        batch_size: int | None = None,
    ) -> tuple[Array, Array, Array]:
        """Complex field of one point on a shared regular grating image.

        Give the weighted slit field (slices, along, across) before
        piston, their quadrature and their registration (x and y
        in arcsec and square root of area stretch). Also return transmitted
        power from the projector inner product and power on the finite grid.
        Shape is rows, columns. Pitch is x, y. Index size // 2 is zero.
        The interpolation stencil must hold each registered slit around
        its midpoint and resolve the field bandwidth on both axes.

        Deposit by the transpose of band-limited interpolation. The
        kernel is sampled at every signed lag on a doubled axis, so
        distant slits interfere without periodic copies of their wings.
        """
        require_float64("grating grid", self, image)
        cycles_per_m_arcsec = arcsec_to_lambda_d(1, wavelength_nm, 1)
        fx, fy = grating_width_m * cycles_per_m_arcsec
        dx, dy = pitch_arcsec
        x, y, stretch = registration
        source = self._source(image[:, None], exit_rule, cycles_per_m_arcsec)[:, 0]
        source *= (
            stretch * opd_phasor(self.slice_piston_nm, wavelength_nm)[:, None, None]
        )
        origin = []
        local = []
        for axis, place in enumerate((y / dy, x / dx)):
            mid = (place.min((1, 2)) + place.max((1, 2))) / 2
            low = jnp.rint(mid).astype(jnp.int32) - stencil.count[axis] // 2
            local.append(place - low[:, None, None])
            origin.append(low + shape[axis] // 2)
        bad = ~(
            jnp.all(grating_width_m > 0)
            & (0 < dx)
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
            lambda args: stencil.deposit(*args),
            (source, local[1], local[0]),
            batch_size=batch_size or len(source),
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
        deposited = wave
        for n, step, freq in ((shape[1], dx, fx), (shape[0], dy, fy)):
            lag = jnp.arange(2 * n, dtype=jnp.int32)
            kernel = freq * jnp.sinc(freq * step * jnp.minimum(lag, 2 * n - lag))
            padded = jnp.fft.fft(wave, n=2 * n) * jnp.fft.fft(kernel)
            wave = jnp.fft.ifft(padded)[:, :n].T
        # An ideal rectangular pupil is an orthogonal projector P.
        # <source,P source> includes tails beyond the finite grid.
        return wave, jnp.vdot(deposited, wave).real, (abs(wave) ** 2).sum() * dx * dy
