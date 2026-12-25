"""The zero-padded FFT form of the continuous-FT pair on the full Nyquist band.

``FullBandFraunhofer`` reproduces ``Fraunhofer`` (the dense-matrix MFT pair of
``cmft``) when the focal grid is the full conjugate band of the pupil grid:
``n * oversample`` samples at a pitch of ``1 / (oversample * n * dx)``, so that
``dx * du * N == 1`` with ``N = n * oversample``. The index-space kernel is then
a plain length-``N`` DFT. The two grids' half-sample centering (axes at index
``(n - 1) / 2`` and ``(N - 1) / 2``) turns into exact unit-modulus phase
ramps applied before and after the FFT, so the result matches the MFT to
roundoff, with the same ``dx**2`` / ``du**2`` weights and the same adjoint
pairing. Cost is ``O(N**2 log N)`` and memory ``O(N**2)``, against
``O(N**2 n)`` and the dense ``(N, n)`` kernel matrices of the MFT.

With ``c_n = (n - 1) / 2`` and ``c_N = (N - 1) / 2``, the forward kernel
``exp(-2j pi u_k x_j)`` factors as ``exp(-2j pi c_n (c_N - k) / N) *
exp(+2j pi c_N j / N) * exp(-2j pi j k / N)``, and the backward kernel as
``exp(2j pi c_n c_N / N) * exp(-2j pi c_N j / N) * exp(-2j pi c_n k / N) *
exp(+2j pi j k / N)``.
"""

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from optixstuff.grids import Frame, PixelGrid

from physicaloptix.core import (
    Field,
    LinearStage,
    PlaneKind,
    refuse_spectrum,
    validate_field,
)


def _cycle(num, den):
    """``exp(2j pi num / den)`` with the integer ``num`` reduced modulo ``den`` first.

    The phase argument stays below one turn, so the rounding of the product with
    ``2 pi`` does not grow with the sample index.
    """
    return np.exp(2j * np.pi * ((num % den) / den))


def ramps(n, n_full):
    """The three unit-modulus phase vectors of the forward and backward maps.

    ``2 c_n = n - 1`` and ``2 c_full = n_full - 1`` are integers, so every phase
    is an exact integer fraction of a turn that is reduced in integer arithmetic.

    Args:
        n: Pupil samples along one axis.
        n_full: Full-band samples along one axis.

    Returns:
        The complex128 vectors ``(pre, post, bwd_in, bwd_out)``: ``pre`` (length ``n``)
        and ``post`` (``n_full``) wrap the forward FFT; ``bwd_in`` (``n_full``) and
        ``bwd_out`` (``n``) wrap the backward one.
    """
    j = np.arange(n, dtype=np.int64)
    k = np.arange(n_full, dtype=np.int64)
    twice_n = n - 1
    twice_full = n_full - 1
    pre = _cycle(twice_full * j, 2 * n_full)
    post = _cycle(-twice_n * (twice_full - 2 * k), 4 * n_full)
    bwd_in = _cycle(-twice_n * k, 2 * n_full)
    bwd_out = _cycle(twice_n * twice_full, 4 * n_full) * _cycle(
        -twice_full * j, 2 * n_full
    )
    return pre, post, bwd_in, bwd_out


def masked_fft(g, mask, n_full):
    """Return ``B[M F g]``: to the focal plane, through a mask, and back.

    Args:
        g: Complex pupil field times the lead-in phase of both axes, shape
            ``(..., n, n)``. The way back leaves the same phase on the result.
        mask: Transmission of the first ``m`` focal samples along each axis, shape
            ``(m, m)``. The samples after them are dark.
        n_full: Focal samples of the full band.

    Returns:
        The field on the pupil, ``(..., n, n)``, weights of both ways included.
    """
    n, m = g.shape[-1], mask.shape[-1]
    # The first pass runs along the last axis, which is contiguous in memory.
    tall = jnp.fft.fft(jnp.swapaxes(g, -1, -2), n=n_full)[..., :m]
    wide = jnp.fft.fft(tall, n=n_full, axis=-2)[..., :m, :] * mask.T
    tall = jnp.fft.ifft(wide, n=n_full, axis=-2)[..., :n, :]
    return jnp.swapaxes(jnp.fft.ifft(tall, n=n_full)[..., :n], -1, -2)


def fft_fwd(f, n_full):
    """FFT form of ``cmft_fwd`` onto the full band, without the weight.

    Args:
        f: Complex field, shape ``(n, n)``, axes at index ``(n - 1) / 2``.
        n_full: Focal samples per side, ``n * oversample``.

    Returns:
        ``sum_j exp(-2j pi u_k x_j) f_j`` on the focal grid, ``(n_full, n_full)``;
        multiply by ``dx**2`` to get ``cmft_fwd``.
    """
    n = f.shape[-1]
    if n_full < n:
        raise ValueError("n_full must be at least the pupil size")
    pre, post, _, _ = ramps(n, n_full)
    pre = jnp.asarray(pre, dtype=f.dtype)
    post = jnp.asarray(post, dtype=f.dtype)
    g = f * pre[:, None] * pre[None, :]
    # Transform only the populated rows before padding along axis 0.
    g = jnp.fft.fft(g, n=n_full, axis=1)
    g = jnp.fft.fft(g, n=n_full, axis=0)
    return post[:, None] * post[None, :] * g


def fft_bwd(h, n):
    """FFT form of ``cmft_bwd`` from the full band, without the weight.

    Args:
        h: Complex focal field, shape ``(n_full, n_full)``.
        n: Pupil samples per side to return.

    Returns:
        ``sum_k exp(+2j pi x_j u_k) h_k``, shape ``(n, n)``; multiply by
        ``du**2`` to get ``cmft_bwd``.
    """
    n_full = h.shape[-1]
    _, _, bwd_in, bwd_out = ramps(n, n_full)
    bwd_in = jnp.asarray(bwd_in, dtype=h.dtype)
    bwd_out = jnp.asarray(bwd_out, dtype=h.dtype)
    # The second inverse FFT acts independently on the retained rows.
    g = jnp.fft.ifft(h * bwd_in[:, None] * bwd_in[None, :], axis=0)[:n]
    g = jnp.fft.ifft(g, axis=1)[:, :n] * n_full**2
    return bwd_out[:, None] * bwd_out[None, :] * g


class FullBandFraunhofer(LinearStage):
    """``Fraunhofer`` pupil <-> full-band focal propagation by zero-padded FFT.

    Same ``forward`` / ``backward`` contract as ``Fraunhofer`` without a
    reference wavelength (achromatic core, monochromatic fields): ``backward``
    is the adjoint of ``forward`` under the two grids' weighted inner
    products, and the round trip is the identity because the focal grid is
    the complete conjugate band. ``grid_out`` is built from ``grid_in`` and
    ``oversample``; there is no sampling gate because that grid is exactly
    Nyquist-complete.

    Attributes:
        field_linear: Padding, phase ramps and the FFT are linear.
        preserves_spectrum: The stage keeps the incident spectrum.
        norm_bound: The full conjugate-grid transform preserves the energy norm.
        grid_in: Pupil-side grid.
        frame: Primary frame defining the focal lambda/D unit.
        oversample: Integer focal samples per ``1 / (n * dx)`` of the band
            (the mask-plane samples per lambda/D for a unit-diameter pupil grid).
        plane_in: Plane the input field must be in.
        plane_out: Plane the output field is tagged with.
    """

    field_linear = True
    preserves_spectrum = True
    norm_bound = 1.0
    grid_in: PixelGrid
    frame: Frame = eqx.field(static=True)
    oversample: int = eqx.field(static=True)
    plane_in: PlaneKind = eqx.field(static=True, default=PlaneKind.PUPIL)
    plane_out: PlaneKind = eqx.field(static=True, default=PlaneKind.FOCAL)

    def __check_init__(self):
        """Require a square pupil and a positive integer oversample."""
        if self.grid_in.shape[0] != self.grid_in.shape[1]:
            raise ValueError("FullBandFraunhofer requires a square pupil grid")
        if (
            isinstance(self.oversample, bool)
            or not isinstance(self.oversample, int | np.integer)
            or self.oversample < 1
        ):
            raise ValueError(
                f"oversample must be a positive integer, got {self.oversample!r}"
            )

    @property
    def grid_out(self):
        """The full-band focal grid: ``n * oversample`` samples."""
        n = self.grid_in.shape[0]
        return PixelGrid.focal(
            n * self.oversample,
            1.0 / (self.oversample * n * self.grid_in.step),
            self.frame,
        )

    def spectral_breaks_nm(self) -> np.ndarray:
        """The fixed conjugate-grid transform has no wavelength breaks.

        Returns:
            Empty array: the fixed conjugate-grid transform has no wavelength breaks.
        """
        return np.empty(0)

    def _origin_phase(self, data, sign):
        """Shift the Fourier origin from the geometric center to the optical axis."""
        center = (self.grid_in.shape[0] - 1) / 2
        dx = self.grid_in.center_x - center
        dy = self.grid_in.center_y - center
        if dx == dy == 0:
            return data
        n = self.grid_out.shape[0]
        cycles = (np.arange(n) - (n - 1) / 2) / n
        x = jnp.asarray(np.exp(sign * 2j * np.pi * dx * cycles), dtype=data.dtype)
        y = jnp.asarray(np.exp(sign * 2j * np.pi * dy * cycles), dtype=data.dtype)
        return data * y[:, None] * x[None, :]

    def forward(self, field):
        """Propagate ``plane_in`` -> ``plane_out``; equals ``cmft_fwd`` on the band.

        Args:
            field: Monochromatic field in plane_in on grid_in.

        Returns:
            Field in plane_out on the full-band focal grid.
        """
        validate_field(
            field, plane=self.plane_in, grid=self.grid_in, context="FullBandFraunhofer"
        )
        refuse_spectrum(field, "FullBandFraunhofer")
        grid_out = self.grid_out
        data = self.grid_in.pixel_area * fft_fwd(field.data, grid_out.shape[0])
        data = self._origin_phase(data, 1)
        return Field(
            data=data, grid=grid_out, plane=self.plane_out, spectrum=field.spectrum
        )

    def backward(self, field):
        """Adjoint propagation ``plane_out`` -> ``plane_in``; equals ``cmft_bwd``.

        Args:
            field: Monochromatic field in plane_out on the full-band focal grid.

        Returns:
            Field in plane_in on grid_in.
        """
        grid_out = self.grid_out
        validate_field(
            field, plane=self.plane_out, grid=grid_out, context="FullBandFraunhofer"
        )
        refuse_spectrum(field, "FullBandFraunhofer")
        data = grid_out.pixel_area * fft_bwd(
            self._origin_phase(field.data, -1), self.grid_in.shape[0]
        )
        return Field(
            data=data,
            grid=self.grid_in,
            plane=self.plane_in,
            spectrum=field.spectrum,
        )

    def apply(self, field):
        """The forward map, :meth:`forward`.

        Args:
            field: Field in plane_in.

        Returns:
            Field in plane_out.
        """
        return self.forward(field)

    def adjoint(self, field, template=None):
        """The weighted adjoint of :meth:`forward`, which is :meth:`backward`.

        Args:
            field: Monochromatic field in plane_out on the full-band focal grid.
            template: Unused; the adjoint is direct.

        Returns:
            Field in plane_in on grid_in.
        """
        return self.backward(field)
