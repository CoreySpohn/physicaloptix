"""The multi-scale vortex coronagraph (Krist/Mawet).

A charge-n vortex focal-plane mask has a phase singularity at its center that
a single-MFT propagation cannot resolve: a phase ramp undersamples the core
and the on-axis null floors orders of magnitude too shallow. The fix is a
stack of progressively finer focal grids -- coarse levels cover the full
field of view, fine levels resolve the singularity -- each propagated with
the continuous Fourier integral so every level's Lyot contribution adds coherently.
The acceptance gates in ``tests/validation`` check the on-axis null against
the HWO Coronagraph Design Survey (cds_pipeline) reference at the
few-1e-11 level.

Grids are half-pixel offset (no sample at r = 0, so no ``atan2`` NaN and no
center-pixel special case). Band subtraction removes what coarser levels
already represent, computed on each level's OWN FFT-conjugate pupil grid
(``dx_conj * du_j = 1/n_j``), NOT the system pupil; getting this wrong is the
classic pitfall.

The level-0 window spans the full Nyquist band of the npup-sampled pupil, and
near its rim the sampled focal field is dominated by fold-in from the sampling
replicas (the Airy wings of the periodic images at npup lambda/D); carried
through the vortex, that rim returns as near-Nyquist checkerboard structure in
the Lyot plane. ``outer_taper`` rolls the level-0 mask off smoothly before the
rim: the clear-circle interior null deepens ~500x and off-axis PSFs are
untouched. Hard truncation (``cap_num_airy0`` alone) is NOT a fix -- the hard
edge rings at the cut frequency instead. The sup-norm taper profile is chosen
for band retention (a radial-clipped taper suppresses the artifact equally
well); when ``cap_num_airy0`` caps the window below npup/2 the taper instead
softens the cap's truncation ringing. The taper is transparent for in-band
content only up to the tapered mask's band-limitation leakage through band
subtraction (~1e-5 relative at npup=128, q-independent, falling ~1/npup).

The coarse-to-fine level handoff is tapered by a 2D center window built from
:func:`_hann_symmetric` (see its docstring: a non-palindromic 1D factor there
would break the taper's point symmetry, showing up as an azimuthally
asymmetric Lyot-plane residual at deep contrast).

The ladder is built once in numpy at construction; the level coordinate and
mask arrays are constant pytree leaves.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.numerics import same
from hwoutils.precision import like
from jaxtyping import Array
from optixstuff.grids import PixelGrid

from physicaloptix.core import Field, LinearStage, PlaneKind, validate_field
from physicaloptix.transforms.cmft import cmft_bwd, cmft_fwd, cmft_norm_bound
from physicaloptix.transforms.fullband import masked_fft

_DEFAULT_TAPER = 0.75


def _hann_symmetric(n):
    """Symmetric (palindromic) Hann window (== scipy.signal.windows.tukey(n, 1, True)).

    The periodic Hann convention (``tukey(n, 1, False)``) is the right choice
    for a 1D DFT analysis window, but it is not a palindrome (``w[0] !=
    w[-1]``, generally). Used as a spatial 2D center taper on a
    point-symmetric grid, a non-palindromic 1D factor breaks the outer
    product's point symmetry: it shows up as an azimuthally-asymmetric
    residual in the Lyot-plane null (bright in one quadrant pair, not its
    mirror) at deep contrast. The symmetric window is exactly palindromic, so
    the taper (and everything downstream of it) is point-symmetric to
    float64 roundoff; the on-axis null floor is unaffected (~2%, well within
    ``outer_taper``'s own documented insensitivity).
    """
    if n == 1:
        return np.ones(1)
    return 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(n) / (n - 1)))


def _tukey2d(window_size, n):
    """A 2D center taper: the outer product of symmetric Hann windows, padded."""
    w1 = _hann_symmetric(window_size)
    w = np.outer(w1, w1)
    pad = (n - window_size) // 2
    return np.pad(w, pad, "constant")


def _focal_u(n, q):
    """Half-pixel-offset focal coords (lambda/D), no sample at r=0."""
    return (np.arange(n) - n / 2 + 0.5) / q


def build_multiscale_vortex(
    charge,
    npup,
    q=1024,
    scaling_factor=4,
    window_size=32,
    cap_num_airy0=128,
    band_subtract=True,
    outer_taper=_DEFAULT_TAPER,
):
    """Build the static level ladder for a charge-n vortex.

    Args:
        charge: Vortex topological charge (static int).
        npup: Pupil grid size (samples across one diameter).
        q: Finest-level oversampling (samples per lambda/D at the deepest
            level; sets the level count via ``scaling_factor``).
        scaling_factor: Geometric ratio between level samplings.
        window_size: Tukey hand-off taper width in finest-level pixels.
        cap_num_airy0: Field-of-view cap (lambda/D) for the coarsest level.
        band_subtract: Remove what coarser levels already represent (required
            for the deep null; exposed for pedagogy).
        outer_taper: Sup-norm fraction of the level-0 half-width where a
            raised-cosine roll-off to the window edge begins, suppressing the
            alias-contaminated Nyquist rim (see module docstring). Any start
            in roughly 0.5-0.8 suppresses the artifact equally well at scale
            (production floors move ~2%); 0.75 is a plateau pick that keeps
            the inner 75% of the coarse band photometrically exact -- sources
            beyond ``outer_taper * num_airys[0]`` lambda/D are attenuated by
            the roll-off. Starts >= ~0.875 readmit the near-unity-
            contamination rim and shallow the floor; on small toy grids
            (npup <= ~128) reducing toward 0.5 buys ~3x. Must satisfy
            0 < outer_taper < 1; ``None`` disables the taper.

    Returns:
        ``(pupil_x, levels)``: the 1D pupil coordinates and a list of
        ``(u_coords, mask)`` pairs, one per level.
    """
    if outer_taper is not None and not 0.0 < outer_taper < 1.0:
        raise ValueError(f"outer_taper must be in (0, 1) or None, got {outer_taper}")
    x = jnp.asarray((np.arange(npup) - npup / 2 + 0.5) / npup)  # pupil coords in D

    levels = int(np.ceil(np.log(q / 2) / np.log(scaling_factor))) + 1
    qs = [2 * scaling_factor**i for i in range(levels)]
    num_airys = [npup / 2.0]
    for i in range(1, levels):
        num_airys.append(window_size / (2.0 * qs[i - 1]))
    num_airys[0] = min(num_airys[0], cap_num_airy0)

    out = []  # (u_jnp, mask_jnp)
    pupils = []

    for i in range(levels):
        q_i = qs[i]
        n_i = round(2 * q_i * num_airys[i])
        u = _focal_u(n_i, q_i)
        ux, uy = np.meshgrid(u, u)
        mask = np.exp(1j * charge * np.arctan2(uy, ux))
        if i != levels - 1:
            mask = mask * (1 - _tukey2d(window_size, n_i))
        if i == 0 and outer_taper is not None:
            s = np.maximum(np.abs(ux), np.abs(uy)) / num_airys[0]
            t = np.clip((s - outer_taper) / (1.0 - outer_taper), 0.0, 1.0)
            mask = mask * (0.5 * (1.0 + np.cos(np.pi * t)))

        u_i = jnp.asarray(u)
        for axis, pupil in pupils:
            mask = mask - np.asarray(cmft_fwd(pupil, axis, u_i))

        sampled = jnp.asarray(mask)
        out.append((u_i, sampled))
        if band_subtract and i + 1 < levels:
            # Each corrected mask has its own FFT-conjugate pupil grid
            # spanning q_i diameters. Reuse it on every finer level.
            axis = jnp.asarray((np.arange(n_i) - n_i / 2 + 0.5) * (q_i / n_i))
            pupils.append((axis, cmft_bwd(sampled, axis, u_i)))

    return x, out


def _waves(u, x):
    """Return ``exp(-2j pi u x^T)``, with whole turns taken off before they round."""
    return np.exp(-2j * np.pi * (np.outer(u, x) % 1))


def _widened(basis, waves):
    """Return a basis with more columns, so that it spans every row of some waves.

    The basis is real and orthonormal, and so are the columns that are added after its
    own. They leave out what is rounding beside the largest singular value.
    """
    rows = np.concatenate((waves.real, waves.imag))
    least = 4 * np.finfo(np.float64).eps * np.linalg.norm(rows, 2)
    for _ in range(2):  # rounding would bring back what is taken out
        rows = rows - (rows @ basis) @ basis.T
    _, size, more = np.linalg.svd(rows, full_matrices=False)
    return np.linalg.qr(np.concatenate((basis, more[size > least].T), axis=1))[0]


class MultiScaleVortex(LinearStage):
    """The vortex as a path stage: pupil in, Lyot-input pupil out.

    A composite operator (pupil -> focal ladder -> pupil), so unlike an
    ``Element`` it carries ``plane_in``/``plane_out`` (both PUPIL) like a
    propagator. Build with :meth:`build`; the ladder arrays are constant leaves.

    **What a pass costs.** The coarse level lies on the frequencies of the pupil's own
    Fourier transform, so an FFT takes the field there and back. A fine level sees only
    a few lambda/D around the axis. On these the field of any pupil is a sum of few
    smooth functions, 65 along each axis for the usual window of 8 lambda/D. So
    the field is written in them once, all fine levels act on these numbers, and the
    sum goes back to the pupil once. The result is the sum of matrix Fourier transforms
    to rounding.

    Attributes:
        field_linear: The output is a sum of linear masked propagations.
        preserves_spectrum: The stage keeps the incident spectrum.
        pupil_coords: 1D pupil coordinates in pupil diameters.
        levels: Tuple of (focal coordinates, mask) pairs, one per level of the ladder;
            coordinates are in lambda/D.
        grid: The pupil grid the stage acts on.
        plane_in: Plane of the incoming field (pupil).
        plane_out: Plane of the returned field (pupil).
        outer_taper: Fraction of the coarse half-width where the roll-off
            starts along either axis, or None for a hard edge.
    """

    field_linear = True
    preserves_spectrum = True
    pupil_coords: Array
    levels: tuple
    grid: PixelGrid
    plane_in: PlaneKind = eqx.field(static=True)
    plane_out: PlaneKind = eqx.field(static=True)
    outer_taper: float | None = eqx.field(static=True)
    _n_full: int = eqx.field(static=True)
    _lead_in: Array = eqx.field(repr=False)
    _basis: Array = eqx.field(repr=False)
    _kernels: tuple[Array, ...] = eqx.field(repr=False)

    def __init__(
        self,
        pupil_coords,
        levels,
        grid,
        plane_in,
        plane_out,
        outer_taper=_DEFAULT_TAPER,
    ):
        """Store a ladder, and prepare the passes through its levels on the host."""
        self.pupil_coords, self.levels = pupil_coords, tuple(levels)
        self.grid, self.outer_taper = grid, outer_taper
        self.plane_in, self.plane_out = plane_in, plane_out
        # Even steps, or the rounding of an axis in 32 bits would look like waves. The
        # axes are fixed numbers, also where a compiled function draws the masks.
        x, *axes = (
            np.linspace(*np.asarray(at, float)[[0, -1]], len(at))
            for at in (pupil_coords, *(u for u, _ in self.levels))
        )
        dx, *steps = ((at[-1] - at[0]) / (at.size - 1) for at in (x, *axes))
        length = 1 / (dx * steps[0])
        # The lead-in puts the first focal sample at the frequency zero of the FFT.
        self._n_full = round(length)
        if not same(length, self._n_full) or length < max(x.size, axes[0].size) - 0.5:
            raise ValueError(
                "the steps of the first level and of the pupil have to be those of one "
                "Fourier transform: their product is one over a whole number of samples"
            )
        self._lead_in = jnp.asarray(_waves(axes[0][0], x)[0])
        # From the finest level on, each spans more of the pupil than the last.
        basis, counts = np.zeros((x.size, 0)), []
        for u in axes[:0:-1]:
            basis = _widened(basis, _waves(u, x))
            counts.append(basis.shape[1])
        self._basis = jnp.asarray(basis)
        self._kernels = tuple(
            jnp.asarray(np.sqrt(dx * du) * _waves(u, x) @ basis[:, :count])
            for u, du, count in zip(axes[1:], steps[1:], counts[::-1], strict=True)
        )

    @property
    def untapered_half_width_lod(self) -> float:
        """Usable half-width along each axis at two coarse samples per lambda/D."""
        half = self.levels[0][0].size / 4
        return half if self.outer_taper is None else half * self.outer_taper

    @property
    def norm_bound(self):
        """Triangle bound for the coherent sum of masked MFT round trips."""
        return sum(
            cmft_norm_bound(self.pupil_coords, u) ** 2
            * jnp.max(jnp.abs(mask.astype(jnp.result_type(mask, 0.0))))
            for u, mask in self.levels
        )

    def spectral_breaks_nm(self) -> np.ndarray:
        """The fixed vortex mask has no wavelength breaks.

        Returns:
            Empty array: the fixed mask has no wavelength breaks.
        """
        return np.empty(0)

    @classmethod
    def build(cls, charge, npup, *, outer_taper=_DEFAULT_TAPER, **kwargs):
        """Construct the ladder for a pupil of ``npup`` samples.

        Args:
            charge: Vortex topological charge.
            npup: Pupil grid size; the stage stamps ``PixelGrid.pupil(npup)``.
            outer_taper: Fraction where the outer roll-off begins, or None.
            **kwargs: Forwarded to :func:`build_multiscale_vortex`.

        Returns:
            A ready ``MultiScaleVortex`` stage.
        """
        # The ladder depends on nothing traced, so a compiled function builds it too.
        with jax.ensure_compile_time_eval():
            x, levels = build_multiscale_vortex(
                charge, npup, outer_taper=outer_taper, **kwargs
            )
            return cls(
                pupil_coords=x,
                levels=tuple((u, mask) for u, mask in levels),
                grid=PixelGrid.pupil(npup),
                plane_in=PlaneKind.PUPIL,
                plane_out=PlaneKind.PUPIL,
                outer_taper=outer_taper,
            )

    def __call__(self, field):
        """Apply the vortex (validates the pupil plane and grid).

        Args:
            field: Pupil field on the stage grid, with trailing axes (npup, npup).

        Returns:
            Lyot-input pupil field on the same grid, with the same spectrum.
        """
        validate_field(
            field, plane=self.plane_in, grid=self.grid, context="MultiScaleVortex"
        )
        data = field.data
        lead_in = like(self._lead_in, data)
        phase = lead_in[:, None] * lead_in
        masks = [like(mask, phase) for _, mask in self.levels]
        coarse = masked_fft(data * phase, masks[0], self._n_full) * phase.conj()
        basis = like(self._basis, data)
        inner = basis.T @ data @ basis
        total = jnp.zeros_like(inner)
        for kernel, mask in zip(self._kernels, masks[1:], strict=True):
            kernel, n = like(kernel, phase), kernel.shape[1]
            focal = kernel @ inner[..., :n, :n] @ kernel.T * mask
            back = kernel.conj().T @ focal @ kernel.conj()
            total = total.at[..., :n, :n].add(back)
        return Field(
            data=coarse + basis @ total @ basis.T,
            grid=field.grid,
            plane=self.plane_out,
            spectrum=field.spectrum,
        )
