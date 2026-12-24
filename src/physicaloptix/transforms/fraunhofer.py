"""The plane-aware Fraunhofer propagator over the cmft pair.

With a ``reference_wavelength_nm``, a chromatic field is projected onto ONE
fixed angular grid (coordinates in reference-wavelength lambda/D): each
wavelength slice propagates with its native coordinates scaled by
``lambda_ref / lambda`` and its amplitude scaled by the same factor, so the
PSF breathes within the fixed grid while sources at a fixed angle stay put,
and each slice conserves energy on the fixed grid's own cell measure (fixed
pupil energy spreads over a solid angle proportional to wavelength squared,
so surface brightness carries the inverse-square factor). Without a
reference (the default), the transform is the achromatic dimensionless-core
MFT: mono fields and chromatic stacks share identical kernels.

``backward`` is the adjoint of ``forward`` under the two FIXED grids'
weighted inner products, at every wavelength: with ``s = lambda_ref /
lambda``, forward is ``s * cmft_fwd(., x, s u)`` and backward is
``cmft_bwd(., x, s u) / s``. ``cmft_bwd`` on the scaled coordinates already
carries the native cell area ``(s du)**2``, so the single ``1 / s`` converts
it to the fixed-grid pairing. Because the continuous Fourier transform is
unitary, the same operator is also the inverse physical propagation (focal
back to pupil): ``backward(forward(f)) == f`` for any wavelength slice whose
native spacing ``s du`` makes the focal grid complete
(``n_focal * s du * dx = 1``). A fixed focal grid can be complete for at most
one wavelength; at the others the round trip is a projection, but the adjoint
identity still holds. The two meanings coincide where both apply, so one
operation serves both.
"""

import warnings

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf, optional
from hwoutils.precision import complex_of, float_dtype, like
from optixstuff.grids import PixelGrid

from physicaloptix.core import Field, LinearStage, PlaneKind, validate_field
from physicaloptix.core.grid import grid_axis
from physicaloptix.diagnostics import mft_sampling_parameter
from physicaloptix.transforms.cmft import (
    _matmul,
    cmft_bwd,
    cmft_fwd,
    cmft_fwd_kernels,
    cmft_norm_bound,
    kernel_fwd,
)


class Fraunhofer(LinearStage):
    """Pupil <-> focal propagation in the dimensionless (achromatic) core.

    ``forward`` maps a ``plane_in`` field on ``grid_in`` to ``plane_out`` on
    ``grid_out`` via the continuous-FT MFT; ``backward`` is its adjoint under
    the weighted inner products of ``grid_in`` and ``grid_out`` (also the
    inverse propagation at a wavelength whose native spacing makes the grid
    complete). The
    kernel Nyquist ratio is computed once at construction on the static grids
    and handled per ``on_undersampled`` ("raise", "warn", or "record") -- the
    construction-time sampling gate.

    Attributes:
        field_linear: The MFT is linear on each wavelength slice.
        preserves_spectrum: The stage keeps the incident spectrum.
        grid_in: Input (pupil-side) grid, in pupil diameters.
        grid_out: Output (focal-side) grid, in lambda/D.
        plane_in: Plane the input field must be in.
        plane_out: Plane the output field is tagged with.
        on_undersampled: Policy applied at construction when the sampling parameter is
            below 1: 'raise', 'warn' or 'record'.
        sampling_parameter: Kernel Nyquist ratio evaluated at construction; values below
            1 mean the kernel is undersampled.
        reference_wavelength_nm: Reference wavelength in nanometers of the fixed angular
            output grid, or None when the output grid is in lambda/D at each wavelength.
        wavelength_nm: Wavelength in nanometers of a field without a spectrum on a fixed
            angular grid, or None for the reference wavelength. It may be traced.
        matmul_precision: ``jax.lax.Precision`` of the MFT matrix products, or None
            for the backend default.
        separable: Declared structure: the transform is a product of row and column
            kernels.
    """

    field_linear = True
    preserves_spectrum = True
    grid_in: PixelGrid
    grid_out: PixelGrid
    plane_in: PlaneKind = eqx.field(static=True)
    plane_out: PlaneKind = eqx.field(static=True)
    on_undersampled: str = eqx.field(static=True)
    sampling_parameter: float = eqx.field(static=True)
    reference_wavelength_nm: float | None = eqx.field(static=True)
    wavelength_nm: jax.Array | None
    matmul_precision: jax.lax.Precision | None = eqx.field(static=True)
    separable = True

    @property
    def norm_bound(self):
        """Energy gain bound on an achromatic grid or at the one wavelength it holds."""
        if self.reference_wavelength_nm is None or self.wavelength_nm is not None:
            return self.norm_bound_at(None)
        return None

    @property
    def _scale(self):
        """Steps of the output grid in lambda/D at ``wavelength_nm``, over its own."""
        return self.reference_wavelength_nm / self.wavelength_nm

    def norm_bound_at(self, spectrum):
        """Bound the MFT including the wavelength scaling of a fixed angular grid.

        Args:
            spectrum: Field spectrum, or None for the monochromatic MFT.

        Returns:
            Largest MFT gain bound across the field's wavelength nodes.
        """
        x, u = grid_axis(self.grid_in), grid_axis(self.grid_out)
        if self.wavelength_nm is not None:
            return cmft_norm_bound(x, u * self._scale)
        if self.reference_wavelength_nm is None or spectrum is None:
            return cmft_norm_bound(x, u)
        scales = self.reference_wavelength_nm / spectrum.nodes_nm[0]
        return jnp.max(jax.vmap(lambda s: cmft_norm_bound(x, s * u))(scales))

    def __init__(
        self,
        grid_in,
        grid_out,
        *,
        plane_in=PlaneKind.PUPIL,
        plane_out=PlaneKind.FOCAL,
        on_undersampled="warn",
        reference_wavelength_nm=None,
        wavelength_nm=None,
        low_nm=None,
        matmul_precision=None,
    ):
        """Build the propagator and evaluate its sampling gate.

        Args:
            grid_in: Input (pupil-side) grid.
            grid_out: Output (focal-side) grid.
            plane_in: Plane the input field must be in.
            plane_out: Plane the output field is tagged with.
            on_undersampled: Policy when the kernel Nyquist ratio is below 1:
                "raise" fails construction, "warn" emits a warning, "record"
                only stores the metric.
            reference_wavelength_nm: When set, ``grid_out`` is a FIXED
                angular grid in reference-wavelength lambda/D and chromatic
                fields propagate per wavelength with scaled coordinates.
            wavelength_nm: Wavelength of fields without a spectrum, which then
                propagate with scaled coordinates too. Needs the reference.
            low_nm: Optional blue end of the band for the
                construction-time sampling gate (the scaled kernel is
                densest there); defaults to the reference wavelength.
            matmul_precision: Optional ``jax.lax.Precision`` for the matrix products
                (default None: the backend's).
        """
        if on_undersampled not in ("raise", "warn", "record"):
            raise ValueError(
                f"on_undersampled must be raise/warn/record, got {on_undersampled!r}"
            )
        self.grid_in = grid_in
        self.grid_out = grid_out
        self.plane_in = plane_in
        self.plane_out = plane_out
        self.on_undersampled = on_undersampled
        self.reference_wavelength_nm = (
            None if reference_wavelength_nm is None else float(reference_wavelength_nm)
        )
        if wavelength_nm is not None and self.reference_wavelength_nm is None:
            raise ValueError("wavelength_nm needs a reference_wavelength_nm")
        self.wavelength_nm = optional(as_float_leaf)(wavelength_nm)
        self.matmul_precision = matmul_precision
        if wavelength_nm is not None and not isinstance(wavelength_nm, jax.core.Tracer):
            low_nm = min(float(wavelength_nm), low_nm or self.reference_wavelength_nm)
        gate_coords = grid_axis(grid_out)
        if self.reference_wavelength_nm is not None and low_nm:
            gate_coords = gate_coords * (self.reference_wavelength_nm / float(low_nm))
        self.sampling_parameter = mft_sampling_parameter(
            grid_axis(grid_in), gate_coords
        )
        if self.sampling_parameter < 1.0:
            message = (
                f"MFT kernel undersampled: sampling parameter "
                f"{self.sampling_parameter:.3g} < 1 for grids "
                f"{grid_in} -> {grid_out}"
            )
            if on_undersampled == "raise":
                raise ValueError(message)
            if on_undersampled == "warn":
                warnings.warn(message, stacklevel=2)

    def spectral_breaks_nm(self) -> np.ndarray:
        """Fourier propagation varies smoothly with wavelength.

        Returns:
            Empty array: Fourier propagation varies smoothly with wavelength.
        """
        return np.empty(0)

    def _chromatic_scaling(self, field):
        """Coordinate scales, one per slice or a scalar, or None for the native path."""
        if self.wavelength_nm is not None:
            if field.spectrum is not None:
                raise ValueError("a transform at one wavelength got a spectrum")
            return like(self._scale, field.data)
        if field.spectrum is None or self.reference_wavelength_nm is None:
            return None
        return self.reference_wavelength_nm / field.spectrum.nodes_nm[0]

    def forward(self, field):
        """Propagate ``plane_in`` -> ``plane_out`` (retags plane and grid).

        Args:
            field: Field in plane_in on grid_in, mono or chromatic.

        Returns:
            Field in plane_out on grid_out with the same spectrum, with energy conserved
            on the weighted grids.
        """
        validate_field(
            field, plane=self.plane_in, grid=self.grid_in, context="Fraunhofer"
        )
        x = grid_axis(self.grid_in)
        u = like(grid_axis(self.grid_out), field.data)
        scaling = self._chromatic_scaling(field)
        if scaling is None:
            data = cmft_fwd(field.data, x, u, precision=self.matmul_precision)
        else:

            def scaled(d, s):
                return cmft_fwd(d, x, u * s, precision=self.matmul_precision) * s

            each = jax.vmap(scaled) if scaling.ndim else scaled
            data = each(field.data, scaling)
        return Field(
            data=data,
            grid=self.grid_out,
            plane=self.plane_out,
            spectrum=field.spectrum,
        )

    def backward(self, field):
        """Adjoint propagation ``plane_out`` -> ``plane_in``.

        The fixed-grid adjoint of :meth:`forward`: for every wavelength slice,
        ``grid_out.pixel_area * vdot(forward(a), y)`` equals
        ``grid_in.pixel_area * vdot(a, backward(y))``, with the fixed angular
        grid's cell area on the focal side (the same measure on which
        ``forward`` conserves energy). With a reference wavelength, each slice
        applies ``cmft_bwd`` on its scaled coordinates, whose built-in
        quadrature is the native cell area ``(s du)**2``, and divides by
        ``s = lambda_ref / lambda``; the product is the fixed-grid adjoint.
        At a wavelength whose native spacing makes the focal grid a complete
        conjugate grid, this is also the exact inverse propagation, so a round
        trip returns the input field.

        Args:
            field: Field in plane_out on grid_out, mono or chromatic.

        Returns:
            Field in plane_in on grid_in with the same spectrum.
        """
        validate_field(
            field, plane=self.plane_out, grid=self.grid_out, context="Fraunhofer"
        )
        x = grid_axis(self.grid_in)
        u = like(grid_axis(self.grid_out), field.data)
        scaling = self._chromatic_scaling(field)
        if scaling is None:
            data = cmft_bwd(field.data, x, u, precision=self.matmul_precision)
        else:

            def scaled(d, s):
                return cmft_bwd(d, x, u * s, precision=self.matmul_precision) / s

            each = jax.vmap(scaled) if scaling.ndim else scaled
            data = each(field.data, scaling)
        return Field(
            data=data,
            grid=self.grid_in,
            plane=self.plane_in,
            spectrum=field.spectrum,
        )

    def apply(self, field):
        """The forward map, :meth:`forward`.

        Args:
            field: Field in plane_in on grid_in, mono or chromatic.

        Returns:
            Field in plane_out on grid_out with the same spectrum.
        """
        return self.forward(field)

    def adjoint(self, field, template=None):
        """The weighted adjoint of :meth:`forward`, which is :meth:`backward`.

        Args:
            field: Field in plane_out on grid_out, mono or chromatic.
            template: Unused; the adjoint is direct.

        Returns:
            Field in plane_in on grid_in with the same spectrum.
        """
        return self.backward(field)


class WindowedFraunhofer(LinearStage):
    """An achromatic ``Fraunhofer`` with cached kernels and a pupil window.

    The forward sum runs over the rows and columns of ``window`` only, with its kernels
    built once, which is exact when the field is zero outside the window (the product of
    a field with stops whose support lies inside it) and drops content outside it. The
    full window is the cached transform alone. The window belongs to the stops in front
    of it, so ``plan`` derives it from their declared support and the shift bound.

    The adjoint is the conjugate-kernel sum from the focal grid back onto the window,
    with zeros elsewhere on the pupil grid; it is not an inverse, and it is the adjoint
    of the restricted forward, not of ``Fraunhofer.backward``.

    Attributes:
        field_linear: The crop and the two cached matrix products are linear.
        preserves_spectrum: The stage keeps the incident spectrum.
        grid_in: Pupil grid.
        grid_out: Focal grid.
        plane_in: Plane of the incoming field.
        plane_out: Plane of the returned field.
        window: ``((row0, row1), (col0, col1))`` half-open pupil window, static.
        matmul_precision: ``jax.lax.Precision`` of the matrix products, or None.
        kernel_y: Forward row kernel over the window rows.
        kernel_x: Forward column kernel over the window columns.
        separable: Declared structure: the transform is a product of row and column
            kernels.
        forward: Alias of ``apply``, the restricted forward map.
    """

    field_linear = True
    preserves_spectrum = True
    grid_in: PixelGrid
    grid_out: PixelGrid
    plane_in: PlaneKind = eqx.field(static=True)
    plane_out: PlaneKind = eqx.field(static=True)
    window: tuple = eqx.field(static=True)
    matmul_precision: jax.lax.Precision | None = eqx.field(static=True)
    kernel_y: jax.Array
    kernel_x: jax.Array
    separable = True

    @property
    def norm_bound(self):
        """Energy gain bound for the cropped kernels at their current values."""
        x, u = grid_axis(self.grid_in), grid_axis(self.grid_out)
        q = self.grid_in.step * self.grid_out.step
        # A row or column restriction cannot increase the full kernel's norm.
        full_norm = np.sqrt(cmft_norm_bound(x, u) / q)

        def kernel_bound(kernel, window):
            reference = kernel_fwd(x[slice(*window)], u)
            rounded = reference.astype(kernel.dtype)
            rounding = np.linalg.norm(reference - rounded)
            # Cached kernels are editable array leaves. Bound the effect of an
            # edit by its Frobenius norm without propagating a field.
            return full_norm + rounding + jnp.linalg.norm(kernel - rounded)

        rows, cols = self.window
        return q * kernel_bound(self.kernel_y, rows) * kernel_bound(self.kernel_x, cols)

    def __init__(self, transform, window=None, dtype=None):
        """Restrict an achromatic ``Fraunhofer`` to a pupil window.

        Args:
            transform: The achromatic ``Fraunhofer`` whose grids, planes and matmul
                precision are taken (its sampling gate has already run).
            window: ``((row0, row1), (col0, col1))`` half-open pupil window; ``None`` is
                the whole grid (cached kernels only).
            dtype: Real working precision of the kernels (built in float64 on the host);
                ``None`` is the active float precision.

        Raises:
            ValueError: The transform has a reference wavelength, or the window is
                empty or outside the grid.
        """
        if getattr(transform, "reference_wavelength_nm", None) is not None:
            raise ValueError(
                "a pupil window is for the achromatic transform; drop "
                "reference_wavelength_nm"
            )
        x = grid_axis(transform.grid_in)
        n_rows, n_cols = transform.grid_in.shape
        window = ((0, n_rows), (0, n_cols)) if window is None else window
        rows, cols = (tuple(int(v) for v in axis) for axis in window)
        for (lo, hi), n in ((rows, n_rows), (cols, n_cols)):
            if not 0 <= lo < hi <= n:
                raise ValueError(
                    f"window {window} is empty or outside the {(n_rows, n_cols)} "
                    "pupil samples"
                )
        u = grid_axis(transform.grid_out)
        self.grid_in = transform.grid_in
        self.grid_out = transform.grid_out
        self.plane_in = transform.plane_in
        self.plane_out = transform.plane_out
        self.window = (rows, cols)
        self.matmul_precision = transform.matmul_precision
        real = np.dtype(float_dtype() if dtype is None else dtype)
        complex_dtype = complex_of(real)
        self.kernel_y = jnp.asarray(
            kernel_fwd(x[rows[0] : rows[1]], u).astype(complex_dtype)
        )
        self.kernel_x = (
            self.kernel_y
            if rows == cols and n_rows == n_cols
            else jnp.asarray(kernel_fwd(x[cols[0] : cols[1]], u).astype(complex_dtype))
        )

    def spectral_breaks_nm(self) -> np.ndarray:
        """Fourier propagation varies smoothly with wavelength.

        Returns:
            Empty array.
        """
        return np.empty(0)

    def apply(self, field):
        """Propagate ``plane_in`` -> ``plane_out`` summing over the window only.

        Args:
            field: Field in plane_in on grid_in.

        Returns:
            Field in plane_out on grid_out with the same spectrum.
        """
        validate_field(
            field, plane=self.plane_in, grid=self.grid_in, context="WindowedFraunhofer"
        )
        x = grid_axis(self.grid_in)
        (r0, r1), (c0, c1) = self.window
        data = cmft_fwd_kernels(
            field.data[..., r0:r1, c0:c1],
            self.kernel_y,
            self.kernel_x,
            x[1] - x[0],
            self.matmul_precision,
        )
        return Field(
            data=data,
            grid=self.grid_out,
            plane=self.plane_out,
            spectrum=field.spectrum,
        )

    forward = apply

    def adjoint(self, field, template=None):
        """The weighted adjoint of :meth:`apply`: zero outside the pupil window.

        Args:
            field: Field in plane_out on grid_out.
            template: Unused; the adjoint is direct.

        Returns:
            Field in plane_in on grid_in, nonzero only inside the window.
        """
        validate_field(
            field,
            plane=self.plane_out,
            grid=self.grid_out,
            context="WindowedFraunhofer",
        )
        u = grid_axis(self.grid_out)
        du = like(u[1] - u[0], field.data)
        ky = jnp.conj(like(self.kernel_y, field.data))
        kx = jnp.conj(like(self.kernel_x, field.data))
        window = du**2 * _matmul(
            _matmul(ky.T, field.data, self.matmul_precision),
            kx,
            self.matmul_precision,
        )
        (r0, r1), (c0, c1) = self.window
        n_rows, n_cols = self.grid_in.shape
        leading = ((0, 0),) * (window.ndim - 2)
        data = jnp.pad(window, (*leading, (r0, n_rows - r1), (c0, n_cols - c1)))
        return Field(
            data=data, grid=self.grid_in, plane=self.plane_in, spectrum=field.spectrum
        )
