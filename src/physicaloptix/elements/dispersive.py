"""Screens whose path or response depends on wavelength in a tabulated way."""

import dataclasses
import math
from typing import ClassVar, Self

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import nm2um
from hwoutils.conversions import lambda_d_to_arcsec
from hwoutils.interpolation import interp_linear
from hwoutils.leaves import HostGrid, as_complex_leaf, as_float_leaf, is_concrete
from hwoutils.precision import complex_of, like
from jaxtyping import Array, ArrayLike
from optixstuff.grids import PixelGrid

from physicaloptix.core import (
    AbstractChromaticOp,
    Field,
    PlaneKind,
    validate_field,
)
from physicaloptix.elements.base import AbstractCommandableElement, SampledOptic
from physicaloptix.elements.basis import ModeBasis
from physicaloptix.elements.phase_screen import SampledPhaseScreen
from physicaloptix.phasors import tilt_phasor


class DispersiveScreen(AbstractCommandableElement, AbstractChromaticOp):
    """A pupil-plane response ``exp(sum_k c_k D_k(lambda) B_k)`` from a mode basis.

    The chromatic generalization of ``PhaseScreen``: instead of the OPD law
    ``i 2 pi / lambda``, each mode carries a tabulated complex dispersion
    kernel ``D_k(lambda)`` -- the complex log-response per unit coefficient
    per unit ``B`` (imaginary part is phase, real part is log-amplitude), so
    coatings and dichroics with an arbitrary wavelength dependence can be
    represented. ``D_k = i 2 pi / lambda`` with ``B`` in the same length unit
    as ``lambda`` reproduces ``PhaseScreen`` exactly at table nodes (between
    nodes, linear interpolation of ``1/lambda`` carries a small convexity
    error). The kernel is tabulated at ``table_wavelengths_nm`` (strictly
    increasing) and linearly interpolated at the incoming field's
    wavelengths. Wavelengths outside the table span clamp to the end values,
    as in ``BeamSplitter.dichroic``. A monochromatic field evaluates at the
    static ``wavelength_nm``.
    ``basis.kind`` is deliberately not checked: the kernel semantics is
    kind-agnostic.

    Attributes:
        field_linear: The chromatic response multiplies each incident sample.
        preserves_spectrum: The stage keeps the incident spectrum.
        basis: Mode basis whose coefficients are the command and whose modes carry the
            spatial maps.
        kernel: Complex dispersion table D_k, shape (m, n_table).
        table_wavelengths_nm: Strictly increasing table wavelengths in nanometers, shape
            (n_table,).
        grid: Plane grid the basis and the incoming field live on.
        wavelength_nm: Evaluation wavelength in nanometers for monochromatic fields.
        plane: Plane the screen acts in.
    """

    field_linear = True
    preserves_spectrum = True
    basis: ModeBasis
    kernel: Array
    table_wavelengths_nm: Array
    grid: PixelGrid
    wavelength_nm: float = eqx.field(static=True)
    plane: PlaneKind = eqx.field(static=True)

    @property
    def norm_bound(self):
        """Peak amplitude over all pixels and wavelength interpolation intervals."""

        # The real log-response at each pixel is piecewise linear in wavelength.
        def peak(kernel):
            response = jnp.tensordot(self.command * kernel, self.basis.B, axes=1)
            return jnp.max(jnp.real(response))

        return jnp.exp(jnp.max(jax.lax.map(peak, self.kernel.T)))

    def __init__(
        self,
        basis,
        kernel,
        table_wavelengths_nm,
        grid,
        *,
        wavelength_nm,
        plane=PlaneKind.PUPIL,
    ):
        """Build a dispersive screen from a mode basis and a kernel table.

        Args:
            basis: The ``ModeBasis`` whose ``coeffs`` are the command/drift
                state and whose ``B`` carries the spatial maps.
            kernel: Complex dispersion table ``D_k``, shape ``(m, n_table)``.
            table_wavelengths_nm: Strictly increasing table wavelengths,
                shape ``(n_table,)``.
            grid: The plane grid the basis and incoming field live on.
            wavelength_nm: Evaluation wavelength for monochromatic fields.
            plane: The plane the screen acts in (default pupil).
        """
        self.basis = basis
        self.kernel = as_complex_leaf(kernel)
        self.table_wavelengths_nm = as_float_leaf(table_wavelengths_nm)
        self.grid = grid
        self.wavelength_nm = float(wavelength_nm)
        self.plane = plane

    def __check_init__(self):
        """Validate basis/grid/kernel shapes and table monotonicity."""
        npix = self.grid.shape[0]
        if self.basis.B.shape[-2:] != (npix, npix):
            raise ValueError(
                f"basis B {tuple(self.basis.B.shape)} does not match grid "
                f"({npix}, {npix})"
            )
        if self.table_wavelengths_nm.ndim != 1:
            raise ValueError("table_wavelengths_nm must be 1D")
        if self.kernel.shape != (
            self.basis.n_modes,
            self.table_wavelengths_nm.shape[0],
        ):
            raise ValueError(
                f"kernel shape {self.kernel.shape} must be (n_modes, n_table) "
                f"= ({self.basis.n_modes}, {self.table_wavelengths_nm.shape[0]})"
            )
        # Host-side value gate, same pattern as the OpticalSystem energy gate.
        table = np.asarray(self.table_wavelengths_nm)
        if not np.all(np.diff(table) > 0):
            raise ValueError("table_wavelengths_nm must be strictly increasing")

    @property
    def command(self) -> Array:
        """The mode coefficients supplied to the dispersive kernel."""
        return self.basis.coeffs

    @property
    def command_kind(self) -> None:
        """None: the kernel, not the basis kind, sets the wavelength law.

        A per-mode dispersion kernel has no single monochromatic wavelength
        law, so a linearization of this command is tabulated on wavelength
        nodes before it becomes a speckle response.
        """
        return None

    def with_command(self, command: Array) -> Self:
        """Return a screen with the specified command.

        Args:
            command: Replacement basis coefficients, shape (m,).

        Returns:
            A screen whose basis coefficients are the new command.
        """
        return eqx.tree_at(lambda screen: screen.basis.coeffs, self, command)

    def spectral_breaks_nm(self) -> np.ndarray:
        """Nodes of the linearly interpolated, endpoint-clamped kernel [nm].

        Returns:
            Table wavelengths in nanometers, where the interpolated kernel changes
            slope.
        """
        return np.asarray(self.table_wavelengths_nm)

    def kernel_at(self, wavelengths_nm):
        """Interpolated kernel ``D_k`` at given wavelengths, shape ``(m, w)``.

        Complex linear interpolation of the table; wavelengths outside the
        table span clamp to the end values.

        Args:
            wavelengths_nm: Query wavelengths, scalar or array-like.

        Returns:
            The complex kernel evaluated per mode per query wavelength.
        """
        return self._kernel_at(wavelengths_nm)

    def _kernel_at(self, wavelengths_nm, *owners):
        """Interpolate at the common working width of the query, table and field."""
        device_dtypes = [
            v.dtype for v in jax.tree.leaves(wavelengths_nm) if isinstance(v, jax.Array)
        ]
        dtype = jnp.finfo(
            jnp.result_type(
                self.kernel, self.table_wavelengths_nm, *owners, *device_dtypes
            )
        ).dtype
        table = self.table_wavelengths_nm.astype(dtype)
        kernel = self.kernel.astype(complex_of(dtype))

        def interpolate(query, nodes):
            return jax.vmap(lambda row: interp_linear(query, nodes, row))(kernel)

        if not device_dtypes:
            host = np.atleast_1d(wavelengths_nm)
            if host.dtype.itemsize > dtype.itemsize:
                # Put each query's origin on a representable wavelength. Its
                # host residual can then resolve even adjacent table nodes.
                with np.errstate(over="ignore"):
                    origin = host.astype(dtype)
                    origin = np.where(np.isfinite(origin), origin, 0)
                    residual = (host - origin).astype(dtype)
                if np.any(residual):
                    result = jax.vmap(
                        lambda base, delta: interpolate(delta, table - base),
                        out_axes=1,
                    )(origin.ravel(), residual.ravel())
                    return result.reshape((kernel.shape[0], *host.shape))
        return interpolate(
            jnp.atleast_1d(jnp.asarray(wavelengths_nm, dtype=dtype)), table
        )

    def __call__(self, field):
        """Apply the chromatic response (same plane and grid).

        Args:
            field: The incident field, monochromatic or chromatic.

        Returns:
            The field multiplied by ``exp(sum_k c_k D_k(lambda) B_k)``.
        """
        validate_field(
            field, plane=self.plane, grid=self.grid, context="DispersiveScreen"
        )
        if field.spectrum is None:
            response = self._transmission(self.wavelength_nm, field.data)
        else:
            d = self._kernel_at(
                field.spectrum.nodes_nm[0], field.data, self.command, self.basis.B
            )
            log_response = jnp.einsum("m,mw,myx->wyx", self.command, d, self.basis.B)
            response = jnp.exp(log_response)
        return Field(
            data=field.data * response,
            grid=field.grid,
            plane=field.plane,
            spectrum=field.spectrum,
        )

    def _transmission(self, wavelength_nm, *owners):
        d = self._kernel_at(wavelength_nm, *owners, self.command, self.basis.B)
        return jnp.exp(jnp.tensordot(self.command * d[:, 0], self.basis.B, axes=1))

    def at_wavelength(self, wavelength_nm):
        """The same screen evaluated at a new monochromatic wavelength.

        Args:
            wavelength_nm: Scalar wavelength in nanometers.

        Returns:
            A ``DispersiveScreen`` sharing the basis, kernel and grid, or a
            ``SampledOptic`` carrying the response when the wavelength is traced.
        """
        if not is_concrete(wavelength_nm):
            return SampledOptic(
                self._transmission(wavelength_nm), self.grid, self.plane
            )
        return dataclasses.replace(self, wavelength_nm=wavelength_nm)


class TabulatedPhaseScreen(AbstractChromaticOp):
    """A path measured at some wavelengths, linear in wavelength between them.

    The path is interpolated, and only then divided by the wavelength. A wavelength
    outside the table is refused.

    Attributes:
        opd_nm: Path at each wavelength of the table, shape (K, n, n).
        wavelengths_nm: Increasing wavelengths of the table in nm, two or more.
        grid: Pupil grid of the maps.
    """

    opd_nm: Array = eqx.field(converter=as_float_leaf)
    wavelengths_nm: HostGrid = eqx.field(static=True, converter=HostGrid)
    grid: PixelGrid
    plane: ClassVar[PlaneKind] = PlaneKind.PUPIL

    def __check_init__(self):
        """Refuse maps that do not belong to the table or to the grid."""
        table = self.wavelengths_nm.values
        if self.opd_nm.shape != (table.size, *self.grid.shape):
            raise ValueError(
                f"expected maps of shape {(table.size, *self.grid.shape)}, one per "
                f"wavelength, got {self.opd_nm.shape}"
            )
        if table.size < 2 or not table[0] > 0 or not np.all(np.diff(table) > 0):
            raise ValueError(
                "a table needs two or more wavelengths that are positive and increase; "
                "a path that holds at every wavelength is a SampledPhaseScreen"
            )

    def spectral_breaks_nm(self) -> np.ndarray:
        """Return the wavelengths of the table, where the path changes its slope."""
        return self.wavelengths_nm.values

    def at_wavelength(self, wavelength_nm: ArrayLike):
        """Return the screen at one wavelength in nm, which may be traced."""
        opd = interp_linear(
            wavelength_nm, self.wavelengths_nm, self.opd_nm, axis=0, tail="raise"
        )
        return SampledPhaseScreen(opd, self.grid).at_wavelength(wavelength_nm)


class DispersiveTilt(AbstractChromaticOp):
    """Move the image by an angle that changes smoothly with the wavelength.

    Glass with a wedge does this, such as a filter, the substrate of a mask or a prism,
    and so do the atmosphere and what a dispersion corrector leaves of it. In front of a
    focal mask the star moves on the mask. Behind the mask only the image moves.

    The angle is a polynomial in ``t``, the wavelength less ``reference_nm`` in
    micrometers::

        shift_arcsec[0] + shift_arcsec[1] * t + shift_arcsec[2] * t**2 + ...

    The coefficients are free values for a fit. The first one moves every wavelength
    alike, as the pointing does in front of a mask and the place of the detector behind
    it, so do not fit both. A polynomial has no bend, and an integral over a band needs
    no break. ``TabulatedPhaseScreen`` holds a path of any shape instead, on straight
    lines between the wavelengths of its table.

    A pupil of ``n`` samples repeats its image every ``n`` lambda/D. Take more samples
    if the image moves by a good part of that.

    Attributes:
        shift_arcsec: Coefficients (x, y) of each power, shape (K, 2), in arcsec per
            micrometer to that power. The image moves toward larger x and y of the
            plane in which the stage stands.
        reference_nm: Wavelength in nm at which the shift is the first coefficient.
        diameter_m: Width of the pupil grid in meters.
        grid: Pupil grid, in pupil diameters.
        plane: The stage acts in a pupil.
    """

    shift_arcsec: Array = eqx.field(converter=as_float_leaf)
    reference_nm: float = eqx.field(static=True, converter=float, kw_only=True)
    diameter_m: float = eqx.field(static=True, converter=float, kw_only=True)
    grid: PixelGrid = eqx.field(kw_only=True)
    plane: ClassVar[PlaneKind] = PlaneKind.PUPIL

    def __check_init__(self):
        """Refuse a table, a wavelength or a pupil that does not give an angle."""
        if self.shift_arcsec.ndim != 2 or self.shift_arcsec.shape[1] != 2:
            raise ValueError(
                "shift_arcsec needs a row (x, y) for each power of the wavelength, "
                f"got shape {self.shift_arcsec.shape}"
            )
        for name in ("reference_nm", "diameter_m"):
            if not 0 < getattr(self, name) < math.inf:
                raise ValueError(f"{name} must be positive and finite")
        if self.grid.unit != "pupil_diameter":
            raise ValueError("the grid of a tilt must be in pupil diameters")

    def spectral_breaks_nm(self) -> np.ndarray:
        """Return no wavelengths: the angle has no bend."""
        return np.empty(0)

    def at_wavelength(self, wavelength_nm: ArrayLike) -> SampledOptic:
        """Return the tilt at one wavelength in nm, which may be traced."""
        nm = like(wavelength_nm, self.shift_arcsec)
        away_um = (nm - self.reference_nm) * nm2um
        shift_arcsec = jnp.polyval(self.shift_arcsec[::-1], away_um)
        shift_lod = shift_arcsec / lambda_d_to_arcsec(1.0, nm, self.diameter_m)
        xy = self.grid.coordinates(dtype=nm.dtype)
        return SampledOptic(tilt_phasor(tuple(xy), shift_lod), self.grid, self.plane)
