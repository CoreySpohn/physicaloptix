"""The affine final evaluator: the exit field on an arbitrary affine detector grid.

``AffineFraunhofer`` evaluates the Fourier integral of a pupil field at the
angles ``x_ij = B (n_ij - c) - d`` of a sheared, rotated, anisotropic grid with
no interpolation:

- ``B`` is the static basis of the output ``PixelGrid`` (arcsec per sample; it
  maps pixel offsets ``(dx, dy)`` to ``(x, y)``), ``c`` its static centre and
  ``d`` a traced displacement of the image in arcsec.
- A positive ``d`` moves the image toward higher indices (the sign of
  ``optixstuff`` detector registration): the field is sampled at ``-d``.
- ``B`` is factored on the host as a rotation ``Q`` times a triangular ``T``.
  ``Q`` is a static clock of the whole computational frame: the input field
  must be sampled on the clocked frame, whose coordinates are the sky
  coordinates rotated by ``Q^T``. ``T`` is exact in two matrix products with
  one elementwise phase in between for its shear term.
- On slanted pixels the two pixel axes turn differently. ``Q`` follows the
  first one (``T`` upper triangular), unless ``clock`` asks for the second
  (``T`` lower triangular). The pupil of an instrument is turned by one angle,
  and which axis has that angle is a fact of the instrument.
- The returned field has intensity in energy per square arcsecond, so the
  sum of ``|E|^2 |det B|`` over a complete grid equals the energy that left
  the last lossy element upstream of the pupil field.

Reflections between the entrance and the detector are not applied here: the
output grid is the detector frame, and sources are placed in it by the
caller's source parity.
"""

import dataclasses
import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.conversions import lambda_d_to_arcsec
from hwoutils.leaves import as_float_leaf
from hwoutils.precision import like
from jaxtyping import Array
from optixstuff.grids import PixelGrid

from physicaloptix._sky import optical_cutoff_cycles_per_sample
from physicaloptix.core import AbstractChromaticOp, Field, PlaneKind, validate_field
from physicaloptix.core.grid import grid_axis

SAME_CLOCK = 1e-9  # tol: algorithm, rad, one angle computed two ways


def _factor_basis(basis):
    """Split a nonsingular 2 by 2 basis into a proper rotation and an upper triangle.

    Args:
        basis: Static matrix mapping pixel offsets ``(dx, dy)`` to ``(x, y)``.

    Returns:
        ``(clock_rad, T)`` with ``basis = Q(clock_rad) @ T`` and ``T`` upper
        triangular (its diagonal may be negative for a reflected grid).
    """
    q, r = np.linalg.qr(np.asarray(basis, dtype=np.float64))
    flip = np.diag(np.sign(np.diag(r)))  # make the triangle's diagonal positive
    q, r = q @ flip, flip @ r
    if np.linalg.det(q) < 0:  # a reflection moves into the triangle as a sign
        mirror = np.diag([1.0, -1.0])
        q, r = q @ mirror, mirror @ r
    return math.atan2(q[1, 0], q[0, 0]), r


def _clocked_basis(basis, clock):
    """Factor a basis with the rotation of one of its two pixel axes.

    Args:
        basis: Static matrix mapping pixel offsets ``(dx, dy)`` to ``(x, y)``.
        clock: The rotation asked for in radians, or None for that of the first axis.

    Returns:
        ``(clock_rad, triangle, second)``. If ``second``, the rotation is that of the
        second axis and ``triangle`` is upper triangular for the basis with both
        its rows and its columns exchanged.
    """
    first, tri = _factor_basis(basis)
    if clock is None or abs(math.remainder(first - clock, math.tau)) <= SAME_CLOCK:
        return first, tri, False
    exchanged = np.asarray(basis, dtype=np.float64)[::-1, ::-1]
    mirrored, swapped = _factor_basis(exchanged)
    if np.linalg.det(exchanged) < 0:
        # The second axis of a reflected grid points the other way: half a turn.
        mirrored, swapped = mirrored - math.copysign(math.pi, mirrored), -swapped
    if abs(math.remainder(-mirrored - clock, math.tau)) <= SAME_CLOCK:
        return -mirrored, swapped, True
    return first, tri, False


def _waves_on(u, x, data):
    """Return ``exp(-2 pi i u x) @ data`` for an axis x that is centred on zero.

    Two samples on opposite sides share a cosine, and a sine but for its sign. So half
    of the rows are left, and the two matrices are real, which halves the work.
    """
    n = len(x)
    far, near = data[: n // 2][::-1], data[n // 2 :]
    if n % 2:
        far = jnp.concatenate((jnp.zeros_like(near[:1]), far))
    angle = 2 * jnp.pi * u[:, None] * x[n // 2 :]
    even, odd = near + far, near - far
    apart = lambda z: jnp.concatenate((z.real, z.imag), axis=1)  # noqa: E731
    even_real, even_imag = jnp.split(jnp.cos(angle) @ apart(even), 2, axis=1)
    odd_real, odd_imag = jnp.split(jnp.sin(angle) @ apart(odd), 2, axis=1)
    return jax.lax.complex(even_real + odd_imag, even_imag - odd_real)


class AffineFraunhofer(AbstractChromaticOp):
    """Pupil field to an affine arcsec grid, with a traced image displacement.

    Built unbound; ``at_wavelength`` returns the operator that acts at one
    wavelength (so it serves as the last stage of a late-bound path).

    Attributes:
        field_linear: The map is linear in the field.
        grid_in: Centred square pupil grid in pupil diameters, in the clocked
            frame (see ``clock_rad``).
        grid_out: Output grid in arcsec; any nonsingular basis.
        pupil_diameter_m: Pupil diameter in meters, the lambda/D scale.
        displacement_arcsec: Traced ``(x, y)`` displacement of the image on the
            detector in arcsec, positive toward higher pixel indices.
        wavelength_nm: Bound wavelength in nanometers, or None while unbound.
        plane_in: Plane the input field must be in.
        plane_out: Plane the output field is tagged with.
        clock: Rotation of the frame of the pupil in radians, that of the first or
            of the second pixel axis. None, or another angle, gives that of the
            first: compare ``clock_rad`` with what was asked for.
    """

    field_linear = True
    grid_in: PixelGrid
    grid_out: PixelGrid
    pupil_diameter_m: float = eqx.field(static=True)
    displacement_arcsec: Array = eqx.field(default=(0.0, 0.0), converter=as_float_leaf)
    wavelength_nm: float | None = eqx.field(static=True, default=None)
    plane_in: PlaneKind = eqx.field(static=True, default=PlaneKind.PUPIL)
    plane_out: PlaneKind = eqx.field(static=True, default=PlaneKind.FOCAL)
    clock: float | None = eqx.field(static=True, default=None)

    def __check_init__(self):
        """Validate the units, the pupil grid and the displacement shape."""
        if self.grid_out.unit != "arcsec":
            raise ValueError(f"grid_out must be in arcsec, got {self.grid_out.unit!r}")
        grid_axis(self.grid_in)  # centred square
        if self.displacement_arcsec.shape != (2,):
            raise ValueError("displacement_arcsec must have shape (2,) as (x, y)")

    def spectral_breaks_nm(self):
        """Fourier evaluation varies smoothly with wavelength.

        Returns:
            Empty array.
        """
        return np.empty(0)

    @property
    def clock_rad(self):
        """Static rotation of the computational frame, in radians.

        Returns:
            The angle of ``Q`` in ``basis = Q T``, positive from +x toward +y.
            The pupil field must be sampled on coordinates ``Q^T`` times the
            sky coordinates.
        """
        return _clocked_basis(self.grid_out.basis, self.clock)[0]

    def to_clocked(self, vectors):
        """Express sky-frame ``(x, y)`` vectors in the clocked frame: ``Q^T v``.

        The one definition of the clocked frame. The displacement of the call
        and the source offsets of ``PolychromaticPath`` both go through it, so a
        source and the registration are rotated by the same matrix.

        Args:
            vectors: Array ``(..., 2)`` of ``(x, y)`` offsets in the frame of the
                output grid's axes (arcsec), traced or concrete.

        Returns:
            Array of the same shape: the vectors on the axes of the clocked frame.
        """
        vectors = jnp.asarray(vectors)
        return jnp.stack(self._clocked_xy(vectors), axis=-1)

    def _clocked_xy(self, vectors):
        """Rotate host grid corners or traced positions with the same clock."""
        clock = self.clock_rad
        cos, sin = math.cos(clock), math.sin(clock)
        x, y = vectors[..., 0], vectors[..., 1]
        return cos * x + sin * y, -sin * x + cos * y

    def clocked_corners(self):
        """Outer grid corners in the pupil frame, before image displacement.

        Returns:
            Host array of shape (4, 2) in arcsec.
        """
        return np.stack(self._clocked_xy(self.grid_out.corners()), axis=-1)

    def optical_cutoff_cycles_per_pixel(self):
        """Per-axis optical cutoff of the image on the output grid.

        The intensity of a diffraction-limited image has no power beyond the
        spatial frequency ``D / lambda``. Along each pixel axis the step is the
        length of the matching basis column, so the cutoff is that length times
        ``D / lambda``, in cycles per pixel. The image is sampled without
        aliasing along an axis when this is at most 0.5 (Nyquist).

        Returns:
            Array ``(x, y)`` of cutoffs in cycles per output pixel, at the
            bound wavelength.

        Raises:
            ValueError: The operator is unbound.
        """
        if self.wavelength_nm is None:
            raise ValueError(
                "AffineFraunhofer is unbound; call at_wavelength(...) first"
            )
        return np.asarray(
            optical_cutoff_cycles_per_sample(
                self.grid_out, self.wavelength_nm, self.pupil_diameter_m
            )
        )

    def at_wavelength(self, wavelength_nm):
        """The operator bound to ``wavelength_nm``.

        Args:
            wavelength_nm: Wavelength in nanometers.

        Returns:
            The same operator with the wavelength bound; leaves are shared.
        """
        return dataclasses.replace(self, wavelength_nm=float(wavelength_nm))

    def __call__(self, field):
        """Evaluate the pupil field on the output grid.

        Args:
            field: Mono field in the input plane on ``grid_in``.

        Returns:
            Focal-plane field on ``grid_out`` whose squared magnitude is
            energy per square arcsec.

        Raises:
            ValueError: The operator is unbound, or the field is chromatic.
        """
        if self.wavelength_nm is None:
            raise ValueError(
                "AffineFraunhofer is unbound; call at_wavelength(...) first"
            )
        return self.evaluate(field, self.wavelength_nm)

    def evaluate(self, field, wavelength_nm):
        """Evaluate the Fourier sum at a supplied, possibly traced wavelength.

        Args:
            field: Monochromatic field on the clocked pupil grid.
            wavelength_nm: Scalar wavelength in nanometers.

        Returns:
            Focal field in amplitude per arcsec on the affine grid.
        """
        if field.spectrum is not None:
            raise ValueError("AffineFraunhofer acts on mono fields")
        validate_field(
            field, plane=self.plane_in, grid=self.grid_in, context="AffineFraunhofer"
        )
        data = field.data
        _, tri, second = _clocked_basis(self.grid_out.basis, self.clock)
        tri = like(tri, data)
        lod = lambda_d_to_arcsec(1.0, wavelength_nm, self.pupil_diameter_m)
        ny, nx = self.grid_out.shape
        x = like(grid_axis(self.grid_in), data)
        dcol = like(np.arange(nx) - self.grid_out.center_x, data)
        drow = like(np.arange(ny) - self.grid_out.center_y, data)
        disp = like(self.displacement_arcsec, data)
        dx_c, dy_c = self.to_clocked(disp)  # displacement in the clocked frame
        if second:
            # With x and y, and rows and columns, exchanged the triangle is upper.
            data, dcol, drow, dx_c, dy_c = data.T, drow, dcol, dy_c, dx_c
        u_y = (tri[1, 1] * drow - dy_c) / lod  # row frequency (lambda/D)
        shear = (tri[0, 1] * drow - dx_c) / lod  # row-dependent column frequency
        u_x = tri[0, 0] * dcol / lod
        stage_one = _waves_on(u_y, x, data)  # (ny, npup columns)
        stage_one = stage_one * jnp.exp(-2j * jnp.pi * shear[:, None] * x[None, :])
        out = (self.grid_in.pixel_area / lod) * _waves_on(u_x, x, stage_one.T).T
        out = out.T if second else out
        return Field(data=out, grid=self.grid_out, plane=self.plane_out)

    def prepare(self, name=None):
        """The operator is ready as built.

        Args:
            name: Stage name, unused.

        Returns:
            This operator.
        """
        return self
