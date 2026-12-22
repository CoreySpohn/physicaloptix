"""Incoherent focal densities from a live pupil relay."""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.conversions import lambda_d_to_arcsec
from hwoutils.leaves import as_float_leaf, is_concrete
from hwoutils.precision import float_dtype, like, require_float64
from jaxtyping import Array, ArrayLike
from optixstuff.grids import PixelGrid
from optixstuff.light import PIXEL_UNKNOWN, Image, Pose, Wavefront
from optixstuff.optics import AbstractOptics, Support
from optixstuff.spectral import Band

from physicaloptix._extended import (
    bound_stages,
    extended_data,
    is_pointwise,
    is_shift_invariant,
    reflect,
)
from physicaloptix._sampling import _check_focal_stage
from physicaloptix._sky import unit_energy
from physicaloptix.core import ChromaticTable, Field, PlaneKind
from physicaloptix.elements import (
    AngularMask,
    DispersiveScreen,
    ModeBasis,
    MultiScaleVortex,
    ParametricFocalMask,
)
from physicaloptix.path import OpticalPath, _planes
from physicaloptix.phasors import tilt_phasor
from physicaloptix.transforms import AffineFraunhofer

# Marking needs only the radius. Let JAX discard the edge propagation
# even for an eager call to columns.
_mark_source = eqx.filter_jit(AbstractOptics.mark_source)

# Reading a row of the relay at the cells costs up to a quarter of a propagation, as
# timed with 128 and 256 pupil samples and 73 by 73 cells.
_READ = 0.25  # tol: algorithm, propagations


def _disk_rule():
    """Seven points of a disk of unit diameter, and mixtures of their fields.

    The points average polynomials of degree five. A relay is linear, so any unitary
    mixture of the seven weighted fields gives the same sum of images. These start with
    the mean field and its two tilts. The others are of second order in the diameter.
    """
    angle = np.arange(6) * (math.pi / 3)
    x = np.append(0.0, np.cos(angle)) / math.sqrt(6)
    y = np.append(0.0, np.sin(angle)) / math.sqrt(6)
    root = np.sqrt(np.array([2.0] + [1.0] * 6) / 8)
    powers = (x**0, x, y, x * y, x**2 - y**2, x**2 + y**2, x**3 - 3 * x * y**2)
    unitary, _ = np.linalg.qr(root[:, None] * np.stack(powers, axis=1))
    return np.stack([x, y], axis=1), root[:, None] * unitary


_POINTS, _MIXTURES = _disk_rule()


class LiveOptics(AbstractOptics):
    """An entrance field and a pupil relay over a continuous band.

    The entrance is normalized to unit power at each read. Put losses in the
    named stages. Sample all maps on the axes of the science grid's rotation
    (AffineFraunhofer.clock_rad). The pupil diameter sets the bandwidth.
    The exit pupil must lie inside that circle, including after a relay.

    The modes give entrance OPD maps with coefficients in nm. A supplied
    wavefront adds to those coefficients by name, and a mode that it does not
    name keeps its own.
    Sample the modes with detector handedness on the clocked axes. The
    path reflects them back to the entrance so that OPD growing toward
    +x or +y moves the image like a source displaced in that direction.
    Fixed aberrations in a stage use the local coordinates of that stage.

    A uniform disk takes seven propagations, and at diameter zero it is a
    point, to rounding. For NIRCam's mask treat the star as a point
    (pass None). At 500 nm on a 6 m pupil, for a 1 mas
    disk at 2 to 5 lambda/D, the largest absolute contrast error was
    5e-14 for both charge-four and charge-six vortices (mean contrasts
    3.6e-10 and 7.6e-12). The rule captures 8/9 of a sixth-order leak.
    For a 2 mas disk at charge six the error rose to 3e-12 at 1.1e-11.

    For a small Gaussian spread in ten modes behind a 2100 nm occulter
    with 70 nm static error, the worst pixel error at 3 to 6 lambda/D
    was 0.04 percent of local starlight for 7.5 nm total rms and 1.2
    percent for 7.5 nm per mode. At 500 nm with a charge-six vortex it
    was 1.4 percent for 100 pm per mode. Check larger excursions against
    resolved averages. A root with R columns costs 1 + 2R propagations
    for a point and 7(1 + 2R) for a disk, per node. The product retains
    mixed star and spread terms that matter near a deep null.

    star_tolerance is the error in contrast that a disk with a spread may
    have in exchange for 7 + 6R propagations. The seven fields of the disk are
    mixed into their mean, two tilts and four small ones, and the spread
    reaches the first three. What that omits is bounded beforehand from the
    pupil, the declared gains of the stages and the spread. Where the bound
    exceeds the tolerance, and with the default of zero, the full product is
    used. Behind a charge-six vortex, for a 1 mas disk and ten modes, a
    tolerance of 1e-12 admits 2 pm per mode and refuses 19 pm. The bound is
    about 1e4 times the error. A read under vmap computes both.

    Unpolarized light is the average of two images. polarizations gives each
    of them its own pupil stages (transmissions, OPD screens, dispersive
    screens) in front of the common path. Both see the same entrance, modes
    and wavefront, and cost twice as much.

    The single option narrows the bound path, entrance and propagation.
    Parameters, geometry checks, spectral binding, incoherent averages and
    returned density stay double. On CPU with a charge-six vortex and
    40 modes at 3 to 8 lambda/D, the median local intensity error and
    relative least-squares step error were 0.03 and 0.45 percent at
    2.5e-10 mean contrast, 0.01 and 0.12 percent at 2.9e-9, and 0.004
    and 0.05 percent at 2.9e-8. At 9.5e-11 in a two-mode test the
    95th percentile pixel error reached 0.53 percent. Check each design
    and use double precision for accepted values and uncertainties.

    The positive integer batch_size limits simultaneous propagations
    (default one). Batch the disk and spread points first, then use
    any remaining capacity for simultaneous wavelengths.
    """

    entrance: Field
    path: OpticalPath
    band: Band = eqx.field(static=True)
    diameter_m: float = eqx.field(static=True)
    modes: ModeBasis | None = None
    clock_rad: float = eqx.field(static=True, default=0.0)
    single: bool = eqx.field(static=True, default=False)
    batch_size: int = eqx.field(static=True, default=1)
    polarizations: tuple[OpticalPath, OpticalPath] | None = None
    star_tolerance: float = eqx.field(static=True, default=0.0)

    def __check_init__(self):
        """Reject incompatible pupils, OPD bases and fixed-node stages."""
        require_float64("LiveOptics", self)
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if not 0 < self.diameter_m < math.inf or not math.isfinite(self.clock_rad):
            raise ValueError("expected a finite positive diameter and a finite clock")
        if not 0 <= self.star_tolerance < math.inf:
            raise ValueError("expected a finite nonnegative star_tolerance")
        pupil = self.entrance.grid
        if (
            self.entrance.spectrum is not None
            or self.entrance.plane != PlaneKind.PUPIL
            or pupil.shape[0] < 2
            or pupil != PixelGrid.pupil(pupil.shape[0])
        ):
            raise ValueError("expected a mono entrance on PixelGrid.pupil(n), n >= 2")
        if self.modes is not None and self.modes.names is None:
            raise ValueError("the entrance modes require names on the basis")
        if self.modes is not None and (
            self.modes.grid_shape != pupil.shape or self.modes.kind != "opd"
        ):
            raise ValueError("expected OPD modes on the entrance pupil")
        if self.polarizations is not None and len(self.polarizations) != 2:
            raise ValueError("expected the stages of two polarizations")
        for stage in (stage for path in self._paths for stage in path.stages):
            op = stage.op
            _check_focal_stage(stage.name, op, self.diameter_m)
            if isinstance(op, ChromaticTable | ParametricFocalMask):
                raise ValueError(f"stage {stage.name!r} needs a continuous band")
            if _planes(op) != (PlaneKind.PUPIL, PlaneKind.PUPIL):
                raise ValueError(f"stage {stage.name!r} must relay the pupil")
            grid = (
                op.transform.grid_in
                if isinstance(op, AngularMask)
                else getattr(op, "grid", pupil)
            )
            if grid != pupil:
                raise ValueError(f"stage {stage.name!r} has a different pupil grid")
            if isinstance(op, DispersiveScreen):
                knots = op.table_wavelengths_nm
                if not knots.size or (is_concrete(knots) and not self._covers(knots)):
                    raise ValueError(f"stage {stage.name!r} does not cover the band")
        for stage in (stage for path in self._paths for stage in bound_stages(path)):
            if not stage.field_linear:
                raise ValueError(f"stage {stage.name!r} must declare field_linear")
        for path in self.polarizations or ():
            if not all(is_pointwise(stage.op) for stage in bound_stages(path)):
                raise ValueError("a polarization may only multiply the pupil")

    @property
    def _paths(self) -> tuple[OpticalPath, ...]:
        """The whole path of each polarization, or the one path of both."""
        if self.polarizations is None:
            return (self.path,)
        return tuple(
            OpticalPath(own.stages + self.path.stages) for own in self.polarizations
        )

    def _covers(self, knots):
        return (knots[0] <= self.band.low_nm) & (knots[-1] >= self.band.high_nm)

    def _lod_arcsec(self, nm: float) -> float:
        return float(lambda_d_to_arcsec(1.0, nm, self.diameter_m))

    @property
    def _vortex_limit_lod(self) -> float:
        return min(
            (
                stage.op.untapered_half_width_lod
                for stage in self.path.stages
                if isinstance(stage.op, MultiScaleVortex)
            ),
            default=math.inf,
        )

    @property
    def reach_arcsec(self) -> float:
        """Source radius inside the blue Fourier band and every vortex taper."""
        radius = min(0.375 / self.entrance.grid.step, self._vortex_limit_lod)
        return radius * self._lod_arcsec(self.band.low_nm)

    @property
    def _cutoff(self) -> float:
        return 1 / self._lod_arcsec(self.band.low_nm)

    @property
    def _radius_arcsec(self) -> float:
        return min(4 * self._lod_arcsec(self.band.high_nm), self.reach_arcsec / 2)

    @property
    def support(self) -> Support:
        """Estimate the wings from one blue-edge propagation of the current path."""
        n = self.entrance.grid.shape[0]
        step = 0.4 * self._lod_arcsec(self.band.low_nm)
        c, s = math.cos(self.clock_rad), math.sin(self.clock_rad)
        basis = ((step * c, -step * s), (step * s, step * c))
        grid = PixelGrid((2 * n, 2 * n), n - 0.5, n - 0.5, basis, "arcsec")
        at = 0.9 * self.reach_arcsec * jnp.array([c, s])
        nm = jnp.asarray(self.band.low_nm)
        entrance = unit_energy(self.entrance)
        data = sum(
            self._point(path, entrance, at, nm, grid, self.modes, None)
            for path in self._paths
        ) / len(self._paths)
        x, y = grid.coordinates()
        far = jnp.hypot(x - at[0], y - at[1]) > self._radius_arcsec
        return Support(
            radius_arcsec=self._radius_arcsec,
            leak_estimate_per_arcsec2=4 * jnp.max(jnp.where(far, data, 0.0)),
            basis=(
                "Four times the peak density sampled outside the radius for a "
                "point at 90 percent of the reach along clocked +x, at the blue "
                "band edge with the current pupil and mode coefficients. Check "
                "other directions, wavelengths and wavefronts separately."
            ),
        )

    def cells(self, grid: PixelGrid) -> PixelGrid:
        """Cover the field plus the wings on the clocked axes, within the reach."""
        if grid.unit != "arcsec":
            raise ValueError("expected a grid in arcsec")
        pitch = 0.9 * self._lod_arcsec(self.band.low_nm)
        science = AffineFraunhofer(self.entrance.grid, grid, self.diameter_m)
        half = np.max(np.abs(science.clocked_corners())) + self._radius_arcsec
        extent = min(
            math.ceil(half / pitch),
            math.floor(self.reach_arcsec / (math.sqrt(2) * pitch)),
        )
        c, s = pitch * math.cos(self.clock_rad), pitch * math.sin(self.clock_rad)
        return PixelGrid(
            (2 * extent + 1,) * 2,
            extent,
            extent,
            ((c, -s), (s, c)),
            "arcsec",
            orientation=grid.orientation,
        )

    def _exit_field(self, path, entrance, offset, nm, grid, modes, shift):
        # A traced surface can change after construction. Never let its
        # interpolator silently clamp wavelengths outside its table.
        for stage in path.stages:
            if isinstance(stage.op, DispersiveScreen):
                nm = eqx.error_if(
                    nm,
                    ~self._covers(stage.op.table_wavelengths_nm),
                    f"stage {stage.name!r} does not cover the band",
                )
        field, science, nm = path._exit_field(
            entrance,
            offset,
            nm,
            grid,
            single=self.single,
            band=self.band,
            diameter_m=self.diameter_m,
            clock_rad=self.clock_rad,
            wavefront=modes,
            shift_arcsec=shift,
        )
        if self.single and field.data.dtype != np.complex64:
            raise ValueError("a stage widened single precision propagation")
        return field, science, nm

    def _point(self, path, entrance, offset, nm, grid, modes, shift) -> Array:
        field, science, nm = self._exit_field(
            path, entrance, offset, nm, grid, modes, shift
        )
        data = science.evaluate(field, like(nm, field.data)).data
        return (data.real**2 + data.imag**2).astype(float_dtype())

    def _modes(self, wavefront):
        """Add a wavefront to the optic's own modes, and return its spread over them."""
        if wavefront is None or not wavefront.names:
            return self.modes, None
        names = () if self.modes is None else self.modes.names
        unknown = [name for name in wavefront.names if name not in names]
        if unknown:
            raise ValueError(f"this optic has no wavefront modes {unknown}")
        at = np.array([names.index(name) for name in wavefront.names], dtype=int)
        coeffs = self.modes.coeffs.at[at].add(wavefront.mean_nm)
        modes = eqx.tree_at(lambda m: m.coeffs, self.modes, coeffs)
        spread = wavefront.spread_nm
        if spread is not None:
            spread = jnp.zeros((len(names), spread.shape[1])).at[at].set(spread)
        return modes, spread

    def _outside(self, grid, shift, nodes):
        if not math.isfinite(self._vortex_limit_lod):
            return jnp.zeros((nodes.size, *grid.shape), bool)
        science = AffineFraunhofer(self.entrance.grid, grid, self.diameter_m)
        xy = jnp.stack(grid.coordinates(), axis=-1)
        if shift is not None:
            xy = xy - shift
        distance = jnp.max(jnp.abs(science.to_clocked(xy)), axis=-1)
        limit = lambda_d_to_arcsec(self._vortex_limit_lod, nodes, self.diameter_m)
        return distance > limit[:, None, None]

    def apply(
        self,
        light: ArrayLike,
        nodes_nm: ArrayLike,
        grid: PixelGrid,
        wavefront: Wavefront | None = None,
        pose: Pose | None = None,
    ) -> Image:
        """Sum the light of every cell, by the cheapest of three exact ways.

        All three agree to 1e-12 of the largest value, or 1e-5 with the single option.
        For C cells, P samples and R columns of spread, a node costs

        - one propagation and 1 + 2R transforms, if the path only multiplies and
          reflects the pupil,
        - P propagations, run backward from each sample, and P(1 + 2R) reads of the
          cells at a quarter of a propagation,
        - C(1 + 2R) propagations, one per cell, as for columns.

        Of the last two the optic takes the one with the lower count. An image
        without a mask is marked as a whole if the spread makes the image of a point
        negative anywhere. Light outside the cells is missing.
        """
        spread = None if wavefront is None else wavefront.spread_nm
        draws = 1 if spread is None else 1 + 2 * spread.shape[1]
        cells = self.cells(grid)
        forward = draws * math.prod(cells.shape)
        backward = (1 + _READ * draws) * math.prod(grid.shape)
        if forward <= backward and not is_shift_invariant(self.path):
            return super().apply(light, nodes_nm, grid, wavefront, pose)
        return self._extended(light, nodes_nm, grid, wavefront, pose, cells)

    def uniform(
        self,
        light: ArrayLike,
        nodes_nm: ArrayLike,
        grid: PixelGrid,
        wavefront: Wavefront | None = None,
        pose: Pose | None = None,
    ) -> Image:
        """Image an even sky that has no edge, exactly.

        The sky fills the whole angular band of the sampled pupil, so it includes
        light from outside the cells that a mask scatters into the grid. The phase
        of the entrance drops out, so a wavefront and its spread change nothing. A
        node costs one propagation if the path only multiplies and reflects the
        pupil, and otherwise one per sample of the grid.
        """
        return self._extended(light, nodes_nm, grid, wavefront, pose, None)

    def _extended(self, light, nodes_nm, grid, wavefront, pose, cells) -> Image:
        light, nodes = as_float_leaf(light), as_float_leaf(nodes_nm)
        require_float64("extended light", self, light, nodes, wavefront, pose)
        shape = nodes.shape if cells is None else (*nodes.shape, *cells.shape)
        if nodes.ndim != 1 or not nodes.size or light.shape != shape:
            raise ValueError(f"light must have shape {shape}, got {light.shape}")
        shift = None if pose is None else pose.shift_arcsec
        modes, spread = self._modes(wavefront)
        if cells is None:
            modes, spread = None, None
        data, unknown = extended_data(
            self, light, nodes, grid, modes, spread, shift, cells
        )
        unknown = unknown | self._outside(grid, shift, nodes).any(axis=0)
        status = jnp.where(unknown, PIXEL_UNKNOWN, 0)
        return Image(data, status, grid, (), "density", self._cutoff)

    def columns(
        self,
        offset_arcsec: ArrayLike,
        diameter_arcsec: ArrayLike | None,
        nodes_nm: ArrayLike,
        grid: PixelGrid,
        wavefront: Wavefront | None = None,
        pose: Pose | None = None,
    ) -> Image:
        """Density per square arcsec at each node, with no detector integral.

        A wavefront adds to the optic's own coefficients by name.

        The disk rule is exact through degree five. For each covariance root
        column of the normal law in wavefront.spread_nm,
        add a sixth of the centered second difference at plus and
        minus sqrt(3) times the column to the image at the mean. Zero columns
        contribute nothing. This captures each separate fourth moment but
        omits mixed fourth moments, so rotating the root can change the result.
        With more than three columns the center weight is negative. Negative
        densities remain visible in data and carry PIXEL_UNKNOWN. Resolve
        the distribution more finely before using those pixels.

        Samples beyond a vortex's untapered square at the node wavelength
        also carry PIXEL_UNKNOWN, accounting for detector displacement.
        """
        offset = as_float_leaf(offset_arcsec)
        nodes = as_float_leaf(nodes_nm)
        require_float64("LiveOptics.columns", self, offset, nodes, wavefront, pose)
        if offset.shape != (2,) or nodes.ndim != 1 or not nodes.size:
            raise ValueError("expected one (x, y) offset and a nonempty node vector")
        diameter = 0.0
        if diameter_arcsec is not None:
            diameter = as_float_leaf(diameter_arcsec)
            require_float64("stellar diameter", diameter)
            if diameter.ndim:
                raise ValueError("expected one stellar diameter")
            diameter = eqx.error_if(
                diameter,
                ~(diameter >= 0) | ~jnp.isfinite(diameter),
                "expected a finite nonnegative stellar diameter",
            )
        placed = jnp.hypot(*offset) + diameter / 2 <= self.reach_arcsec
        at = jnp.where(placed, offset, 0.0)
        shift = None if pose is None else pose.shift_arcsec
        entrance = unit_energy(self.entrance)
        science = AffineFraunhofer(entrance.grid, grid, self.diameter_m)
        turned = science.to_clocked(jnp.where(placed, diameter, 0.0) * _POINTS)

        modes, spread = self._modes(wavefront)
        rank = 0 if spread is None else spread.shape[1]
        draws = 1 + 2 * rank
        means = None
        if rank:
            delta = math.sqrt(3) * spread.T
            pairs = jnp.stack((modes.coeffs + delta, modes.coeffs - delta), axis=1)
            means = jnp.concatenate((modes.coeffs[None], pairs.reshape(2 * rank, -1)))

        size = 1 if diameter_arcsec is None else len(_POINTS)
        adapts = self.star_tolerance > 0 and rank > 0 and size > 1
        batch = min(draws * size, self.batch_size)
        # Mapping a conditional over nodes would evaluate both branches.
        node_batch = 1 if adapts else min(len(nodes), self.batch_size // batch)

        def total(path, nm, fields, drifting):
            """Sum the images of the fields, the first ones averaged over the spread."""
            chosen = [
                (k, d) for k in range(size) for d in range(draws if k < drifting else 1)
            ]
            count = len(chosen)

            def point(k, d):
                basis = modes
                if means is not None:
                    basis = eqx.tree_at(lambda m: m.coeffs, modes, means[d])
                field = Field(fields[k], entrance.grid, PlaneKind.PUPIL)
                return self._point(path, field, at, nm, grid, basis, shift)

            if count == 1:
                return point(0, 0)

            # Fold in fixed order even when a batch splits a +/- pair.
            def add(carry, item):
                data, center, previous = carry
                d, value = item
                center = jnp.where(d == 0, value, center)
                change = (previous + value - 2 * center) / 6
                term = jnp.where(d == 0, center, change)
                data = data + jnp.where(d % 2 == 0, term, 0.0)
                return (data, center, value), None

            def block(carry, items):
                values = jax.vmap(jax.checkpoint(point))(*items)
                return jax.lax.scan(add, carry, (items[1], values))

            full = count - count % batch
            items = jnp.array(chosen).T
            dark = jnp.zeros(grid.shape)
            blocks = items[:, :full].reshape(2, -1, batch).swapaxes(0, 1)
            carry, _ = jax.lax.scan(block, (dark, dark, dark), blocks)
            if full < count:
                carry, _ = block(carry, items[:, full:])
            return carry[0]

        def star(path, nm):
            fields = entrance.data[None]
            if size > 1:
                xy = entrance.grid.coordinates()
                lod = lambda_d_to_arcsec(1.0, nm, self.diameter_m)
                tilts = jax.vmap(lambda to: tilt_phasor(xy, to))(turned / lod)
                mixed = jnp.tensordot(_MIXTURES.T, tilts, axes=1)
                fields = entrance.data * reflect(path, mixed)
            if not adapts:
                return total(path, nm, fields, size)
            missing = self._missed_contrast(path, nm, fields[3:], spread)
            return jax.lax.cond(
                missing <= self.star_tolerance,
                lambda: total(path, nm, fields, 3),
                lambda: total(path, nm, fields, size),
            )

        def at_node(nm):
            return sum(star(path, nm) for path in self._paths) / len(self._paths)

        if len(nodes) == 1:
            # The sky sum already streams one node at a time.
            data = at_node(nodes[0])[None]
        else:
            data = jax.lax.map(
                jax.checkpoint(at_node),
                nodes,
                batch_size=node_batch if node_batch > 1 else None,
            )
        data = jnp.where(placed, data, 0.0)
        status = _mark_source(self, placed, offset, diameter_arcsec, grid, pose)
        if rank:
            status = status | jnp.where(data < 0, PIXEL_UNKNOWN, 0)
        status = status | jnp.where(
            placed & self._outside(grid, shift, nodes), PIXEL_UNKNOWN, 0
        )
        return Image(data, status, grid, ("node",), "density", self._cutoff)

    def _missed_contrast(self, path, nm, fields, spread) -> Array:
        """Bound what the spread changes in the image of some small fields.

        A column h in radians changes the image of a field f by a third of
        ``|P f sin d|^2 + |P f cos d|^2 - |P f|^2`` with d = sqrt(3) h. The density of
        a relay P with gain g is at most g^2 times the power of f over (lambda/D)^2,
        so the change is at most 2 max(h)^2 of that. The unit is the peak of the star
        without masks and stops.
        """
        gain = 1.0
        for stage in path.at_wavelength(nm).stages:
            bound = stage.norm_bound
            gain = gain * (math.inf if bound is None else bound)
        entrance = unit_energy(self.entrance)
        opd = reflect(path, jnp.tensordot(spread.T, self.modes.B, axes=1))
        opd = jnp.where(entrance.data == 0, 0.0, abs(opd))
        phases = 2 * math.pi / nm * jnp.max(opd, axis=(1, 2))
        area = entrance.grid.pixel_area
        power = area * jnp.sum(abs(fields) ** 2)
        peak = (area * jnp.sum(abs(entrance.data))) ** 2
        return 2 * gain**2 * power * jnp.sum(phases**2) / peak
