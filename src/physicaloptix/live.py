"""Incoherent focal densities from a live pupil relay."""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.conversions import lambda_d_to_arcsec
from hwoutils.leaves import as_float_leaf, is_concrete
from hwoutils.precision import float_dtype, require_float64
from jaxtyping import Array, ArrayLike
from optixstuff.grids import PixelGrid
from optixstuff.light import PIXEL_UNKNOWN, Image, Pose, Wavefront
from optixstuff.optics import AbstractOptics, Support
from optixstuff.spectral import Band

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
from physicaloptix.transforms import AffineFraunhofer

# Marking needs only the radius. Let JAX discard the edge propagation
# even for an eager call to columns.
_mark_source = eqx.filter_jit(AbstractOptics.mark_source)


class LiveOptics(AbstractOptics):
    """An entrance field and a pupil relay over a continuous band.

    The entrance is normalized to unit power at each read. Put losses in the
    named stages. Sample all maps on the axes of the science grid's rotation
    (AffineFraunhofer.clock_rad). The pupil diameter sets the bandwidth.
    The exit pupil must lie inside that circle, including after a relay.

    The modes give entrance OPD maps with coefficients in nm. A supplied
    wavefront replaces those coefficients by the names on the basis.
    Sample the modes with detector handedness on the clocked axes. The
    path reflects them back to the entrance so that OPD growing toward
    +x or +y moves the image like a source displaced in that direction.
    Fixed aberrations in a stage use the local coordinates of that stage.

    A uniform disk takes seven pointings. For NIRCam's mask treat the
    star as a point (pass None). At 500 nm on a 6 m pupil, for a 1 mas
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
    per pointing per node, or 7(1 + 2R) for a disk. The product retains
    mixed star and spread terms that matter near a deep null.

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

    def __check_init__(self):
        """Reject incompatible pupils, OPD bases and fixed-node stages."""
        require_float64("LiveOptics", self)
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if not 0 < self.diameter_m < math.inf or not math.isfinite(self.clock_rad):
            raise ValueError("expected a finite positive diameter and a finite clock")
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
        for stage in self.path.stages:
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
        data = self._point(unit_energy(self.entrance), at, nm, grid, self.modes, None)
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
        """Cover the field plus the wings, clipped to a placeable square."""
        if grid.unit != "arcsec":
            raise ValueError("expected a grid in arcsec")
        pitch = 0.9 * self._lod_arcsec(self.band.low_nm)
        half = np.max(np.abs(grid.corners())) + self._radius_arcsec
        extent = min(
            math.ceil(half / pitch),
            math.floor(self.reach_arcsec / (math.sqrt(2) * pitch)),
        )
        return PixelGrid.regular(
            (2 * extent + 1,) * 2, pitch, "arcsec", orientation=grid.orientation
        )

    def _point(self, entrance, offset, nm, grid, modes, shift) -> Array:
        # A traced surface can change after construction. Never let its
        # interpolator silently clamp wavelengths outside its table.
        for stage in self.path.stages:
            if isinstance(stage.op, DispersiveScreen):
                nm = eqx.error_if(
                    nm,
                    ~self._covers(stage.op.table_wavelengths_nm),
                    f"stage {stage.name!r} does not cover the band",
                )
        field = self.path._focal_field(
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
        return (field.data.real**2 + field.data.imag**2).astype(float_dtype())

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
        modes = self.modes
        spread = None
        if wavefront is not None:
            if modes is None:
                raise ValueError("this optic has no wavefront modes")
            wavefront = wavefront.match(modes.names)
            modes = eqx.tree_at(lambda m: m.coeffs, modes, wavefront.mean_nm)
            spread = wavefront.spread_nm

        positions, weights = at[None], jnp.ones(1)
        if diameter_arcsec is not None:
            # Six equal ring weights and a central weight match the first
            # two moments of squared radius on a uniform disk.
            angle = np.arange(6) * (math.pi / 3)
            ring = np.stack((np.cos(angle), np.sin(angle)), axis=1)
            radius = jnp.where(placed, diameter, 0.0) / math.sqrt(6)
            positions = jnp.concatenate((positions, at + radius * ring))
            weights = jnp.array([2.0] + [1.0] * 6) / 8
        means = None
        rank = 0 if spread is None else spread.shape[1]
        if rank:
            delta = math.sqrt(3) * spread.T
            mean = modes.coeffs[None]
            pairs = jnp.stack((mean + delta, mean - delta), axis=1)
            means = jnp.concatenate((mean, pairs.reshape(2 * rank, -1)))
        draws = 1 + 2 * rank
        count = draws * len(weights)
        batch = min(count, self.batch_size)
        node_batch = min(len(nodes), self.batch_size // batch)

        def at_node(nm):
            if count == 1:
                return self._point(entrance, at, nm, grid, modes, shift)

            def point(i):
                k, draw = divmod(i, draws)
                basis = modes
                if means is not None:
                    basis = eqx.tree_at(lambda m: m.coeffs, modes, means[draw])
                return self._point(entrance, positions[k], nm, grid, basis, shift)

            # Fold in fixed order even when a batch splits a +/- pair.
            def add(carry, sample):
                total, center, previous = carry
                i, value = sample
                k, draw = divmod(i, draws)
                center = jnp.where(draw == 0, value, center)
                change = (previous + value - 2 * center) / 6
                term = jnp.where(draw == 0, center, change)
                total = total + jnp.where(draw % 2 == 0, weights[k] * term, 0.0)
                return (total, center, value), None

            def block(carry, indices):
                values = jax.vmap(jax.checkpoint(point))(indices)
                return jax.lax.scan(add, carry, (indices, values))

            full = count - count % batch
            indices = jnp.arange(full).reshape(-1, batch)
            dark = jnp.zeros(grid.shape)
            carry, _ = jax.lax.scan(block, (dark, dark, dark), indices)
            if full < count:
                carry, _ = block(carry, jnp.arange(full, count))
            return carry[0]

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
        if math.isfinite(self._vortex_limit_lod):
            science = AffineFraunhofer(entrance.grid, grid, self.diameter_m)
            xy = jnp.stack(grid.coordinates(), axis=-1)
            if shift is not None:
                xy = xy - shift
            distance = jnp.max(jnp.abs(science.to_clocked(xy)), axis=-1)
            limit = lambda_d_to_arcsec(self._vortex_limit_lod, nodes, self.diameter_m)
            status = status | jnp.where(
                placed & (distance > limit[:, None, None]), PIXEL_UNKNOWN, 0
            )
        cutoff = 1 / self._lod_arcsec(self.band.low_nm)
        return Image(data, status, grid, ("node",), "density", cutoff)
