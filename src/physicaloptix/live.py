"""Incoherent focal densities from a live pupil relay."""

import math
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.conversions import lambda_d_to_arcsec
from hwoutils.leaves import as_float_leaf, is_concrete
from hwoutils.precision import like, require_float64
from jaxtyping import Array, ArrayLike
from optixstuff.grids import PixelGrid
from optixstuff.light import PIXEL_UNKNOWN, Image, Pose, Wavefront
from optixstuff.optics import AbstractOptics, Support
from optixstuff.spectral import Band

from physicaloptix._extended import (
    bound_stages,
    extended_image,
    is_pointwise,
    is_shift_invariant,
    power,
    weighted_sum,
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
from physicaloptix.path import OpticalPath, _check_entrance, _planes
from physicaloptix.transforms import AffineFraunhofer

# Marking needs only the radius. Let JAX discard the edge propagation
# even for an eager call to columns.
_mark_source = eqx.filter_jit(AbstractOptics.mark_source)

# Reading a row of the relay at the cells costs up to a quarter of a propagation, as
# timed with 128 and 256 pupil samples and 73 by 73 cells.
_READ = 0.25  # tol: algorithm, propagations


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

    Unpolarized light is half the sum of the images of the elements of the Jones
    pupil. polarizations gives each element as pupil stages (transmissions, OPD
    screens, dispersive screens) in front of the common path: the two diagonal
    elements, or all four with the cross terms. Each costs as much as the one image
    of an optic without them. Left out are polarized sources, and masks, stops and
    detectors that act on polarization.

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
    polarizations: tuple[OpticalPath, ...] | None = None

    def __check_init__(self):
        """Reject incompatible pupils, OPD bases and fixed-node stages."""
        require_float64("LiveOptics", self)
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if not 0 < self.diameter_m < math.inf or not math.isfinite(self.clock_rad):
            raise ValueError("expected a finite positive diameter and a finite clock")
        _check_entrance(self.entrance)
        pupil = self.entrance.grid
        if self.modes is not None and self.modes.names is None:
            raise ValueError("the entrance modes require names on the basis")
        if self.modes is not None and (
            self.modes.grid_shape != pupil.shape or self.modes.kind != "opd"
        ):
            raise ValueError("expected OPD modes on the entrance pupil")
        if self.polarizations is not None and len(self.polarizations) not in (2, 4):
            raise ValueError("expected two or four elements of the Jones pupil")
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
                raise ValueError("a Jones element may only multiply the pupil")

    @property
    def _paths(self) -> tuple[OpticalPath, ...]:
        """The whole path of each element of the Jones pupil, or the one path of all."""
        if self.polarizations is None:
            return (self.path,)
        return tuple(
            OpticalPath(own.stages + self.path.stages) for own in self.polarizations
        )

    @property
    def _share(self) -> float:
        """The weight of the image of each path, one half for a Jones element."""
        return 1.0 if self.polarizations is None else 0.5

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
        data = self._share * sum(
            self._point(path, entrance, at, nm, grid, self.modes, None)
            for path in self._paths
        )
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
        return power(data)

    def _drift(self, wavefront):
        """Add a wavefront to the optic's own modes.

        Returns:
            The modes at the mean, and the steps (S, M) in nm away from it and their
            weights (S,), which average an image over the spread.
        """
        weights = np.ones(1)
        if wavefront is None or not wavefront.names:
            return self.modes, None, weights
        names = () if self.modes is None else self.modes.names
        unknown = [name for name in wavefront.names if name not in names]
        if unknown:
            raise ValueError(f"this optic has no wavefront modes {unknown}")
        at = np.array([names.index(name) for name in wavefront.names], dtype=int)
        coeffs = self.modes.coeffs.at[at].add(wavefront.mean_nm)
        modes = eqx.tree_at(lambda m: m.coeffs, self.modes, coeffs)
        spread = wavefront.spread_nm
        if spread is None or not spread.shape[1]:
            return modes, None, weights
        rank = spread.shape[1]
        root = math.sqrt(3) * spread.T
        steps = jnp.concatenate((jnp.zeros((1, len(at))), root, -root))
        steps = jnp.zeros((1 + 2 * rank, len(names))).at[:, at].set(steps)
        return modes, steps, np.array([1 - rank / 3] + [1 / 6] * (2 * rank))

    def _unknown(self, grid, shift, nodes, source, half_width) -> Array:
        """Mark samples too far from the axis or from a square of light, per node.

        The source is the center of the square on the clocked axes. A sample farther
        than half the angular band of the pupil from a point of light holds a copy of
        its image from the other side.
        """
        science = AffineFraunhofer(self.entrance.grid, grid, self.diameter_m)
        xy = jnp.stack(grid.coordinates(), axis=-1)
        seen = science.to_clocked(xy if shift is None else xy - shift)
        lod = lambda_d_to_arcsec(1.0, nodes, self.diameter_m)[:, None, None]
        apart = jnp.max(jnp.abs(seen - source), axis=-1) + half_width
        copied = apart > 0.5 / self.entrance.grid.step * lod
        return copied | (jnp.max(jnp.abs(seen), axis=-1) > self._vortex_limit_lod * lod)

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
        invariant = is_shift_invariant(self.path)
        if forward <= backward and not invariant:
            return super().apply(light, nodes_nm, grid, wavefront, pose)
        return extended_image(
            self, light, nodes_nm, grid, wavefront, pose, cells, invariant
        )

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
        invariant = is_shift_invariant(self.path)
        return extended_image(
            self, light, nodes_nm, grid, wavefront, pose, None, invariant
        )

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
        # The place decides and marks, and has no slope: hypot has none at the axis.
        place, width = jax.lax.stop_gradient((offset, diameter))
        placed = jnp.hypot(*place) + width / 2 <= self.reach_arcsec
        at = jnp.where(placed, offset, 0.0)
        shift = None if pose is None else pose.shift_arcsec
        entrance = unit_energy(self.entrance)
        modes, steps, weights = self._drift(wavefront)

        positions = at[None]
        if diameter_arcsec is not None:
            # Six equal ring weights and a central weight match the first
            # two moments of squared radius on a uniform disk.
            angle = np.arange(6) * (math.pi / 3)
            ring = np.stack((np.cos(angle), np.sin(angle)), axis=1)
            radius = jnp.where(placed, diameter, 0.0) / math.sqrt(6)
            positions = jnp.concatenate((positions, at + radius * ring))
            weights = np.outer(np.array([2.0] + [1.0] * 6) / 8, weights).ravel()
        batch = min(len(weights), self.batch_size)
        node_batch = min(len(nodes), self.batch_size // batch)

        def at_node(nm):
            def point(path, index):
                star, draw = jnp.divmod(index, len(weights) // len(positions))
                basis = modes
                if steps is not None:
                    coeffs = modes.coeffs + steps[draw]
                    basis = eqx.tree_at(lambda m: m.coeffs, modes, coeffs)
                return self._point(
                    path, entrance, positions[star], nm, grid, basis, shift
                )

            points = jnp.arange(len(weights))
            images = jnp.stack(
                [
                    weighted_sum(partial(point, path), points, weights, batch)
                    for path in self._paths
                ]
            )
            return self._share * jnp.sum(images, axis=0), jnp.any(images < 0, axis=0)

        if len(nodes) == 1:
            # The sky sum already streams one node at a time.
            data, negative = (leaf[None] for leaf in at_node(nodes[0]))
        else:
            data, negative = jax.lax.map(
                jax.checkpoint(at_node),
                nodes,
                batch_size=node_batch if node_batch > 1 else None,
            )
        data = jnp.where(placed, data, 0.0)
        source = AffineFraunhofer(entrance.grid, grid, self.diameter_m).to_clocked(at)
        unknown = negative | self._unknown(grid, shift, nodes, source, 0.0)
        status = _mark_source(self, placed, place, diameter_arcsec, grid, pose)
        status = status | jnp.where(placed & unknown, PIXEL_UNKNOWN, 0)
        return Image(data, status, grid, ("node",), "density", self._cutoff)
