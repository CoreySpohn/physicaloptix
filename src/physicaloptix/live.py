"""Incoherent focal densities from a live pupil relay."""

import itertools
import math
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import um2nm
from hwoutils.conversions import arcsec_to_mas, lambda_d_to_arcsec
from hwoutils.leaves import as_float_leaf, is_concrete, optional
from hwoutils.precision import like, require_float64
from hwoutils.status import is_unknown
from jaxtyping import Array, ArrayLike
from optixstuff.grids import PixelGrid
from optixstuff.light import PIXEL_UNKNOWN, FocalField, Image, Lattice, Pose, Wavefront
from optixstuff.optics import AbstractOptics, Support
from optixstuff.placement import Placement
from optixstuff.spectral import Band
from optixstuff.starlight import turned_grid

from physicaloptix._extended import (
    bound_stages,
    extended_images,
    is_pointwise,
    is_shift_invariant,
    power,
    weighted_sum,
)
from physicaloptix._sampling import _check_focal_stage
from physicaloptix.core import ChromaticTable, Field, PlaneKind
from physicaloptix.core.chromatic import _planes
from physicaloptix.elements import (
    AngularMask,
    CoordinateInversion,
    DispersiveScreen,
    ModeBasis,
    MultiScaleVortex,
    PhaseScreen,
    PlacedStop,
    TabulatedPhaseScreen,
)
from physicaloptix.elements.base import Element
from physicaloptix.path import OpticalPath, Stage, _check_entrance
from physicaloptix.transforms import AffineFraunhofer, Fresnel
from physicaloptix.transforms.affine import SAME_CLOCK

# The time of one read of a sample over that of one propagation. It was 0.15 to 0.4 for
# an occulter and a vortex on 128 and 256 pupil samples, for any number of points.
_READ = 0.3  # tol: algorithm, propagations

# The lattice of extended light: points a quarter of the shortest lambda/D apart. A read
# between them is right to 6e-8 for any wave that the pupil passes.
_STEP_LOD = 0.25  # tol: algorithm, lambda/D


# Points on a star of unit diameter, and their weights. A central one and six on a ring
# match the first two moments of squared radius on a uniform disk. What they leave out
# grows as the sixth power of the diameter, and passes 0.1 percent of the peak of a
# clear round pupil at 1.05 lambda/D.
_WIDEST_LOD = 1.0  # tol: algorithm, lambda/D
_ANGLE = np.arange(6) * (math.pi / 3)
_RING = np.stack((np.cos(_ANGLE), np.sin(_ANGLE)), axis=1) / math.sqrt(6)
_STAR = np.concatenate((np.zeros((1, 2)), _RING)), np.array([2.0] + [1.0] * 6) / 8


@jax.custom_jvp
def _without_slope(diameter_arcsec):
    """Return the diameter of a star that is drawn as one point, which has no slope."""
    return diameter_arcsec


def _refuse_slope(primals, tangents):
    (diameter,), (tangent,) = primals, tangents
    if not isinstance(tangent, jax.custom_derivatives.SymbolicZero):
        raise ValueError(
            "a derivative in the diameter of the star was asked for, and these optics "
            "draw the star as one point, whose image does not change with it. For a "
            "diameter that a fit moves take "
            "dataclasses.replace(optics, point_star_arcsec=None)"
        )
    return diameter, jnp.zeros_like(diameter)


_without_slope.defjvp(_refuse_slope, symbolic_zeros=True)


def _light(whole, field):
    """Return the light in each sample, from the field in its open part and its mean."""
    return jnp.real(jnp.conj(whole.data) * field.data)


def _has_names(op):
    """Whether a wavefront can reach the modes of a stage."""
    return isinstance(op, PhaseScreen) and op.basis.names is not None


class LiveOptics(AbstractOptics):
    """An entrance field and a pupil relay over a continuous band.

    Sample every map on the axes of the science grid, turned by clock_rad. A
    positive OPD slope of a mode moves the image like a source displaced along it.
    An image is a density per square arcsec for unit power on the entrance pupil.
    The page "Live optics" of the documentation has the measured errors and times.

    Attributes:
        entrance: Field at one wavelength on PixelGrid.pupil(n), or the mirror as a
            PlacedStop on that grid, which is drawn under even light at each read, so
            that a fit can move the edges of its gaps: ``optic.entrance.edge_offset_m``.
            The power is normalized at each read, so put losses in the stages. A sample
            of a PlacedStop counts for its open share of the light. One of a Field is an
            amplitude and counts for its square, so a mirror with gray samples is better
            given as its outline: as a Field its image is 1 percent too bright for gaps
            of 7 mm in samples of 26 mm.
        path: Stages that relay the pupil to the exit pupil, which must fit inside the
            circle of diameter_m. Maps in a stage are in its own coordinates, after
            the reflections in front of it. A PhaseScreen with names on its basis is a
            second place of named modes, for example behind the mask. It has to follow
            every reflection, so that its modes too have the signs of the detector.
            A deformable mirror out of the pupil is three stages: a
            :class:`~physicaloptix.Fresnel` hop to ``PlaneKind.INTERMEDIATE``, the
            screen in that plane, and the hop back over the opposite distance.
        band: Wavelengths that the optic accepts, in nm.
        diameter_m: Width of the pupil grid in meters.
        modes: Named OPD maps at the entrance, with the handedness of the detector and
            coefficients in nm. A wavefront adds to the ones that it names, here and
            in the screens of the path.
        clock_rad: Rotation of the axes of all maps, from +x toward +y. On slanted
            pixels it is that of the first or of the second pixel axis of the grids
            that are read, as the instrument has it.
        single: Propagate in 32 bits. Squares, sums and results keep 64 bits. Errors
            grow in deep nulls, and marks of values near zero can differ.
        batch_size: Most propagations to hold at a time: first the points of a star
            and its drift, then wavelengths.
        polarizations: Elements of the Jones pupil, each as stages that multiply the
            pupil in front of path: the two on the diagonal, or all four. The image of
            unpolarized light is half the sum of theirs. Polarized sources are left
            out, and so are masks, stops and detectors that act on polarization.
        amplitude_modes: Named maps of the relative amplitude at the entrance, with
            the handedness of the detector like modes, and coefficients without unit:
            the field is that of the entrance at unit power times one plus their sum,
            so 0.01 is 1 percent and a mode that changes the power changes the image.
            A wavefront does not reach them; a prior names their coefficients.
        size: Growth of the image beyond diffraction, shape (K,), or None. At the
            wavelength nm the image is magnified about the optical axis by
            ``1 + sum_k size[k] ((nm - size_reference_nm) / 1000)**k``, at constant
            total light: size[0] is the relative growth at the reference and size[1]
            its slope per micrometer. The lambda/D checks of the sampling and of the
            reach are those without it.
        size_reference_nm: Wavelength in nm about which size is written.
        point_star_arcsec: Largest star that is drawn as one point, by its diameter in
            arcsec, or None to draw every star as a disk of seven points. It is fixed,
            so the number of propagations is known before anything is compiled. The
            star keeps its diameter in the scene. A larger one is refused, and so is a
            derivative in the diameter, which one point does not have. What the point
            leaves out grows as the square of the diameter: see :meth:`columns`.
    """

    options: ClassVar[tuple[str, ...]] = ("single", "batch_size")

    entrance: Field | PlacedStop
    path: OpticalPath
    band: Band = eqx.field(static=True)
    diameter_m: float = eqx.field(static=True)
    modes: ModeBasis | None = None
    clock_rad: float = eqx.field(static=True, default=0.0)
    single: bool = eqx.field(static=True, default=False)
    batch_size: int = eqx.field(static=True, default=1)
    polarizations: tuple[OpticalPath, ...] | None = None
    amplitude_modes: ModeBasis | None = None
    size: jax.Array | None = eqx.field(default=None, converter=optional(as_float_leaf))
    size_reference_nm: float | None = eqx.field(static=True, default=None)
    point_star_arcsec: float | None = eqx.field(static=True, default=None)

    def __check_init__(self):
        """Reject incompatible pupils, OPD bases and fixed-node stages."""
        require_float64("LiveOptics", self)
        largest = self.point_star_arcsec
        if largest is not None and not 0 <= largest < math.inf:
            raise ValueError("point_star_arcsec must be finite and not negative")
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if not 0 < self.diameter_m < math.inf or not math.isfinite(self.clock_rad):
            raise ValueError("expected a finite positive diameter and a finite clock")
        if self.size is not None:
            if self.size.ndim != 1 or not self.size.size:
                raise ValueError("size is a vector of coefficients")
            reference = self.size_reference_nm
            if reference is None or not math.isfinite(reference):
                raise ValueError("size needs size_reference_nm")
        _check_entrance(self.entrance)
        width = getattr(self.entrance, "pupil_diameter_m", self.diameter_m)
        if width != self.diameter_m:
            raise ValueError(
                f"the mirror is drawn on a pupil of {width} m, and diameter_m is "
                f"{self.diameter_m} m"
            )
        pupil = self.entrance.grid
        if self.modes is not None and self.modes.names is None:
            raise ValueError(
                "the entrance modes need names, by which a drift, a history or a "
                "command calls them: dataclasses.replace(modes, names=('focus', ...)), "
                "one for each map"
            )
        if self.modes is not None and (
            self.modes.grid_shape != pupil.shape or self.modes.kind != "opd"
        ):
            raise ValueError("expected OPD modes on the entrance pupil")
        names = self._mode_names
        if self.amplitude_modes is not None:
            amplitude = self.amplitude_modes
            if amplitude.names is None:
                raise ValueError(
                    "the amplitude modes need names, by which a prior calls them: "
                    "dataclasses.replace(modes, names=('gray', ...)), one for each map"
                )
            if amplitude.grid_shape != pupil.shape or amplitude.kind != "amplitude":
                raise ValueError("expected amplitude modes on the entrance pupil")
            names = names + amplitude.names
        if len(set(names)) != len(names):
            raise ValueError(f"the mode names {names} repeat")
        ops = [stage.op for stage in self.path.stages]
        first = next((i for i, op in enumerate(ops) if _has_names(op)), len(ops))
        if any(isinstance(op, CoordinateInversion) for op in ops[first:]):
            raise ValueError("a screen with named modes must follow every reflection")
        own = [stage.op for path in self.polarizations or () for stage in path.stages]
        if any(getattr(getattr(op, "basis", None), "names", None) for op in own):
            raise ValueError(
                "a wavefront does not reach a Jones element; take the names off its "
                "basis, or put the modes into the entrance or the path"
            )
        if self.polarizations is not None and len(self.polarizations) not in (2, 4):
            raise ValueError("expected two or four elements of the Jones pupil")
        for stage in (stage for path in self._paths for stage in path.stages):
            op = stage.op
            _check_focal_stage(stage.name, op, self.diameter_m, self.band)
            if isinstance(op, ChromaticTable):
                raise ValueError(f"stage {stage.name!r} needs a continuous band")
            if not set(_planes(op)) <= {PlaneKind.PUPIL, PlaneKind.INTERMEDIATE}:
                raise ValueError(f"stage {stage.name!r} must relay the pupil")
            grid = (
                op.transform.grid_in
                if isinstance(op, AngularMask)
                else getattr(op, "grid", pupil)
            )
            if grid != pupil:
                raise ValueError(f"stage {stage.name!r} has a different pupil grid")
            knots = None
            if isinstance(op, DispersiveScreen):
                knots = op.table_wavelengths_nm
            elif isinstance(op, TabulatedPhaseScreen):
                knots = op.wavelengths_nm.values
            if knots is not None and (
                not knots.size or (is_concrete(knots) and not self._covers(knots))
            ):
                raise ValueError(
                    f"stage {stage.name!r} does not cover the band; give it "
                    "wavelengths up to both edges, or make the band narrower"
                )
        for path in self._paths:
            ends = [_planes(stage.op) for stage in path.stages]
            if ends and (ends[0][0], ends[-1][1]) != (PlaneKind.PUPIL, PlaneKind.PUPIL):
                raise ValueError("the path must start and end in a pupil")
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
    def _mode_names(self) -> tuple[str, ...]:
        """The names that a wavefront reaches, those of the entrance first."""
        own = () if self.modes is None else self.modes.names
        ops = [stage.op for stage in self.path.stages]
        return sum((op.basis.names for op in ops if _has_names(op)), own)

    def _move(self, step_nm) -> "LiveOptics":
        """Add a step in nm to the coefficient of every mode, ordered as the names."""
        at = [i for i, stage in enumerate(self.path.stages) if _has_names(stage.op)]

        def coefficients(optic):
            own = [] if self.modes is None else [optic.modes.coeffs]
            return own + [optic.path.stages[i].op.basis.coeffs for i in at]

        old = coefficients(self)
        ends = np.cumsum([coeffs.size for coeffs in old])[:-1]
        new = [a + b for a, b in zip(old, jnp.split(step_nm, ends), strict=True)]
        return eqx.tree_at(coefficients, self, new)

    @property
    def _lit(self) -> tuple[Field, Field]:
        """The field of the mirror at unit power, and the one in its open parts.

        The light in a sample is the product of the two. The samples of a ``PlacedStop``
        are open shares under even light. Those of a ``Field`` are amplitudes, and
        count with their squares.
        """
        lit = whole = self.entrance
        if isinstance(lit, PlacedStop):
            lit = lit.lit()
            whole = Field(jnp.ones_like(lit.data), lit.grid, lit.plane)
        total = jnp.sum(_light(whole, lit)) * lit.grid.pixel_area
        return lit.normalized(total), whole.normalized(total)

    def _incident(self) -> tuple[Field, Field]:
        """Return the two fields of the mirror with the modes of its amplitude."""
        if self.amplitude_modes is None:
            return self._lit
        modes = self.amplitude_modes
        x, y = self.path.parity()
        gain = 1 + jnp.tensordot(modes.coeffs, modes.B, axes=1)[::y, ::x]
        lit, whole = self._lit
        return tuple(
            eqx.tree_at(lambda f: f.data, field, field.data * gain)
            for field in (lit, whole)
        )

    @property
    def open_share(self) -> Array:
        """Open area of the pupil over that of a full disk of ``diameter_m``.

        That of an outline is exact, and changes with the offset of its edges. A field
        gives its light over that of its brightest sample.
        """
        _, whole = self._lit
        return 4 / np.pi / jnp.max(power(whole.data))

    def _focus(self, grid: PixelGrid) -> AffineFraunhofer:
        """Return the transform from the pupil to a grid, on the axes of the maps."""
        return AffineFraunhofer(
            self.entrance.grid, grid, self.diameter_m, clock=self.clock_rad
        )

    @property
    def _share(self) -> float:
        """The weight of the image of each path, one half for a Jones element."""
        return 1.0 if self.polarizations is None else 0.5

    def _covers(self, knots):
        return (knots[0] <= self.band.low_nm) & (knots[-1] >= self.band.high_nm)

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
        return radius * self.lod_arcsec(self.band.low_nm)

    @property
    def _cutoff(self) -> float:
        return 1 / self.lod_arcsec(self.band.low_nm)

    @property
    def _radius_arcsec(self) -> float:
        return min(4 * self.lod_arcsec(self.band.high_nm), self.reach_arcsec / 2)

    @property
    def support(self) -> Support:
        """Four lambda/D at the red edge, or half the reach if that is nearer."""
        return Support(
            self._radius_arcsec,
            "four lambda/D, or half the distance to which a source can be placed",
        )

    def lattice(self, grid: PixelGrid) -> Lattice:
        """Return the points on which apply takes extended light, on the clocked axes.

        They are a quarter of a lambda/D apart at the blue edge. Their room is a square
        that covers the grid and the sky around it that every optic draws
        (:meth:`~optixstuff.light.Lattice.room_for`), and 7 more points lie on each side
        of it. All points lie inside the reach, so the room is smaller where the pupil
        has few samples. They do not follow a pose. The light from beyond the room is
        for the caller to add, with :class:`~optixstuff.far_sky.FarSky`.
        """
        if grid.unit != "arcsec":
            raise ValueError("expected a grid in arcsec")
        step = _STEP_LOD * self.lod_arcsec(self.band.low_nm)
        science = self._focus(grid)
        farthest = np.max(np.abs(science.clocked_corners()))
        square = Lattice.room_for(farthest, self.lod_arcsec(self.band.high_nm))
        room = min(
            math.ceil(square / step),
            math.floor(self.reach_arcsec / (math.sqrt(2) * step)) - Lattice.margin,
        )
        if room < 1:
            raise ValueError(
                "the reach of this optic holds no lattice: sample the pupil finer"
            )
        extent = room + Lattice.margin
        c, s = step * math.cos(self.clock_rad), step * math.sin(self.clock_rad)
        points = PixelGrid(
            (2 * extent + 1,) * 2, extent, extent, ((c, -s), (s, c)), "arcsec"
        )
        return Lattice(points, self._cutoff)

    def accept_lattice(
        self, grid: PixelGrid, lattice: Lattice | None = None
    ) -> Lattice:
        """Return the lattice for light on the sky, which has to be on the clocked axes.

        See :meth:`~optixstuff.optics.AbstractOptics.accept_lattice`.
        """
        lattice = super().accept_lattice(grid, lattice)
        turned = self._focus(lattice.grid).clock_rad
        if abs(math.remainder(turned - self.clock_rad, math.tau)) > SAME_CLOCK:
            raise ValueError("expected a lattice on the clocked axes")
        return lattice

    def _opd_nm(self, steps_nm=None) -> Array | None:
        """Return the sum of the entrance modes, or one for each step (S, M) from it."""
        if self.modes is None:
            return None
        if steps_nm is None:
            return self.modes.opd()
        coeffs = self.modes.coeffs + steps_nm[:, : self.modes.n_modes]
        return jnp.tensordot(coeffs, self.modes.B, axes=1)

    def _ready(self) -> "LiveOptics":
        """Return the optic with all done that no wavelength changes.

        Every stop is drawn, and every mask knows the rows in which it varies.
        """
        path = self.path.prepare()
        stages = tuple(
            Stage(stage.name, stage.op.planned(self.band))
            if isinstance(stage.op, AngularMask)
            else stage
            for stage in path.stages
        )
        return replace(self, path=replace(path, stages=stages))

    def _exit_field(
        self,
        path,
        entrance,
        offset,
        nm,
        grid,
        opd_nm,
        shift,
        bound=None,
        *,
        before=None,
    ):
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
            opd_nm=opd_nm,
            shift_arcsec=shift,
            bound=bound,
            before=before,
        )
        if self.single and field.data.dtype != np.complex64:
            raise ValueError("a stage widened single precision propagation")
        return field, science, nm

    def _wave(
        self, path, entrance, offset, nm, grid, opd_nm, shift, bound=None
    ) -> Array:
        field, science, nm = self._exit_field(
            path, entrance, offset, nm, grid, opd_nm, shift, bound
        )
        seen = nm * self._magnification(nm)
        return science.evaluate(field, like(seen, field.data)).data

    def _magnification(self, nm):
        """Return the factor of size on the image at a wavelength, 1 without it."""
        if self.size is None:
            return 1.0
        past = (nm - self.size_reference_nm) / um2nm
        return 1 + jnp.polyval(self.size[::-1], past)

    def _point(self, *args) -> Array:
        return power(self._wave(*args))

    def _star(self, diameter_arcsec):
        """Return the diameter of a source, and the points that it is drawn with.

        Returns:
            The diameter, zero for a point, the places ``(C, 2)`` in units of it, and
            their weights ``(C,)``.
        """
        one = np.zeros((1, 2)), np.ones(1)
        if diameter_arcsec is None:
            return 0.0, *one
        diameter = as_float_leaf(diameter_arcsec)
        require_float64("stellar diameter", diameter)
        if diameter.ndim:
            raise ValueError("expected one stellar diameter")
        largest = self.point_star_arcsec
        if largest is not None:
            diameter = eqx.error_if(
                _without_slope(diameter),
                diameter > largest,
                f"these optics draw a star of up to {arcsec_to_mas(largest):g} mas as "
                "one point, and this one is larger. Take "
                "dataclasses.replace(optics, point_star_arcsec=None) to draw its disk",
            )
        widest = lambda_d_to_arcsec(_WIDEST_LOD, self.band.low_nm, self.diameter_m)
        diameter = eqx.error_if(
            diameter,
            ~((diameter >= 0) & (diameter <= widest)),
            "expected a nonnegative stellar diameter of up to one lambda/D at the "
            f"short end of the band, {arcsec_to_mas(widest):g} mas: a larger star "
            "needs more points than this draws. Give it to apply as extended light",
        )
        return diameter, *(_STAR if largest is None else one)

    def _drift(self, wavefront):
        """Add a wavefront to the optic's own modes.

        Returns:
            The optic at the mean, and the steps (S, M) in nm away from it and their
            weights (S,), which average an image over the spread.
        """
        if wavefront is None or not wavefront.names:
            return self, None, np.ones(1)
        names, wavefront = wavefront.names, wavefront.match(self._mode_names)
        optic = self._move(wavefront.mean_nm)
        if self.modes is not None and set(names) <= set(self.modes.names):
            # The path has not moved, and nothing should have to find that out.
            optic = replace(optic, path=self.path)
        spread = wavefront.spread_nm
        if spread is None or not spread.shape[1]:
            return optic, None, np.ones(1)
        count, rank = spread.shape
        root = math.sqrt(3) * spread.T
        steps = jnp.concatenate((jnp.zeros((1, count)), root, -root))
        return optic, steps, np.array([1 - rank / 3] + [1 / 6] * (2 * rank))

    def _varies_inside(self, wavefront) -> bool:
        """Whether a spread reaches a mode behind the entrance."""
        if wavefront is None or wavefront.spread_nm is None:
            return False
        own = () if self.modes is None else self.modes.names
        return wavefront.spread_nm.size > 0 and not set(wavefront.names) <= set(own)

    def _unknown(self, grid, shift, nodes, sources) -> Array:
        """Mark samples too far from the axis or from a source, per node.

        The sources (S, 2) are on the clocked axes. A sample farther than half the
        angular band of the pupil from one, along either axis, holds a copy of its
        image from the other side.
        """
        science = self._focus(grid)
        xy = jnp.stack(grid.coordinates(), axis=-1)
        seen = science.to_clocked(xy if shift is None else xy - shift)
        # The magnification moves the images of the sources and widens the pattern.
        grown = jnp.broadcast_to(self._magnification(nodes), nodes.shape)
        lod = lambda_d_to_arcsec(1.0, nodes * grown, self.diameter_m)[:, None, None]
        # Along an axis the farthest source is the first or the last one.
        first, last = (
            grown[:, None, None, None] * end for end in (sources.min(0), sources.max(0))
        )
        far = jnp.maximum(seen - first, last - seen).max(-1)
        copied = far > 0.5 / self.entrance.grid.step * lod
        return copied | (jnp.abs(seen).max(-1) > self._vortex_limit_lod * lod)

    def apply(
        self,
        light: ArrayLike,
        nodes_nm: ArrayLike,
        grid: PixelGrid,
        wavefront: Wavefront | None = None,
        pose: Pose | None = None,
        lattice: Lattice | None = None,
    ) -> Image:
        """Image the light on a lattice, shape (Q, y, x), summed over the nodes.

        It is the sum of columns over the points, to 1e-12 of its peak, or 1e-5 with the
        single option. The peak may lie off the grid, where the light is. The lattice
        may be any on the clocked axes with a cutoff no lower than that of the optic,
        and is the one of :meth:`lattice` by default. Light on a point can be negative.
        Light outside the points is not in the image, and no sample is marked for that.

        For C points, P samples and R columns of spread, a node costs

        - one propagation and 1 + 2R transforms, if the path only multiplies and
          reflects the pupil,
        - otherwise the lower count of C(1 + 2R) propagations, one per point, and P
          propagations with P(1 + 2R) reads of the points,
        - and C(1 + 2R) propagations for any path if the spread reaches a mode behind
          the entrance.

        In the first case a negative value in the image of a point, at steps of half
        lambda/D, marks every sample. A negative sum of light that is nowhere negative
        is marked too.
        """
        spread = None if wavefront is None else wavefront.spread_nm
        draws = 1 if spread is None else 1 + 2 * spread.shape[1]
        lattice = self.accept_lattice(grid, lattice)
        points = lattice.grid
        forward = draws * math.prod(points.shape)
        backward = (1 + _READ * draws) * math.prod(grid.shape)
        invariant = is_shift_invariant(self.path)
        inside = self._varies_inside(wavefront)
        if inside or (forward <= backward and not invariant):
            return super().apply(light, nodes_nm, grid, wavefront, pose, lattice)
        light, nodes = as_float_leaf(light), as_float_leaf(nodes_nm)
        return extended_images(
            self, light, None, nodes, grid, wavefront, pose, points, invariant
        )[0]

    def uniform(
        self,
        light: ArrayLike,
        nodes_nm: ArrayLike,
        grid: PixelGrid,
        wavefront: Wavefront | None = None,
        pose: Pose | None = None,
    ) -> Image:
        """Image an even sky, of light per steradian and shape (Q,), without an edge.

        The sky fills the angular band of the sampled pupil, so it includes light from
        beyond the lattice, except what the taper of a vortex dims. A wavefront at the
        entrance changes nothing, and neither does its spread. A node costs one
        propagation if the path only multiplies and reflects the pupil, and otherwise
        one per sample, 1 + 2R times if the spread reaches a mode behind the entrance.
        A sample whose average over that spread is negative, at any node and in any
        polarization, carries PIXEL_UNKNOWN.
        """
        invariant = is_shift_invariant(self.path)
        light, nodes = as_float_leaf(light), as_float_leaf(nodes_nm)
        return extended_images(
            self, None, light, nodes, grid, wavefront, pose, None, invariant
        )[1]

    def apply_together(
        self,
        light: ArrayLike,
        even: ArrayLike,
        nodes_nm: ArrayLike,
        grid: PixelGrid,
        wavefront: Wavefront | None = None,
        pose: Pose | None = None,
        lattice: Lattice | None = None,
    ) -> tuple[Image, Image]:
        """Image some maps of light and some even skies, for the price of one map.

        See :meth:`~optixstuff.optics.AbstractOptics.apply_together`. Behind a mask one
        propagation backward from each sample serves all of them.
        """
        lattice, rest = self.accept_lattice(grid, lattice), (grid, wavefront, pose)
        # A few points beside many samples go forward for less than the reads of a row.
        few = math.prod(lattice.grid.shape) <= _READ * math.prod(grid.shape)
        if few or is_shift_invariant(self.path) or self._varies_inside(wavefront):
            return super().apply_together(light, even, nodes_nm, *rest, lattice)
        light, even, nodes = map(as_float_leaf, (light, even, nodes_nm))
        count = max(len(light), len(even))

        def filled(stack):
            dark = jnp.zeros((count - len(stack), *stack.shape[1:]))
            return jnp.concatenate((stack, dark))

        def both(light, even):
            return extended_images(self, light, even, nodes, *rest, lattice.grid, False)

        # What does not depend on the light is worked out once for all.
        disks, skies = jax.vmap(both)(filled(light), filled(even))
        return (
            jax.tree.map(lambda x: x[: len(light)], disks),
            jax.tree.map(lambda x: x[: len(even)], skies),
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
        """Image one source of unit light at each node, per square arcsec.

        A star is the average of seven points, exact through degree five in the
        position on its disk. It may be one lambda/D wide at the short end of the band,
        where the peak of a clear pupil is 0.07 percent too bright. One of up to
        ``point_star_arcsec`` is a point in its middle. That leaves out
        ``diameter**2 / 32`` times the Laplacian of the image in the place of the star.
        The page "Live optics" has the size of both errors.

        The spread of a wavefront is averaged over the mean and two points per column,
        at sqrt(3) times the column. That is exact through degree five along a column,
        and leaves out fourth moments of two columns together, so another root of the
        same covariance can give another image. With R columns a node costs 1 + 2R
        propagations for a point and 7(1 + 2R) for a disk.

        These samples carry PIXEL_UNKNOWN:

        - negative ones, in the image of any polarization. The mean has a negative
          weight above three columns.
        - ones farther than half the angular band of the pupil from the source, along
          a clocked axis. They hold a copy of its image from the other side.
        - ones beyond the untapered square of a vortex at the wavelength of the node.
        """
        offset = as_float_leaf(offset_arcsec)
        nodes = as_float_leaf(nodes_nm)
        require_float64("LiveOptics.columns", self, offset, nodes, wavefront, pose)
        if offset.shape != (2,) or nodes.ndim != 1 or not nodes.size:
            raise ValueError("expected one (x, y) offset and a nonempty node vector")
        return _columns(
            self,
            offset,
            optional(as_float_leaf)(diameter_arcsec),
            nodes,
            grid,
            wavefront,
            pose,
        )

    def _columns(self, offset, diameter_arcsec, nodes, grid, wavefront, pose):
        # A loop outside of a compiled function is a new program at every call.
        return self.drawing(offset, diameter_arcsec, grid, wavefront, pose)[0](nodes)

    def drawing(
        self,
        offset_arcsec: ArrayLike,
        diameter_arcsec: ArrayLike | None,
        grid: PixelGrid,
        wavefront: Wavefront | None = None,
        pose: Pose | None = None,
    ) -> tuple[Callable[[Array], Image], int]:
        """Return ``(draw, node_batch)`` for one source.

        ``draw(nodes_nm)`` gives :meth:`columns` of the source as a function of
        the nodes alone. ``node_batch`` is the number of nodes propagated at a
        time. The modes are added up here, the stops are drawn, and the rows are
        found in which a mask varies. That holds for all nodes.
        """
        return self._drawing(
            offset_arcsec, diameter_arcsec, grid, wavefront, pose, False
        )

    def focal_field(
        self, offset_arcsec, diameter_arcsec, nm, grid, wavefront=None, pose=None
    ) -> FocalField:
        """Give a spectrograph waves for every point, drift and Jones element.

        Keep the signed weights of the drift separate from the amplitudes.
        The marks follow the same reach and sampling tests as the image.
        """
        draw, _ = self._drawing(
            offset_arcsec, diameter_arcsec, grid, wavefront, pose, True
        )
        return draw(as_float_leaf(nm)[None])

    def field_before(
        self,
        stage: str,
        offset_arcsec: ArrayLike,
        wavelength_nm: ArrayLike,
        *,
        grid: PixelGrid,
    ) -> Field:
        """Return the complex scalar field immediately upstream of a named stage.

        Supply a point offset (x, y) in arcsec along the output grid axes
        and one wavelength in nm. The science grid fixes the clock rotation.
        The unit-power entrance receives amplitude modes, positive source
        tilt and late-positive path in the parity of the whole train before
        propagation. Samples are (y, x) on the incoming plane of the stage.

        Uses the current coefficients without drift or a pose. Rejects Jones
        paths, an incompatible or undersampled grid, out-of-band wavelength
        or offset beyond pupil Nyquist. Unknown stage names raise KeyError.
        """
        if self.polarizations is not None:
            raise ValueError("expected one scalar path")
        if not isinstance(stage, str):
            raise TypeError("expected a stage name")
        field, _, _ = self._exit_field(
            self.path.prepare(),
            self._incident()[0],
            as_float_leaf(offset_arcsec),
            as_float_leaf(wavelength_nm),
            grid,
            self._opd_nm(),
            None,
            before=stage,
        )
        return field

    def slicer_field(
        self, offset_arcsec: ArrayLike, nm: ArrayLike, grid: PixelGrid
    ) -> tuple[FocalField, Array]:
        """Return one scalar point field and the exit power outside the grid.

        Give the source offset along the grid axes in arcsec. A second
        propagation on a wider grid measures the enclosed power independently
        of the returned amplitudes. Losses upstream of focus are excluded.
        """
        xy, nm = as_float_leaf(offset_arcsec), as_float_leaf(nm)
        light = self.focal_field(xy, None, nm, grid)
        if len(light.weights) != 1:
            raise ValueError("supply a scalar telescope path per point")
        pupil, focus, nm = self._exit_field(
            self.path, self._incident()[0], xy, nm, grid.padded(1), self._opd_nm(), None
        )
        seen = like(nm * self._magnification(nm), pupil.data)
        reference = focus.evaluate(pupil, seen).data[1:-1, 1:-1]
        return light, pupil.energy() - (abs(reference) ** 2).sum() * grid.pixel_area

    def _drawing(
        self, offset_arcsec, diameter_arcsec, grid, wavefront, pose, keep_field
    ):
        """Prepare one optical path for images or the waves that produce them."""
        offset = as_float_leaf(offset_arcsec)
        require_float64("LiveOptics.columns", self, offset, wavefront, pose)
        if offset.shape != (2,):
            raise ValueError("expected one (x, y) offset")
        diameter, ring, shares = self._star(diameter_arcsec)
        # The place decides and marks, and has no slope: hypot has none at the axis.
        place, width = jax.lax.stop_gradient((offset, diameter))
        placed = jnp.hypot(*place) + width / 2 <= self.reach_arcsec
        at = jnp.where(placed, offset, 0.0)
        shift = None if pose is None else pose.shift_arcsec
        entrance, _ = self._incident()
        optic, steps, weights = self._drift(wavefront)
        optic, opd_nm = optic._ready(), optic._opd_nm(steps)

        positions = at + jnp.where(placed, diameter, 0.0) * ring
        weights = np.outer(shares, weights).ravel()
        batch = min(len(weights), self.batch_size)
        node_batch = self.batch_size // batch
        inside = self._varies_inside(wavefront)

        def at_node(nm):
            # A mask is drawn once for all points, unless their drift moves the path.
            bound = [None if inside else one.at_wavelength(nm) for one in optic._paths]

            def point(i, index):
                star, draw = jnp.divmod(index, len(weights) // len(positions))
                here = optic if steps is None else optic._move(steps[draw])
                evaluate = here._wave if keep_field else here._point
                return evaluate(
                    here._paths[i],
                    entrance,
                    positions[star],
                    nm,
                    grid,
                    opd_nm if steps is None or opd_nm is None else opd_nm[draw],
                    shift,
                    bound[i],
                )

            points = jnp.arange(len(weights))
            if keep_field:
                waves = jnp.stack(
                    [
                        jax.lax.map(partial(point, i), points, batch_size=batch)
                        for i in range(len(self._paths))
                    ]
                )
                # A negative approximation to an average over the drift is
                # unreliable, even if a second polarization conceals it.
                negative = jnp.any(
                    jnp.einsum("c,pcyx->pyx", weights, power(waves)) < 0, axis=0
                )
                return waves.reshape(-1, *grid.shape), negative
            images = jnp.stack(
                [
                    weighted_sum(partial(point, i), points, weights, batch)
                    for i in range(len(self._paths))
                ]
            )
            return self._share * jnp.sum(images, axis=0), jnp.any(images < 0, axis=0)

        def draw(nodes_nm):
            nodes = as_float_leaf(nodes_nm)
            require_float64("LiveOptics.columns", nodes)
            if nodes.ndim != 1 or not nodes.size:
                raise ValueError("expected a nonempty node vector")
            # A sum over the band already streams so many nodes at a time.
            if len(nodes) == 1:
                data, negative = (leaf[None] for leaf in at_node(nodes[0]))
            elif len(nodes) <= node_batch:
                data, negative = jax.vmap(at_node)(nodes)
            else:
                data, negative = jax.lax.map(
                    jax.checkpoint(at_node, prevent_cse=False),
                    nodes,
                    batch_size=node_batch if node_batch > 1 else None,
                )
            data = jnp.where(placed, data, 0.0)
            source = self._focus(grid).to_clocked(positions)
            unknown = negative | self._unknown(grid, shift, nodes, source)
            status = self.mark_source(placed, place, diameter_arcsec, grid, pose)
            status = status | jnp.where(placed & unknown, PIXEL_UNKNOWN, 0)
            if keep_field:
                shares = self._share * np.tile(weights, len(self._paths))
                return FocalField(data[0], shares, status[0], grid, self._cutoff)
            return Image(data, status, grid, ("node",), "density", self._cutoff)

        return draw, node_batch

    def pupil_axes_m(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the places in meters of the columns and rows of the entrance pupil."""
        x, y = self.entrance.grid.regular_axes()
        return self.diameter_m * x, self.diameter_m * y

    def pupil_response(
        self,
        nodes_nm: ArrayLike,
        grid: PixelGrid,
        rows: ArrayLike,
        columns: ArrayLike,
        wavefront: Wavefront | None = None,
        pose: Pose | None = None,
        offset_arcsec: ArrayLike = (0.0, 0.0),
    ) -> Array:
        """Return how the star's field in some pixels answers to errors on the pupil.

        Args:
            nodes_nm: Wavelengths in nanometers.
            grid: Sky grid in arcseconds.
            rows: Row indices of the selected pixels on ``grid``.
            columns: Column indices paired with ``rows``.
            wavefront: Mode amplitudes at which to evaluate the response.
            pose: Optional image displacement on the sky.
            offset_arcsec: Source position (x, y) in arcseconds.

        Returns:
            Complex response of shape ``(Q, C, J, ny, nx)`` for Q wavelengths,
            C paths (one scalar or two or four Jones elements), J selected
            pixels and an entrance pupil of ny rows and nx columns.

        Raises:
            ValueError: The wavefront has a spread.
        """
        if wavefront is not None and wavefront.spread_nm is not None:
            raise ValueError("a field belongs to one wavefront, without a spread")
        nodes, offset = as_float_leaf(nodes_nm), as_float_leaf(offset_arcsec)
        require_float64("LiveOptics.pupil_response", self, nodes, wavefront, pose)
        at = jnp.asarray(rows), jnp.asarray(columns)
        return _pupil_response(self, nodes, grid, at, wavefront, pose, offset)

    def _pupil_response(self, nodes, grid, at, wavefront, pose, offset) -> Array:
        optic, _, _ = self._drift(wavefront)
        shift = None if pose is None else pose.shift_arcsec
        entrance, whole = self._incident()
        # An error is counted from its mean over the light that is on the pupil now.
        share = _light(whole, entrance)
        share = share / jnp.sum(share)
        optic, opd_nm = optic._ready(), optic._opd_nm()

        def backward(path, nm):
            def field(error):
                wave = eqx.tree_at(
                    lambda f: f.data, entrance, entrance.data * (1 + error)
                )
                field = optic._wave(path, wave, offset, nm, grid, opd_nm, shift)
                return field[at]

            _, pull = jax.vjp(field, jnp.zeros(share.shape, entrance.data.dtype))
            each = jnp.eye(len(at[0]), dtype=entrance.data.dtype)
            rows_of = jax.lax.map(lambda one: pull(one)[0], each, batch_size=16)
            return rows_of - jnp.sum(rows_of, (-2, -1), keepdims=True) * share

        def at_node(nm):
            return jnp.stack([backward(path, nm) for path in optic._paths])

        return np.sqrt(self._share) * jax.lax.map(at_node, nodes)

    def quick(self) -> "LiveOptics":
        """Return the optic with its light propagated in 32 bits (``single``)."""
        return replace(self, single=True)

    def without_mask(self) -> "LiveOptics":
        """Return the optic with its focal masks taken out, and every stop left in."""
        stages = tuple(
            stage
            for stage, bound in zip(
                self.path.stages, bound_stages(self.path), strict=True
            )
            # An element acts in one plane, and a mask is a way to the focus and back.
            # A hop through free space is no mask.
            if is_pointwise(bound.op) or isinstance(bound.op, Element | Fresnel)
        )
        return replace(self, path=OpticalPath(stages))

    def passed_share(self, stop: Placement) -> Array:
        """Return the share of the light on the pupil that passes the stops, mask out.

        The mirror is that of the optic, amplitude modes included, and so is every other
        stop. The light is counted as in an image, where one is what falls on the
        entrance pupil without its amplitude modes. A sample that the edge of the stop
        or of a ``PlacedStop`` at the entrance cuts passes its open share of the light,
        and not the square of it. The share costs no propagation.

        Args:
            stop: Where to put the stop of the path, a ``PlacedStop``. That of the optic
                may stand elsewhere, and stays there.

        Raises:
            ValueError: If the path has no stop with a placement, or more than one, or
                the placement is in another frame.
        """
        placed = [
            i
            for i, stage in enumerate(self.path.stages)
            if isinstance(stage.op, PlacedStop)
        ]
        if len(placed) != 1:
            raise ValueError(
                f"the path has {len(placed)} stops with a placement, and the share is "
                "that behind one. Give the share at the calibration as a number"
            )
        optic = eqx.tree_at(lambda o: o.path.stages[placed[0]].op.placement, self, stop)
        name, optic = self.path.stages[placed[0]].name, optic.without_mask()
        (entrance, whole), nm = optic._incident(), self.band.center_nm

        def passed(stages, field):
            path = OpticalPath(stages).prepare().at_wavelength(nm)
            return path.propagate(field)[0]

        light = 0.0
        for path in optic._paths:
            free = tuple(stage for stage in path.stages if stage.name != name)
            behind = passed(free, whole), passed(path.stages, entrance)
            light = light + jnp.sum(_light(*behind))
        return self._share * light * entrance.grid.pixel_area

    def grid_contrast(
        self, finer: "LiveOptics", *, from_lod: float = 2.0, to_lod: float = 10.0
    ) -> Array:
        """Return the starlight that comes from the samples of the pupil alone.

        A vortex behind a clear round pupil nulls a point on its axis. Drawn on samples,
        whose edges are a staircase in gray, the same design lets light through that no
        telescope has, and nothing in an image tells it from real light: its status is
        0. Another drawing of the design does. This is the rms difference of the two
        images of a star on the axis, a point without size, in a ring at the middle of
        the band, over the brightest point of its image without the focal masks::

            drawn = design_at(128)  # your own function of the number of samples
            assert drawn.grid_contrast(design_at(256)) < 0.1 * planet_contrast

        A planet like Earth has 1e-10 to 3e-10 of the light of its star.

        Args:
            finer: The same design with more samples across the pupil. Twice as many
                leak so much less that the difference is what this optic leaks, to a
                few percent. Where a real error of the wavefront leaks as well, the
                difference holds its product with that of the samples too.
            from_lod: Inner radius of the ring, in lambda/D.
            to_lod: Outer radius of the ring.

        Returns:
            The contrast, a scalar.

        Raises:
            ValueError: If the other optic is not of this mirror and band, or has no
                more samples, or the ring holds no pixel.
            RuntimeError: If the ring holds a pixel that one of the two cannot draw.
        """
        if (finer.diameter_m, finer.band) != (self.diameter_m, self.band):
            raise ValueError("expected the same design, with one diameter and one band")
        if not finer.entrance.grid.step < self.entrance.grid.step:
            raise ValueError(
                f"the other drawing has {finer.entrance.grid.shape[0]} samples across "
                f"the pupil, and has to have more than {self.entrance.grid.shape[0]}"
            )
        nm = self.band.center_nm
        lod_arcsec, step = (
            self.lod_arcsec(nm),
            0.4 * self.lod_arcsec(self.band.low_nm),
        )
        half = math.ceil(to_lod * lod_arcsec / step)
        grid = turned_grid((2 * half + 1,) * 2, (half, half), step, self.clock_rad)
        radius = np.hypot(*grid.coordinates()) / lod_arcsec
        ring = (radius >= from_lod) & (radius <= to_lod)
        if not ring.any():
            raise ValueError("the ring from from_lod to to_lod is empty")

        def star(optic):
            image = optic.columns(jnp.zeros(2), None, jnp.array([nm]), grid)
            return image.data[0], jnp.any(is_unknown(image.status[0]) & ring)

        (light, lost), (other, gone) = star(self), star(finer)
        light = eqx.error_if(
            light,
            lost | gone,
            "a pixel of the ring is unknown: it ends beyond what the samples of the "
            "pupil can show, so take a smaller to_lod",
        )
        peak = jnp.max(star(self.without_mask())[0])
        return jnp.sqrt(jnp.mean((light - other)[ring] ** 2)) / peak

    def with_errors(self, path_nm: ArrayLike, log_amplitude: ArrayLike) -> "LiveOptics":
        """Return the optic with errors of the field on its entrance pupil.

        Nothing is linearized, and the errors pass the mask and the stops as those of a
        telescope do. An optic that has such errors already gets these on top.

        A sample of a map is one of the entrance, as in :meth:`pupil_response`. Behind
        a reflection the maps of ``modes`` lie the other way up.

        Args:
            path_nm: Optical path to add at each sample of the pupil, in nm.
            log_amplitude: Logarithm of the factor on the amplitude there. It moves
                the light that is on the pupil and adds none.
        """
        # The maps of modes are drawn as the detector sees the pupil.
        x, y = self.path.parity()
        maps, coeffs = as_float_leaf(path_nm)[None, ::y, ::x], jnp.ones(1)
        taken = set(self._mode_names)
        if self.amplitude_modes is not None:
            taken |= set(self.amplitude_modes.names)

        def free(name):
            """Return a name that no mode has."""
            tried = (f"{name} {i}" for i in itertools.count(1))
            return next(one for one in tried if one not in taken)

        names = (free("path that nobody names"),)
        if self.modes is not None:
            maps = jnp.concatenate((self.modes.B, maps))
            coeffs = jnp.concatenate((self.modes.coeffs, coeffs))
            names = self.modes.names + names
        factor, light = jnp.exp(as_float_leaf(log_amplitude)), _light(*self._incident())
        factor = factor * jnp.sqrt(jnp.sum(light) / jnp.sum(light * factor**2))
        gain = factor[::y, ::x]
        if self.amplitude_modes is not None:
            own = self.amplitude_modes
            gain = gain * (1 + jnp.tensordot(own.coeffs, own.B, axes=1))
        amplitude = ModeBasis(
            (gain - 1)[None],
            jnp.ones(1),
            kind="amplitude",
            names=(free("amplitude that nobody names"),),
        )
        modes = ModeBasis(maps, coeffs, names=names)
        return replace(self, modes=modes, amplitude_modes=amplitude)


_columns = eqx.filter_jit(LiveOptics._columns)
_pupil_response = eqx.filter_jit(
    LiveOptics._pupil_response, inline=jax.Inline.JAX_EARLY
)
