"""The optical path: named, plane-tagged stages folded once.

``OpticalPath.propagate`` is one Python fold over a static tuple of stages, so
plane validation and tapped intermediates are views
of the same fold rather than separate code paths. The fold is unrolled at
trace time by construction -- each stage retags the field's static plane and
grid, so the pytree structure changes stage to stage and a ``lax.scan`` over
stages is structurally impossible (and unnecessary at ~10 stages).

The tap set is a static argument: taps off is the production hot path,
bit-identical and cost-free; taps on returns the same result plus the named
intermediate fields (which carry their plane tags and grids, so a path
renderer consumes them directly).
"""

import dataclasses
import math

import equinox as eqx
import jax
import jax.ad_checkpoint
import jax.numpy as jnp
import numpy as np
from hwoutils.conversions import lambda_d_to_arcsec
from hwoutils.leaves import canonical
from hwoutils.precision import require_float64
from jaxtyping import Array
from optixstuff.grids import Frame, PixelGrid
from optixstuff.spectral import Band, Quadrature, spectral_breaks

from physicaloptix._sampling import _check_focal_stage, _check_nodes
from physicaloptix._sky import entrance_energy, optical_cutoff_cycles_per_sample
from physicaloptix.core import Field, PlaneKind, validate_field
from physicaloptix.core.chromatic import AbstractChromaticOp, _planes
from physicaloptix.core.stage import apply, is_field_linear, prepare, stage_norm_bound
from physicaloptix.elements.base import AbstractCommandableElement
from physicaloptix.elements.basis import ModeBasis
from physicaloptix.elements.inversion import CoordinateInversion
from physicaloptix.elements.phase_screen import SampledPhaseScreen
from physicaloptix.sources import PointSource
from physicaloptix.transforms import AffineFraunhofer
from physicaloptix.transforms.affine import SAME_CLOCK


def _named(field, name):
    """``field`` with its samples tagged ``name`` for a save-only-these-names policy.

    A complex array is tagged as its real and imaginary parts: rematerialization
    inserts a ``reduce_precision`` on every saved residual, and that primitive does
    not accept complex dtypes, which fails when the scan around the node folds to
    a single step.
    """
    data = field.data
    if jnp.iscomplexobj(data):
        tag = jax.ad_checkpoint.checkpoint_name
        data = jax.lax.complex(tag(data.real, name), tag(data.imag, name))
    else:
        data = jax.ad_checkpoint.checkpoint_name(data, name)
    return eqx.tree_at(lambda f: f.data, field, data)


class Stage(eqx.Module):
    """A named step of the path: an element or propagator.

    Attributes:
        name: Stage name, unique within a path.
        op: The element or propagator the stage applies.
    """

    name: str = eqx.field(static=True)
    op: eqx.Module

    @property
    def field_linear(self):
        """Field-linearity declaration of the named operator."""
        return is_field_linear(self.op)

    @property
    def norm_bound(self):
        """Spectrum-independent energy gain bound of the named operator."""
        if self.field_linear and "norm_bound" in vars(type(self.op)):
            return self.op.norm_bound
        return None

    def norm_bound_at(self, spectrum):
        """Bound the named operator on a given field spectrum.

        Args:
            spectrum: Field spectrum, or None for a monochromatic field.

        Returns:
            Upper gain bound, or None for an undeclared gain.
        """
        return stage_norm_bound(self.op, spectrum)


def _check_entrance(entrance):
    """Refuse an entrance that is not one wavelength on the centered square pupil."""
    n = entrance.grid.shape[0]
    if (
        getattr(entrance, "spectrum", None) is not None
        or entrance.plane != PlaneKind.PUPIL
        or n < 2
        or entrance.grid != PixelGrid.pupil(n)
    ):
        raise ValueError("expected a mono entrance on PixelGrid.pupil(n), n >= 2")


class OpticalPath(eqx.Module):
    """A linear chain of named stages with construction-time plane checking.

    Attributes:
        stages: Tuple of Stage objects applied in order.
    """

    stages: tuple

    def __check_init__(self):
        """Reject duplicate names and plane-inconsistent chains at build."""
        names = [stage.name for stage in self.stages]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate stage names in {names}")
        current = None
        for stage in self.stages:
            if getattr(stage.op, "multi_output", False):
                raise ValueError(
                    f"stage '{stage.name}' is a multi-output op and cannot "
                    "be a Stage of the linear fold; use OpticalSystem to "
                    "fork a path"
                )
            plane_in, plane_out = _planes(stage.op)
            if current is not None and plane_in is not current:
                raise ValueError(
                    f"stage '{stage.name}' expects the {plane_in.value} "
                    f"plane but the chain is in the {current.value} plane"
                )
            current = plane_out

    def spectral_breaks_nm(self) -> np.ndarray:
        """Union of the wavelength breaks declared by the path's stages.

        Returns:
            Sorted union of the wavelength breaks, in nanometers, declared by the
            stages.
        """
        return spectral_breaks(*(stage.op for stage in self.stages))

    def at_wavelength(self, wavelength_nm):
        """The path with every late-bound stage bound to ``wavelength_nm``.

        Stages that derive from ``AbstractChromaticOp`` are replaced by
        ``op.at_wavelength(wavelength_nm)``; every other stage is kept as is.
        A bound stage can share the original leaves or evaluate its
        transmission from them at this wavelength.

        Args:
            wavelength_nm: Wavelength in nanometers. May be traced when all
                chromatic stages support traced binding.

        Returns:
            A new ``OpticalPath`` with the same stage names.
        """
        return dataclasses.replace(
            self,
            stages=tuple(
                Stage(stage.name, stage.op.at_wavelength(wavelength_nm))
                if isinstance(stage.op, AbstractChromaticOp)
                else stage
                for stage in self.stages
            ),
        )

    def _stage_index(self, name):
        """The position of the stage called ``name`` in ``stages``.

        Args:
            name: The stage name.

        Returns:
            The index of the stage.

        Raises:
            KeyError: No stage has that name.
        """
        for index, stage in enumerate(self.stages):
            if stage.name == name:
                return index
        raise KeyError(
            f"no stage named {name!r}; stages are {[s.name for s in self.stages]}"
        )

    def prepare(self):
        """The path ready for repeated calls: each stage's ``prepare`` applied.

        Propagation checks support boxes and mask row plans against the current
        leaves, including after changes through ``eqx.tree_at``.

        Returns:
            An ``OpticalPath`` with the same stage names and prepared stages.
        """
        return dataclasses.replace(
            self,
            stages=tuple(
                Stage(stage.name, prepare(stage.op, stage.name))
                for stage in self.stages
            ),
        )

    def plan(self, domain=None):
        """The path with the exact rewrites applied, from declared structure.

        See :func:`physicaloptix.plan.plan`.

        Args:
            domain: A ``PlanDomain``; ``None`` is the default domain.

        Returns:
            An ``OpticalPath`` with the same stage names.
        """
        from physicaloptix.plan import plan

        return plan(self, domain)

    def stage(self, name):
        """The op of the stage called ``name``.

        Plain attribute access over the static stage names, so it can be
        used inside the selector of ``eqx.tree_at`` (for example
        ``eqx.tree_at(lambda p: p.stage("lyot_stop").transmission, path,
        new)``) without reaching into ``stages[i]``. ``eqx.tree_at`` skips
        the field's converter, so pass a value already converted (for
        example ``hwoutils.leaves.as_float_leaf(new)``), or rebuild the op
        through its constructor.

        Args:
            name: The stage name.

        Returns:
            The stage's op.

        Raises:
            KeyError: No stage has that name.
        """
        return self.stages[self._stage_index(name)].op

    def with_commands(self, commands):
        """The path with new commands written onto named commandable stages.

        All writes land in one pytree update, so the result is identical to
        replacing each stage's op with its ``with_command``.

        Args:
            commands: Mapping from stage name to the replacement command of
                that stage, in the shape and units of its current command.

        Returns:
            A path with the same stages, the named ones carrying the new
            commands.

        Raises:
            KeyError: A name is not a stage.
            TypeError: A named stage is not a commandable element.
        """
        indices = tuple(self._stage_index(name) for name in commands)
        for name, index in zip(commands, indices, strict=True):
            op = self.stages[index].op
            if not isinstance(op, AbstractCommandableElement):
                raise TypeError(
                    f"stage {name!r} is a {type(op).__name__}, "
                    "not a commandable element"
                )
        if not indices:
            return self
        return eqx.tree_at(
            lambda p: tuple(p.stages[i].op for i in indices),
            self,
            tuple(
                self.stages[i].op.with_command(command)
                for i, command in zip(indices, commands.values(), strict=True)
            ),
        )

    def propagate(self, field, *, taps=(), save=()):
        """Fold the field through every stage.

        The stages are applied in turn and ordinary autodiff differentiates them.

        Args:
            field: The input field (must match the first stage's plane).
            taps: Static tuple of stage names whose output fields to record.
            save: Static tuple of stage names whose output fields are tagged
                with ``jax.ad_checkpoint.checkpoint_name`` (the stage name), for a
                rematerialization policy that saves only those fields.

        Returns:
            ``(field, tapped)``: the output field and a dict mapping each
            tapped stage name to the field just after that stage (empty when
            ``taps`` is empty).

        Raises:
            ValueError: A name in ``taps`` or ``save`` is not a stage.
        """
        path = self.prepare()
        names = {stage.name for stage in self.stages}
        for label, requested in (("tap", taps), ("save", save)):
            unknown = [name for name in requested if name not in names]
            if unknown:
                raise ValueError(
                    f"unknown {label} name(s) {unknown}; stages are {sorted(names)}"
                )
        tapped = {}
        for stage in path.stages:
            field = apply(stage.op, field)
            if stage.name in save:
                field = _named(field, stage.name)
            if stage.name in taps:
                tapped[stage.name] = field
        return field, tapped

    def focal_field(
        self,
        entrance: Field,
        offset_arcsec: Array,
        wavelength_nm: Array,
        grid: PixelGrid,
        *,
        band: Band,
        diameter_m: float,
        clock_rad: float = 0.0,
        wavefront: ModeBasis | None = None,
        shift_arcsec: Array | None = None,
    ) -> Field:
        """Image a point through a pupil-to-pupil path at one traced wavelength.

        Use ordinary stages for stops, inversions, vortices and surfaces.
        An ``AngularMask`` samples its transmission at each node. Omit that
        stage for open imaging. Every chromatic stage must accept a traced
        wavelength, including any instrument surface after the stop. Stages
        fixed at one wavelength are refused even inside a ``ChromaticTable``.

        Hard mask edges snap to a grid that moves with wavelength. Even at
        four samples per lambda/D, a fit can mistake changes in leaked power
        for stellar color. Check against finer sampling at several wavelengths,
        including both band edges.

        Map the returned field's data with ``jax.lax.map`` or ``jax.vmap``.
        For reverse mode checkpoint each node with
        ``jax.lax.map(jax.checkpoint(one), nodes_nm)``, so that memory does not grow
        with the number of nodes.

        The grid must resolve intensity strictly below Nyquist and fit inside
        the pupil Fourier band at the blue edge, including displacement.
        A vortex can limit the usable field further. Its default outer taper
        starts at 0.75 of the coarse half-width along either axis in lambda/D.

        Args:
            entrance: Monochromatic field on PixelGrid.pupil(n). Sample the
                pupil and optics in the clocked frame of AffineFraunhofer.
                The incident amplitude sets the normalization.
            offset_arcsec: Detector-frame (x, y) source offset. CoordinateInversion
                stages supply the signs between entrance and detector.
            wavelength_nm: Scalar wavelength in the inclusive band.
            grid: Static affine science grid in arcseconds.
            band: Static wavelength range in nanometers.
            diameter_m: Static physical width of the pupil grid in meters.
            clock_rad: Static rotation of the axes on which the pupil, stops,
                wavefront and mask profile are sampled, in radians. Must match
                the grid rotation given by ``AffineFraunhofer.clock_rad``.
            wavefront: Optional entrance OPD modes in nanometers, sampled
                with detector handedness on the clocked axes. A positive
                ramp moves the image like a positive source displacement.
            shift_arcsec: Optional detector-frame (x, y) image displacement
                applied only at the final Fourier evaluation.

        Returns:
            Complex focal field whose squared magnitude is power per square arcsec.

        Raises:
            hwoutils.PrecisionError: Double precision is unavailable or an
                input has insufficient precision.
            ValueError: The entrance must be monochromatic on PixelGrid.pupil(n)
                with n >= 2. The wavefront must use OPD modes on that grid.
                Supply one (x, y) offset and a scalar wavelength. The grid
                clock must match ``clock_rad``. At the blue edge the grid must
                fit within the pupil Nyquist band with spacing below half a
                lambda/D. Stages must match the pupil diameter, support the
                band and resolve the mask.
            RuntimeError: The wavelength is outside ``band``, the source reaches
                or crosses the pupil Nyquist limit, or the shifted grid extends
                beyond it. These checks use ``equinox.error_if``.
        """
        require_float64(
            "OpticalPath.focal_field",
            self,
            entrance,
            offset_arcsec,
            wavelength_nm,
            wavefront,
            shift_arcsec,
        )
        opd_nm = None
        if wavefront is not None:
            if wavefront.kind != "opd" or wavefront.grid_shape != entrance.grid.shape:
                raise ValueError("expected OPD modes sampled on the entrance pupil")
            opd_nm = wavefront.opd()
        exit_field, science, nm = self._exit_field(
            entrance,
            offset_arcsec,
            wavelength_nm,
            grid,
            band=band,
            diameter_m=diameter_m,
            clock_rad=clock_rad,
            opd_nm=opd_nm,
            shift_arcsec=shift_arcsec,
            single=False,
        )
        return science.evaluate(exit_field, nm)

    def _exit_field(
        self,
        entrance,
        offset_arcsec,
        wavelength_nm,
        grid,
        *,
        band,
        diameter_m,
        clock_rad,
        opd_nm,
        shift_arcsec,
        single,
        bound=None,
        before=None,
    ):
        """Propagate a point to the exit pupil, after every check of focal_field.

        Geometry and wavelength binding stay exact across propagation widths.
        ``opd_nm`` is the sum of the entrance modes, and ``bound`` this path at the
        wavelength. A caller with several wavelengths or points gives them, because a
        compiled loop on a GPU does not take them out of itself.

        Returns:
            The exit field, the evaluator of the science grid and the checked
            wavelength, which stays in double precision.
        """
        _check_entrance(entrance)
        pupil = entrance.grid
        validate_field(entrance, plane=PlaneKind.PUPIL, grid=pupil, context="entrance")
        if jnp.shape(offset_arcsec) != (2,) or jnp.shape(wavelength_nm) != ():
            raise ValueError("expected one (x, y) offset and a scalar wavelength")

        frame = Frame(band.low_nm, diameter_m, "circumscribed")
        science = AffineFraunhofer(pupil, grid, frame.diameter_m, clock=clock_rad)
        if abs(math.remainder(science.clock_rad - clock_rad, math.tau)) > SAME_CLOCK:
            raise ValueError(
                f"science grid has clock {science.clock_rad} rad but the optics "
                f"were sampled at clock_rad={clock_rad}"
            )
        cutoff = optical_cutoff_cycles_per_sample(grid, band.low_nm, diameter_m)
        if max(cutoff) >= 0.5:
            raise ValueError(
                f"the samples of the grid are {max(cutoff):.3g} lambda/D apart at "
                f"{band.low_nm:g} nm, and an image needs less than half a lambda/D"
            )
        corners = science.clocked_corners()
        limit = frame.lod_to_arcsec(band.low_nm) * (0.5 / pupil.step)
        farthest = np.max(np.abs(corners))
        if farthest > limit:
            raise ValueError(
                f"the grid reaches {farthest:.4g} arcsec from the axis, and "
                f"{pupil.shape[0]} pupil samples draw an image up to {limit:.4g} at "
                f"{band.low_nm:g} nm, half as many lambda/D as samples. Take a smaller "
                "grid or more pupil samples"
            )
        nm = jnp.asarray(wavelength_nm)
        nm = eqx.error_if(
            nm,
            ~((nm >= band.low_nm) & (nm <= band.high_nm)),
            f"wavelength outside [{band.low_nm}, {band.high_nm}] nm",
        )
        if shift_arcsec is not None:
            # The check hangs on the shift alone, so that many of them, under
            # ``jax.vmap``, share all that lies in front of the last transform.
            shifted = corners - science.to_clocked(shift_arcsec)
            shift = eqx.error_if(
                shift_arcsec,
                ~jnp.all(jnp.abs(shifted) <= limit),
                "shifted grid extends beyond the pupil Nyquist band",
            )
            science = dataclasses.replace(science, displacement_arcsec=shift)
        position = science.to_clocked(offset_arcsec)
        reach = lambda_d_to_arcsec(0.5 / pupil.step, nm, diameter_m)
        position = eqx.error_if(
            position,
            ~jnp.all(jnp.abs(position) < reach),
            "source offset outside the pupil Nyquist band",
        )
        for stage in self.stages:
            _check_focal_stage(stage.name, stage.op, diameter_m, band)
        bound = self.at_wavelength(nm) if bound is None else bound
        parity = bound.parity()
        if before is not None:
            bound = OpticalPath(bound.stages[: bound._stage_index(before)])
        node = nm
        if single:
            entrance, bound, opd_nm, node = canonical(
                (entrance, bound, opd_nm, nm), precision="float32"
            )
        field = PointSource(position).entrance_field(
            entrance, node, diameter_m, parity=parity
        )
        if opd_nm is not None:
            # Reflect the sum once, with the same parity as the source tilt.
            opd = opd_nm[:: parity[1], :: parity[0]]
            field = SampledPhaseScreen(opd, pupil).at_wavelength(node)(field)
        exit_field, _ = bound.propagate(field)
        return exit_field, science, nm

    def parity(self, *, before: str | None = None) -> tuple[int, int]:
        """Return (x, y) signs of the coordinate inversions along this path.

        Each reflection negates its axis (column x or row y). With a stage
        name, count only stages strictly before it. None counts the whole
        path. An unknown name raises KeyError.
        """
        stop = None if before is None else self._stage_index(before)
        ops = [stage.op for stage in self.stages[:stop]]
        flips = [op.axis for op in ops if isinstance(op, CoordinateInversion)]
        return tuple((-1) ** flips.count(axis) for axis in ("x", "y"))

    def linearize(self, field, basis=None, **kwargs):
        """Build the (E_nom, G) linearization of this path around ``field``.

        See :func:`physicaloptix.linearize.linearize` for the arguments
        (``wavelength_nm`` is required for a monochromatic ``field`` and
        defaults to the first band when ``wavelengths_nm`` is given for a
        chromatic one; ``method`` defaults to ``"auto"``).

        Args:
            field: Unperturbed input field.
            basis: Mode basis injected at the input plane; None when a
                perturbation_stage is passed in kwargs.
            **kwargs: Forwarded to :func:`physicaloptix.linearize.linearize`.

        Returns:
            The linearization (nominal field and sensitivity stack) of this path around
            the field.
        """
        from physicaloptix.linearize import linearize

        return linearize(self, field, basis, **kwargs)


def _inversions(last_dropped, flips):
    """Stages that carry the net coordinate inversion of a dropped run on its grid."""
    op = last_dropped.op
    grid = getattr(op, "grid_out", None) or getattr(op, "grid", None)
    if grid is None or _planes(op)[1] is not PlaneKind.PUPIL:
        raise ValueError(
            f"stage {last_dropped.name!r} ends a dropped run that reverses the "
            "coordinates, but the run does not end in a pupil plane on a known grid"
        )
    return [
        Stage(
            f"{last_dropped.name}_invert_{axis}", CoordinateInversion(grid, axis=axis)
        )
        for axis, flipped in flips.items()
        if flipped
    ]


ENTRANCE_PUPIL = "entrance_pupil"


def illuminated_energy(path, entrance):
    """Energy of the illuminated entrance pupil: the entrance after its pupil stage.

    The fractions of ``reference_node_fractions`` and
    ``PolychromaticPath.node_fractions`` are relative to this energy, so they do not
    depend on the unlit samples of the entrance rectangle. A path with no stage named
    ``"entrance_pupil"`` has none, and its whole entrance is the illuminated pupil.

    Args:
        path: The ``OpticalPath``.
        entrance: Monochromatic entrance ``Field`` in the pupil plane.

    Returns:
        The energy (a scalar), from ``entrance_energy`` of the field after the stage.
    """
    for stage in path.stages:
        if stage.name == ENTRANCE_PUPIL:
            return entrance_energy(apply(stage.op, entrance))
    return entrance_energy(entrance)


def reference_node_fractions(relay, entrance, quadrature, *, through, without=()):
    """Fraction of entrance energy kept by the relay's lossy stops, mask out, per node.

    This is the reference fraction ``r_k`` of the photometric contract: the energy that
    leaves the last lossy element over the energy of the illuminated entrance pupil
    (``illuminated_energy``: the entrance after the ``"entrance_pupil"`` stage), with
    the focal-plane mask out of the beam. It is summed over the complete exit pupil
    grid, so no focal window or padded focal field truncates it, and it is traced in
    every leaf of the stops, a stop placement included. Each node is propagated alone
    through the stages up to ``through``; no node weight, spectrum or source flux
    enters, and the ratio does not change with the amplitude scale of ``entrance``. Both
    energies come from ``entrance_energy``, the whole sample rectangle with the
    weighting of the field; the denominator is taken after the pupil stage, so unlit
    samples of the entrance rectangle do not enter it.

    The mask is taken out by dropping stages: ``without`` names a contiguous run that
    starts and ends in one plane (the transform to the focal plane, the mask and the
    transform back). The stops after the run sit in the frame the science path gives
    them: light that passes a focus arrives with both coordinates reversed (a Fourier
    transform applied twice is ``f(-x)``), and each ``CoordinateInversion`` inside the
    run reverses one, so the run is replaced by the net reversal (an inversion of each
    reversed axis) on the pupil grid the run returns to. The reference then has the
    stops in the frame of the science path. Hops through ``PlaneKind.INTERMEDIATE``
    alone, as to a mirror out of the pupil and back, pass no focus. A run whose net
    reversal is not the identity and that does not end in a pupil plane on a known grid
    raises.

    Args:
        relay: The ``OpticalPath``, bound to the science state: stop placements
            and every other fitted leaf are read from it.
        entrance: Monochromatic entrance ``Field`` in the pupil plane.
        quadrature: An ``optixstuff.spectral.Quadrature`` or a sequence of node
            wavelengths in nanometers; concrete values.
        through: Name of the last lossy stage (the support after the stop); the
            energy is taken at its output, which must be a pupil plane.
        without: Names of stages to drop (the mask and its transforms).

    Returns:
        Array of the shape of the node wavelengths (``(W, Q)`` for a quadrature),
        fractions in ``[0, 1]`` for lossy stops.

    Raises:
        KeyError: ``through`` or a name in ``without`` is not a stage.
        ValueError: The entrance is chromatic or not in the pupil plane, ``through`` is
            dropped, or the kept stages are plane inconsistent, do not end in a pupil,
            or hold one that is built for another wavelength than a node.
    """
    if entrance.spectrum is not None:
        raise ValueError("the entrance field must be monochromatic")
    if entrance.plane is not PlaneKind.PUPIL:
        raise ValueError("the entrance field must be in the pupil plane")
    last = relay._stage_index(through)
    dropped = {relay._stage_index(name) for name in without}
    if last in dropped:
        raise ValueError(f"through stage {through!r} is named in without")
    kept = []
    flips = {"x": False, "y": False}
    foci = 0
    for i, stage in enumerate(relay.stages[: last + 1]):
        if i not in dropped:
            kept.append(stage)
            continue
        if isinstance(stage.op, CoordinateInversion):
            flips[stage.op.axis] ^= True
        plane_in, plane_out = _planes(stage.op)
        foci += plane_out is PlaneKind.FOCAL and plane_in is not PlaneKind.FOCAL
        if i + 1 not in dropped:
            if foci % 2:  # behind a focus both axes are reversed
                flips = {axis: not flipped for axis, flipped in flips.items()}
            if any(flips.values()):
                kept.extend(_inversions(stage, flips))
            flips = {"x": False, "y": False}
            foci = 0
    kept = tuple(kept)
    if _planes(kept[-1].op)[1] is not PlaneKind.PUPIL:
        raise ValueError(f"stage {through!r} does not end in a pupil plane")
    path = OpticalPath(kept).prepare()
    nodes = np.asarray(
        quadrature.nodes_nm if isinstance(quadrature, Quadrature) else quadrature,
        dtype=float,
    )
    _check_nodes(path, nodes.ravel())
    inverse = 1.0 / illuminated_energy(relay, entrance)
    fractions = []
    for wavelength_nm in nodes.ravel():
        out, _ = path.at_wavelength(float(wavelength_nm)).propagate(entrance)
        fractions.append(entrance_energy(out) * inverse)
    return jnp.stack(fractions).reshape(nodes.shape)
