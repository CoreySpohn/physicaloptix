"""The optical path: named, plane-tagged stages folded once.

``OpticalPath.propagate`` is one Python fold over a static tuple of stages, so
plane validation, tapped intermediates, and (later) linearization are views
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

import equinox as eqx
import jax
import jax.ad_checkpoint
import jax.numpy as jnp
import numpy as np
from optixstuff.spectral import spectral_breaks

from physicaloptix.core.chromatic import AbstractChromaticOp
from physicaloptix.core.stage import apply, is_field_linear, prepare, stage_norm_bound
from physicaloptix.elements.base import AbstractCommandableElement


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


def _planes(op):
    """The (input, output) planes an op consumes and produces."""
    if hasattr(op, "plane_in"):
        return op.plane_in, op.plane_out
    return op.plane, op.plane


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
        Dynamic leaves stay shared with this path.

        Args:
            wavelength_nm: Wavelength in nanometers (a concrete float).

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

        A shifted stop is interpolated once instead of at every node and source, and the
        guards of a plan (``eqx.error_if``: shift bound, support box, mask row plan)
        run.
        The output is unchanged and the shifted transmission stays differentiable in
        ``shift_px``. ``propagate`` prepares the path it is called on, so the guards
        always check the current leaves, also after an edit through ``stage`` or
        ``eqx.tree_at``; preparing a prepared path again changes no value and checks the
        leaves it now holds. Only a caller that propagates many times needs to call
        this, to interpolate the stops once.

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
            domain: A ``PlanDomain``; ``None`` is the default domain (no shift bound).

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
