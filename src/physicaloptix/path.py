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

import equinox as eqx
import jax
import jax.ad_checkpoint
import jax.numpy as jnp
import numpy as np
from optixstuff.spectral import spectral_breaks

from physicaloptix.core.chromatic import AbstractChromaticOp
from physicaloptix.elements.base import SampledOptic
from physicaloptix.operators import apply, fold_adjoint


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
        return OpticalPath(
            stages=tuple(
                Stage(stage.name, stage.op.at_wavelength(wavelength_nm))
                if isinstance(stage.op, AbstractChromaticOp)
                else stage
                for stage in self.stages
            )
        )

    def bind_shifts(self):
        """The path with every shifted ``SampledOptic`` stage's shift applied once.

        Each ``SampledOptic`` with a ``shift_px`` is replaced by
        ``SampledOptic.bind_shift()``, so a fold over many wavelength nodes and
        sources interpolates the stop once instead of once per node and source. The
        output is unchanged, and the shifted transmission stays differentiable with
        respect to ``shift_px`` of this path (the bound stage is computed from it).
        Stages without a shift are kept.

        Returns:
            A new ``OpticalPath`` with the same stage names.
        """
        return OpticalPath(
            stages=tuple(
                Stage(stage.name, stage.op.bind_shift())
                if isinstance(stage.op, SampledOptic) and stage.op.shift_px is not None
                else stage
                for stage in self.stages
            )
        )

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
        for stage in self.stages:
            if stage.name == name:
                return stage.op
        raise KeyError(
            f"no stage named {name!r}; stages are {[s.name for s in self.stages]}"
        )

    def propagate(self, field, *, taps=(), save=(), adjoint=False):
        """Fold the field through every stage.

        Args:
            field: The input field (must match the first stage's plane).
            taps: Static tuple of stage names whose output fields to record.
            save: Static tuple of stage names whose output fields are tagged
                with ``jax.ad_checkpoint.checkpoint_name`` (the stage name), for a
                rematerialization policy that saves only those fields.
            adjoint: Fold with the adjoint reverse rule (``operators.fold_adjoint``):
                the same value, and reverse mode costs one forward plus one adjoint
                pass with no recomputation. Reverse mode only; incompatible with
                ``taps`` and ``save``, which need the intermediate fields.

        Returns:
            ``(field, tapped)``: the output field and a dict mapping each
            tapped stage name to the field just after that stage (empty when
            ``taps`` is empty).
        """
        names = {stage.name for stage in self.stages}
        unknown = [t for t in taps if t not in names]
        if unknown:
            raise ValueError(
                f"unknown tap name(s) {unknown}; stages are {sorted(names)}"
            )
        if adjoint:
            if taps or save:
                raise ValueError("adjoint=True does not support taps or save")
            return fold_adjoint(self, field), {}
        tapped = {}
        for stage in self.stages:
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
