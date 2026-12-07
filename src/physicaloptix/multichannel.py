"""Multi-channel linearization: the shared trunk hoisted once.

Every channel sees the same shared command through its own downstream
optics. A named trunk stage is differentiated through its real optical
response at its current command. The prefix is evaluated once, and the
splitter and branches share the trunk output and its tangent. An explicitly
supplied basis instead perturbs the field at the entrance plane.

The blocks feed two consumers: correlated per-channel speckle (the same
shared draw through each channel's ``g_shared``) and cross-channel
feed-forward control. Monochromatic, like ``linearize``; run per sub-band
for a broadband model.
"""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.leaves import is_concrete
from hwoutils.provenance import stamp_tree, stamp_words
from jaxtyping import Array
from optixstuff import LinearRemainder
from optixstuff.grids import PixelGrid

from physicaloptix._remainder import (
    _AffineCommandRemainder,
    _concrete_owners,
    _field_linear,
    _path_gain,
    _preserves_spectrum,
    _stage_record,
    _stored_energy,
)
from physicaloptix.command import command_response
from physicaloptix.core.stage import (
    is_field_linear,
    preserves_spectrum,
    stage_norm_bound,
)
from physicaloptix.elements import PhaseScreen
from physicaloptix.linearize import _replace_data, linearize
from physicaloptix.path import OpticalPath
from physicaloptix.system import OpticalSystem, SplitterPort


class ChannelLinearization(eqx.Module):
    """One channel's nominal field and shared-mode sensitivity block.

    Attributes:
        name: The branch name.
        e_nom: Complex nominal field at the channel's terminal plane.
        g_shared: Shared-mode sensitivity ``d(E_channel)/d(mode)``, shape
            ``(m, y, x)``, per unit mode coefficient.
        grid: The terminal grid including its Frame.
        remainder: Physical-command remainder bound through this branch.
    """

    name: str = eqx.field(static=True)
    e_nom: Array
    g_shared: Array
    grid: PixelGrid
    remainder: LinearRemainder | None = None

    @property
    def n_modes(self):
        """Number of shared-mode columns."""
        return self.g_shared.shape[0]


class MultiChannelLinearization(eqx.Module):
    """The per-channel ``(e_nom, g_shared)`` blocks of one shared basis.

    Attributes:
        channels: One ``ChannelLinearization`` per branch.
        wavelength_nm: Design wavelength of the phase factor, or NaN when traced.
        kind: The shared basis kind (``"opd"`` or ``"amplitude"``).
        input_energy: Total incident power shared by the channels. Each channel
            uses its output pixel area to convert density to per-pixel power.
            Traced input samples or pixel areas give NaN in this static metadata.
    """

    channels: tuple
    wavelength_nm: float = eqx.field(static=True)
    kind: str | None = eqx.field(static=True)
    input_energy: float = eqx.field(static=True)

    @property
    def names(self):
        """The channel names, in branch order."""
        return tuple(channel.name for channel in self.channels)

    def __getitem__(self, name):
        """The named channel's block.

        Args:
            name: Channel name.

        Returns:
            The ChannelLinearization with that name.
        """
        for channel in self.channels:
            if channel.name == name:
                return channel
        raise KeyError(f"unknown channel {name!r}; channels are {self.names}")


def _channel_record(trunk_record, system, branch, grid, dtype):
    """Extend a concrete trunk's remainder bound through one splitter port.

    Args:
        trunk_record: The trunk remainder, or None for a traced trunk.
        system: The forked optical system.
        branch: The branch whose record is being built.
        grid: The output pixel grid of the branch.
        dtype: Working precision for the optical path gain.

    Returns:
        The channel remainder, or None if an owner is traced or the trunk has no record.
    """
    if trunk_record is None:
        return None
    port = SplitterPort(system.split, branch.port)
    builtin_system = type(system) is OpticalSystem
    if not _concrete_owners(port, branch, grid) or (
        not builtin_system and not is_concrete(system)
    ):
        return None
    bounded, gain = False, jnp.inf
    if builtin_system and trunk_record.bounded:
        bounded, gain = _path_gain(
            branch.path,
            dtype=dtype,
            extra_gains=(trunk_record.path_gain, stage_norm_bound(port)),
        )
    center = stamp_tree((trunk_record.center, port, branch))
    affine_facts = {}
    if isinstance(trunk_record, _AffineCommandRemainder):
        affine_facts["linear_path"] = (
            builtin_system
            and trunk_record.exact
            and is_field_linear(port)
            and _field_linear(branch.path)
            and _preserves_spectrum(branch.path)
        )
    return replace(
        trunk_record,
        bounded=bounded,
        path_gain=jnp.asarray(gain, trunk_record.path_gain.dtype),
        **affine_facts,
        center=stamp_words((("center", center),))[0],
    )


def linearize_shared(
    system,
    field,
    *,
    wavelength_nm,
    shared_stage=None,
    basis=None,
    chunk_size=None,
):
    """Per-channel shared-mode blocks of a forked system, trunk hoisted once.

    Args:
        system: The ``OpticalSystem``.
        field: The unperturbed entrance field (monochromatic).
        wavelength_nm: Design wavelength for the OPD phase factor.
        shared_stage: Name of the commanded trunk element. The derivative
            is evaluated at its current command. Mutually exclusive with
            ``basis``.
        basis: A ``ModeBasis`` applied at the ENTRANCE plane instead (only
            correct when nothing precedes the shared modes).
        chunk_size: Modes per propagation batch; ``None`` batches all.

    Returns:
        A ``MultiChannelLinearization``.
    """
    if field.spectrum is not None:
        raise ValueError(
            "linearize_shared is monochromatic (like linearize); run it per "
            "sub-band for a broadband model"
        )
    if (shared_stage is None) == (basis is None):
        raise ValueError("provide exactly one of shared_stage or basis")

    builtin_system = type(system) is OpticalSystem
    if shared_stage is not None:
        response = command_response(system, field, shared_stage)
        outputs = response._propagate(response.element.command)
        blocks = response.materialize(chunk_size)
        kind = response.element.command_kind
        trunk_response = replace(response, downstream=response.downstream.trunk)
        trunk_record = None
        record_owners = (
            (system.trunk, trunk_response, trunk_response.field.grid)
            if builtin_system
            else (system, outputs, blocks)
        )
        if _concrete_owners(*record_owners, field, field.grid, wavelength_nm):
            with jax.ensure_compile_time_eval():
                trunk_record = _stage_record(
                    system.trunk, field, trunk_response, wavelength_nm
                )
        input_energy = _stored_energy(field)
    else:
        # An explicitly supplied entrance basis is a perturbation of the
        # input field. Reuse the single-path linearization.
        trunk_path = system.trunk if builtin_system else OpticalPath(())
        trunk = linearize(
            trunk_path,
            field,
            basis,
            wavelength_nm=wavelength_nm,
            chunk_size=chunk_size,
        )
        trunk_out, _ = trunk_path.propagate(field)
        downstream = (
            eqx.tree_at(lambda s: s.trunk, system, OpticalPath(()))
            if builtin_system
            else system
        )
        outputs, _ = downstream.propagate(trunk_out)
        kind = trunk.kind
        trunk_record = trunk.remainder
        input_energy = trunk.input_energy

        def through_channels(data):
            fields, _ = downstream.propagate(_replace_data(trunk_out, data))
            return {name: out.data for name, out in fields.items()}

        push = through_channels
        if not (
            builtin_system
            and is_field_linear(system.split)
            and preserves_spectrum(system.split)
            and all(_field_linear(branch.path) for branch in system.branches)
        ):
            _, push = jax.linearize(through_channels, trunk_out.data)
        if chunk_size is None:
            blocks = jax.vmap(push)(trunk.G)
        else:
            blocks = jax.lax.map(push, trunk.G, batch_size=chunk_size)

    channels = []
    for branch in system.branches:
        output = outputs[branch.name]
        with jax.ensure_compile_time_eval():
            record = _channel_record(
                trunk_record, system, branch, output.grid, field.data.real.dtype
            )
        channels.append(
            ChannelLinearization(
                name=branch.name,
                e_nom=output.data,
                g_shared=blocks[branch.name],
                grid=output.grid,
                remainder=record,
            )
        )
    return MultiChannelLinearization(
        channels=tuple(channels),
        wavelength_nm=float(wavelength_nm)
        if is_concrete(wavelength_nm)
        else float("nan"),
        kind=kind,
        input_energy=input_energy,
    )


def ncpa_differential_opd(system, name_a, name_b):
    """The differential (non-common-path) OPD map between two branches.

    Sum the applied ``PhaseScreen`` OPD maps in each branch and return
    branch ``a`` minus branch ``b``.

    Args:
        system: The ``OpticalSystem``.
        name_a: First branch name.
        name_b: Second branch name.

    Returns:
        The differential OPD map, shape ``(npix, npix)``, in the basis's
        length unit (nm by convention).

    Raises:
        KeyError: A branch name does not resolve.
    """
    branch_a, branch_b = system.branch(name_a), system.branch(name_b)

    def branch_opd(branch):
        npix = system.split.grid.shape[0]
        total = jnp.zeros((npix, npix))
        for stage in branch.path.stages:
            if isinstance(stage.op, PhaseScreen):
                total = total + stage.op.opd()
        return total

    return branch_opd(branch_a) - branch_opd(branch_b)
