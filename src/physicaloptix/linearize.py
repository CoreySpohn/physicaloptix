"""Field linearization and batches of intensity derivatives.

Use ``intensity_columns`` for the weighted image response to a block of
local modes. Use ``linearize`` for a reusable complex field response.

For a path whose operators declare linearity in the field, the analytic
OPD derivative is ``G_k = i (2 pi / lambda) Path(B_k * E_in)``.
An undeclared operator triggers automatic differentiation. The default
remainder record certifies finite commands wherever the propagation law
admits a bound. ``jvp`` and ``jacfwd`` differentiate the
full nonlinear map ``eps -> Path(E_in * exp(i 2 pi (B . eps) / lambda))`` at
``eps = 0`` and exist as autodiff cross-checks; all three agree to roundoff
on a linear chain.

Amplitude bases (``kind="amplitude"``) linearize the fractional-amplitude
map ``E * (1 + B . eps)``: their columns are ``Path(B_k * E_in)`` with no
phase factor, so G is achromatic for them. A single-plane focal response
carries the basis kind as its wavelength law. A chromatic response carries
``wavelength_law=None`` because each node already includes its dispersion.

Memory policy: mode stacks at pupil resolution are the wall (a dense basis at
2048^2 in complex128 is tens of MB per mode), so the analytic method streams
mode chunks through a vmapped propagation when the full stack would exceed
``memory_budget_bytes``; ``jvp`` maps over the modes in one compiled program,
memory-flat by construction (peak is one mode), while ``jacfwd`` vectorizes
every mode at once.

Chromatic linearization: passing ``wavelengths_nm`` (matching
``field.spectrum.nodes_nm[0]``) builds a per-band stack, ``e_nom``
``(w, y, x)`` and ``G`` ``(w, m, y, x)``, one column set per wavelength. For an
input basis, ``dispersion`` gives a complex factor per mode and wavelength
(shape ``(m, w)``). The default derives from
``basis.kind`` (``i 2 pi / lambda_w`` for ``"opd"``, ``1`` for
``"amplitude"``), or an explicit table (e.g.
:meth:`physicaloptix.elements.DispersiveScreen.kernel_at`) stands in for a
non-OPD chromatic response. For an input basis the perturbation acts on
``field`` at the entrance. A mode elsewhere can be represented by
``dispersion`` when that stage's own response is linear and diagonal in the
mode's spatial map -- see :class:`physicaloptix.elements.DispersiveScreen`
for the case this makes exact. The per-mode dispersion factors are otherwise
independent across wavelength bands (no cross-band coupling is modeled).
"""

from collections.abc import Callable
from dataclasses import replace
from functools import update_wrapper
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import is_concrete, require_range
from hwoutils.numerics import eps as machine_eps
from hwoutils.numerics import safe_norm, same
from hwoutils.precision import like
from hwoutils.provenance import (
    Stamps,
    build_stamps,
    check_stamps,
    warn_unverified,
)
from jaxtyping import Array, ArrayLike
from optixstuff import (
    FocalResponse,
    LinearRemainder,
)
from optixstuff.linear_remainder import _command, peak_row_norm
from priorities import Process

from physicaloptix._remainder import (
    _center,
    _check_center,
    _check_stage_basis,
    _command_basis,
    _command_names,
    _concrete_owners,
    _factors,
    _field_linear,
    _input_record,
    _stage_record,
    _stored_energy,
    _unverified_record,
)
from physicaloptix.command import command_response
from physicaloptix.core import Field
from physicaloptix.elements import AngularMask, ModeBasis
from physicaloptix.path import OpticalPath
from physicaloptix.phasors import opd_phasor, phase_slope_per_nm
from physicaloptix.speckle import SpeckleProcess
from physicaloptix.transforms import AffineFraunhofer, Fraunhofer

_response_field = jax.jit(FocalResponse.field)


class _JittableMethod:
    """Bind array-valued owners as pytree arguments to a hashable callable."""

    def __init__(self, function):
        """Store the unbound evaluation method.

        Args:
            function: The method whose first argument is the optical model.
        """
        self.function = function

    def __get__(self, instance, owner):
        """Bind the model when accessed on an instance.

        Args:
            instance: Model instance, or None for class access.
            owner: Model class.

        Returns:
            The original function or a partial carrying the model's leaves.
        """
        if instance is None:
            return self.function
        # Equinox bound methods hash their owner, which can contain arrays.
        # A JAX partial can itself be jitted or passed as a dynamic pytree.
        bound = jax.tree_util.Partial(self.function, instance)
        return update_wrapper(bound, self.function.__get__(instance, owner))


class Linearization(eqx.Module):
    """A propagated response and the facts needed to check its construction.

    Attributes:
        response: Density samples and derivatives with leading wavelength
            axis, power references and optional command certificate.
        method: Resolved propagation method.
        dispersion: Complex mode factors (M, L) for a spectral input basis.
        perturbation_stage: Command plane label, or None for entrance modes.
        built_at: Input mode stamps for checking a live basis.
        command_amplitude: Incident modulus at a command plane with a finite row gain.
        command_stages: Ordered stages of a joint displacement.
    """

    response: FocalResponse
    method: str = eqx.field(static=True, kw_only=True)
    dispersion: Array | None = None
    perturbation_stage: str | None = eqx.field(static=True, default=None)
    built_at: Stamps = eqx.field(static=True, default=())
    command_amplitude: Array | None = None
    command_stages: tuple[str, ...] = eqx.field(static=True, default=())

    def __check_init__(self):
        """Require a response carrying its own spectral and power references."""
        if not isinstance(self.response, FocalResponse):
            raise TypeError("expected a FocalResponse; rebuild the linearization")

    @property
    def n_modes(self):
        """Number of physical command columns."""
        return self.response.G.shape[1]

    @property
    def e_nom(self):
        """Use response.e_nom for the wavelength-first field."""
        return (
            self.response.e_nom[0]
            if self.response.wavelength_law
            else self.response.e_nom
        )

    @property
    def G(self):
        """Use response.G for the wavelength-first derivatives."""
        return self.response.G[0] if self.response.wavelength_law else self.response.G

    @property
    def grid(self):
        """Use response.grid for the output sampling."""
        return self.response.grid

    @property
    def input_energy(self):
        """Use response.input_energy for the per-plane powers."""
        energy = self.response.input_energy
        return energy[0] if self.response.wavelength_law else energy

    @_JittableMethod
    def field(self, eps, *, tolerance):
        """Use FocalResponse.field; the caller applies its policy to the status.

        Args:
            eps: One real command displacement in physical units.
            tolerance: Maximum normalized field error.

        Returns:
            Predicted density and the combined status across all planes. The
            status keeps every bit, and 0 is a field within its bound.
        """
        value, status = _response_field(
            replace(self.response, tolerance=tolerance), eps
        )
        return (
            value[0] if self.response.wavelength_law else value
        ), jnp.bitwise_or.reduce(status)

    def to_speckle_process(
        self,
        drift=None,
        *,
        per_mode_rms=None,
        knee_hz=None,
        decorr_hours=None,
        total_rms=None,
        tolerance=0.0,
        **kwargs,
    ):
        """Package (E_nom, G) as a ``SpeckleProcess``.

        Say how the modes drift in one of three ways: a ``priorities.Process`` of
        their names, the parameters of a spectrum with a knee (``per_mode_rms`` +
        ``knee_hz``), or a memory and a budget (``decorr_hours`` + ``total_rms``), for
        modes that forget with that memory and share the budget evenly. The process
        inherits the recorded photometric primitives (``input_energy``, ``grid``) and,
        for a chromatic linearization, the recorded ``wavelengths_nm``, so
        its moments are per-pixel flux fractions (per channel, chromatic)
        with no further input; pass ``input_energy=...`` explicitly to
        re-reference (e.g. when a coronagraph mask was baked into the input
        field instead of living in the path). A change to pixel area or
        incident energy rescales the relative field-error bound and clears
        probe measurements made with the previous normalization.

        Args:
            drift: The drift of the modes, with the names of the response.
            per_mode_rms: Standard deviation of each mode, or one for all (with
                ``knee_hz``).
            knee_hz: Knee of the power spectrum of each mode, or one for all (with
                ``per_mode_rms``).
            decorr_hours: Time in which the modes forget (with ``total_rms``). The knee
                is ``1 / (2 pi tau)`` for the memory ``tau``.
            total_rms: Root of the summed variances of all modes.
            tolerance: Maximum normalized field remainder that the response of
                the process allows for a displacement. The default requires a
                zero bound.
            **kwargs: ``slope`` and ``pieces`` of ``Process.from_knee``, and ``grid``,
                ``input_energy`` and ``wavelengths_nm`` as above.

        Returns:
            The parameter object whose ``draw(key, times_s)`` yields histories of
            the wavefront, and whose ``response`` makes the star that they move.

        Raises:
            ValueError: A requested wavelength list relabels the propagated nodes, or
                the drift is given in no way or in two.
        """
        ways = (drift,), (per_mode_rms, knee_hz), (decorr_hours, total_rms)
        given = [[x is not None for x in way] for way in ways]
        if sum(map(any, given)) != 1 or sum(map(all, given)) != 1:
            raise ValueError(
                "say how the modes drift in one way: a drift, per_mode_rms with "
                "knee_hz, or decorr_hours with total_rms"
            )
        response = self.response
        nodes = response.wavelengths_nm if response.wavelength_law is None else None
        requested = kwargs.pop("wavelengths_nm", nodes)
        if requested is not nodes and not np.array_equal(requested, nodes):
            raise ValueError("wavelengths_nm must match the linearization's nodes")
        response = response.rescaled(
            grid=kwargs.pop("grid", None),
            input_energy=kwargs.pop("input_energy", None),
            tolerance=jnp.asarray(tolerance, dtype=response.G.real.dtype),
        )
        if decorr_hours is not None:
            per_mode_rms = total_rms / len(response.names) ** 0.5
            knee_hz = 1 / (2 * np.pi * 3600 * decorr_hours)
        if drift is None:
            drift = Process.from_knee(response.names, per_mode_rms, knee_hz, **kwargs)
        elif kwargs:
            raise TypeError(f"the drift is given, and {sorted(kwargs)} would change it")
        return SpeckleProcess(response, drift)


def _replace_data(field, data):
    return Field(data=data, grid=field.grid, plane=field.plane, spectrum=field.spectrum)


def intensity_columns(
    path: OpticalPath,
    field: Field,
    modes: ModeBasis | Callable[[Array, Array, Array], Array],
    *,
    stage: str,
    weights: ArrayLike,
) -> Array:
    """Return one batch of derivatives of the wavelength-summed intensity.

    Call once per generated batch. Each wavelength contributes
    ``weight * 2 * real(conj(E) * dE)`` on the path's output grid. The sum
    holds one node's tangents at a time. Apply a linear detector to the sum.

    Args:
        path: Optical path with a common output sampling. Chromatic stages
            must bind at a traced wavelength. For a fixed sky grid end with
            AffineFraunhofer or a Fraunhofer with a reference wavelength.
            A native lambda/D grid sums at equal lambda/D, not equal angles.
        field: Incident field (W, y, x) with a one-band spectrum, including
            the nominal wavefront. Use a one-node spectrum for one wavelength.
        modes: A ModeBasis of B real maps (B, y, x) immediately before
            ``stage``, in nm of OPD or fractional amplitude per unit step.
            Only the maps and kind are used. Alternatively, for an AngularMask,
            a function of x (1, N) and y (N, 1) in arcsec and scalar wavelength
            in nm returning (B, N, N) fractional changes of the final complex
            transmission. An opaque sample stays opaque. Use local coordinates
            in both cases. Path inversions act on the light exactly once.
        stage: Name of the stage where the modes act.
        weights: Real (W,) factors in spectrum order, including any quadrature,
            flux and duration. No additional normalization is applied.

    Returns:
        Real (B, ny, nx) intensity density changes per unit step, in weighted
        field power per output grid unit squared.
    """
    if field.spectrum is None:
        raise ValueError("intensity_columns needs a field with a spectrum")
    weights = jnp.asarray(weights)
    if weights.shape != field.data.shape[:1] or jnp.iscomplexobj(weights):
        raise ValueError("give one real weight per wavelength")
    require_range("weights", weights)
    index = path._stage_index(stage)
    op = path.stages[index].op
    before = OpticalPath(path.stages[:index])
    if isinstance(modes, ModeBasis):
        if not modes.n_modes or jnp.iscomplexobj(modes.B):
            raise ValueError("expected a nonempty batch of real modes")
        # Per-block mode names must not become compilation keys.
        modes = modes.B, modes.kind
        mask = None
        tail = path.stages[index:]
    elif callable(modes) and isinstance(op, AngularMask):
        # A perturbation can vary along rows that are flat in the base mask.
        mask = replace(op, runs=None)
        tail = path.stages[index + 1 :]
    else:
        raise TypeError("give a ModeBasis or an angular function at an AngularMask")
    science = None
    if tail and isinstance(tail[-1].op, AffineFraunhofer):
        # Its at_wavelength stores a static float. evaluate accepts a tracer.
        science, tail = tail[-1].op, tail[:-1]
    weights = like(weights, field.data)
    return _intensity_columns(
        before, mask, OpticalPath(tail), science, field, modes, weights
    )


@eqx.filter_jit
def _intensity_columns(before, mask, after, science, field, modes, weights):
    """Scan over the spectrum with just the real batch as the carry."""
    nodes = like(field.spectrum.nodes_nm[0], field.data)

    def at_node(data, nm):
        incident = Field(data, field.grid, field.plane)
        local, _ = before.at_wavelength(nm).propagate(incident)
        suffix = after.at_wavelength(nm)
        # A fixed angular MFT normally reads its scale from the spectrum.
        # The monochromatic slice needs the same scale explicitly.
        if suffix.stages:
            last = suffix.stages[-1].op
            if (
                isinstance(last, Fraunhofer)
                and last.reference_wavelength_nm is not None
                and last.wavelength_nm is None
            ):
                suffix = eqx.tree_at(
                    lambda p: p.stages[-1].op.wavelength_nm,
                    suffix,
                    nm,
                    is_leaf=lambda x: x is None,
                )
        if mask is None:
            patterns, kind = modes
            if patterns.shape[1:] != local.grid.shape:
                raise ValueError("mode grid must match the input of the named stage")
            base = local.data
            maps = like(patterns, base)
            if kind == "opd":
                maps = maps * phase_slope_per_nm(nm)
        else:
            bound = mask.at_wavelength(nm)
            base = bound.transmission.astype(local.data.dtype)
            axis = mask._axis_arcsec(nm)
            maps = like(modes(axis[None, :], axis[:, None], nm), base)
            if maps.ndim != 3 or not maps.size or maps.shape[1:] != base.shape:
                raise ValueError("angular modes must have shape (batch, N, N)")

        def propagate(samples):
            if mask is None:
                start = _replace_data(local, samples)
            else:
                start = replace(bound, transmission=samples)(local)
            out, _ = suffix.propagate(start)
            if science is not None:
                out = science.evaluate(out, nm)
            return out.data

        nominal, push = jax.linearize(propagate, base)
        delta = jax.vmap(push)(base * maps)
        return 2 * (nominal.conj() * delta).real

    def add(total, node):
        data, nm, weight = node
        return total + weight * at_node(data, nm), None

    batch = jax.eval_shape(at_node, field.data[0], nodes[0])
    zero = jnp.zeros(batch.shape, batch.dtype)
    return jax.lax.scan(add, zero, (field.data, nodes, weights))[0]


def perturbed_map(
    path, field, basis, wavelength_nm, *, wavelengths_nm=None, dispersion=None
):
    """The nonlinear map ``eps -> E_focal`` the linearization approximates.

    OPD modes perturb the phase (``E * exp(i 2 pi (B . eps) / lambda)``);
    amplitude modes perturb the field multiplicatively
    (``E * (1 + B . eps)``, fractional amplitude, achromatic). With
    ``wavelengths_nm`` set, both kinds use the exp-form
    ``E * exp(sum_k eps_k D_k(lambda) B_k)`` built from the per-mode
    dispersion factors (``D_k``: the default derived from ``basis.kind``, or
    the supplied ``dispersion`` table). For ``kind="amplitude"`` this differs
    from the mono ``E * (1 + B . eps)`` at finite ``eps`` (the exp-form is
    only exact to first order there); the first derivative at ``eps = 0`` --
    what ``linearize`` actually uses -- is identical.

    Args:
        path: Optical path that propagates the perturbed field to the focal plane.
        field: Unperturbed input field.
        basis: Mode basis; its kind selects the phase or amplitude perturbation.
        wavelength_nm: Design wavelength in nanometers for the phase factor of a
            monochromatic map.
        wavelengths_nm: Channel wavelengths in nanometers, shape (w,), for the chromatic
            exp-form; None for the monochromatic map.
        dispersion: Optional complex (m, w) table of per-mode factors at wavelengths_nm;
            the default derives from basis.kind.

    Returns:
        Function of the coefficient vector eps, shape (m,), that returns the complex
        propagated field data.
    """
    factors = (
        None
        if wavelengths_nm is None
        else _factors(basis, wavelength_nm, wavelengths_nm, dispersion, field.data)
    )
    return _perturbed_run(path, field, basis, wavelength_nm, factors)


def _perturbed_run(path, field, basis, wavelength_nm, factors):
    """The map of :func:`perturbed_map`; ``factors`` is None for a monochromatic map."""

    def run(eps):
        if factors is None:
            mode_map = jnp.tensordot(eps, basis.B, axes=1)
            if basis.kind == "opd":
                data = field.data * opd_phasor(mode_map, wavelength_nm)
            else:
                data = field.data * (1.0 + mode_map)
        else:
            mode_log = jnp.einsum("m,mw,myx->wyx", eps, factors, basis.B)
            data = field.data * jnp.exp(mode_log)
        out, _ = path.propagate(_replace_data(field, data))
        return out.data

    return run


class _Plan(NamedTuple):
    """The validated arguments of one ``linearize`` call.

    Attributes:
        wavelength_nm: Design wavelength, defaulted for a chromatic call.
        wavelengths_nm: Channel wavelengths in the field's real dtype, or None.
        method: The method that runs (``auto`` already resolved).
        chunk_size: Modes per propagation batch, or None for all at once.
        factors: Per-mode complex factors, shape ``(m,)`` mono or ``(m, w)``
            chromatic; None on the stage route.
        stage: Name of the perturbed stage, or None for input-plane injection.
    """

    wavelength_nm: Array
    wavelengths_nm: Array | None
    method: str
    chunk_size: int | None
    factors: Array | None
    stage: str | None

    @property
    def chromatic_factors(self):
        """The factors of a chromatic call, else None."""
        return None if self.wavelengths_nm is None else self.factors


def _check_linearize_args(
    field,
    basis,
    wavelength_nm,
    method,
    chunk_size,
    memory_budget_bytes,
    wavelengths_nm,
    dispersion,
    perturbation_stage,
):
    """Validate the arguments of ``linearize`` and resolve them into a plan."""
    if perturbation_stage is not None:
        if basis is not None:
            raise ValueError(
                "pass either basis (input-plane injection) or "
                "perturbation_stage (a stage's own modes), not both"
            )
        if method in ("auto", "analytic"):
            method = "jvp"
    elif basis is None:
        raise ValueError("basis is required without perturbation_stage")

    if dispersion is not None and wavelengths_nm is None:
        raise ValueError("dispersion requires wavelengths_nm")
    if wavelengths_nm is not None:
        if field.spectrum is None:
            raise ValueError(
                "wavelengths_nm requires a chromatic field (with a spectrum)"
            )
        field_wavelengths = field.spectrum.nodes_nm[0]
        if field_wavelengths.shape != np.shape(wavelengths_nm) or (
            is_concrete(wavelengths_nm, field_wavelengths)
            and not np.all(
                same(np.asarray(field_wavelengths), np.asarray(wavelengths_nm))
            )
        ):
            raise ValueError("wavelengths_nm must match field.spectrum.nodes_nm[0]")
        wavelengths_nm = jnp.asarray(wavelengths_nm, dtype=field.data.real.dtype)
        if wavelength_nm is None:
            wavelength_nm = wavelengths_nm[0]
    else:
        if field.spectrum is not None:
            raise ValueError(
                "linearize is monochromatic without wavelengths_nm: pass "
                "wavelengths_nm for a chromatic field or slice per band"
            )
        if wavelength_nm is None:
            raise ValueError(
                "wavelength_nm is required for a monochromatic linearization"
            )

    wavelength_nm = jnp.asarray(wavelength_nm, dtype=field.data.real.dtype)
    if method not in ("auto", "analytic", "jvp", "jacfwd"):
        raise ValueError(f"method must be auto/analytic/jvp/jacfwd, got {method!r}")
    if method == "auto":
        method = "analytic"
        estimate = basis.n_modes * field.data.size * 16
        if chunk_size is None and estimate > memory_budget_bytes:
            per_mode = field.data.size * 16
            chunk_size = max(1, int(memory_budget_bytes // per_mode))
    if perturbation_stage is not None and method == "jvp" and chunk_size is None:
        chunk_size = 1
    factors = (
        None
        if perturbation_stage is not None
        else _factors(basis, wavelength_nm, wavelengths_nm, dispersion, field.data)
    )
    return _Plan(
        wavelength_nm=wavelength_nm,
        wavelengths_nm=wavelengths_nm,
        method=method,
        chunk_size=chunk_size,
        factors=factors,
        stage=perturbation_stage,
    )


def _analytic(path, field, basis, plan):
    """Columns as the propagated modes: ``(G, kind)`` with the mode axis leading."""
    size = plan.chunk_size
    if size is not None and size < 1:
        raise ValueError("chunk_size must be positive")
    inputs = (basis.B, plan.factors)
    if size is not None and size >= basis.n_modes:
        size = None
    return _columns(path, field, inputs, size), basis.kind


def _column(path, field, pair):
    """The factor is scalar for one wavelength and a vector for a spectrum."""
    mode, factor = pair
    data = factor[..., None, None] * mode * field.data
    return path.propagate(_replace_data(field, data))[0].data


@eqx.filter_jit(inline=jax.Inline.JAX_EARLY)
def _columns(path, field, inputs, size):
    """All modes at once, or a loop over batches of ``size``, as one program."""
    if size is None:
        return jax.vmap(_column, in_axes=(None, None, 0))(path, field, inputs)
    return jax.lax.map(lambda pair: _column(path, field, pair), inputs, batch_size=size)


@eqx.filter_jit
def _jvp(path, field, basis, plan):
    """Columns as forward-mode tangents along each unit mode: ``(G, kind)``.

    One mode at a time through ``lax.map``, so the live set is one mode. Jitted, so a
    second call with the same shapes and static settings compiles nothing.
    """
    run = _perturbed_run(path, field, basis, plan.wavelength_nm, plan.chromatic_factors)
    real = field.data.real.dtype
    zero = jnp.zeros(basis.n_modes, dtype=real)

    def tangent(index):
        unit = jax.nn.one_hot(index, basis.n_modes, dtype=real)
        return jax.jvp(run, (zero,), (unit,))[1]

    g = jax.lax.map(tangent, jnp.arange(basis.n_modes))
    return g, basis.kind


def _jacfwd(path, field, basis, plan):
    """Columns as the forward-mode Jacobian of the perturbed map: ``(G, kind)``."""
    run = _perturbed_run(path, field, basis, plan.wavelength_nm, plan.chromatic_factors)
    zero = jnp.zeros(basis.n_modes, dtype=field.data.real.dtype)
    return jnp.moveaxis(jax.jacfwd(run)(zero), -1, 0), basis.kind


def _stage(response, plan):
    """The stage route: ``(nominal field, G, kind)`` from the stage's own command."""
    e_nom_field = response._propagate(response.element.command)
    g = response.materialize(plan.chunk_size)
    return e_nom_field, g, response.element.command_kind


def _assemble(plan, field, e_nom_field, g, kind, names, basis=None):
    """Normalize the column layout and record the provenance of the product."""
    grid = e_nom_field.grid
    waves = plan.wavelengths_nm
    law = None
    if waves is None:
        waves = jnp.atleast_1d(plan.wavelength_nm)
        g = g[None]
        # An off-reference propagation can only certify its own node.
        if grid.frame is None or (
            is_concrete(waves)
            and np.asarray(waves)[0]
            == np.asarray(grid.frame.reference_wavelength_nm, dtype=waves.dtype)
        ):
            law = kind
    else:
        g = jnp.moveaxis(g, 1, 0)
    response = FocalResponse(
        e_nom=e_nom_field.data.reshape((-1, *grid.shape)),
        G=g,
        grid=grid,
        input_energy=jnp.atleast_1d(_stored_energy(field)),
        wavelengths_nm=waves,
        wavelength_law=law,
        names=names,
    )
    return Linearization(
        response=response,
        method=plan.method,
        dispersion=plan.chromatic_factors,
        perturbation_stage=plan.stage,
        built_at=() if basis is None else build_stamps(basis=(basis.kind, basis.B)),
    )


_METHODS = {"analytic": _analytic, "jvp": _jvp, "jacfwd": _jacfwd}


def linearize(
    path,
    field,
    basis=None,
    *,
    wavelength_nm=None,
    method="auto",
    chunk_size=None,
    memory_budget_bytes=4 * 2**30,
    wavelengths_nm=None,
    dispersion=None,
    perturbation_stage=None,
    remainder="bound",
):
    """Build the (E_nom, G) linearization of a path around ``field``.

    ``wavelengths_nm`` must be passed explicitly rather than inferred from
    ``field.spectrum``: it is a deliberate opt-in, so a caller cannot
    silently get a 4-D chromatic ``G`` back from what looks like a
    monochromatic call.

    Two ways to place the perturbed modes: ``basis`` injects them at the
    INPUT plane ``field`` is given at; ``perturbation_stage`` instead
    differentiates with respect to a named stage's current command
    (an additive delta around its current values, propagated through the
    remainder of the path). The stage route is correct for modes living at
    any plane and automatically differentiates the stage's actual command.

    Args:
        path: The ``OpticalPath`` (or any object with ``propagate`` and,
            for ``perturbation_stage``, ``stages``); every stage must be
            linear in the field for the analytic method.
        field: The unperturbed input field; the OPD perturbation applies at
            this plane (or, with ``perturbation_stage``, is propagated from
            it). Chromatic (``field.spectrum`` set) requires
            ``wavelengths_nm``; mono requires it to be absent.
        basis: An OPD ``ModeBasis`` in the same length unit as
            ``wavelength_nm`` (or an ``"amplitude"`` basis). Required
            unless ``perturbation_stage`` is given, and mutually exclusive
            with it.
        wavelength_nm: Design wavelength for the phase factor. Required for
            a mono field; optional for a chromatic one, where it defaults to
            ``float(wavelengths_nm[0])`` and is then record-only (the
            per-band factors come from ``wavelengths_nm`` / ``dispersion``).
        method: ``"analytic"`` (default via ``"auto"``), ``"jvp"``, or
            ``"jacfwd"``. Named stages and undeclared field operators use
            automatic differentiation even if an analytic method is requested.
        chunk_size: Modes per propagation batch for the analytic method;
            ``None`` batches all modes (subject to ``memory_budget_bytes``
            under ``"auto"``).
        memory_budget_bytes: When ``method="auto"``, the mode-stack size
            above which the analytic method streams chunks instead of
            batching everything.
        wavelengths_nm: Channel wavelengths, shape ``(w,)``, matching
            ``field.spectrum.nodes_nm[0]``; set this to build a chromatic
            linearization.
        dispersion: Optional complex ``(m, w)`` table of per-mode factors
            evaluated at ``wavelengths_nm``; default derives from
            ``basis.kind`` (``i 2 pi / lambda_w`` for ``"opd"``, ``1`` for
            ``"amplitude"``). Only meaningful with ``wavelengths_nm`` set.
            Not used by the ``perturbation_stage`` route (the stage's own
            per-wavelength physics runs unchanged).
        perturbation_stage: Name of a stage in ``path.stages`` whose command
            to differentiate, instead of injecting
            ``basis`` at the input plane. Mutually exclusive with ``basis``;
            ``method="analytic"`` and ``"auto"`` resolve to ``"jvp"`` here.
        remainder: "bound" builds a propagation-free error record, "bound+probe"
            adds direction measurements, and None omits the record. Traced
            owners omit the default record and require an exact check.

    Returns:
        A ``Linearization``. Its response has the names of the basis, or of that of
        the stage, so a history or a drift finds the modes that a live optic with
        this basis has.

    Raises:
        ValueError: Supply exactly one of ``basis`` and ``perturbation_stage``.
            A monochromatic field requires ``wavelength_nm`` alone. A chromatic
            field requires ``wavelengths_nm`` matching its nodes. Dispersion
            requires ``wavelengths_nm``. Unknown methods and remainder options
            are invalid. ``chunk_size`` must be positive for analytic and
            stage batches. ``"bound+probe"`` requires concrete inputs.
    """
    if remainder not in ("bound", "bound+probe", None):
        raise ValueError("remainder must be 'bound', 'bound+probe' or None")
    if (
        perturbation_stage is None
        and method in ("auto", "analytic")
        and not _field_linear(path)
    ):
        method = "jvp"
    plan = _check_linearize_args(
        field,
        basis,
        wavelength_nm,
        method,
        chunk_size,
        memory_budget_bytes,
        wavelengths_nm,
        dispersion,
        perturbation_stage,
    )
    if plan.stage is not None:
        response = command_response(path, field, plan.stage)
        e_nom_field, g, kind = _stage(response, plan)
        owner = getattr(response.element, "basis", None)
    else:
        e_nom_field, _ = path.propagate(field)
        g, kind = _METHODS[plan.method](path, field, basis, plan)
        owner = basis
    names = getattr(owner, "names", None)
    result = _assemble(plan, field, e_nom_field, g, kind, names, basis=basis)
    # Stamp and certify concrete owners only. A missing record rejects
    # finite-displacement use while leaving the optical map differentiable.
    if remainder is None:
        return result
    command_grid = response.field.grid if plan.stage is not None else None
    if not _concrete_owners(
        path, field, field.grid, basis, plan, result, result.response.grid, command_grid
    ):
        if remainder == "bound+probe":
            raise ValueError("probe measurements require concrete owners")
        return result
    if plan.stage is None:
        record = _input_record(path, field, basis, plan)
    else:
        record = _stage_record(
            path, field, response, plan.wavelength_nm, plan.wavelengths_nm
        )
        if np.isfinite(record.row_gain):
            result = replace(result, command_amplitude=jnp.abs(response.field.data))
    result = replace(result, response=replace(result.response, remainder=record))
    if remainder == "bound+probe":
        record = measure_remainder(result, path, field, basis)
        result = replace(result, response=replace(result.response, remainder=record))
    return result


def linearize_stages(
    path,
    field,
    stage_names,
    *,
    wavelength_nm=None,
    method="jacfwd",
    wavelengths_nm=None,
):
    """Concatenate per-stage plane-aware linearizations along the mode axis.

    Builds one ``perturbation_stage`` :func:`linearize` per name in
    ``stage_names`` and stacks their ``G`` columns, so a caller can budget a
    sensitivity matrix across several stages (e.g. two mirrors' drift bases)
    without re-deriving the column layout by hand.

    Args:
        path: The ``OpticalPath``.
        field: The unperturbed input field.
        stage_names: Names of stages in ``path.stages`` to linearize, in the
            order their columns should appear.
        wavelength_nm: Forwarded to :func:`linearize`.
        method: Forwarded to :func:`linearize`. Accepts ``"jvp"`` or ``"jacfwd"``.
            The ``perturbation_stage`` route has no analytic method, so
            ``"auto"`` and ``"analytic"`` resolve to ``"jvp"``.
        wavelengths_nm: Forwarded to :func:`linearize`; set for a chromatic
            linearization.

    Returns:
        ``(Linearization, {stage_name: slice})``: the concatenated
        linearization (``e_nom`` and the recorded normalization primitives
        are shared across stages by construction, so those are checked
        rather than merged) and each stage's column slice into ``G``'s mode
        axis. Modes that two stages name alike get the name of the stage in front.
        The merged model records all command stage names for exact
        joint evaluations. Perturbations at multiple planes have no
        single-plane remainder bound. The merged product records
        ``dispersion=None`` (no single per-mode table is coherent once
        stages with different mode counts / kinds are concatenated). Stages
        of different kinds merge only on wavelength nodes, where the merged
        ``kind`` is ``None``; a monochromatic merge requires one kind. The
        merged model has no remainder record when any stage has none, for
        example with traced owners.
    """
    stage_names = tuple(stage_names)
    if not stage_names or len(set(stage_names)) != len(stage_names):
        raise ValueError("stage_names must contain distinct command stages")
    parts = [
        linearize(
            path,
            field,
            wavelength_nm=wavelength_nm,
            method=method,
            wavelengths_nm=wavelengths_nm,
            perturbation_stage=name,
        )
        for name in stage_names
    ]
    first = parts[0]
    base = first.response
    for part in parts[1:]:
        other = part.response
        if part.method != first.method:
            raise ValueError("linearize_stages: stage parts disagree on method")
        if other.wavelength_law != base.wavelength_law:
            raise ValueError("linearize_stages: stage parts disagree on kind")
        if other.grid != base.grid:
            raise ValueError("linearize_stages: stage parts disagree on grid")
        for name in ("input_energy", "e_nom", "wavelengths_nm"):
            left, right = getattr(base, name), getattr(other, name)
            if is_concrete(left, right) and not np.array_equal(left, right):
                raise ValueError(f"linearize_stages: stage parts disagree on {name}")

    g = jnp.concatenate([part.response.G for part in parts], axis=1)
    slices, start, names = {}, 0, []
    for name, part in zip(stage_names, parts, strict=True):
        m = part.n_modes
        slices[name] = slice(start, start + m)
        start += m
        names += [(name, mode) for mode in part.response.names]
    modes = [mode for _, mode in names]
    if len(set(modes)) < len(modes):
        modes = [f"{stage} {mode}" for stage, mode in names]

    if len(parts) == 1:
        return first, slices
    record = None
    if all(part.response.remainder is not None for part in parts):
        record = replace(
            base.remainder,
            bounded=False,
            exact=False,
            pure_phase=False,
            path_gain=jnp.full_like(base.remainder.path_gain, jnp.inf),
            row_gain=jnp.full_like(base.remainder.row_gain, jnp.inf),
            scale=jnp.concatenate([part.response.remainder.scale for part in parts]),
            center=_center(path, field, stage_names),
        )
    merged = Linearization(
        response=replace(base, G=g, names=modes, remainder=record),
        method=first.method,
        perturbation_stage=",".join(stage_names),
        command_stages=stage_names,
    )
    return merged, slices


def check_linearization(linearization, path, field, basis):
    """Refuse a path, field or basis the linearization was not built from.

    Checks run in order of cost: static facts and shapes, then stamps, then
    values. The analytic law and mode count are static and always checked. The rest
    read values, so they run only when every input is concrete: the basis
    digest, the field energy and the nominal propagation.
    The check never warns; a user-facing read passes the labels to
    ``hwoutils.provenance.warn_unverified``.

    Args:
        linearization: The product to check; read first because it owns the
            wavelengths and the dispersion.
        path: Optical path the linearization was built from.
        field: Unperturbed input field it was built around.
        basis: Mode basis it was built with.

    Returns:
        The labels that could not be verified, sorted: ``"basis"`` when the
        product records no basis digest, and ``"basis"``, ``"energy"`` and
        ``"nominal"`` when the inputs are traced.

    Raises:
        ValueError: A fact differs; the message names it.
        hwoutils.provenance.StampMismatchError: The basis digest differs.
    """
    labels, _ = _checked_nominal(linearization, path, field, basis)
    return labels


def _checked_nominal(linearization, path, field, basis):
    """Return owner-check labels and the nominal samples from the same propagation."""
    stage_route = linearization.perturbation_stage is not None
    if (
        stage_route
        and is_concrete(path, basis)
        and linearization.response.remainder is None
    ):
        _check_stage_basis(linearization, path, basis)
    if not stage_route and basis is None:
        raise ValueError("an input-plane linearization requires its basis")
    if (
        not stage_route
        and linearization.response.wavelength_law is not None
        and basis.kind != linearization.response.wavelength_law
    ):
        raise ValueError(
            f"basis kind {basis.kind!r} differs from the linearization's "
            f"{linearization.response.wavelength_law!r}"
        )
    if not stage_route and basis.n_modes != linearization.n_modes:
        raise ValueError(
            f"basis has {basis.n_modes} modes but the linearization has "
            f"{linearization.n_modes}"
        )
    if not is_concrete(linearization, path, field, basis):
        return ("basis", "energy", "nominal"), linearization.response.e_nom
    unverified = (
        ()
        if stage_route
        else check_stamps(
            linearization.built_at,
            build_stamps(basis=(basis.kind, basis.B)),
            what="linearization",
            labels=["basis"],
        )
    )
    energy = np.atleast_1d(np.asarray(_stored_energy(field), dtype=np.float64))
    built_energy = np.asarray(linearization.response.input_energy, dtype=np.float64)
    if energy.shape != built_energy.shape or not np.all(same(energy, built_energy)):
        raise ValueError(
            f"field energy {energy.tolist()} differs from the linearization's "
            f"input_energy {built_energy.tolist()}"
        )
    nominal, _ = path.propagate(field)
    if nominal.grid != linearization.response.grid:
        raise ValueError("the path's output grid differs from the linearization's grid")
    if (
        nominal.data.reshape((-1, *nominal.grid.shape)).shape
        != linearization.response.e_nom.shape
    ):
        raise ValueError(
            f"the path's nominal field has shape {nominal.data.shape} but the "
            f"linearization's e_nom has shape {linearization.response.e_nom.shape}"
        )
    scale = float(jnp.max(jnp.abs(linearization.response.e_nom)))
    bound = 2 * max(nominal.data.shape[-2:]) * machine_eps(nominal.data) * scale
    gap = float(jnp.max(jnp.abs(nominal.data - linearization.response.e_nom)))
    if gap > bound:
        raise ValueError(
            "the path and field give a nominal focal field that differs from "
            f"the linearization's e_nom by {gap:.3g} (bound {bound:.3g})"
        )
    unverified = (*unverified, *_check_center(linearization, path, field, basis))
    return tuple(unverified), nominal.data


def _exact_map(linearization, path, field, basis):
    if linearization.perturbation_stage is None:
        return perturbed_map(
            path,
            field,
            basis,
            linearization.response.wavelengths_nm[0],
            wavelengths_nm=None
            if field.spectrum is None
            else linearization.response.wavelengths_nm,
            dispersion=linearization.dispersion,
        )
    names = _command_names(linearization, path)
    commands = {name: path.stage(name).command for name in names}
    if sum(c.size for c in commands.values()) != linearization.n_modes:
        raise ValueError("stage command sizes differ from the linearization")

    def run(eps):
        updated = {}
        start = 0
        for name, command in commands.items():
            updated[name] = command + eps[start : start + command.size].reshape(
                command.shape
            )
            start += command.size
        return path.with_commands(updated).propagate(field)[0].data

    return run


def _reference_norm(linearization, field):
    """Input energy norm in units of a sample on the output grid."""
    return safe_norm(field.data, axis=None) * jnp.sqrt(
        field.grid.pixel_area / linearization.response.grid.pixel_area
    )


def linearity_residual(linearization, path, field, basis, eps, *, weight=None):
    """Measure a weighted field error relative to the fixed incident energy norm.

    The output norm includes focal pixel area. The stored nominal field,
    checked against the owners on the host, supplies the expansion intercept.

    Args:
        linearization: First-order model at the nominal state.
        path: Optical path used to build the model.
        field: Nominal incident field.
        basis: Input-plane basis, or None for named command stages. A single
            stage also accepts its own basis.
        eps: Physical displacement from the nominal state, shape (m,).
        weight: Optional focal intensity weights between zero and one.

    Returns:
        Scalar array containing the normalized weighted field error.

    Raises:
        ValueError: An owner differs or the reference has zero energy.
        hwoutils.provenance.StampMismatchError: The input basis digest differs.
    """
    eps = _command(eps, linearization.n_modes)
    at_center = False
    if is_concrete(linearization, path, field, basis):
        with jax.ensure_compile_time_eval():
            labels, nominal = _checked_nominal(linearization, path, field, basis)
            at_center = is_concrete(eps) and bool(jnp.all(eps == 0))
            if at_center and linearization.perturbation_stage is not None:
                # Adding even zero can promote an integer center before its
                # contraction with the modes, changing the represented OPD.
                commands = (
                    path.stage(name).command
                    for name in _command_names(linearization, path)
                )
                at_center = all(
                    jnp.result_type(cmd, eps) == cmd.dtype for cmd in commands
                )
        warn_unverified(labels, what="linearization", stacklevel=3)
    if at_center:
        exact = nominal
    else:
        exact = _exact_map(linearization, path, field, basis)(eps)
    response = linearization.response
    difference = exact - (response.e_nom + response.increment(eps))
    if weight is not None:
        require_range("weight", weight, 0, 1)
        difference = (
            jnp.sqrt(jnp.broadcast_to(jnp.asarray(weight), difference.shape))
            * difference
        )
    norm = _reference_norm(linearization, field)
    require_range("reference norm", norm, 0, open_low=True)
    return safe_norm(difference, axis=None) / norm


def remainder_bound(linearization, path, field, basis, eps):
    """Bound the normalized field remainder of a physical proposal without propagation.

    Args:
        linearization: Model carrying the expansion's operator norm bounds.
        path: Optical path used to build the model.
        field: Incident field at the expansion state.
        basis: Original input-plane basis, or None for a commanded stage.
        eps: Real mode coefficients in physical units, shape (m,).

    Returns:
        Upper bound in units of the fixed incident energy norm, zero for an
        exact response and infinity for an unverified response. Compiled
        proposals can close over concrete owners. Dynamic owners return infinity.
    """
    record = linearization.response.remainder
    eps = _command(eps, linearization.n_modes)
    if record is None or (not record.bounded and not record.exact):
        return jnp.asarray(jnp.inf, field.data.real.dtype)
    if not is_concrete(linearization, path, field, basis):
        return jnp.asarray(jnp.inf, field.data.real.dtype)
    with jax.ensure_compile_time_eval():
        labels = _check_center(linearization, path, field, basis)
    warn_unverified(labels, what="linearization", stacklevel=3)
    if labels:
        return jnp.asarray(jnp.inf, field.data.real.dtype)
    if record.exact:
        return record.bound(eps)
    modes, factors = _command_basis(linearization, path, field, basis)
    # Form z first so the chromatic case never materializes (m,w,y,x).
    common = jnp.result_type(eps, factors, modes)
    z = jnp.einsum(
        "m,m...,myx->...yx",
        eps.astype(common),
        jnp.asarray(factors).astype(common),
        jnp.asarray(modes).astype(common),
    )
    amplitude = field.data
    if linearization.command_amplitude is not None:
        amplitude = linearization.command_amplitude
        # An extinguished command plane produces zero remainder at every output.
        dark = jnp.all(amplitude == 0)
        amplitude = jnp.where(dark, 1, amplitude)
        z = jnp.where(dark, 0, z)
    bound = LinearRemainder.pointwise_bound(
        record.path_gain,
        amplitude,
        z[None],
        jnp.ones(1, z.real.dtype),
        pure_phase=record.pure_phase,
    )
    return jnp.where(jnp.all(jnp.isfinite(eps)), bound, jnp.inf)


def measure_remainder(
    linearization,
    path,
    field,
    basis,
    *,
    scale=None,
    n_probes=8,
    seed=0,
    weight=None,
    radii=None,
    tolerance=1e-3,
):
    """Measure directional errors and a one-sided 95 percent exceedance limit.

    Isotropic normal directions are normalized in scaled coordinates. The
    selection seed chooses the largest passing radius. Independent directions
    from seed + 1 supply the binomial count for the Clopper-Pearson limit.

    Args:
        linearization: Model to measure. A model without an existing certificate
            retains unverified status after measurement.
        path: Optical path used to build the model.
        field: Nominal incident field.
        basis: Original basis, or None for named command stages.
        scale: Positive physical unit per coefficient, defaulting to the record.
        n_probes: Number of independent directions in each sample.
        seed: Integer seed of the selection sample.
        weight: Optional focal intensity weights between zero and one.
        radii: Positive radii in scaled coordinates. Defaults to radii giving
            maximum pointwise perturbations of 0.05, 0.1 and 0.2 for unit gain.
        tolerance: Relative field error used to select a radius.

    Returns:
        Analytic record in the requested coordinates with physical probe norms,
        normalized errors, the selected scaled radius and its exceedance limit.

    Raises:
        ValueError: An argument is invalid, the weight
            or reference is empty, or a measured residual is below roundoff.
    """
    labels = check_linearization(linearization, path, field, basis)
    record = linearization.response.remainder
    if record is None:
        record = _unverified_record(linearization, path, field, basis)
    warn_unverified(labels, what="linearization", stacklevel=3)
    if scale is not None:
        scale = jnp.asarray(scale, dtype=record.scale.dtype)
        if scale.shape != record.scale.shape:
            raise ValueError("scale must contain one positive unit per mode")
        require_range("scale", scale, 0, open_low=True)
        row = record.row_gain
        if np.isfinite(row):
            modes, factors = _command_basis(linearization, path, field, basis)
            light = linearization.command_amplitude
            if linearization.perturbation_stage is None:
                light = field.data
            row = peak_row_norm(modes, factors, scale, light)
        record = replace(record, scale=scale, row_gain=row)
    if radii is None:
        gain = float(record.row_gain)
        radii = jnp.array([0.05, 0.1, 0.2]) / (gain if 0 < gain < np.inf else 1)
    radii = jnp.asarray(radii, dtype=record.scale.dtype)
    if radii.ndim != 1 or not radii.size:
        raise ValueError("radii must be a nonempty vector")
    require_range("tolerance", tolerance, 0)
    if weight is not None:
        weight = jnp.broadcast_to(
            jnp.asarray(weight), linearization.response.e_nom.shape
        )
    return record.probe(
        _exact_map(linearization, path, field, basis),
        lambda eps: (
            linearization.response.e_nom + linearization.response.increment(eps)
        ),
        field_norm=_reference_norm(linearization, field),
        radii=radii,
        n_probes=n_probes,
        seed=seed,
        weight=weight,
        tolerance=tolerance,
    )
