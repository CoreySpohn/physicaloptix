"""linearize(): one entry point for the (E_nom, G) linearization.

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
``(w, y, x)`` and ``G`` ``(w, m, y, x)``, one column set per wavelength. The
hardcoded OPD phase law is replaced by a per-mode, per-wavelength complex
factor table (``dispersion``, shape ``(m, w)``): the default derives from
``basis.kind`` (``i 2 pi / lambda_w`` for ``"opd"``, ``1`` for
``"amplitude"``), or an explicit table (e.g.
:meth:`physicaloptix.elements.DispersiveScreen.kernel_at`) stands in for a
non-OPD chromatic response. The perturbation is applied at the INPUT plane
``field`` is given at (the same scope the mono method has always had); a
mode's effect elsewhere in the path is only captured through
``dispersion`` when that stage's own response is linear and diagonal in the
mode's spatial map -- see :class:`physicaloptix.elements.DispersiveScreen`
for the case this makes exact. The per-mode dispersion factors are otherwise
independent across wavelength bands (no cross-band coupling is modeled).
"""

from dataclasses import replace
from functools import update_wrapper
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import is_concrete, require_range
from hwoutils.numerics import eps as machine_eps
from hwoutils.numerics import same
from hwoutils.provenance import (
    Stamps,
    build_stamps,
    check_stamps,
    warn_unverified,
)
from jaxtyping import Array
from optixstuff import (
    NO_LINEAR_BOUND,
    NONFINITE,
    OUT_OF_LINEAR_RANGE,
    FocalResponse,
    LinearRemainder,
    l2_norm,
)
from optixstuff.grids import PixelGrid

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
    _phase_factor,
    _row_gain,
    _stage_record,
    _stored_energy,
    _unverified_record,
)
from physicaloptix.command import command_response
from physicaloptix.core import Field
from physicaloptix.speckle import SpeckleProcess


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


class LinearizationRangeError(ValueError):
    """A concrete command exceeds the allowed relative field error."""


class Linearization(eqx.Module):
    """The (E_nom, G) product of ``linearize``.

    Monochromatic (no ``wavelengths_nm``): ``e_nom`` is ``(y, x)`` and ``G``
    is ``(m, y, x)``, per unit mode coefficient (an OPD basis in the same
    length unit as ``wavelength_nm``). Chromatic (``wavelengths_nm`` set):
    ``e_nom`` is ``(w, y, x)`` and ``G`` is ``(w, m, y, x)`` -- one column
    stack per wavelength band. A mono product needs a known basis kind to
    supply the focal response's wavelength law. A chromatic product supplies
    a tabulated response with no additional scaling.

    Attributes:
        e_nom: Complex nominal focal field, shape ``(y, x)`` mono or
            ``(w, y, x)`` chromatic, in density-amplitude units.
        G: Complex sensitivity ``d(E_focal)/d(mode)``, shape ``(m, y, x)``
            mono or ``(w, m, y, x)`` chromatic.
        wavelength_nm: The recorded design wavelength; per-band phase
            factors come from ``wavelengths_nm`` when chromatic. A traced
            design wavelength is recorded as NaN.
        method: The method that actually ran (``auto`` resolves before this
            is recorded).
        kind: The basis kind the columns were built from (``"opd"`` or
            ``"amplitude"``).
        grid: The actual output grid, including its Frame, on which
            ``e_nom`` and ``G`` are sampled. A
            speckle field built from this product carries its true plate scale.
        input_energy: Total incident power used with the output pixel area
            to convert intensity density to flux fraction. A scalar for a
            mono field or a tuple of powers for a chromatic field. Traced
            input samples or pixel areas give NaN in this static metadata.
        wavelengths_nm: Channel wavelengths, shape ``(w,)``, for a chromatic
            linearization; ``None`` for a mono one.
        dispersion: The resolved per-mode, per-wavelength complex factor
            table, shape ``(m, w)``, for a chromatic linearization (whether
            supplied explicitly or derived from ``basis.kind``); ``None``
            for a mono one.
        perturbation_stage: The name of the stage whose optical command
            was differentiated (the plane-aware route), or ``None`` for the
            input-plane injection route.
        built_at: Build facts of the input-plane route, made with
            ``hwoutils.provenance.build_stamps``: one fact, ``basis``, the
            digest of the mode stack ``basis.B``. ``linearity_residual`` checks
            it against the basis it is given. The path and the field are not
            stored; they are checked through ``e_nom``, ``grid`` and
            ``input_energy``. Empty on the stage route and on a product made
            before the field existed, whose basis is then unverified.
        remainder: Relative field-error bound and optional probe measurements.
        command_amplitude: Incident field modulus at a named command plane,
            reused for per-proposal bounds without propagating the prefix.
        command_stages: Ordered stage names for a joint command displacement.
    """

    e_nom: Array
    G: Array
    wavelength_nm: float = eqx.field(static=True)
    method: str = eqx.field(static=True)
    kind: str | None = eqx.field(static=True)
    grid: PixelGrid
    input_energy: float | tuple[float, ...] = eqx.field(static=True)
    wavelengths_nm: Array | None = None
    dispersion: Array | None = None
    perturbation_stage: str | None = eqx.field(static=True, default=None)
    built_at: Stamps = eqx.field(static=True, default=())

    remainder: LinearRemainder | None = None
    command_amplitude: Array | None = None
    command_stages: tuple[str, ...] = eqx.field(static=True, default=())

    def _increment(self, eps):
        return jnp.einsum("m,...myx->...yx", eps, self.G)

    def _prediction(self, eps):
        return self.e_nom + self._increment(eps)

    @_JittableMethod
    def field(self, eps, *, tolerance, unverified="reject"):
        """Evaluate one proposal and its linear-range status.

        Args:
            eps: Physical displacement from the expansion center, shape (m,).
                Certification requires a real floating-point dtype.
            tolerance: Maximum relative field error in the energy norm.
            unverified: Static policy. "reject" checks the bound. "allow"
                delegates the check to a caller evaluating the exact forward model.

        Returns:
            Finite complex field and an int32 status word. A nonzero word
            rejects the proposal. Under "reject", a missing record or one
            that is neither exact nor bounded sets NO_LINEAR_BOUND; a bound
            above the tolerance, a non-floating or complex command, or a
            wavelength outside the record sets OUT_OF_LINEAR_RANGE. A
            nonfinite command, sensitivity or prediction, or a NaN tolerance
            under "reject", sets NONFINITE instead of either bit.

        Raises:
            ValueError: The static unverified policy is unknown.
        """
        if unverified not in ("reject", "allow"):
            raise ValueError("unverified must be 'reject' or 'allow'")
        eps = jnp.asarray(eps)
        finite_eps = jnp.all(jnp.isfinite(eps))
        finite_g = jnp.isfinite(self.G)
        # Reverse mode must never multiply a masked cotangent by NaN.
        safe_eps = jnp.where(finite_eps, eps, 0)
        safe_g = jnp.where(finite_g, self.G, 0)
        value = self.e_nom + jnp.einsum("m,...myx->...yx", safe_eps, safe_g)
        unbounded = self.remainder is None or not (
            self.remainder.exact or self.remainder.bounded
        )
        # Without a bound only NO_LINEAR_BOUND is set: the range bit means a
        # bound exists and this command or wavelength exceeds it.
        range_bits = unverified == "allow" or not unbounded
        if unverified == "allow":
            status = jnp.int32(0)
        elif unbounded:
            status = jnp.int32(NO_LINEAR_BOUND)
        elif not jnp.issubdtype(eps.dtype, jnp.floating):
            status = jnp.int32(OUT_OF_LINEAR_RANGE)
        else:
            bound = self.remainder.bound(safe_eps)
            accepted = jnp.isfinite(bound) & (
                self.remainder.exact | (bound <= tolerance)
            )
            status = jnp.where(accepted, jnp.int32(0), jnp.int32(OUT_OF_LINEAR_RANGE))
        real_command = jnp.all(jnp.imag(eps) == 0)
        if self.remainder is not None and range_bits:
            low, high = self.remainder.wavelength_domain_nm
            waves = (
                self.wavelength_nm
                if self.wavelengths_nm is None
                else self.wavelengths_nm
            )
            inside = jnp.all((low <= waves) & (waves <= high))
            status |= jnp.where(inside, 0, OUT_OF_LINEAR_RANGE).astype(jnp.int32)
        finite = finite_eps & jnp.all(finite_g, axis=-3) & jnp.isfinite(value)
        if range_bits:
            status |= jnp.where(real_command, 0, OUT_OF_LINEAR_RANGE).astype(jnp.int32)
        usable = jnp.all(finite)
        if unverified == "reject":
            usable &= ~jnp.isnan(tolerance)
        status = jnp.where(usable, status, jnp.int32(NONFINITE))
        return jnp.where(finite, value, 0), status

    def checked_field(self, eps, *, tolerance):
        """Evaluate a concrete displacement subject to the field-error tolerance.

        Args:
            eps: Physical command vector from the expansion center.
            tolerance: Allowed relative field error.

        Returns:
            Complex linear field at the displacement.

        Raises:
            LinearizationRangeError: The displacement has no accepted bound.
        """
        value, status = self.field(eps, tolerance=tolerance)
        if int(status):
            record = self.remainder
            norm = jnp.linalg.norm(eps) if record is None else record.norm(eps)
            bound = np.inf if record is None else record.bound(eps)
            raise LinearizationRangeError(
                f"linearization out of range: norm={float(norm):g}, "
                f"bound={float(bound):g}, tolerance={float(tolerance):g}"
            )
        return value

    @property
    def n_modes(self):
        """Number of sensitivity columns (correct in both mono and chromatic layout)."""
        return self.G.shape[-3]

    def to_speckle_process(
        self,
        *,
        per_mode_rms=None,
        knee_hz=None,
        decorr_hours=None,
        total_rms=None,
        tolerance=0.0,
        **kwargs,
    ):
        """Package (E_nom, G) as a ``SpeckleProcess``.

        Either give the process parameters directly (``per_mode_rms`` +
        ``knee_hz``) or the decorrelation parameterization
        (``decorr_hours`` + ``total_rms``). The process inherits the recorded
        photometric primitives (``input_energy``, ``grid``) and,
        for a chromatic linearization, the recorded ``wavelengths_nm``, so
        realized maps are per-pixel flux fractions (per channel, chromatic)
        with no further input; pass ``input_energy=...`` explicitly to
        re-reference (e.g. when a coronagraph mask was baked into the input
        field instead of living in the path). A change to pixel area or
        incident energy rescales the relative field-error bound and clears
        probe measurements made with the previous normalization.

        Args:
            per_mode_rms: Per-mode rms drift (with ``knee_hz``).
            knee_hz: Temporal PSD knee frequency (with ``per_mode_rms``).
            decorr_hours: Decorrelation time (with ``total_rms``).
            total_rms: Total WFE budget, split evenly over modes.
            tolerance: Maximum normalized field remainder for each realized
                displacement. The default requires a zero bound.
            **kwargs: Forwarded to ``SpeckleProcess``. ``epoch``, the day zero
                of the drawn fields' clock, is required and has no default.
                ``epoch_d`` is optional and defaults to 0.0 days.

        Returns:
            The parameter object whose ``draw(key)`` yields
            ``AnalyticSpeckleField`` realizations.

        Raises:
            ValueError: A monochromatic product lacks a known basis kind, or the
                requested wavelength nodes relabel a recorded sensitivity table.
        """
        grid = kwargs.pop("grid", self.grid)
        change_reference = (
            "input_energy" in kwargs or grid.pixel_area != self.grid.pixel_area
        )
        reference_wavelength_nm = kwargs.pop(
            "reference_wavelength_nm",
            self.wavelength_nm
            if self.wavelengths_nm is None
            else grid.frame.reference_wavelength_nm,
        )
        law = None
        if self.wavelengths_nm is None:
            if self.kind not in ("opd", "amplitude"):
                raise ValueError(
                    f"unknown monochromatic basis kind {self.kind!r}; linearize "
                    "with wavelengths_nm to obtain a tabulated response"
                )
            law = self.kind
        response = FocalResponse(
            self.e_nom,
            self.G,
            grid,
            jnp.asarray(
                kwargs.pop("input_energy", self.input_energy), dtype=self.G.real.dtype
            ),
            reference_wavelength_nm,
            wavelength_law=law,
            remainder=self.remainder,
            wavelength_nodes_nm=self.wavelengths_nm,
            tolerance=jnp.asarray(
                tolerance, dtype=jnp.result_type(self.G.real, tolerance)
            ),
        )
        if change_reference and self.remainder is not None:
            # A density amplitude becomes a normalized pixel amplitude through
            # sqrt(area / energy). The largest band factor bounds the stack.
            # Form the ratios on the host before rounding the final gain to
            # the record's precision.
            old_energy = np.asarray(self.input_energy, dtype=np.float64)
            new_energy = np.asarray(response.input_energy, dtype=np.float64)
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                area_ratio = np.sqrt(grid.pixel_area) / np.sqrt(self.grid.pixel_area)
                amplitude_ratio = area_ratio * (
                    np.sqrt(old_energy) / np.sqrt(new_energy)
                )
            if np.any(amplitude_ratio != 1):
                record = self.remainder
                valid_ratio = np.all(
                    (amplitude_ratio > 0) & np.isfinite(amplitude_ratio)
                )
                dtype = record.path_gain.dtype
                gain = (
                    float(record.path_gain) * float(np.max(amplitude_ratio))
                    if valid_ratio
                    else np.inf
                )
                if valid_ratio and float(record.path_gain) > 0:
                    gain = max(gain, np.finfo(dtype).tiny)
                if gain > np.finfo(dtype).max:
                    gain = np.inf
                rounded = np.asarray(gain, dtype=dtype)
                if float(rounded) < gain:
                    rounded = np.nextafter(rounded, np.asarray(np.inf, dtype=dtype))
                updated = replace(
                    record,
                    bounded=record.bounded and np.isfinite(gain).item(),
                    path_gain=jnp.asarray(rounded),
                    probe_radii=record.probe_radii[:0, :0],
                    probe_errors=record.probe_errors[:0, :0],
                    suggested_radius=jnp.zeros_like(record.suggested_radius),
                    exceedance_upper=jnp.ones_like(record.exceedance_upper),
                    probe_status=jnp.zeros_like(record.probe_status),
                    **(
                        {"linear_path": False}
                        if not valid_ratio and hasattr(record, "linear_path")
                        else {}
                    ),
                )
                response = eqx.tree_at(lambda r: r.remainder, response, updated)
        kwargs.setdefault("wavelengths_nm", self.wavelengths_nm)
        if (
            self.remainder is not None
            and self.wavelengths_nm is not None
            and kwargs["wavelengths_nm"] is not self.wavelengths_nm
            and not np.array_equal(kwargs["wavelengths_nm"], self.wavelengths_nm)
        ):
            raise ValueError("wavelengths_nm must match the linearization's nodes")
        if decorr_hours is not None:
            return SpeckleProcess.from_decorrelation(
                response, decorr_hours=decorr_hours, total_rms=total_rms, **kwargs
            )
        return SpeckleProcess(response, per_mode_rms, knee_hz, **kwargs)


def _replace_data(field, data):
    return Field(data=data, grid=field.grid, plane=field.plane, spectrum=field.spectrum)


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
                data = field.data * jnp.exp(_phase_factor(wavelength_nm) * mode_map)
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

    wavelength_nm: float | Array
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
        field_wavelengths = np.asarray(field.spectrum.nodes_nm[0])
        query_wavelengths = np.asarray(wavelengths_nm)
        if field_wavelengths.shape != query_wavelengths.shape or not np.all(
            same(field_wavelengths, query_wavelengths)
        ):
            raise ValueError("wavelengths_nm must match field.spectrum.nodes_nm[0]")
        wavelengths_nm = jnp.asarray(wavelengths_nm, dtype=field.data.real.dtype)
        if wavelength_nm is None:
            wavelength_nm = wavelengths_nm[0]
            if is_concrete(wavelength_nm):
                wavelength_nm = float(wavelength_nm)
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
    # OPD columns carry the phase factor; amplitude columns are the
    # propagated fractional-amplitude modes themselves (achromatic).
    # Chunked in lockstep with B: a closed-over full-size factor table
    # would raise at chunked sizes.
    propagate_stack = jax.vmap(
        lambda data: path.propagate(_replace_data(field, data))[0].data
    )

    if plan.wavelengths_nm is None:

        def columns(mode_chunk, factor_chunk):
            return propagate_stack(
                factor_chunk[:, None, None] * mode_chunk * field.data
            )
    else:

        def columns(mode_chunk, factor_chunk):
            return propagate_stack(
                factor_chunk[:, :, None, None] * mode_chunk[:, None] * field.data[None]
            )

    if plan.chunk_size is None or basis.n_modes == 0:
        g = columns(basis.B, plan.factors)
    else:
        size = plan.chunk_size
        g = jnp.concatenate(
            [
                columns(basis.B[s : s + size], plan.factors[s : s + size])
                for s in range(0, basis.n_modes, size)
            ]
        )
    return g, basis.kind


@eqx.filter_jit
def _jvp(path, field, basis, plan):
    """Columns as forward-mode tangents along each unit mode: ``(G, kind)``.

    One mode at a time through ``lax.map``, so the live set is one mode. Jitted, so a
    second call with the same shapes and static settings compiles nothing.
    """
    run = _perturbed_run(path, field, basis, plan.wavelength_nm, plan.chromatic_factors)
    real = field.data.real.dtype
    zero = jnp.zeros(basis.n_modes, dtype=real)
    g = jax.lax.map(
        lambda tangent: jax.jvp(run, (zero,), (tangent,))[1],
        jnp.eye(basis.n_modes, dtype=real),
    )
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


def _assemble(plan, field, e_nom_field, g, kind, basis=None):
    """Normalize the column layout and record the provenance of the product."""
    # All three methods produce a leading mode axis; under the chromatic map
    # that is (m, w, y, x), normalized here to the documented (w, m, y, x).
    input_energy = _stored_energy(field)
    if plan.wavelengths_nm is not None:
        g = jnp.moveaxis(g, 1, 0)
    # The stage route ignores dispersion (the stage's own per-wavelength physics
    # runs unchanged), so no derived table describes what was applied: the plan
    # holds no factors there and the product records None.
    return Linearization(
        e_nom=e_nom_field.data,
        G=g,
        wavelength_nm=float(plan.wavelength_nm)
        if is_concrete(plan.wavelength_nm)
        else np.nan,
        method=plan.method,
        kind=kind,
        grid=e_nom_field.grid,
        input_energy=input_energy,
        wavelengths_nm=plan.wavelengths_nm,
        dispersion=plan.chromatic_factors,
        perturbation_stage=plan.stage,
        built_at=() if basis is None else build_stamps(basis=basis.B),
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
        A ``Linearization``.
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
    else:
        e_nom_field, _ = path.propagate(field)
        g, kind = _METHODS[plan.method](path, field, basis, plan)
    result = _assemble(plan, field, e_nom_field, g, kind, basis=basis)
    # Stamp and certify concrete owners only. A missing record rejects
    # finite-displacement use while leaving the optical map differentiable.
    if remainder is None:
        return result
    command_grid = response.field.grid if plan.stage is not None else None
    if not _concrete_owners(
        path, field, field.grid, basis, plan, result, result.grid, command_grid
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
        if record.bounded:
            result = replace(result, command_amplitude=jnp.abs(response.field.data))
    result = replace(result, remainder=record)
    if remainder == "bound+probe":
        result = replace(
            result, remainder=measure_remainder(result, path, field, basis)
        )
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
        method: Forwarded to :func:`linearize`; must be ``"jvp"`` or
            ``"jacfwd"`` (the ``perturbation_stage`` route has no analytic
            method yet).
        wavelengths_nm: Forwarded to :func:`linearize`; set for a chromatic
            linearization.

    Returns:
        ``(Linearization, {stage_name: slice})``: the concatenated
        linearization (``e_nom`` and the recorded normalization primitives
        are shared across stages by construction, so those are checked
        rather than merged) and each stage's column slice into ``G``'s mode
        axis. The merged model records all command stage names for exact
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
    # The stored input energy is a NaN placeholder when its source is traced.
    check_energy = is_concrete(field.data, field.grid.pixel_area)
    for part in parts[1:]:
        if part.method != first.method:
            raise ValueError("linearize_stages: stage parts disagree on method")
        # A tabulated product carries each column's own wavelength response,
        # so stages of different kinds merge on wavelength nodes only.
        if part.kind != first.kind and wavelengths_nm is None:
            raise ValueError("linearize_stages: stage parts disagree on kind")
        if part.wavelength_nm != first.wavelength_nm:
            raise ValueError("linearize_stages: stage parts disagree on wavelength_nm")
        if part.grid != first.grid:
            raise ValueError("linearize_stages: stage parts disagree on grid")
        if check_energy and part.input_energy != first.input_energy:
            raise ValueError("linearize_stages: stage parts disagree on input_energy")
        if is_concrete(part.e_nom, first.e_nom) and not np.array_equal(
            np.asarray(part.e_nom), np.asarray(first.e_nom)
        ):
            raise ValueError("linearize_stages: stage parts disagree on e_nom")
        if (
            first.wavelengths_nm is not None
            and is_concrete(part.wavelengths_nm, first.wavelengths_nm)
            and not np.array_equal(
                np.asarray(part.wavelengths_nm), np.asarray(first.wavelengths_nm)
            )
        ):
            raise ValueError("linearize_stages: stage parts disagree on wavelengths_nm")

    axis = 0 if wavelengths_nm is None else 1
    g = jnp.concatenate([part.G for part in parts], axis=axis)
    slices, start = {}, 0
    for name, part in zip(stage_names, parts, strict=True):
        m = part.G.shape[axis]
        slices[name] = slice(start, start + m)
        start += m

    if len(parts) == 1:
        return first, slices
    record = None
    if all(part.remainder is not None for part in parts):
        record = replace(
            first.remainder,
            bounded=False,
            pure_phase=False,
            path_gain=jnp.full_like(first.remainder.path_gain, jnp.inf),
            row_gain=jnp.full_like(first.remainder.row_gain, jnp.inf),
            scale=jnp.concatenate([part.remainder.scale for part in parts]),
            center=_center(path, field, stage_names),
        )
    merged = Linearization(
        e_nom=first.e_nom,
        G=g,
        wavelength_nm=first.wavelength_nm,
        method=first.method,
        kind=first.kind if all(part.kind == first.kind for part in parts) else None,
        grid=first.grid,
        input_energy=first.input_energy,
        wavelengths_nm=first.wavelengths_nm,
        dispersion=None,
        perturbation_stage=",".join(stage_names),
        command_stages=stage_names,
        remainder=record,
    )
    return merged, slices


def check_linearization(linearization, path, field, basis):
    """Refuse a path, field or basis the linearization was not built from.

    Checks run in order of cost: static facts and shapes, then stamps, then
    values. The basis kind and mode count are static and always run. The rest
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
    if stage_route and is_concrete(path, basis) and linearization.remainder is None:
        _check_stage_basis(linearization, path, basis)
    if not stage_route and basis is None:
        raise ValueError("an input-plane linearization requires its basis")
    if not stage_route and basis.kind != linearization.kind:
        raise ValueError(
            f"basis kind {basis.kind!r} differs from the linearization's "
            f"{linearization.kind!r}"
        )
    if not stage_route and basis.n_modes != linearization.n_modes:
        raise ValueError(
            f"basis has {basis.n_modes} modes but the linearization has "
            f"{linearization.n_modes}"
        )
    if not is_concrete(linearization, path, field, basis):
        return ("basis", "energy", "nominal"), linearization.e_nom
    unverified = (
        ()
        if stage_route
        else check_stamps(
            linearization.built_at,
            build_stamps(basis=basis.B),
            what="linearization",
            labels=["basis"],
        )
    )
    energy = np.asarray(_stored_energy(field), dtype=np.float64)
    built_energy = np.asarray(linearization.input_energy, dtype=np.float64)
    if energy.shape != built_energy.shape or not np.all(same(energy, built_energy)):
        raise ValueError(
            f"field energy {energy.tolist()} differs from the linearization's "
            f"input_energy {built_energy.tolist()}"
        )
    nominal, _ = path.propagate(field)
    if nominal.grid != linearization.grid:
        raise ValueError("the path's output grid differs from the linearization's grid")
    if nominal.data.shape != linearization.e_nom.shape:
        raise ValueError(
            f"the path's nominal field has shape {nominal.data.shape} but the "
            f"linearization's e_nom has shape {linearization.e_nom.shape}"
        )
    scale = float(jnp.max(jnp.abs(linearization.e_nom)))
    bound = 2 * max(nominal.data.shape[-2:]) * machine_eps(nominal.data) * scale
    gap = float(jnp.max(jnp.abs(nominal.data - linearization.e_nom)))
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
            linearization.wavelength_nm,
            wavelengths_nm=linearization.wavelengths_nm,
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
    return l2_norm(field.data) * jnp.sqrt(
        field.grid.pixel_area / linearization.grid.pixel_area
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
    eps = jnp.asarray(eps)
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
    difference = exact - linearization._prediction(eps)
    if weight is not None:
        require_range("weight", weight, 0, 1)
        difference = (
            jnp.sqrt(jnp.broadcast_to(jnp.asarray(weight), difference.shape))
            * difference
        )
    norm = _reference_norm(linearization, field)
    require_range("reference norm", norm, 0, open_low=True)
    return l2_norm(difference) / norm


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
    record = linearization.remainder
    eps = jnp.asarray(eps)
    if (
        record is None
        or (not record.bounded and not record.exact)
        or not jnp.issubdtype(eps.dtype, jnp.floating)
    ):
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
    z = jnp.einsum("m,m...,myx->...yx", eps, factors, modes)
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
    record = linearization.remainder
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
            row, _ = _row_gain(modes, factors, scale)
        record = replace(record, scale=scale, row_gain=row)
    if radii is None:
        gain = float(record.row_gain)
        radii = jnp.array([0.05, 0.1, 0.2]) / (gain if 0 < gain < np.inf else 1)
    radii = jnp.asarray(radii, dtype=record.scale.dtype)
    if radii.ndim != 1 or not radii.size:
        raise ValueError("radii must be a nonempty vector")
    require_range("tolerance", tolerance, 0)
    if weight is not None:
        weight = jnp.broadcast_to(jnp.asarray(weight), linearization.e_nom.shape)
    return record.probe(
        _exact_map(linearization, path, field, basis),
        linearization._prediction,
        field_norm=_reference_norm(linearization, field),
        radii=radii,
        n_probes=n_probes,
        seed=seed,
        weight=weight,
        tolerance=tolerance,
    )
