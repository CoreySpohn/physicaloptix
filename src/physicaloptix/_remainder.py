"""Analytic error certificates for single-plane optical commands."""

from decimal import MAX_EMAX, MIN_EMIN, ROUND_CEILING, Context, Decimal, localcontext
from math import frexp, inf, isfinite, nan, prod

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.constants import two_pi
from hwoutils.leaves import as_float_leaf, is_concrete
from hwoutils.provenance import (
    UNKNOWN,
    build_stamps,
    check_stamp_words,
    check_stamps,
    stamp_tree,
    stamp_words,
)
from optixstuff import (
    NO_LINEAR_BOUND,
    NONFINITE,
    OUT_OF_LINEAR_RANGE,
    LinearRemainder,
    l2_norm,
)
from optixstuff.grids import PixelGrid

from physicaloptix.core.stage import (
    is_field_linear,
    preserves_spectrum,
    stage_norm_bound,
)
from physicaloptix.elements import DispersiveScreen, ModeBasis, PhaseScreen
from physicaloptix.path import OpticalPath


class _CommandRemainder(LinearRemainder):
    """Field-error certificate for finite real floating-point commands."""

    def bound(self, eps):
        """Bound the relative error of each command.

        Args:
            eps: Physical displacements of shape (..., m).

        Returns:
            Relative error bounds, infinite for inadmissible displacements.
        """
        eps = jnp.asarray(eps)
        if not jnp.issubdtype(eps.dtype, jnp.floating):
            return jnp.full(eps.shape[:-1], jnp.inf, dtype=self.scale.dtype)
        finite = jnp.all(jnp.isfinite(eps), axis=-1)
        safe_eps = jnp.where(finite[..., None], eps, 0)
        return jnp.where(finite, super().bound(safe_eps), jnp.inf)

    def status(self, eps, tolerance):
        """Check the error bound for each command.

        Args:
            eps: Physical displacements of shape (..., m).
            tolerance: Maximum allowed relative field error.

        Returns:
            Int32 status words for each displacement: NONFINITE where a
            coefficient is not finite, the tolerance is NaN, or a bounded law
            has a NaN path gain; else NO_LINEAR_BOUND for a record that is
            neither exact nor bounded, and OUT_OF_LINEAR_RANGE where a bound
            is infinite or exceeds the tolerance.
        """
        eps = jnp.asarray(eps)
        bound = self.bound(eps)
        accepted = jnp.isfinite(bound) & (self.exact | (bound <= tolerance))
        exit_bit = (
            OUT_OF_LINEAR_RANGE if self.exact or self.bounded else NO_LINEAR_BOUND
        )
        word = jnp.where(accepted, jnp.int32(0), jnp.int32(exit_bit))
        finite = jnp.all(jnp.isfinite(eps), axis=-1) & ~jnp.isnan(tolerance)
        if self.bounded and not self.exact:
            finite &= ~jnp.isnan(self.path_gain)
        return jnp.where(finite, word, jnp.int32(NONFINITE))


class _AffineCommandRemainder(_CommandRemainder):
    """Exact affine propagation can be established without an operator norm.

    Attributes:
        linear_path: All downstream stages declare linearity in the field.
    """

    linear_path: bool = eqx.field(static=True, kw_only=True)

    @property
    def exact(self):
        """Whether the entire propagated command law is affine."""
        return self.linear_path


def _stored_energy(field):
    """Return per-plane incident power for the photometric reference."""
    pixel_area = field.grid.pixel_area
    if not is_concrete(field.data, pixel_area):
        # Static photometric metadata is unavailable during this trace.
        return nan if field.spectrum is None else (nan,) * field.data.shape[0]
    # A representable plane energy can have unrepresentable sample squares.
    with jax.ensure_compile_time_eval():
        real, imag = field.data.real, field.data.imag
        peak = jnp.max(jnp.maximum(abs(real), abs(imag)), axis=(-2, -1), keepdims=True)
        _, exponent = jnp.frexp(peak)
        power = jnp.ldexp(real, -exponent) ** 2 + jnp.ldexp(imag, -exponent) ** 2
        area, area_exponent = frexp(pixel_area)
        energy = jnp.ldexp(
            jnp.sum(power, axis=(-2, -1)) * area,
            2 * exponent[..., 0, 0] + area_exponent,
        )
    return tuple(map(float, energy)) if energy.ndim else float(energy)


def _phase_factor(wavelength_nm):
    return 1j * two_pi / wavelength_nm


def _factors(basis, wavelength_nm, wavelengths_nm, dispersion, field_data):
    """Per-mode complex factors: shape (m,) mono or (m, w) chromatic."""
    if wavelengths_nm is None:
        if dispersion is not None:
            raise ValueError("dispersion requires wavelengths_nm")
        scalar = _phase_factor(wavelength_nm) if basis.kind == "opd" else 1.0
        return jnp.full((basis.n_modes,), scalar, dtype=field_data.dtype)
    wavelengths = jnp.asarray(wavelengths_nm, dtype=field_data.real.dtype)
    if dispersion is not None:
        d = jnp.asarray(dispersion, dtype=field_data.dtype)
        if d.shape != (basis.n_modes, wavelengths.shape[0]):
            raise ValueError(
                f"dispersion shape {d.shape} must be (n_modes, n_wavelengths) "
                f"= ({basis.n_modes}, {wavelengths.shape[0]})"
            )
        return d
    if basis.kind == "opd":
        return jnp.broadcast_to(
            _phase_factor(wavelengths), (basis.n_modes, wavelengths.shape[0])
        )
    return jnp.ones((basis.n_modes, wavelengths.shape[0]), dtype=field_data.dtype)


def _field_linear(path):
    if type(path) is OpticalPath:
        return all(is_field_linear(s.op) for s in path.stages)
    return is_field_linear(path)


def _preserves_spectrum(path):
    if type(path) is OpticalPath:
        return all(preserves_spectrum(s.op) for s in path.stages)
    return preserves_spectrum(path)


def _concrete_owners(*owners):
    """Check owners and their exposed grids before building a host record.

    Args:
        *owners: Owner pytrees and any grids held in their static metadata.

    Returns:
        Whether the owner leaves and pixel grid bases are concrete.
    """
    # PixelGrid is a static pytree node, even when its basis is traced.
    leaves = jax.tree.leaves(owners, is_leaf=lambda obj: isinstance(obj, PixelGrid))
    return is_concrete(
        tuple(obj.basis if isinstance(obj, PixelGrid) else obj for obj in leaves)
    )


def _path_gain(path, spectrum=None, *, dtype=None, extra_gains=()):
    """Sum log gains on the host and round the upper bound into the record."""
    if not (_field_linear(path) and _preserves_spectrum(path)):
        return False, inf
    operators = (s.op for s in path.stages) if type(path) is OpticalPath else (path,)
    bounds = [stage_norm_bound(op, spectrum) for op in operators]
    gains = []
    for bound in (*bounds, *extra_gains):
        if bound is None or jnp.ndim(bound) or not is_concrete(bound):
            return False, inf
        value = float(bound)
        if not isfinite(value) or value < 0:
            return False, inf
        if value != 1:
            gains.append(Decimal.from_float(value))

    dtype = jnp.asarray(1.0).dtype if dtype is None else dtype
    if 0 in gains:
        return True, jnp.zeros((), dtype)
    limits = jnp.finfo(dtype)
    low = Decimal.from_float(float(limits.tiny))
    high = Decimal.from_float(float(limits.max))
    context = Context(
        prec=80, rounding=ROUND_CEILING, Emin=MIN_EMIN, Emax=MAX_EMAX, traps=[]
    )
    with localcontext(context) as ctx:
        # ln and exp themselves round to nearest. Advance each result once
        # before the directed sum or conversion so cancellation stays safe.
        if len(gains) > 1:
            log_gain = sum(g.ln().next_plus() for g in gains)
            upper = log_gain.exp().next_plus()
            if not low <= upper <= high:
                # The upward log estimate can cross a representable endpoint.
                # A product has at most the sum of its factors' digit counts.
                ctx.prec = sum(len(g.as_tuple().digits) for g in gains)
                upper = prod(gains)
        else:
            upper = gains[0] if gains else Decimal(1)
        if not low <= upper <= high:
            return False, inf
        gain = jnp.asarray(float(upper), dtype)
        if not is_concrete(gain):
            return False, inf
        if Decimal.from_float(float(gain)) < upper:
            gain = jnp.nextafter(gain, jnp.asarray(inf, dtype))
    return bool(jnp.isfinite(gain)), gain


def _center(path, field, command):
    # A path without a stage declaration cannot certify an optical operator.
    stages = path.stages if type(path) is OpticalPath else ()
    classes = tuple(
        f"{type(s.op).__module__}.{type(s.op).__qualname__}" for s in stages
    )
    try:
        fact = stamp_tree((field, type(path).__qualname__, classes, path, command))
    except TypeError:
        # Callable leaves of external operators have no portable digest.
        # Zero digest words are the provenance convention for unverified data.
        fact = UNKNOWN
    return stamp_words((("center", fact),))[0]


@jax.jit
def _row_gain(modes, factors, scale):
    # Accumulate row norms one mode at a time without an (m,w,y,x) stack.
    def add_mode(i, state):
        row, phase_only = state
        column = factors[i, ..., None, None] * modes[i]
        return jnp.hypot(row, abs(column * scale[i])), phase_only & jnp.all(
            column.real == 0
        )

    shape = (*factors.shape[1:], *modes.shape[1:])
    if modes.shape[0] == 0:
        return jnp.zeros((), scale.dtype), jnp.array(True)
    row, phase_only = jax.lax.fori_loop(
        0,
        modes.shape[0],
        add_mode,
        (
            jnp.zeros(shape, jnp.result_type(modes.real, factors.real, scale)),
            jnp.array(True),
        ),
    )
    return jnp.max(row), phase_only


def _record(
    law,
    bounded,
    gain,
    field,
    wavelengths,
    center,
    scale,
    modes,
    factors,
    *,
    linear_path=False,
):
    if modes is None:
        row, pure_phase = inf, False
    else:
        row, pure_phase = _row_gain(modes, factors, scale)
    # Each node can become the sole photometric reference of a product.
    peak = jnp.max(jnp.abs(field.data), axis=(-2, -1))
    valid_reference = bool(jnp.all((peak > 0) & jnp.isfinite(peak)))
    # Keep the wavelength endpoints and row norm at their computed precision.
    domain = as_float_leaf(jnp.array([jnp.min(wavelengths), jnp.max(wavelengths)]))
    dtype = jnp.result_type(scale.dtype, domain.dtype, jnp.asarray(row).dtype)
    empty = jnp.empty((0, 0), dtype)
    exact_affine = law == "affine" and linear_path and valid_reference
    record_type = _AffineCommandRemainder if exact_affine else _CommandRemainder
    return record_type(
        command_law=law,
        bounded=bounded and valid_reference,
        pure_phase=bool(pure_phase),
        path_gain=jnp.asarray(gain, dtype),
        row_gain=jnp.asarray(row, dtype),
        scale=jnp.asarray(scale, dtype),
        wavelength_domain_nm=domain.astype(dtype),
        center=center,
        probe_radii=empty,
        probe_errors=empty,
        suggested_radius=jnp.zeros((), dtype),
        exceedance_upper=jnp.ones((), dtype),
        **({"linear_path": True} if exact_affine else {}),
    )


def _floating_modes(basis):
    return type(basis) is ModeBasis and jnp.issubdtype(basis.B.dtype, jnp.floating)


def _input_record(path, field, basis, plan):
    mono = plan.wavelengths_nm is None
    law = "affine" if mono and basis.kind == "amplitude" else "exponential"
    known_basis = _floating_modes(basis)
    bounded, gain = (
        _path_gain(path, field.spectrum, dtype=field.data.real.dtype)
        if known_basis
        else (False, inf)
    )
    wavelengths = jnp.asarray(plan.wavelength_nm) if mono else plan.wavelengths_nm
    return _record(
        law,
        bounded,
        gain,
        field,
        wavelengths,
        _center(path, field, (basis.B, plan.factors, law)),
        jnp.ones(basis.n_modes, field.data.real.dtype),
        basis.B,
        plan.factors,
        linear_path=known_basis and _field_linear(path) and _preserves_spectrum(path),
    )


def _stage_factors(element, field):
    if type(element) not in (PhaseScreen, DispersiveScreen):
        return None
    if not _floating_modes(element.basis) or not jnp.issubdtype(
        element.command.dtype, jnp.floating
    ):
        return None
    wavelengths = (
        element.wavelength_nm if field.spectrum is None else field.spectrum.nodes_nm[0]
    )
    if isinstance(element, DispersiveScreen):
        factors = element._kernel_at(
            wavelengths, field.data, element.command, element.basis.B
        )
        return factors[:, 0] if field.spectrum is None else factors
    return _factors(
        element.basis,
        element.wavelength_nm,
        None if field.spectrum is None else wavelengths,
        None,
        field.data,
    )


def _stage_record(path, field, response, wavelength_nm, wavelengths_nm=None):
    element = response.element
    factors = _stage_factors(element, response.field)
    bounded, gain = False, inf
    if (
        response.stage_name is None
        and _preserves_spectrum(path)
        and factors is not None
    ):
        # The fixed prefix acts on this illumination. Normalize per node
        # because a derived response may select just one wavelength.
        incident = l2_norm(field.data, axis=(-2, -1))
        local = l2_norm(response.field.data, axis=(-2, -1))
        ratio = jnp.where(incident > 0, local / incident, inf)
        if not bool(jnp.any((local > 0) & (ratio == 0))):
            bounded, gain = _path_gain(
                response.downstream,
                response.field.spectrum,
                dtype=field.data.real.dtype,
                extra_gains=(
                    stage_norm_bound(element, response.field.spectrum),
                    jnp.max(ratio),
                    (response.field.grid.pixel_area / field.grid.pixel_area) ** 0.5,
                ),
            )
    waves = (
        jnp.asarray(getattr(element, "wavelength_nm", wavelength_nm))
        if wavelengths_nm is None
        else wavelengths_nm
    )
    return _record(
        "exponential",
        bounded,
        gain,
        field,
        waves,
        _center(path, field, element),
        jnp.ones(element.command.size, field.data.real.dtype),
        None if factors is None else element.basis.B,
        factors,
    )


def _command_names(linearization, path):
    if linearization.command_stages:
        return linearization.command_stages
    stage = linearization.perturbation_stage
    if stage in {s.name for s in path.stages}:
        return (stage,)
    # Older joint models carry only the comma-separated display label.
    return tuple(stage.split(","))


def _check_stage_basis(linearization, path, basis):
    if basis is None:
        return
    names = _command_names(linearization, path)
    if len(names) != 1:
        raise ValueError("pass basis=None for commands at multiple planes")
    owner = getattr(path.stage(names[0]), "basis", None)
    if owner is None or owner.kind != basis.kind or owner.B.shape != basis.B.shape:
        raise ValueError("basis differs from the commanded stage")
    check_stamps(
        build_stamps(basis=owner.B),
        build_stamps(basis=basis.B),
        what="commanded stage",
        labels=["basis"],
    )


def _command_basis(linearization, path, field, basis):
    if linearization.perturbation_stage is None:
        factors = _factors(
            basis,
            linearization.wavelength_nm,
            linearization.wavelengths_nm,
            linearization.dispersion,
            field.data,
        )
        return basis.B, factors
    element = path.stage(linearization.perturbation_stage)
    return element.basis.B, _stage_factors(element, field)


def _unverified_record(linearization, path, field, basis):
    """Start a measurement for a model whose columns have no certificate."""
    stage = linearization.perturbation_stage
    waves = linearization.wavelengths_nm
    law = "exponential"
    modes = factors = None
    if stage is None:
        if waves is None and basis.kind == "amplitude":
            law = "affine"
        modes, factors = _command_basis(linearization, path, field, basis)
        command = (modes, factors, law)
    else:
        names = _command_names(linearization, path)
        command = path.stage(names[0]) if len(names) == 1 else names
    return _record(
        law,
        False,
        inf,
        field,
        jnp.asarray(linearization.wavelength_nm) if waves is None else waves,
        _center(path, field, command),
        jnp.ones(linearization.n_modes, field.data.real.dtype),
        modes,
        factors,
    )


def _check_center(linearization, path, field, basis):
    record = linearization.remainder
    if record is None:
        return ()
    stage = linearization.perturbation_stage
    if stage is None:
        modes, factors = _command_basis(linearization, path, field, basis)
        command = (modes, factors, record.command_law)
    else:
        _check_stage_basis(linearization, path, basis)
        names = _command_names(linearization, path)
        command = path.stage(names[0]) if len(names) == 1 else names
    center = _center(path, field, command)
    return check_stamp_words(
        record.center[None], center[None], labels=("center",), what="linearization"
    )
