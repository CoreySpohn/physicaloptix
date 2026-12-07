"""Analytic error certificates for single-plane optical commands."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import two_pi
from hwoutils.provenance import (
    UNKNOWN,
    build_stamps,
    check_stamp_words,
    check_stamps,
    stamp_tree,
    stamp_words,
)
from optixstuff import LinearRemainder

from physicaloptix.core.stage import is_field_linear, stage_norm_bound
from physicaloptix.elements import DispersiveScreen, PhaseScreen
from physicaloptix.path import OpticalPath


class _AffineCommandRemainder(LinearRemainder):
    """Exact affine propagation can be established without an operator norm.

    Attributes:
        linear_path: All downstream stages declare linearity in the field.
    """

    linear_path: bool = eqx.field(static=True)

    @property
    def exact(self):
        """Whether the entire propagated command law is affine."""
        return self.linear_path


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


def _path_gain(path, spectrum=None):
    if not _field_linear(path):
        return False, np.inf
    gain = 1.0
    operators = (s.op for s in path.stages) if type(path) is OpticalPath else (path,)
    for op in operators:
        bound = stage_norm_bound(op, spectrum)
        if bound is None or np.ndim(bound) or not 0 <= float(bound) < np.inf:
            return False, np.inf
        gain = gain * bound
    return bool(np.isfinite(gain)), gain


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
        row, pure_phase = np.inf, False
    else:
        row, pure_phase = _row_gain(modes, factors, scale)
    empty = jnp.empty((0, 0), dtype=field.data.real.dtype)
    record_type = _AffineCommandRemainder if law == "affine" else LinearRemainder
    return record_type(
        command_law=law,
        bounded=bounded,
        pure_phase=bool(pure_phase),
        path_gain=gain,
        row_gain=row,
        scale=scale,
        wavelength_domain_nm=jnp.array([jnp.min(wavelengths), jnp.max(wavelengths)]),
        center=center,
        probe_radii=empty,
        probe_errors=empty,
        suggested_radius=0.0,
        exceedance_upper=1.0,
        **({"linear_path": linear_path} if law == "affine" else {}),
    )


def _input_record(path, field, basis, plan):
    mono = plan.wavelengths_nm is None
    law = "affine" if mono and basis.kind == "amplitude" else "exponential"
    bounded, gain = _path_gain(path, field.spectrum)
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
        linear_path=_field_linear(path),
    )


def _stage_factors(element, field):
    if type(element) not in (PhaseScreen, DispersiveScreen):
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
    bounded, gain = _path_gain(response.downstream, response.field.spectrum)
    element_gain = stage_norm_bound(element, response.field.spectrum)
    if (
        factors is None
        or element_gain is None
        or np.ndim(element_gain)
        or not 0 <= float(element_gain) < np.inf
    ):
        bounded, gain = False, np.inf
    elif bounded:
        # The prefix is fixed at the expansion center. Its actual gain on
        # this illumination converts the command-plane norm to incident units.
        incident = jnp.sqrt(field.energy())
        local = jnp.sqrt(response.field.energy())
        # The same record may be used by a product selecting just one node.
        ratio = jnp.max(jnp.where(incident > 0, local / incident, jnp.inf))
        gain = gain * element_gain * ratio
        bounded = bool(jnp.isfinite(gain))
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
        np.inf,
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
