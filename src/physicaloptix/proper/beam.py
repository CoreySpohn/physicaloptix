"""Pilot-beam propagation in the convention of the PROPER library.

PROPER (Krist 2007) carries a Gaussian pilot beam beside the field. A propagation
whose ends both lie within a Rayleigh distance of the pilot waist uses the
paraxial Fresnel transfer function on a fixed grid. Any other is split at the
waist: a leg inside the Rayleigh distance uses the transfer function, and a leg
outside it is carried relative to a spherical reference surface and moved to or
from the waist by a single-FFT Fresnel transform, which sets the sample spacing to
``lambda |dz| / (n dx)`` with ``dz`` the leg length. A lens
updates the pilot waist and applies only the part of its phase that the change of
reference surface does not absorb.

The beam state never reads the field, so :func:`plan_propagate` and
:func:`plan_lens` resolve the schedule in NumPy when a model is built and
:func:`run_ops` executes the fixed operation list in JAX. Arrays are held in
PROPER's layout, with the grid center ``n // 2`` rolled to the ``[0, 0]`` corner.
Expressions follow PROPER's operation order so the schedule reproduces its beam
state to rounding.

The schedule is ported from PROPER's prop_propagate, prop_lens, prop_ptp,
prop_stw and prop_wts (Copyright California Institute of Technology, designated
Technology and Software Publicly Available); see the NOTICE file for its terms.
"""

import dataclasses
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from hwoutils.constants import m2nm
from hwoutils.precision import like

from physicaloptix.phasors import quadratic_phasor
from physicaloptix.proper.ops import (
    fft_backward,
    fft_forward,
    shift_center,
)

RAYLEIGH_FACTOR = 1.0
_MIN_PLANAR_HOP_M = 1e-12  # tol: algorithm, PROPER's 1 pm no-op distance


@dataclasses.dataclass(frozen=True)
class PilotBeam:
    """Gaussian pilot-beam state; lengths in meters, ``n`` samples across the grid.

    Attributes:
        lam_m: Wavelength.
        n: Samples across the grid (even).
        dx: Sample spacing of the field at ``z``.
        z: Position along the beam.
        z_w0: Position of the pilot waist.
        w0: Pilot waist radius.
        reference: Reference surface the field is stored against, ``"PLANAR"``
            or ``"SPHERI"`` (spherical, centered on the waist).
        beam_type_old: Whether ``z`` was last classified ``"INSIDE_"`` or
            ``"OUTSIDE"`` the Rayleigh range.
    """

    lam_m: float
    n: int
    dx: float
    z: float
    z_w0: float
    w0: float
    reference: str
    beam_type_old: str

    def __post_init__(self):
        """Hold plain Python floats (static data under jit, never NumPy scalars)."""
        for name in ("lam_m", "dx", "z", "z_w0", "w0"):
            object.__setattr__(self, name, float(getattr(self, name)))

    @classmethod
    def begin(cls, beam_diameter_m, lam_m, n, beam_diam_fraction):
        """Entrance state: a collimated beam of ``beam_diameter_m`` at its waist.

        Args:
            beam_diameter_m: Entrance beam diameter.
            lam_m: Wavelength.
            n: Samples across the grid; must be even.
            beam_diam_fraction: Fraction of the grid the beam diameter spans.

        Returns:
            Entrance beam state at z = 0 with a planar reference.

        Raises:
            ValueError: If ``n`` is not an even integer.
        """
        if int(n) != n or int(n) % 2:
            raise ValueError(f"grid size n={n} must be an even integer")
        n = int(n)
        diam = float(beam_diameter_m)
        return cls(
            lam_m=lam_m,
            n=n,
            dx=diam / (n * beam_diam_fraction),
            z=0.0,
            z_w0=0.0,
            w0=diam / 2.0,
            reference="PLANAR",
            beam_type_old="INSIDE_",
        )

    @property
    def z_rayleigh(self):
        """Rayleigh distance of the pilot beam."""
        return np.pi * self.w0**2 / self.lam_m

    @property
    def radius(self):
        """Pilot-beam radius at ``z``."""
        return self.w0 * np.sqrt(1.0 + ((self.z - self.z_w0) / self.z_rayleigh) ** 2)

    def _regime(self, z):
        """PROPER's word for a position inside or outside the Rayleigh range."""
        inside = np.abs(self.z_w0 - z) < RAYLEIGH_FACTOR * self.z_rayleigh
        return "INSIDE_" if inside else "OUTSIDE"


class Op(NamedTuple):
    """One scheduled array operation.

    ``kind`` is ``"ptp"``, ``"stw"``, ``"wts"`` or ``"lens"``; ``value`` is the
    distance in meters (for a lens, the applied curvature in 1/m); ``dx`` is the
    sample spacing the operation's phase uses; ``forward`` selects the FFT
    direction of ``stw`` and ``wts``.

    Attributes:
        kind: Operation name: 'ptp', 'stw', 'wts' or 'lens'.
        value: Distance in meters, or for a lens the applied curvature in 1/m.
        dx: Sample spacing in meters that the phase of the operation uses.
        forward: FFT direction of 'stw' and 'wts': True for forward.
    """

    kind: str
    value: float
    dx: float
    forward: bool


def _op(kind, value, dx, forward):
    return Op(kind, float(value), float(dx), bool(forward))


def _ptp(beam, dz):
    if np.abs(dz) < _MIN_PLANAR_HOP_M:
        return beam, ()
    if beam.reference != "PLANAR":
        raise ValueError("ptp: input reference surface is not planar")
    return dataclasses.replace(beam, z=beam.z + dz), (_op("ptp", dz, beam.dx, True),)


def _stw(beam, dz=0.0):
    if beam.reference != "SPHERI":
        return _ptp(beam, dz)
    if dz == 0.0:
        dz = beam.z_w0 - beam.z
    dx = beam.lam_m * np.abs(dz) / (beam.n * beam.dx)
    beam = dataclasses.replace(beam, z=beam.z + dz, dx=dx, reference="PLANAR")
    return beam, (_op("stw", dz, dx, dz >= 0.0),)


def _wts(beam, dz):
    beam = dataclasses.replace(beam, reference="SPHERI")
    if dz == 0.0:
        return beam, ()
    op = _op("wts", dz, beam.dx, dz >= 0.0)
    dx = beam.lam_m * np.abs(dz) / (beam.n * beam.dx)
    return dataclasses.replace(beam, z=beam.z + dz, dx=dx), (op,)


def plan_propagate(beam, dz, *, to_plane=False):
    """Schedule a propagation by ``dz`` meters (PROPER's prop_propagate).

    Args:
        beam: Pilot beam before the propagation.
        dz: Signed distance.
        to_plane: End on a planar reference regardless of the beam (PROPER's
            ``TO_PLANE``); the recorded beam type keeps its selected value.

    Returns:
        The new beam, the scheduled operations, and the propagator type
        (``"INSIDE__to_OUTSIDE"`` and so on).
    """
    new = beam._regime(beam.z + dz)
    ptype = beam.beam_type_old + "_to_" + new
    beam = dataclasses.replace(beam, beam_type_old=new)
    z1 = beam.z
    z2 = z1 + dz
    if to_plane:
        ptype = ptype[:11] + "INSIDE_"
    if ptype == "INSIDE__to_INSIDE_":
        plan = ((_ptp, dz),)
    elif ptype == "INSIDE__to_OUTSIDE":
        plan = ((_ptp, beam.z_w0 - z1), (_wts, z2 - beam.z_w0))
    elif ptype == "OUTSIDE_to_INSIDE_":
        plan = ((_stw, beam.z_w0 - z1), (_ptp, z2 - beam.z_w0))
    else:
        plan = ((_stw, beam.z_w0 - z1), (_wts, z2 - beam.z_w0))
    ops = ()
    for step, d in plan:
        beam, new_ops = step(beam, d)
        ops = ops + new_ops
    return beam, ops, ptype


def plan_lens(beam, lens_fl):
    """Schedule a thin lens of focal length ``lens_fl`` meters (PROPER's prop_lens).

    Positive focal lengths converge. Returns the new beam and the lens operation.

    Args:
        beam: Pilot beam state before the lens.
        lens_fl: Focal length in meters; positive converges.

    Returns:
        Pair of the pilot beam state after the lens and the scheduled lens operation.
    """
    lam = beam.lam_m
    w_at_surface = beam.radius
    g_inf = False
    g_new = 0.0
    if (beam.z - beam.z_w0) != 0.0:
        g_old = (beam.z - beam.z_w0) + beam.z_rayleigh**2 / (beam.z - beam.z_w0)
        if g_old != lens_fl:
            g_new = 1.0 / (1.0 / g_old - 1.0 / lens_fl)
        else:
            g_inf = True
    else:
        g_new = -lens_fl
    if beam.beam_type_old == "INSIDE_" or beam.reference == "PLANAR":
        r_old = 0.0
    else:
        r_old = beam.z - beam.z_w0
    if not g_inf:
        z_w0 = -g_new / (1.0 + (lam * g_new / (np.pi * w_at_surface**2)) ** 2) + beam.z
        w0 = w_at_surface / np.sqrt(
            1.0 + (np.pi * w_at_surface**2 / (lam * g_new)) ** 2
        )
    else:
        z_w0, w0 = beam.z, w_at_surface
    beam = dataclasses.replace(beam, z_w0=z_w0, w0=w0)
    new = beam._regime(beam.z)
    r_new = 0.0 if new == "INSIDE_" else beam.z - z_w0
    # A radius of zero stands for a plane reference, which adds no curvature.
    phase = 1.0 / lens_fl
    if r_old != 0.0:
        phase -= 1.0 / r_old
    if r_new != 0.0:
        phase += 1.0 / r_new
    beam = dataclasses.replace(
        beam,
        reference="PLANAR" if new == "INSIDE_" else "SPHERI",
        beam_type_old=new,
    )
    return beam, _op("lens", phase, beam.dx, True)


def _ptp_array(a, lam, dz, dx, n):
    x = ((jnp.arange(n, dtype=a.real.dtype) - n // 2) / (n * dx)) ** 2
    rhosqr = shift_center(x[None, :] + x[:, None])
    a = fft_forward(a, n)
    a = a * jnp.exp((-1j * jnp.pi * lam * dz) * rhosqr)
    return fft_backward(a, n)


def _curve(a, lam, curvature, dx, n):
    """Multiply by the phase of a sphere about the sample ``n // 2``."""
    x2 = ((jnp.arange(n, dtype=a.real.dtype) - n // 2) * dx) ** 2
    r2 = shift_center(x2[None, :] + x2[:, None])
    return a * quadratic_phasor(r2, like(curvature, a), like(lam * m2nm, a))


def apply_op(a, op, lam_m):
    """Execute one scheduled operation on a corner-layout field.

    Args:
        a: Complex field in corner layout, trailing axes (n, n).
        op: Scheduled operation to execute.
        lam_m: Wavelength in meters.

    Returns:
        The field after the operation, with the shape of the input.
    """
    n = a.shape[-1]
    if op.kind == "ptp":
        return _ptp_array(a, lam_m, op.value, op.dx, n)
    if op.kind == "lens":
        return _curve(a, lam_m, -op.value, op.dx, n)
    fft = fft_forward if op.forward else fft_backward
    if op.kind == "stw":
        return _curve(fft(a, n), lam_m, 1 / op.value, op.dx, n)
    if op.kind == "wts":
        return fft(_curve(a, lam_m, 1 / op.value, op.dx, n), n)
    raise ValueError(f"unknown operation {op.kind!r}")


def run_ops(a, ops, lam_m):
    """Execute a fixed operation list; ``ops`` and ``lam_m`` are static under jit.

    Args:
        a: Complex field in corner layout, trailing axes (n, n).
        ops: Operations to execute in order.
        lam_m: Wavelength in meters.

    Returns:
        The field after all operations, with the shape of the input.
    """
    for op in ops:
        a = apply_op(a, op, lam_m)
    return a
