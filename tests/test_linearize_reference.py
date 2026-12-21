"""Stored outputs of ``linearize`` for every method and route.

Each case stores the sensitivity stack, the nominal focal field, the recorded
scalars and the resolved dispersion table of one call, and the strings that name
the method that ran and the analytic law (None for tables).
Strings compare exactly. Floating leaves use the values stored for the lane.

Cases: the analytic, ``jvp`` and ``jacfwd`` methods on a monochromatic OPD basis
and a fractional-amplitude basis; the analytic method chunked by size and by
memory budget; the three methods on a two-band field, with the derived and with
an explicit dispersion table; and the stage route with both autodiff methods,
monochromatic and chromatic.

Regenerate one lane's values by running this file under that lane with
``PHYSICALOPTIX_REGEN_GOLDEN=1``.
"""

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest
from conftest import TEST_FRAME
from hwoutils.testing import PeakUlps, stored_reference
from optixstuff.grids import PixelGrid
from optixstuff.spectral import Band, Quadrature
from test_linearize import _train_and_field

from physicaloptix.core import Field, PlaneKind
from physicaloptix.core.grid import grid_axis
from physicaloptix.elements import ModeBasis, SampledOptic
from physicaloptix.linearize import linearize
from physicaloptix.path import OpticalPath, Stage
from physicaloptix.transforms import Fraunhofer

STORED = Path(__file__).parent / "data" / "linearize_reference.npz"

# Roundings allowed per float leaf, at the leaf's peak magnitude. Basis: the stored
# values are CPU output on one Mac, and a rerun there reproduces every leaf bitwise
# (worst difference 0 in both lanes). Another XLA build vectorizes the FFTs and
# reductions differently. On the Linux runner the largest difference (key
# ``stage_p_drift_jacfwd/G``) was 10.8 roundings in float64 and 8.6 in float32,
# 0.168 and 0.135 of the 64 allowed. The allowance stays at 64, above four times
# that maximum; it is not tightened.
_BOUND = PeakUlps(64)

WL_NM = 500.0
NPUP = 12
N_MODES = 3
NPIX_STAGE = 32


def _small():
    """A twelve-pixel disk stop and Fraunhofer path, a flat field and a mode basis."""
    grid = PixelGrid.pupil(NPUP)
    x = np.asarray(grid_axis(grid))
    xx, yy = np.meshgrid(x, x)
    disk = jnp.asarray((xx**2 + yy**2) <= 0.25).astype(complex)
    path = OpticalPath(
        stages=(
            Stage(
                "stop",
                SampledOptic(transmission=disk.real, grid=grid, plane=PlaneKind.PUPIL),
            ),
            Stage(
                "science",
                Fraunhofer(grid_in=grid, grid_out=PixelGrid.focal(16, 0.5, TEST_FRAME)),
            ),
        )
    )
    field = Field(data=disk, grid=grid, plane=PlaneKind.PUPIL)
    spectrum = Quadrature.build((Band(450.0, 550.0),), order=2)
    chromatic = Field(
        data=jnp.broadcast_to(disk, (2, NPUP, NPUP)),
        grid=grid,
        plane=PlaneKind.PUPIL,
        spectrum=spectrum,
    )
    rng = np.random.default_rng(0)
    basis = ModeBasis(
        B=jnp.asarray(rng.standard_normal((N_MODES, NPUP, NPUP))),
        coeffs=jnp.zeros(N_MODES),
    )
    return path, field, chromatic, basis


def _record(values, name, lin):
    """Add the arrays, scalars and strings of one linearization under ``name``."""
    response = lin.response
    mono = response.wavelength_law is not None
    values[f"{name}/G"] = np.asarray(response.G[0] if mono else response.G)
    values[f"{name}/e_nom"] = np.asarray(response.e_nom[0] if mono else response.e_nom)
    values[f"{name}/wavelength_nm"] = np.asarray(
        response.wavelengths_nm[0], dtype=float
    )
    values[f"{name}/input_energy"] = np.asarray(
        response.input_energy[0] if mono else response.input_energy, dtype=float
    )
    values[f"{name}/method"] = np.array(lin.method)
    values[f"{name}/kind"] = np.array(str(response.wavelength_law))
    if not mono:
        values[f"{name}/wavelengths_nm"] = np.asarray(response.wavelengths_nm)
    if lin.dispersion is not None:
        values[f"{name}/dispersion"] = np.asarray(lin.dispersion)


def _amplitude(basis):
    return ModeBasis(B=basis.B, coeffs=basis.coeffs, kind="amplitude")


@pytest.mark.medium(reason="linearize three methods across mono, chromatic and stage")
def test_parity_linearization_response(precision):
    """Fails if any method or route of ``linearize`` changes its output.

    Truth: the stored values of this lane, made from the function before it was
    split into argument checking, one builder per method and assembly. Strings
    compare exactly; floating leaves within 64 roundings at their peak.
    """
    values = {}
    small_path, mono_field, chromatic_field, opd_basis = _small()
    amp = _amplitude(opd_basis)
    wavelengths = chromatic_field.spectrum.nodes_nm[0]
    for method in ("analytic", "jvp", "jacfwd"):
        _record(
            values,
            f"mono_opd_{method}",
            linearize(
                small_path, mono_field, opd_basis, wavelength_nm=WL_NM, method=method
            ),
        )
        _record(
            values,
            f"mono_amplitude_{method}",
            linearize(small_path, mono_field, amp, wavelength_nm=WL_NM, method=method),
        )
        _record(
            values,
            f"chromatic_opd_{method}",
            linearize(
                small_path,
                chromatic_field,
                opd_basis,
                method=method,
                wavelengths_nm=wavelengths,
            ),
        )
    _record(
        values,
        "mono_opd_chunk1",
        linearize(
            small_path,
            mono_field,
            opd_basis,
            wavelength_nm=WL_NM,
            method="analytic",
            chunk_size=1,
        ),
    )
    _record(
        values,
        "mono_opd_chunk2",
        linearize(
            small_path,
            mono_field,
            opd_basis,
            wavelength_nm=WL_NM,
            method="analytic",
            chunk_size=2,
        ),
    )
    _record(
        values,
        "mono_opd_budget",
        linearize(
            small_path,
            mono_field,
            opd_basis,
            wavelength_nm=WL_NM,
            memory_budget_bytes=2 * mono_field.data.size * 16,
        ),
    )
    _record(
        values,
        "chromatic_opd_chunk1",
        linearize(
            small_path,
            chromatic_field,
            opd_basis,
            wavelengths_nm=wavelengths,
            chunk_size=1,
        ),
    )
    _record(
        values,
        "chromatic_amplitude_analytic",
        linearize(small_path, chromatic_field, amp, wavelengths_nm=wavelengths),
    )
    rng = np.random.default_rng(3)
    table = jnp.asarray(
        rng.standard_normal((N_MODES, 2)) + 1j * rng.standard_normal((N_MODES, 2)),
        dtype=complex,
    )
    for method in ("analytic", "jvp", "jacfwd"):
        _record(
            values,
            f"chromatic_table_{method}",
            linearize(
                small_path,
                chromatic_field,
                opd_basis,
                method=method,
                wavelengths_nm=wavelengths,
                dispersion=table,
            ),
        )
    path, field = _train_and_field(npix=NPIX_STAGE)
    for method in ("jvp", "jacfwd"):
        for stage in ("p_drift", "q_drift"):
            _record(
                values,
                f"stage_{stage}_{method}",
                linearize(
                    path,
                    field,
                    wavelength_nm=WL_NM,
                    method=method,
                    perturbation_stage=stage,
                ),
            )
    path, field = _train_and_field(nlam=2, npix=NPIX_STAGE)
    _record(
        values,
        "stage_chromatic_jacfwd",
        linearize(
            path,
            field,
            method="jacfwd",
            wavelengths_nm=field.spectrum.nodes_nm[0],
            perturbation_stage="q_drift",
        ),
    )
    stored_reference(STORED, precision, values, _BOUND, "PHYSICALOPTIX_REGEN_GOLDEN")
