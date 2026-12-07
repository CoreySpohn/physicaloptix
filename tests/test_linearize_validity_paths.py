"""Energy-norm checks for the propagated first-order field remainder."""

import json
import os
from pathlib import Path

import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import TEST_FRAME
from hwoutils.numerics import eps
from optixstuff.grids import PixelGrid
from test_polychromatic import _masked

from physicaloptix import remainder_bound
from physicaloptix.core import Field, PlaneKind
from physicaloptix.elements import ModeBasis, PhaseScreen, SampledOptic
from physicaloptix.path import OpticalPath, Stage
from physicaloptix.transforms import FullBandFraunhofer

# Each sampled inequality must hold for every input; no sampling interval
# decides its outcome. The 95% diagnostic is checked against the exact beta
# quantile for its realized counts, independent of coverage in any one run.
FALSE_REJECTION_BUDGET = {
    "phase_proposals": 0.0,
    "power_iteration_start": 0.0,
    "diagnostic_probe_errors": 0.0,
    "diagnostic_binomial_quantile": 0.0,
    "speckle_draw_record": 0.0,
    "optixstuff_tail_bracket": 1e-4,
}


def test_stochastic_budget():
    assert sum(FALSE_REJECTION_BUDGET.values()) <= 1e-3


def _public_band():
    bundle = os.environ.get("PHYSICALOPTIX_NIRCAM_BUNDLE")
    if not bundle:
        pytest.skip("set PHYSICALOPTIX_NIRCAM_BUNDLE to the public NIRCam prescription")
    instruments = pytest.importorskip("instrumentarium")
    manifest = json.loads((Path(bundle) / "manifest.json").read_text())
    cfg = manifest["configuration"]
    inputs = instruments.NIRCamInputs.from_bundle(bundle)
    band = instruments.NIRCamBand.from_bundle(bundle, 9)
    config = instruments.NIRCamConfig(
        wavelength_nm=cfg["wavelength_nm"],
        pixel_scale_arcsec=cfg["pixelscale_arcsec"],
        detector_npix=cfg["fov_pixels"],
        oversample=cfg["detector_oversample"],
        ote_opd=True,
        focal_mask=True,
        lyot_stop=True,
        si_wfe=True,
    )
    model, _ = instruments.build_nircam_band(config, inputs, band)
    return model


PATHS = [
    "identity",
    "unitary",
    "masked",
    pytest.param("synthetic-band", marks=pytest.mark.slow),
    pytest.param("public-nircam-band", marks=pytest.mark.slow),
]


def _node_paths(name):
    if name in ("synthetic-band", "public-nircam-band"):
        model = _masked(planned=False) if name == "synthetic-band" else _public_band()
        for wavelength_nm in model.wavelengths_nm:
            yield model.path.at_wavelength(wavelength_nm), model.entrance, wavelength_nm
        return

    grid = PixelGrid.pupil(8)
    y, x = jnp.indices(grid.shape)
    field = Field((1 + x / 8) * jnp.exp(0.25j * y), grid, PlaneKind.PUPIL)
    transform = Stage("focus", FullBandFraunhofer(grid, TEST_FRAME, 1))
    mask = Stage("stop", SampledOptic((x + 1) / 10, grid, PlaneKind.PUPIL))
    stages = {"identity": (), "unitary": (transform,), "masked": (mask, transform)}
    yield OpticalPath(stages[name]), field, 500.0


def _modes(grid):
    # These profiles are orthonormal in pupil RMS, so coefficient norm in
    # radians is also the RMS phase of the full sampled pupil.
    y, x = np.indices(grid.shape)
    ny, nx = grid.shape
    values = np.stack(
        [
            np.ones_like(x),
            np.sqrt(2) * np.cos(2 * np.pi * x / nx),
            np.sqrt(2) * np.sin(2 * np.pi * y / ny),
        ]
    )
    return ModeBasis(jnp.asarray(values), jnp.zeros(len(values)))


def _proposals_nm(basis, wavelength_nm):
    rng = np.random.default_rng(381)
    directions = rng.normal(size=(1000, basis.n_modes))
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    samples = np.geomspace(1e-3, 3, 1000)[:, None] * directions
    rows = np.asarray(basis.B).reshape(basis.n_modes, -1).T
    row = rows[np.argmax(np.linalg.norm(rows, axis=1))]
    maximizer = 3 * row / np.linalg.norm(row)
    return jnp.asarray(np.vstack([samples, maximizer]) * (wavelength_nm / (2 * np.pi)))


def _check_phase_remainder(path, field, wavelength_nm, batch):
    basis = _modes(field.grid)
    lin = path.linearize(field, basis, wavelength_nm=wavelength_nm)
    assert lin.remainder.bounded and lin.remainder.pure_phase
    proposals = _proposals_nm(basis, wavelength_nm)
    factor = jnp.sqrt(lin.grid.pixel_area / field.energy())
    precision = eps(field.data)
    output_norm = factor * jnp.linalg.norm(lin.e_nom)

    def compare(command_nm):
        phase = (2 * np.pi / wavelength_nm) * jnp.tensordot(command_nm, basis.B, 1)
        moved = Field(field.data * jnp.exp(1j * phase), field.grid, field.plane)
        exact, _ = path.propagate(moved)
        tangent = jnp.tensordot(command_nm, lin.G, 1)
        residual = factor * jnp.linalg.norm(exact.data - lin.e_nom - tangent)
        floor = (
            (basis.n_modes + 2)
            * precision
            * (output_norm + factor * jnp.linalg.norm(tangent))
        )
        bound = remainder_bound(lin, path, field, basis, command_nm)
        return residual, floor, bound, lin.remainder.bound(command_nm)

    residual, floor, bound, worst = jax.lax.map(compare, proposals, batch_size=batch)
    assert np.all(np.isfinite(worst))
    assert np.all(residual <= bound + floor)
    assert np.all(bound <= worst * (1 + (basis.n_modes + 2) * precision))
    return float(jnp.max(residual / bound))


@vv.case("linearization", "code-verification", basis="floating-point")
@pytest.mark.parametrize("name", PATHS)
def test_phase_remainder_envelope(name, vv_record, record_property):
    """Check the two inequalities against exact pupil-phase propagation.

    The output L2 norm includes the focal pixel area. Its cancellation floor
    counts a rounding per mode plus the two terms of the field subtraction.
    The comparison of positive bounds uses relative roundoff only.

    Args:
        name: Path family.
        vv_record: Recorder of the maximum error-to-bound ratio at each node.
        record_property: Recorder for the JUnit report.
    """
    # Large public pupil masks need a single live propagation at a time.
    batch = 1 if name == "public-nircam-band" else 16
    for path, field, wavelength_nm in _node_paths(name):
        ratio = _check_phase_remainder(path, field, wavelength_nm, batch)
        vv_record(ratio, wavelength_nm=wavelength_nm)
        record_property(f"max_residual_over_bound_at_{wavelength_nm:g}_nm", ratio)


def _check_path_gain(path, field, wavelength_nm):
    lin = path.linearize(field, _modes(field.grid), wavelength_nm=wavelength_nm)
    assert lin.remainder.bounded
    area_ratio = jnp.sqrt(lin.grid.pixel_area / field.grid.pixel_area)

    def forward(data):
        moved = Field(data, field.grid, field.plane)
        return path.propagate(moved)[0].data * area_ratio

    rng = np.random.default_rng(118)
    shape = field.data.shape
    v = jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))
    v /= jnp.linalg.norm(v)
    transpose = jax.linear_transpose(forward, v)

    def step(_, u):
        adjoint = jnp.conj(transpose(jnp.conj(forward(u)))[0])
        return adjoint / jnp.linalg.norm(adjoint)

    v = jax.lax.fori_loop(0, 32, step, v)
    estimate = float(jnp.linalg.norm(forward(v)) / jnp.linalg.norm(v))
    gain = float(lin.remainder.path_gain)
    assert 0 < estimate <= gain * (1 + 4 * eps(v))
    return estimate, gain


@vv.case("linearization", "code-verification", basis="floating-point")
@pytest.mark.parametrize("name", PATHS)
def test_declared_path_gain(name, vv_record, record_property):
    """Power iteration in energy coordinates lower-bounds the operator norm.

    Any unit vector gives a lower bound, even before convergence. Four
    roundings cover the two norm evaluations, area scaling and final division.

    Args:
        name: Path family.
        vv_record: Recorder of the estimated and declared operator norms.
        record_property: Recorder for the JUnit report.
    """
    for path, field, wavelength_nm in _node_paths(name):
        estimate, gain = _check_path_gain(path, field, wavelength_nm)
        vv_record(estimate, declared=gain, wavelength_nm=wavelength_nm)
        record_property(f"estimated_norm_at_{wavelength_nm:g}_nm", estimate)
        record_property(f"declared_gain_at_{wavelength_nm:g}_nm", gain)


@vv.case("linearization", "code-verification", basis="floating-point")
def test_twenty_mode_drift(vv_record, record_property):
    """Record the worst-direction field bound for 10 pm total pupil RMS.

    Ten sampled harmonics and their quadratures give twenty orthonormal
    unit-RMS modes. The reported bound has no acceptance threshold.

    Args:
        vv_record: Recorder of the relative worst-direction field error bound.
        record_property: Recorder for the JUnit report.
    """
    grid = PixelGrid.pupil(32)
    angle = (2 * jnp.pi / 32) * jnp.arange(32, dtype=jnp.zeros(()).dtype)
    harmonics = jnp.arange(1, 11)[:, None] * angle
    profiles = jnp.sqrt(2.0) * jnp.concatenate([jnp.cos(harmonics), jnp.sin(harmonics)])
    basis = ModeBasis(
        jnp.broadcast_to(profiles[:, None], (20, *grid.shape)), jnp.zeros(20)
    )
    field = Field(jnp.ones(grid.shape, dtype=complex), grid, PlaneKind.PUPIL)
    lin = OpticalPath(()).linearize(field, basis, wavelength_nm=500.0)
    drift_nm = jnp.full(20, 0.01 / np.sqrt(20))
    bound = float(lin.remainder.bound(drift_nm))
    assert np.isfinite(bound) and bound > 0
    vv_record(bound, wavelength_nm=500.0, total_opd_rms_nm=0.01, n_modes=20)
    record_property("twenty_mode_bound", bound)


@pytest.mark.parametrize(
    "exponents,named",
    [
        ((-80, -80, 80, 80), False),
        ((80, 80, -80, -80), False),
        ((-80, 80), True),
        ((-80, -80), False),
    ],
)
def test_piston_through_extreme_gains(exponents, named):
    grid = PixelGrid.pupil(2)
    shape = grid.shape
    # Keep intermediate field samples normal in both orders.
    amplitude = 1.0 if named else 2.0 ** (-40 if exponents[0] > 0 else 40)
    field = Field(jnp.full(shape, amplitude, jnp.complex64), grid, PlaneKind.PUPIL)
    basis = ModeBasis(jnp.ones((1, *shape), jnp.float32), jnp.zeros(1, jnp.float32))
    stages = [
        Stage(
            str(i),
            SampledOptic(jnp.full(shape, 2.0**e, jnp.float32), grid, field.plane),
        )
        for i, e in enumerate(exponents)
    ]
    if named:
        stages.insert(
            1, Stage("command", PhaseScreen(basis, grid, wavelength_nm=2 * np.pi))
        )
    path = OpticalPath(tuple(stages))
    args = {"perturbation_stage": "command"} if named else {"basis": basis}
    model = path.linearize(field, wavelength_nm=2 * np.pi, **args)
    step = jnp.array([0.1], jnp.float32)
    gain = 2.0 ** sum(exponents)
    if gain == 1:
        assert model.remainder.bounded
        assert float(model.remainder.path_gain) <= np.nextafter(
            np.float32(1), np.float32(2)
        )
    assert float(model.remainder.path_gain) >= gain
    assert model.field(step, tolerance=0)[1] != 0
    bound = remainder_bound(model, path, field, None if named else basis, step)
    assert float(bound) >= gain * abs(np.expm1(0.1j) - 0.1j)
