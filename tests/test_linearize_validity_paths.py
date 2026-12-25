"""Energy-norm checks for the propagated first-order field remainder."""

from decimal import Inexact, localcontext
from importlib import import_module
from importlib.resources import files
from pathlib import Path
from typing import ClassVar

import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import TEST_FRAME
from hwoutils.numerics import eps
from hwoutils.status import NO_LINEAR_BOUND
from optixstuff import Placement
from optixstuff.grids import PixelGrid
from optixstuff.spectral import Band, Quadrature
from test_polychromatic import _masked
from test_support_outline import D as STOP_D
from test_support_outline import demo_outline

from physicaloptix import remainder_bound
from physicaloptix.core import Field, PlaneKind
from physicaloptix.core.chromatic import ChromaticTable
from physicaloptix.core.grid import grid_axis
from physicaloptix.core.stage import LinearStage, apply, stage_norm_bound
from physicaloptix.design.drawings import CentroidStop
from physicaloptix.elements import (
    CoordinateInversion,
    DispersiveScreen,
    FocalPlaneMask,
    ModeBasis,
    MultiScaleVortex,
    PhaseScreen,
    PlacedStop,
    SampledOptic,
    SampledPhaseScreen,
    WindowMask,
)
from physicaloptix.path import OpticalPath, Stage
from physicaloptix.system import BeamSplitter, SplitterPort
from physicaloptix.transforms import (
    Fraunhofer,
    Fresnel,
    FullBandFraunhofer,
    WindowedFraunhofer,
)

PATHS = [
    "identity",
    "unitary",
    "masked",
    pytest.param("synthetic-band", marks=pytest.mark.slow),
]


def _node_paths(name):
    if name == "synthetic-band":
        model = _masked(planned=False)
        for wavelength_nm in model.row.wavelengths_nm:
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


def _proposals_nm(basis, wavelength_nm, count):
    rng = np.random.default_rng(381)
    directions = rng.normal(size=(count, basis.n_modes))
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    samples = np.geomspace(1e-3, 3, count)[:, None] * directions
    rows = np.asarray(basis.B).reshape(basis.n_modes, -1).T
    row = rows[np.argmax(np.linalg.norm(rows, axis=1))]
    maximizer = 3 * row / np.linalg.norm(row)
    return jnp.asarray(np.vstack([samples, maximizer]) * (wavelength_nm / (2 * np.pi)))


def _check_phase_remainder(path, field, wavelength_nm, count, batch):
    basis = _modes(field.grid)
    lin = path.linearize(field, basis, wavelength_nm=wavelength_nm)
    assert lin.response.remainder.bounded and lin.response.remainder.pure_phase
    proposals = _proposals_nm(basis, wavelength_nm, count)
    factor = jnp.sqrt(lin.response.grid.pixel_area / field.energy())
    precision = eps(field.data)
    output_norm = factor * jnp.linalg.norm(lin.response.e_nom[0])

    def compare(command_nm):
        phase = (2 * np.pi / wavelength_nm) * jnp.tensordot(command_nm, basis.B, 1)
        moved = Field(field.data * jnp.exp(1j * phase), field.grid, field.plane)
        exact, _ = path.propagate(moved)
        tangent = jnp.tensordot(command_nm, lin.response.G[0], 1)
        residual = factor * jnp.linalg.norm(
            exact.data - lin.response.e_nom[0] - tangent
        )
        floor = (
            (basis.n_modes + 2)
            * precision
            * (output_norm + factor * jnp.linalg.norm(tangent))
        )
        bound = remainder_bound(lin, path, field, basis, command_nm)
        return residual, floor, bound, lin.response.remainder.bound(command_nm)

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
    for path, field, wavelength_nm in _node_paths(name):
        ratio = _check_phase_remainder(path, field, wavelength_nm, 1000, 16)
        vv_record(ratio, wavelength_nm=wavelength_nm)
        record_property(
            f"max_residual_over_bound_at_{wavelength_nm:g}_nm", float(ratio)
        )


def _dense_gain(forward, shape, dtype):
    size = int(np.prod(shape))
    columns = jnp.eye(size, dtype=dtype).reshape(size, *shape)
    matrix = np.asarray(jax.vmap(forward)(columns), dtype=np.complex128).reshape(
        size, -1
    )
    return float(np.linalg.svd(matrix, compute_uv=False)[0])


def _power_gain(forward, shape):
    rng = np.random.default_rng(118)
    starts = jnp.asarray(
        np.stack(
            [rng.normal(size=shape) + 1j * rng.normal(size=shape) for _ in range(3)]
        )
    )
    transpose = jax.linear_transpose(forward, starts[0])

    def step(_, u):
        adjoint = jnp.conj(transpose(jnp.conj(forward(u)))[0])
        return adjoint / jnp.linalg.norm(adjoint)

    def estimate_from(start):
        v = start / jnp.linalg.norm(start)
        v = jax.lax.fori_loop(0, 32, step, v)
        return jnp.linalg.norm(forward(v)) / jnp.linalg.norm(v)

    estimates = jax.lax.map(estimate_from, starts)
    return float(jnp.max(estimates))


def _check_path_gain(path, field, wavelength_nm):
    lin = path.linearize(field, _modes(field.grid), wavelength_nm=wavelength_nm)
    assert lin.response.remainder.bounded
    area_ratio = jnp.sqrt(lin.response.grid.pixel_area / field.grid.pixel_area)

    def forward(data):
        moved = Field(data, field.grid, field.plane)
        return path.propagate(moved)[0].data * area_ratio

    shape = field.data.shape
    roundoff = 4 * eps(field.data)
    if field.data.size <= 256:
        estimate = _dense_gain(forward, shape, field.data.dtype)
        roundoff += field.data.size * np.finfo(np.float64).eps
    else:
        estimate = _power_gain(forward, shape)
    gain = float(lin.response.remainder.path_gain)
    assert 0 < estimate <= gain * (1 + roundoff), (
        f"estimated norm {estimate:.7g}, declared gain {gain:.7g}"
    )
    return estimate, gain


@vv.case("linearization", "code-verification", basis="floating-point")
@pytest.mark.parametrize(
    "name",
    [
        *PATHS,
        pytest.param(8, id="underdeclared"),
        pytest.param(9, id="underdeclared-9"),
    ],
)
def test_declared_path_gain(name, vv_record, record_property):
    """Measure the gain in energy coordinates with an SVD or power iteration.

    Any unit vector gives a lower bound, even before convergence. Four
    roundings cover the two norm evaluations, area scaling and final division.
    The dense case also allows matrix-size-scaled float64 SVD roundoff.

    Args:
        name: Path family, or the pupil size of an underdeclared mutant.
        vv_record: Recorder of the estimated and declared operator norms.
        record_property: Recorder for the JUnit report.
    """
    if isinstance(name, int):

        class LowDeclaration(SampledOptic):
            field_linear = True
            preserves_spectrum = True
            norm_bound = 1.0005

        grid = PixelGrid.pupil(name)
        field = Field(jnp.ones(grid.shape), grid, PlaneKind.PUPIL)
        transmission = jnp.ones(field.grid.shape).at[0, 0].set(1.001)
        op = LowDeclaration(transmission, field.grid, field.plane)
        path = OpticalPath((Stage("amplify", op),))
        with pytest.raises(AssertionError, match=r"1\.001"):
            _check_path_gain(path, field, 500.0)
        return
    for path, field, wavelength_nm in _node_paths(name):
        estimate, gain = _check_path_gain(path, field, wavelength_nm)
        vv_record(estimate, declared=gain, wavelength_nm=wavelength_nm)
        record_property(f"estimated_norm_at_{wavelength_nm:g}_nm", float(estimate))
        record_property(f"declared_gain_at_{wavelength_nm:g}_nm", float(gain))


def _norm_owners():
    root = Path(files("physicaloptix"))
    for source in sorted(root.rglob("*.py")):
        # Import only modules that mention the declaration. This avoids optional
        # renderers and other modules unrelated to the operator contract.
        if "norm_bound" not in source.read_text(encoding="utf-8"):
            continue
        parts = source.relative_to(root).with_suffix("").parts
        if parts[-1] == "__init__":
            parts = parts[:-1]
        module = import_module(".".join(("physicaloptix", *parts)))
        for cls in vars(module).values():
            if (
                isinstance(cls, type)
                and cls.__module__ == module.__name__
                and "norm_bound" in vars(cls)
            ):
                yield cls


def _norm_cases(grid):
    plane = PlaneKind.PUPIL
    shape = grid.shape
    n = shape[0]
    yy, xx = jnp.indices(shape)
    mode = ModeBasis(jnp.ones((1, *shape)), jnp.array([1.5]))
    split = BeamSplitter.energy(0.25, plane=plane, grid=grid)

    def focus(size, pitch, **kwargs):
        return Fraunhofer(
            grid,
            PixelGrid.focal(size, pitch, TEST_FRAME),
            on_undersampled="record",
            **kwargs,
        )

    def masks():
        for transform in (FullBandFraunhofer(grid, TEST_FRAME, 2), focus(6, 0.5)):
            u = grid_axis(transform.grid_out)
            x, y = np.meshgrid(u, u)
            rng = np.random.default_rng(1)
            for transmission in (
                np.hypot(x, y) > 1.5,
                rng.uniform(0, 1, x.shape)
                * np.exp(1j * rng.uniform(0, 2 * np.pi, x.shape)),
                np.exp(2j * np.arctan2(y, x)),
                np.full(x.shape, 2.0),
                np.zeros(x.shape),
            ):
                mask = FocalPlaneMask(transform, jnp.asarray(transmission))
                yield mask
                if isinstance(transform, Fraunhofer):
                    for ratio in (0.5, 0.8, 1.0, 1.13):
                        nm = TEST_FRAME.reference_wavelength_nm * ratio
                        yield WindowMask(mask).at_wavelength(nm)

    return {
        Stage: lambda: (Stage("focus", FullBandFraunhofer(grid, TEST_FRAME, 2)),),
        BeamSplitter: lambda: (split,),
        SplitterPort: lambda: (
            SplitterPort(split, "transmit"),
            SplitterPort(split, "reflect"),
        ),
        CoordinateInversion: lambda: (CoordinateInversion(grid, axis="x"),),
        SampledOptic: lambda: (SampledOptic(0.2 * (1 + xx + yy), grid, plane),),
        CentroidStop: lambda: (
            CentroidStop((1 + xx + yy) / 7, (xx - 1.5) / 4, (1.5 - yy) / 4),
        ),
        PlacedStop: lambda: (
            PlacedStop(
                demo_outline(),
                Placement(shift_m=(0.4, -0.3), frame="pupil", clock_rad=0.1),
                grid,
                pupil_diameter_m=STOP_D,
            ),
        ),
        PhaseScreen: lambda: (PhaseScreen(mode, grid, wavelength_nm=500.0),),
        SampledPhaseScreen: lambda: (
            SampledPhaseScreen(100.0 * xx, grid, wavelength_nm=500.0),
        ),
        DispersiveScreen: lambda: (
            DispersiveScreen(
                mode, [[0.2 + 0.1j, -0.1 + 0.2j]], [400, 600], grid, wavelength_nm=400
            ),
        ),
        Fraunhofer: lambda: tuple(
            focus(m, pitch)
            for m, pitch in ((n, 1.0), (2 * n, 0.5), (2, 2.0), (5, 0.37), (3, 2.5))
        ),
        WindowedFraunhofer: lambda: (
            WindowedFraunhofer(focus(2 * n, 0.5)),
            WindowedFraunhofer(focus(2 * n, 0.5), ((1, 3), (0, 3))),
        ),
        FullBandFraunhofer: lambda: tuple(
            FullBandFraunhofer(grid, TEST_FRAME, q) for q in (1, 2)
        ),
        FocalPlaneMask: masks,
        MultiScaleVortex: lambda: (
            MultiScaleVortex.build(charge=2, npup=n, q=8, window_size=4),
        ),
        Fresnel: lambda: tuple(
            Fresnel(
                grid,
                distance_m=distance,
                beam_diameter_m=0.01,
                wavelength_nm=500,
                method=method,
                on_undersampled="record",
            )
            for method in ("fresnel", "exact")
            for distance in (0.5, -3.0)
        ),
    }


@pytest.mark.parametrize("cls", list(_norm_owners()), ids=lambda cls: cls.__name__)
def test_declared_stage_norm(cls):
    """Measure the complete represented operator in weighted pixel coordinates."""
    if cls in (LinearStage, ChromaticTable):
        assert cls.norm_bound is None
        return
    grid = PixelGrid.pupil(4)
    cases = _norm_cases(grid)
    assert cls in cases, f"add a norm case for {cls.__module__}.{cls.__name__}"
    for stage in cases[cls]():
        if cls is Stage:
            bound, op = stage.norm_bound, stage.op
        else:
            bound, op = stage_norm_bound(stage), stage

        def weighted_forward(data, op=op):
            out = apply(op, Field(data, grid, PlaneKind.PUPIL))
            fields = out.values() if isinstance(out, dict) else (out,)
            return jnp.concatenate(
                [
                    f.data.ravel() * jnp.sqrt(f.grid.pixel_area / grid.pixel_area)
                    for f in fields
                ]
            )

        estimate = _dense_gain(weighted_forward, grid.shape, complex)
        assert bound is not None
        assert estimate <= float(bound) * (1 + 1e-6)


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
    bound = float(lin.response.remainder.bound(drift_nm))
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
        assert model.response.remainder.bounded
        assert float(model.response.remainder.path_gain) <= np.nextafter(
            np.float32(1), np.float32(2)
        )
    assert float(model.response.remainder.path_gain) >= gain
    assert model.field(step, tolerance=0)[1] != 0
    bound = remainder_bound(model, path, field, None if named else basis, step)
    assert float(bound) >= gain * abs(np.expm1(0.1j) - 0.1j)


@pytest.mark.parametrize("case", ["inexact-trap", "maximum"])
def test_two_stop_gain(case):
    grid = PixelGrid.pupil(2)
    field = Field(jnp.full(grid.shape, 0.25), grid, PlaneKind.PUPIL)
    basis = ModeBasis(jnp.ones((1, *grid.shape)), jnp.zeros(1))
    maximum = float(jnp.finfo(field.data.real.dtype).max)
    gains = (0.5, 2.0) if case == "inexact-trap" else (2.0, maximum / 2)
    path = OpticalPath(
        tuple(
            Stage(str(i), SampledOptic(jnp.full(grid.shape, gain), grid, field.plane))
            for i, gain in enumerate(gains)
        )
    )
    with localcontext() as context:
        context.traps[Inexact] = case == "inexact-trap"
        model = path.linearize(field, basis, wavelength_nm=500.0)
    assert model.response.remainder.bounded
    if case == "maximum":
        assert float(model.response.remainder.path_gain) == maximum
    else:
        assert 1 <= float(model.response.remainder.path_gain) <= 1 + eps(field.data)


@pytest.mark.parametrize(("port", "power"), [("transmit", 0.81), ("reflect", 0.96)])
def test_gain_behind_a_filter_is_that_of_its_brightest_wavelength(port, power):
    """Fails if a bound that holds for every wavelength is that of a darker one."""
    grid, nodes = PixelGrid.pupil(4), jnp.array([500.0, 600.0])
    rule = Quadrature((Band(500, 600),), nodes[None], jnp.full((1, 2), 50.0))
    field = Field(jnp.ones((2, *grid.shape)), grid, PlaneKind.PUPIL, rule)
    split = BeamSplitter.dichroic(
        wavelengths_nm=nodes,
        transmittance=[0.04, 0.81],
        grid=grid,
        plane=PlaneKind.PUPIL,
    )
    side = SplitterPort(split, port)
    np.testing.assert_allclose(side.norm_bound, power**0.5, rtol=1e-12)
    screen = PhaseScreen(
        ModeBasis(jnp.ones((1, *grid.shape)), jnp.zeros(1)), grid, wavelength_nm=500.0
    )
    path = OpticalPath((Stage("filter", side), Stage("command", screen)))
    model = path.linearize(field, wavelengths_nm=nodes, perturbation_stage="command")
    assert model.response.remainder.bounded
    np.testing.assert_allclose(
        model.response.remainder.path_gain, power**0.5, rtol=1e-12
    )


def test_reordered_wavelength_planes_are_unbounded():
    class ReverseNodes(LinearStage):
        field_linear = True
        norm_bound = 1.0
        plane: ClassVar = PlaneKind.FOCAL

        def __call__(self, field):
            return Field(field.data[::-1], field.grid, field.plane, field.spectrum)

    grid = PixelGrid.focal(2, 1.0, TEST_FRAME)
    nodes = jnp.array([400.0, 800.0])
    rule = Quadrature((Band(400, 800),), nodes[None], jnp.ones((1, 2)))
    amplitudes = jnp.array([1.0, 100.0])[:, None, None]
    field = Field(amplitudes * jnp.ones(grid.shape), grid, PlaneKind.FOCAL, rule)
    basis = ModeBasis(jnp.ones((1, *grid.shape)), jnp.zeros(1))
    path = OpticalPath((Stage("reverse", ReverseNodes()),))
    model = path.linearize(field, basis, wavelengths_nm=nodes)
    prediction, word = model.field(jnp.ones(1), tolerance=0.0002)
    # The 400 nm output comes from a 100-fold brighter plane at 800 nm.
    exact = 100 * np.exp(2j * np.pi / 800)
    assert abs(exact - complex(prediction[0, 0, 0])) > 0.0002
    assert word == NO_LINEAR_BOUND
    assert not model.response.remainder.bounded
