"""The planner of exact rewrites, and the exact phasor chain and ramps.

Every rewrite in ``REWRITES`` is compared with the unplanned stage it replaces on
randomized small cases (a generated test per registry entry, plus a registry test that
fails when an entry has no case): forward value to round-off and the real-pairing
adjoint of the planned forward. The stamps are tested separately: a plan refuses when a
concrete leaf no longer satisfies what it froze, and does not when the structure holds.
"""

import os
import subprocess
import sys
from dataclasses import replace
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import TEST_FRAME
from hwoutils.testing import ulps
from hypothesis import given, settings
from hypothesis import strategies as st
from optixstuff.grids import PixelGrid

from physicaloptix.core import ChromaticTable, Field, PlaneKind
from physicaloptix.core.grid import grid_axis
from physicaloptix.core.stage import apply, inner
from physicaloptix.elements import (
    Element,
    FocalPlaneMask,
    MaskModes,
    ParametricFocalMask,
    SampledOptic,
    SampledPhaseScreen,
    mask_basis,
    mask_window,
    select_mask_transform,
)
from physicaloptix.path import OpticalPath, Stage
from physicaloptix.plan import REWRITES, PlanDomain, plan
from physicaloptix.sources import PointSource
from physicaloptix.transforms import Fraunhofer, WindowedFraunhofer, fullband

X64 = jax.config.jax_enable_x64
ROUNDOFF = 1e-12 if X64 else 1e-5
ADJOINT_TOL = 1e-11 if X64 else 1e-5
NPUP = 16
OVERSAMPLE = 2
SHIFT_BOUND = 3.0


def _complex(rng, *shape):
    return jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))


def _field(pupil, seed=1):
    return Field(
        _complex(np.random.default_rng(seed), *pupil.shape), pupil, PlaneKind.PUPIL
    )


def _case_prune_mask_rows(rng):
    """A full-band FFT mask with a few random varying rows and random constant rows."""
    pupil = PixelGrid.pupil(NPUP)
    window = mask_window(pupil, OVERSAMPLE, frame=TEST_FRAME)
    transform = select_mask_transform(pupil, window, OVERSAMPLE, "fft")
    n = window.shape[0]
    values = np.ones((n, n)) * rng.uniform(0.1, 1.0, size=(n, 1))
    rows = rng.choice(n, size=int(rng.integers(1, 8)), replace=False)
    values[rows] = rng.uniform(0.1, 1.0, size=(len(rows), n))
    mask = FocalPlaneMask(transform, jnp.asarray(values))
    return OpticalPath((Stage("mask", mask),)), pupil, PlanDomain()


def _case_prune_parametric_mask_rows(rng, *, opd):
    path, pupil, domain = _case_prune_mask_rows(rng)
    mask = path.stage("mask")
    wavelength_nm = TEST_FRAME.reference_wavelength_nm
    wavelengths_nm = (wavelength_nm,)
    axis = grid_axis(mask.transform.grid_out.to_arcsec(wavelength_nm))
    # The spline support spans more rows than the design can vary on.
    modes = MaskModes(half_width_arcsec=0.36, radial=2, tensor_per_axis=2, opd=opd)
    basis = mask_basis(modes, (axis,), wavelengths_nm, dtype=mask.transmission.dtype)
    mask = ParametricFocalMask(
        ChromaticTable((mask,), wavelengths_nm),
        basis,
        amplitude=rng.normal(0, 0.05, basis.size),
        opd_nm=rng.normal(0, 20.0, basis.size) if opd else None,
    )
    return OpticalPath((Stage("mask", mask),)), pupil, domain


def _design_rows_only(mask):
    ops = tuple(replace(op, row_plan=op.varying_rows()) for op in mask.design.ops)
    return replace(mask, design=replace(mask.design, ops=ops))


def _mft_path(rng, stop=False, shift=None):
    """An optional shifted compact stop, a phase screen and an achromatic MFT."""
    pupil = PixelGrid.pupil(32)
    focal = PixelGrid.regular((12, 12), 0.03, "arcsec").to_lod(
        TEST_FRAME.reference_wavelength_nm, TEST_FRAME
    )
    stages = []
    if stop:
        values = np.zeros((32, 32))
        r0, c0 = rng.integers(4, 10, size=2)
        h, w = rng.integers(8, 16, size=2)
        values[r0 : r0 + h, c0 : c0 + w] = rng.uniform(0.2, 1.0, size=(h, w))
        stages.append(
            Stage(
                "stop",
                SampledOptic(
                    jnp.asarray(values), pupil, PlaneKind.PUPIL, shift_px=shift
                ),
            )
        )
        opd = jnp.asarray(rng.normal(size=(32, 32)) * 20.0)
        stages.append(
            Stage("screen", SampledPhaseScreen(opd, pupil, wavelength_nm=500.0))
        )
    stages.append(Stage("mft", Fraunhofer(pupil, focal, on_undersampled="record")))
    return OpticalPath(tuple(stages)), pupil


def _case_cache_kernels(rng):
    path, pupil = _mft_path(rng)
    return path, pupil, PlanDomain()


def _case_window_mft(rng):
    shift = jnp.asarray(rng.uniform(-2.5, 2.5, size=2))
    path, pupil = _mft_path(rng, stop=True, shift=shift)
    return path, pupil, PlanDomain(SHIFT_BOUND)


CASES = {
    "prune_mask_rows": {
        "plain": _case_prune_mask_rows,
        "amplitude": partial(_case_prune_parametric_mask_rows, opd=False),
        "amplitude-and-opd": partial(_case_prune_parametric_mask_rows, opd=True),
    },
    "cache_kernels": {"achromatic": _case_cache_kernels},
    "window_mft": {"shifted-stop": _case_window_mft},
}
REWRITE_CASES = [
    pytest.param(name, build_case, id=f"{name}-{variant}")
    for name, variants in CASES.items()
    for variant, build_case in variants.items()
]


def _through(name, path, domain):
    """The path after the registry up to ``name``, and whether ``name`` acted."""
    stages, changed = list(path.stages), False
    for rewrite in list(REWRITES)[: list(REWRITES).index(name) + 1]:
        new = REWRITES[rewrite](stages, domain)
        changed = any(a.op is not b.op for a, b in zip(new, stages, strict=True))
        stages = new
    return OpticalPath(tuple(stages)), changed


def _apply(path, grid):
    return lambda data: path.propagate(Field(data, grid, PlaneKind.PUPIL))[0].data


def test_every_rewrite_has_a_case():
    """A rewrite cannot be registered without a generated test."""
    assert set(CASES) == set(REWRITES)


class TestRewrites:
    """Fails if a registered rewrite changes the planned forward beyond round-off,
    does nothing on the structure it declares, or loses its real-pairing adjoint.
    """

    @pytest.mark.parametrize(("name", "build_case"), REWRITE_CASES)
    @settings(max_examples=10, deadline=None)
    @given(seed=st.integers(0, 2**16))
    def test_forward_equals_the_unplanned_path(self, name, build_case, seed):
        """The planned forward equals the unplanned one to ``ROUNDOFF`` of its peak.

        Fails if a parametric row plan drops rows that only the modes vary on.

        Args:
            name: Registered rewrite.
            build_case: Builder for the rewrite variant.
            seed: Seed of the random case.
        """
        rng = np.random.default_rng(seed)
        path, grid, domain = build_case(rng)
        planned, changed = _through(name, path, domain)
        assert changed
        data = _complex(rng, *grid.shape)
        wavelength_nm = TEST_FRAME.reference_wavelength_nm
        want = _apply(path.at_wavelength(wavelength_nm), grid)(data)
        got = _apply(planned.at_wavelength(wavelength_nm), grid)(data)
        assert float(jnp.abs(got - want).max()) <= ROUNDOFF * float(jnp.abs(want).max())
        mask = path.stages[0].op
        if isinstance(mask, ParametricFocalMask):
            with pytest.raises(eqx.EquinoxRuntimeError, match="outside the row plan"):
                jax.block_until_ready(_design_rows_only(mask).prepare("mask"))

    @pytest.mark.parametrize(("name", "build_case"), REWRITE_CASES)
    @settings(max_examples=10, deadline=None)
    @given(seed=st.integers(0, 2**16))
    def test_declared_adjoints_pair_with_the_planned_forward(
        self, name, build_case, seed
    ):
        """``<v, T u> = <T^H v, u>`` for the planned forward ``T``, with ``T^H`` the
        chain of the stages' own declared adjoints (the pruned mask, the windowed
        transform and the sampled stop), not a transpose JAX derives from ``T``.

        Args:
            name: Registered rewrite.
            build_case: Builder for the rewrite variant.
            seed: Seed of the random case.
        """
        rng = np.random.default_rng(seed)
        path, grid, domain = build_case(rng)
        planned, changed = _through(name, path, domain)
        assert changed
        planned = planned.prepare().at_wavelength(TEST_FRAME.reference_wavelength_nm)
        u = Field(_complex(rng, *grid.shape), grid, PlaneKind.PUPIL)
        fields = [u]
        for stage in planned.stages:
            fields.append(apply(stage.op, fields[-1]))
        out = fields[-1]
        v = Field(_complex(rng, *out.data.shape), out.grid, out.plane)
        back = v
        for stage, entering in zip(planned.stages[::-1], fields[-2::-1], strict=True):
            back = stage.op.adjoint(back, template=entering)
        defect = abs(inner(v, out) - inner(back, u))
        norm = jnp.sqrt(jnp.real(inner(u, u)) * jnp.real(inner(v, v)))
        assert float(defect / norm) < ADJOINT_TOL

    @settings(max_examples=10, deadline=None)
    @given(seed=st.integers(0, 2**16))
    def test_pruned_mask_derivative_in_the_transmission_equals_the_unplanned_one(
        self, seed
    ):
        """The forward and reverse derivatives of the pruned mask in every entry of its
        transmission (also the entries of the rows it prunes) equal those of the Babinet
        form: the ``mask`` tangent branch of the pruned operator's custom derivative.

        Args:
            seed: Seed of the random case.
        """
        rng = np.random.default_rng(seed)
        path, grid, domain = _case_prune_mask_rows(rng)
        planned = plan(path, domain)
        assert planned.stage("mask").row_plan is not None
        data = _complex(rng, *grid.shape)
        t = path.stage("mask").transmission
        dt = jnp.asarray(rng.normal(size=t.shape))
        weight = _complex(rng, *grid.shape)

        def run(model):
            def out(values):
                moved = eqx.tree_at(
                    lambda p: p.stage("mask").transmission, model, values
                )
                return _apply(moved, grid)(data)

            primal, tangent = jax.jvp(out, (t,), (dt,))
            cotangent = jax.vjp(out, t)[1](weight)[0]
            return primal, tangent, cotangent

        for got, want in zip(run(planned), run(path), strict=True):
            scale = float(jnp.abs(want).max())
            assert (
                float(jnp.abs(got - want).max()) <= 1e-10 * scale
                if X64
                else (float(jnp.abs(got - want).max()) <= 1e-4 * scale)
            )


class TestStamps:
    """Fails if a plan outlives a leaf it froze without an error, or refuses a change
    that keeps the structure it froze.
    """

    @staticmethod
    def _mask_plan():
        path, grid, _ = _case_prune_mask_rows(np.random.default_rng(0))
        return path, plan(path), grid

    def test_plan_sets_the_modes_it_declares(self):
        """The mask carries a row plan, the MFT a window, the stop a box and bound."""
        assert self._mask_plan()[1].stage("mask").row_plan is not None
        path, _, domain = _case_window_mft(np.random.default_rng(0))
        planned = plan(path, domain)
        assert isinstance(planned.stage("mft"), WindowedFraunhofer)
        assert planned.stage("stop").box is not None
        assert planned.stage("stop").shift_bound_px == SHIFT_BOUND

    def test_a_new_varying_row_is_refused(self):
        """A constant row of the mask that gains a variation makes the plan raise."""
        _, planned, grid = self._mask_plan()
        values = np.asarray(planned.stage("mask").transmission).copy()
        flat = np.flatnonzero(np.all(values == values[:, :1], axis=1))[0]
        values[flat, 3] += 0.25
        stale = eqx.tree_at(
            lambda p: p.stage("mask").transmission, planned, jnp.asarray(values)
        )
        for run in (
            lambda: _apply(stale, grid)(jnp.ones(grid.shape, complex)),
            lambda: eqx.filter_jit(_apply(stale, grid))(jnp.ones(grid.shape, complex)),
            lambda: jax.grad(
                lambda t: jnp.sum(
                    jnp.abs(
                        _apply(
                            eqx.tree_at(
                                lambda p: p.stage("mask").transmission, stale, t
                            ),
                            grid,
                        )(jnp.ones(grid.shape, complex))
                    )
                )
            )(jnp.asarray(values)),
        ):
            with pytest.raises(RuntimeError, match="outside the row plan"):
                run()

    def test_new_values_on_the_same_structure_are_used(self):
        """Changed values in the planned rows give the unplanned answer for them."""
        path, planned, grid = self._mask_plan()
        mask = planned.stage("mask")
        rows = np.asarray(planned.stage("mask").row_plan)
        values = np.asarray(mask.transmission).copy()
        values[rows] *= 0.5
        new = jnp.asarray(values)
        data = _complex(np.random.default_rng(1), *grid.shape)
        fresh = eqx.tree_at(lambda p: p.stage("mask").transmission, path, new)
        stale = eqx.tree_at(lambda p: p.stage("mask").transmission, planned, new)
        want, got = _apply(fresh, grid)(data), _apply(stale, grid)(data)
        assert float(jnp.abs(got - want).max()) <= ROUNDOFF * float(jnp.abs(want).max())

    def test_a_stop_that_leaves_the_window_is_refused(self):
        """A stop with support outside the window raises; new values inside do not."""
        path, grid, domain = _case_window_mft(np.random.default_rng(3))
        planned = plan(path, domain)
        stop = np.asarray(planned.stage("stop").transmission)
        data = jnp.ones(grid.shape, complex)
        wide = eqx.tree_at(
            lambda p: p.stage("stop").transmission, planned, jnp.ones_like(stop)
        )
        with pytest.raises(RuntimeError, match="outside the support box"):
            _apply(wide, grid)(data)
        with pytest.raises(RuntimeError, match="outside the support box"):
            eqx.filter_jit(_apply(wide, grid))(data)
        scaled = eqx.tree_at(
            lambda p: p.stage("stop").transmission, planned, jnp.asarray(stop * 0.5)
        )
        _apply(scaled, grid)(data)

    def test_a_shift_beyond_the_bound_is_refused(self):
        """A concrete shift larger than the bound raises when planning; a shift set
        beyond it afterwards raises when the path runs, also under ``jit`` and ``grad``.
        """
        path, grid = _mft_path(
            np.random.default_rng(0), stop=True, shift=jnp.asarray([3.0, 0.0])
        )
        with pytest.raises(ValueError, match="shift_bound_px"):
            plan(path, PlanDomain(2.0))
        path, grid, domain = _case_window_mft(np.random.default_rng(0))
        planned = plan(path, domain)
        data = jnp.ones(grid.shape, complex)

        def run(shift):
            moved = eqx.tree_at(lambda p: p.stage("stop").shift_px, planned, shift)
            return jnp.sum(jnp.abs(_apply(moved, grid)(data)))

        far = jnp.asarray([SHIFT_BOUND + 0.5, 0.0])
        for call in (run, eqx.filter_jit(run), jax.grad(run)):
            with pytest.raises(RuntimeError, match="exceeds the bound"):
                call(far)
        run(jnp.asarray([SHIFT_BOUND - 0.5, 0.2]))

    def test_the_stop_shift_differentiates_exactly_inside_the_bound(self):
        """The planned gradient in the stop shift equals the unplanned one."""
        path, grid, domain = _case_window_mft(np.random.default_rng(1))
        planned = plan(path, domain)
        data = _complex(np.random.default_rng(2), *grid.shape)

        def loss(model, shift):
            moved = eqx.tree_at(lambda p: p.stage("stop").shift_px, model, shift)
            return jnp.sum(jnp.abs(_apply(moved, grid)(data)) ** 2)

        shift = jnp.asarray([0.7, -1.1])
        want = jax.grad(lambda s: loss(path, s))(shift)
        got = jax.grad(lambda s: loss(planned, s))(shift)
        np.testing.assert_allclose(got, want, rtol=1e-9 if X64 else 1e-3)

    def test_a_stale_plan_is_poisoned_when_errors_return_nan(self):
        """Under ``EQX_ON_ERROR=nan`` (errors do not raise) a stale plan returns NaN
        instead of a plausible wrong value, for both the mask row plan and the stop box.
        The checks guard a float scalar, because that mode poisons only inexact arrays
        (an integer index comes back as its maximum, a silent wrong gather). Equinox
        reads the variable at import, so the check runs in one child process that
        goes stale in both leaves (one process, not one per leaf, to pay the import
        once).
        """
        script = """
import equinox as eqx
import jax.numpy as jnp
import numpy as np
from test_exact_speed import TestStamps, _apply, _case_window_mft
from physicaloptix.plan import plan

_, planned, grid = TestStamps._mask_plan()
values = np.asarray(planned.stage("mask").transmission).copy()
flat = np.flatnonzero(np.all(values == values[:, :1], axis=1))[0]
values[flat, 3] += 0.25
stale = eqx.tree_at(
    lambda p: p.stage("mask").transmission, planned, jnp.asarray(values)
)
path, stop_grid, domain = _case_window_mft(np.random.default_rng(3))
stop_planned = plan(path, domain)
stop = stop_planned.stage("stop").transmission
stop_stale = eqx.tree_at(
    lambda p: p.stage("stop").transmission, stop_planned, jnp.ones_like(stop)
)
for kind, bad_model, good_model, g in (
    ("mask", stale, planned, grid),
    ("stop", stop_stale, stop_planned, stop_grid),
):
    data = jnp.ones(g.shape, complex)
    bad, good = _apply(bad_model, g)(data), _apply(good_model, g)(data)
    assert bool(jnp.all(jnp.isnan(bad))), kind + ": stale plan not poisoned"
    assert bool(jnp.all(jnp.isfinite(good))), kind + ": valid plan poisoned"
print("poisoned")
"""
        env = dict(os.environ, EQX_ON_ERROR="nan")
        env["PYTHONPATH"] = os.pathsep.join(sys.path)
        run = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert "poisoned" in run.stdout, run.stderr[-2000:]

    def test_a_differentiated_stop_transmission_is_refused(self):
        """The transmission of a stop that fixed a window does not differentiate."""
        path, grid, domain = _case_window_mft(np.random.default_rng(1))
        planned = plan(path, domain)
        data = jnp.ones(grid.shape, complex)

        def loss(t):
            moved = eqx.tree_at(lambda p: p.stage("stop").transmission, planned, t)
            return jnp.sum(jnp.abs(_apply(moved, grid)(data)))

        with pytest.raises(ValueError, match="frozen by the plan"):
            jax.grad(loss)(planned.stage("stop").transmission)

    def test_an_unbounded_shifted_stop_is_not_windowed(self):
        """Without a bound the shifted stop stays out of the window (full sum)."""
        path, _, _ = _case_window_mft(np.random.default_rng(0))
        planned = plan(path)
        assert planned.stage("mft").window == ((0, 32), (0, 32))

    def test_a_prepared_path_equals_the_unprepared_fold_in_value_and_shift_gradient(
        self,
    ):
        """``propagate`` hoists the stop shift; the value and the shift gradient equal
        the fold of the stages as written, which interpolates the stop where it stands.
        """
        path, grid, _ = _case_window_mft(np.random.default_rng(4))
        data = _complex(np.random.default_rng(5), *grid.shape)

        def fold(model, shift):
            model = eqx.tree_at(lambda p: p.stage("stop").shift_px, model, shift)
            field = Field(data, grid, PlaneKind.PUPIL)
            for stage in model.stages:
                field = apply(stage.op, field)
            return field.data

        def prepared(model, shift):
            model = eqx.tree_at(lambda p: p.stage("stop").shift_px, model, shift)
            return model.propagate(Field(data, grid, PlaneKind.PUPIL))[0].data

        shift = jnp.asarray([0.7, -1.1])
        want, got = fold(path, shift), prepared(path, shift)
        assert float(jnp.abs(got - want).max()) <= ROUNDOFF * float(jnp.abs(want).max())
        assert path.prepare().stage("stop").shift_px is None

        def loss(fn):
            return lambda s: jnp.sum(jnp.abs(fn(path, s)) ** 2)

        np.testing.assert_allclose(
            jax.grad(loss(prepared))(shift),
            jax.grad(loss(fold))(shift),
            rtol=1e-9 if X64 else 1e-3,
        )


class TestReplanning:
    """Fails if planning an already planned path keeps a mode of a stage the new
    domain declares free, or leaves a window resting on a stop that no longer limits it.
    """

    def test_a_mask_newly_declared_free_loses_its_row_plan(self):
        """The second plan clears the row plan, so the mask can be fitted: a constant
        row that gains a variation gives the unplanned answer, not the guard error.
        """
        path, planned, grid = TestStamps._mask_plan()
        assert planned.stage("mask").row_plan is not None
        again = plan(planned, PlanDomain(free=("mask",)))
        assert again.stage("mask").row_plan is None
        values = np.asarray(planned.stage("mask").transmission).copy()
        values[np.flatnonzero(np.all(values == values[:, :1], axis=1))[0], 3] += 0.25

        def edited(model):
            return eqx.tree_at(
                lambda p: p.stage("mask").transmission, model, jnp.asarray(values)
            )

        data = _complex(np.random.default_rng(1), *grid.shape)
        want, got = _apply(edited(path), grid)(data), _apply(edited(again), grid)(data)
        assert float(jnp.abs(got - want).max()) <= ROUNDOFF * float(jnp.abs(want).max())

    def test_a_stop_newly_declared_free_loses_its_box_and_can_be_fitted(self):
        """The second plan clears box and shift bound of the stop and widens the window,
        and the stop transmission differentiates to the unplanned gradient.
        """
        path, grid, domain = _case_window_mft(np.random.default_rng(1))
        planned = plan(path, domain)
        assert planned.stage("stop").box is not None
        again = plan(planned, PlanDomain(SHIFT_BOUND, free=("stop",)))
        stop = again.stage("stop")
        assert stop.box is None
        assert stop.shift_bound_px is None
        assert again.stage("mft").window == ((0, 32), (0, 32))
        data = _complex(np.random.default_rng(2), *grid.shape)

        def grad(model):
            def loss(t):
                moved = eqx.tree_at(lambda p: p.stage("stop").transmission, model, t)
                return jnp.sum(jnp.abs(_apply(moved, grid)(data)) ** 2)

            return jax.grad(loss)(path.stage("stop").transmission + 0.1)

        want = grad(path)
        np.testing.assert_allclose(
            grad(again),
            want,
            rtol=0,
            atol=(1e-9 if X64 else 1e-4) * float(jnp.abs(want).max()),
        )

    def test_dropping_the_shift_bound_unfreezes_a_shifted_stop(self):
        """A plan without a bound leaves a shifted stop out of the window, so replanning
        a bounded plan without one clears the stop's modes and the window.
        """
        path, _, domain = _case_window_mft(np.random.default_rng(1))
        again = plan(plan(path, domain))
        assert again.stage("stop").box is None
        assert again.stage("stop").shift_bound_px is None
        assert again.stage("mft").window == ((0, 32), (0, 32))

    def test_replanning_equals_planning_from_the_definition(self):
        """``plan(plan(p, d1), d2)`` has the modes of ``plan(p, d2)``."""
        path, _, domain = _case_window_mft(np.random.default_rng(1))
        twice = plan(plan(path, domain), PlanDomain(4.0))
        once = plan(path, PlanDomain(4.0))
        for name in ("stop", "mft"):
            assert getattr(twice.stage(name), "box", None) == getattr(
                once.stage(name), "box", None
            )
        assert twice.stage("mft").window == once.stage("mft").window
        assert twice.stage("stop").shift_bound_px == once.stage("stop").shift_bound_px


class TestPreparedState:
    """Fails if a path that was prepared keeps a verdict on leaves it has since lost, or
    an unshifted frozen stop accepts a shift the window does not cover.
    """

    @pytest.mark.parametrize("order", ["plan_then_prepare", "prepare_then_plan"])
    def test_a_stop_widened_after_preparing_is_refused(self, order):
        """Widening the stop of a prepared planned path raises, in either order of
        ``plan`` and ``prepare``, instead of returning the truncated field.

        Args:
            order: Which of ``plan`` and ``prepare`` runs first.
        """
        path, grid, domain = _case_window_mft(np.random.default_rng(3))
        planned = (
            plan(path, domain).prepare()
            if order == "plan_then_prepare"
            else plan(path.prepare(), domain)
        )
        stop = planned.stage("stop").transmission
        wide = eqx.tree_at(
            lambda p: p.stage("stop").transmission, planned, jnp.ones_like(stop)
        )
        data = jnp.ones(grid.shape, complex)
        with pytest.raises(RuntimeError, match="outside the support box"):
            _apply(wide, grid)(data)
        _apply(planned, grid)(data)

    def test_preparing_twice_changes_nothing(self):
        """Preparing a prepared path gives the same field: no second shift."""
        path, grid, domain = _case_window_mft(np.random.default_rng(4))
        once = plan(path, domain).prepare()
        twice = once.prepare()
        data = _complex(np.random.default_rng(5), *grid.shape)
        np.testing.assert_array_equal(
            np.asarray(_apply(twice, grid)(data)), np.asarray(_apply(once, grid)(data))
        )

    def test_a_shift_added_to_an_unshifted_frozen_stop_is_refused(self):
        """An unshifted stop whose window was fixed records a zero shift bound, so a
        shift attached afterwards raises instead of truncating the field.
        """
        path, grid = _mft_path(np.random.default_rng(0), stop=True, shift=None)
        planned = plan(path, PlanDomain(SHIFT_BOUND))
        assert planned.stage("stop").box is not None
        assert planned.stage("stop").shift_bound_px == 0.0
        moved = eqx.tree_at(
            lambda p: p.stage("stop").shift_px,
            planned,
            jnp.asarray([2.0, 0.0]),
            is_leaf=lambda x: x is None,
        )
        with pytest.raises(RuntimeError, match="exceeds the bound"):
            _apply(moved, grid)(jnp.ones(grid.shape, complex))

    def test_the_guard_messages_name_the_stage(self):
        """The errors of a stale stop, a stale mask and a differentiated frozen stop
        each name the stage to declare free.
        """
        path, grid, domain = _case_window_mft(np.random.default_rng(3))
        planned = plan(path, domain)
        stop = planned.stage("stop").transmission
        data = jnp.ones(grid.shape, complex)
        wide = eqx.tree_at(
            lambda p: p.stage("stop").transmission, planned, jnp.ones_like(stop)
        )
        with pytest.raises(RuntimeError, match="stage 'stop'"):
            _apply(wide, grid)(data)

        def loss(t):
            moved = eqx.tree_at(lambda p: p.stage("stop").transmission, planned, t)
            return jnp.sum(jnp.abs(_apply(moved, grid)(data)))

        with pytest.raises(ValueError, match="stage 'stop'"):
            jax.grad(loss)(stop)
        _, mplanned, mgrid = TestStamps._mask_plan()
        values = np.asarray(mplanned.stage("mask").transmission).copy()
        values[np.flatnonzero(np.all(values == values[:, :1], axis=1))[0], 3] += 0.25
        stale = eqx.tree_at(
            lambda p: p.stage("mask").transmission, mplanned, jnp.asarray(values)
        )
        with pytest.raises(RuntimeError, match="stage 'mask'"):
            _apply(stale, mgrid)(jnp.ones(mgrid.shape, complex))


class TestPlanValidation:
    """Fails if a domain or a save name that cannot mean anything is accepted."""

    @pytest.mark.parametrize("bound", [-1.0, float("nan")])
    def test_a_negative_or_nan_shift_bound_is_refused(self, bound):
        """The window grows by ``ceil(bound)``, so a negative bound would shrink it.

        Args:
            bound: An invalid shift bound.
        """
        with pytest.raises(ValueError, match="shift_bound_px"):
            PlanDomain(shift_bound_px=bound)

    def test_free_is_a_tuple_and_a_bare_string_is_refused(self):
        """A list becomes a hashable tuple; a string would split into characters."""
        assert PlanDomain(free=["mask"]).free == ("mask",)
        hash(PlanDomain(free=["mask"]))
        with pytest.raises(ValueError, match="not a string"):
            PlanDomain(free="mask")

    def test_propagate_refuses_unknown_save_names(self):
        """A typo in ``save`` fails like a typo in ``taps``."""
        path, grid, _ = _case_window_mft(np.random.default_rng(0))
        field = Field(jnp.ones(grid.shape, complex), grid, PlaneKind.PUPIL)
        with pytest.raises(ValueError, match="unknown save name"):
            path.propagate(field, save=("no_such_stage",))
        path.propagate(field, save=("stop",))


class _Roll(Element):
    """A pupil-to-pupil stage that is not pointwise: it moves light across the pupil."""

    plane: PlaneKind = eqx.field(static=True)

    def __call__(self, field):
        return eqx.tree_at(lambda f: f.data, field, jnp.roll(field.data, 16, axis=1))


class TestChromaticTables:
    """Fails if a rewrite is authorized by the first node of a table whose nodes differ
    in kind, or a table of mixed transforms breaks planning.
    """

    NODES = (500.0, 600.0)

    @staticmethod
    def _grids():
        pupil = PixelGrid.pupil(32)
        focal = PixelGrid.regular((12, 12), 0.03, "arcsec").to_lod(
            TEST_FRAME.reference_wavelength_nm, TEST_FRAME
        )
        return pupil, focal

    def _stop(self, pupil):
        values = np.zeros((32, 32))
        values[6:18, 6:18] = 1.0
        return Stage("stop", SampledOptic(jnp.asarray(values), pupil, PlaneKind.PUPIL))

    def _compare(self, path, grid):
        planned = plan(path)
        data = _complex(np.random.default_rng(6), *grid.shape)
        for wavelength in self.NODES:
            want = _apply(path.at_wavelength(wavelength), grid)(data)
            got = _apply(planned.at_wavelength(wavelength), grid)(data)
            err = float(jnp.abs(got - want).max())
            assert err <= ROUNDOFF * float(jnp.abs(want).max()), (wavelength, err)

    def test_a_table_with_a_non_pointwise_node_stops_the_support_walk(self):
        """A pointwise first node and a pupil roll second: the stop upstream must not
        window the MFT, because the second node moves light out of its box.
        """
        pupil, focal = self._grids()
        opd = jnp.asarray(np.random.default_rng(1).normal(size=(32, 32)) * 20.0)
        table = ChromaticTable(
            (
                SampledPhaseScreen(opd, pupil, wavelength_nm=500.0),
                _Roll(PlaneKind.PUPIL),
            ),
            self.NODES,
        )
        path = OpticalPath(
            (
                self._stop(pupil),
                Stage("table", table),
                Stage("mft", Fraunhofer(pupil, focal, on_undersampled="record")),
            )
        )
        assert plan(path).stage("mft").window == ((0, 32), (0, 32))
        self._compare(path, pupil)

    def test_a_table_of_an_achromatic_and_a_scaled_transform_plans(self):
        """An achromatic MFT node next to a wavelength-scaled one plans without error
        and each node equals the unplanned one.
        """
        pupil, focal = self._grids()
        table = ChromaticTable(
            (
                Fraunhofer(pupil, focal, on_undersampled="record"),
                Fraunhofer(
                    pupil,
                    focal,
                    on_undersampled="record",
                    reference_wavelength_nm=600.0,
                ),
            ),
            self.NODES,
        )
        path = OpticalPath((self._stop(pupil), Stage("mft", table)))
        self._compare(path, pupil)


class TestPhasorChain:
    """Fails if the separable tilt or the cosine-sine phasor differs from the
    expression it replaces.
    """

    def test_separable_tilt_equals_the_two_dimensional_exponential(self):
        """The outer product of two phasors equals ``exp(2 pi i (px x + py y))``."""
        pupil = PixelGrid.pupil(NPUP)
        entrance = _field(pupil, 7)
        source = PointSource(jnp.asarray([0.31, -0.22]), jnp.asarray(1.0), None)
        got = source.entrance_field(entrance, 4400.0, 6.5, (1, -1)).data
        x = (np.arange(NPUP) - (NPUP - 1) / 2) / NPUP
        lod = np.asarray(source.position_arcsec) / 206264.80624709636 * 6.5 / 4.4e-6
        px, py = np.array([1, -1]) * lod
        want = entrance.data * np.exp(2j * np.pi * (px * x[None, :] + py * x[:, None]))
        np.testing.assert_allclose(
            got, want, rtol=0, atol=float(ulps(16, np.abs(want).max()))
        )

    def test_phase_screen_matches_exp(self):
        """``cos + i sin`` of the phase equals ``exp(i phase)``."""
        pupil = PixelGrid.pupil(NPUP)
        opd = jnp.asarray(np.random.default_rng(8).normal(size=(NPUP, NPUP)) * 30.0)
        screen = SampledPhaseScreen(opd, pupil).at_wavelength(4400.0)
        field = _field(pupil, 9)
        got = screen(field).data
        want = field.data * jnp.exp(1j * (opd / 4400.0) * 2.0 * jnp.pi)
        np.testing.assert_allclose(got, want, rtol=0, atol=float(ulps(16, 4.0)))


@pytest.mark.parametrize(("n", "n_full"), [(16, 32), (255, 1020), (1024, 2048)])
def test_ramps_cancel_to_roundoff(n, n_full):
    """The forward and backward ramps cancel to a constant at every index.

    ``post[k] bwd_in[k]`` and ``pre[j] bwd_out[j]`` are the exact constants
    ``exp(-+2j pi c_n c_full / N)``; the direct full-band form relies on that. Phase
    arguments reduced in integer arithmetic keep the residual at a few ulp however
    large the index product ``(k - c_full)(j - c_n)`` grows.
    """
    pre, post, bwd_in, bwd_out = fullband.ramps(n, n_full)
    c_n, c_full = (n - 1) / 2, (n_full - 1) / 2
    for ramp in (pre, post, bwd_in, bwd_out):
        np.testing.assert_allclose(np.abs(ramp), 1.0, rtol=0, atol=4e-16)
    const_post = np.exp(-2j * np.pi * ((c_n * c_full) % n_full) / n_full)
    const_pre = np.exp(2j * np.pi * ((c_n * c_full) % n_full) / n_full)
    np.testing.assert_allclose(post * bwd_in, const_post, rtol=0, atol=2e-15)
    np.testing.assert_allclose(pre * bwd_out, const_pre, rtol=0, atol=2e-15)
