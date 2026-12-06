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

from physicaloptix.core import Field, PlaneKind
from physicaloptix.elements import (
    FocalPlaneMask,
    SampledOptic,
    SampledPhaseScreen,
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
    "prune_mask_rows": _case_prune_mask_rows,
    "cache_kernels": _case_cache_kernels,
    "window_mft": _case_window_mft,
}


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

    @pytest.mark.parametrize("name", list(REWRITES))
    @settings(max_examples=10, deadline=None)
    @given(seed=st.integers(0, 2**16))
    def test_forward_equals_the_unplanned_path(self, name, seed):
        """The planned forward equals the unplanned one to ``ROUNDOFF`` of its peak.

        Args:
            name: Registered rewrite.
            seed: Seed of the random case.
        """
        rng = np.random.default_rng(seed)
        path, grid, domain = CASES[name](rng)
        planned, changed = _through(name, path, domain)
        assert changed
        data = _complex(rng, *grid.shape)
        want, got = _apply(path, grid)(data), _apply(planned, grid)(data)
        assert float(jnp.abs(got - want).max()) <= ROUNDOFF * float(jnp.abs(want).max())

    @pytest.mark.parametrize("name", list(REWRITES))
    @settings(max_examples=10, deadline=None)
    @given(seed=st.integers(0, 2**16))
    def test_real_pairing_adjoint(self, name, seed):
        """``Re<v, T u> = Re<T^H v, u>`` for the planned forward ``T``.

        Args:
            name: Registered rewrite.
            seed: Seed of the random case.
        """
        rng = np.random.default_rng(seed)
        path, grid, domain = CASES[name](rng)
        apply = _apply(_through(name, path, domain)[0], grid)
        u = _complex(rng, *grid.shape)
        v = _complex(rng, *apply(u).shape)
        tv = jnp.conj(jax.linear_transpose(apply, u)(jnp.conj(v))[0])
        defect = abs(jnp.real(jnp.vdot(v, apply(u))) - jnp.real(jnp.vdot(tv, u)))
        assert defect / (jnp.linalg.norm(u) * jnp.linalg.norm(v)) < ADJOINT_TOL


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

    @pytest.mark.parametrize("kind", ["mask", "stop"])
    def test_a_stale_plan_is_poisoned_when_errors_return_nan(self, kind):
        """Under ``EQX_ON_ERROR=nan`` (errors do not raise) a stale plan returns NaN
        instead of a plausible wrong value, for both the mask row plan and the stop box.
        The checks guard a float scalar, because that mode poisons only inexact arrays
        (an integer index comes back as its maximum, a silent wrong gather). Equinox
        reads the variable at import, so the check runs in a child process.

        Args:
            kind: Which planned leaf goes stale.
        """
        script = f"""
import sys
import equinox as eqx
import jax.numpy as jnp
import numpy as np
from test_exact_speed import TestStamps, _apply, _case_window_mft
from physicaloptix.plan import plan

if {kind!r} == "mask":
    _, planned, grid = TestStamps._mask_plan()
    values = np.asarray(planned.stage("mask").transmission).copy()
    flat = np.flatnonzero(np.all(values == values[:, :1], axis=1))[0]
    values[flat, 3] += 0.25
    stale = eqx.tree_at(
        lambda p: p.stage("mask").transmission, planned, jnp.asarray(values)
    )
else:
    path, grid, domain = _case_window_mft(np.random.default_rng(3))
    planned = plan(path, domain)
    stop = planned.stage("stop").transmission
    stale = eqx.tree_at(
        lambda p: p.stage("stop").transmission, planned, jnp.ones_like(stop)
    )
data = jnp.ones(grid.shape, complex)
bad, good = _apply(stale, grid)(data), _apply(planned, grid)(data)
assert bool(jnp.all(jnp.isnan(bad))), "stale plan not poisoned"
assert bool(jnp.all(jnp.isfinite(good))), "valid plan poisoned"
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

        with pytest.raises(Exception, match="frozen by the plan"):
            jax.grad(loss)(planned.stage("stop").transmission)

    def test_an_unbounded_shifted_stop_is_not_windowed(self):
        """Without a bound the shifted stop stays out of the window (full sum)."""
        path, _, _ = _case_window_mft(np.random.default_rng(0))
        planned = plan(path)
        assert planned.stage("mft").window == ((0, 32), (0, 32))

    def test_a_prepared_path_equals_the_unprepared_one(self):
        """Shift hoisting changes no value, and the shift stays differentiable."""
        path, grid, _ = _case_window_mft(np.random.default_rng(4))
        data = _complex(np.random.default_rng(5), *grid.shape)
        want = _apply(path, grid)(data)
        got = _apply(path.prepare(), grid)(data)
        assert float(jnp.abs(got - want).max()) <= ROUNDOFF * float(jnp.abs(want).max())
        assert path.prepare().stage("stop").shift_px is None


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
