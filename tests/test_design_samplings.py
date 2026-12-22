"""Scores of one design on several drawings, against closed forms."""

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from physicaloptix.design import (
    DiscOcculter,
    LatticeApodizer,
    Prescription,
    SamplingPlan,
    VortexMask,
    circular_outline,
    score_at_samplings,
)

pytestmark = pytest.mark.float64_only(reason="nulls ten decades below the light")
D = 6.0
RADIUS = 2.9


def _design(mask, lattice=12):
    """A clear round pupil, a gray apodizer at 0.9, a mask and a round stop."""
    pupil = circular_outline(RADIUS)
    free = LatticeApodizer.from_aperture(pupil, D, lattice, "d2", 64)
    stages = (("free", free), ("mask", mask), ("stop", circular_outline(2.4)))
    design = Prescription(pupil, stages, 500.0, D)
    return design.with_coeffs("free", 0.9 * free.coeffs)


def _fields(drawn):
    """The field of an on-axis star at eight places from 3 to 6.5 lambda/D."""
    pupil, _ = drawn.path.propagate(drawn.entrance)
    x, y = (jnp.asarray(axis) for axis in pupil.grid.coordinates())
    places = np.stack([np.linspace(3.0, 6.5, 8), np.linspace(1.0, 4.0, 8)], axis=1)
    waves = jnp.exp(-2j * jnp.pi * (places @ jnp.stack([x.ravel(), y.ravel()])))
    return waves @ pupil.data.ravel() * pupil.grid.step**2


def _leakage(drawn):
    return jnp.sum(jnp.abs(_fields(drawn)) ** 2)


@vv.case("design-sampling", "code-verification", basis="exact-algebra")
def test_area_does_not_depend_on_the_drawing():
    """The drawn area of a circle is its area. Fails if a score meets another design."""
    design = Prescription(circular_outline(RADIUS), (), 500.0, D)
    plans = [SamplingPlan(16), SamplingPlan(33), SamplingPlan(64, 8.0, (0.3, 0.2), 1)]

    def score(drawn):
        area = jnp.sum(drawn.entrance.data.real) * drawn.entrance.grid.step**2
        return {"area": area, "samples": jnp.array([drawn.entrance.grid.shape[0]])}

    got = score_at_samplings(design, plans, score)
    truth = np.pi * (RADIUS / D) ** 2
    np.testing.assert_allclose(got["area"], truth, rtol=1e-12)
    np.testing.assert_array_equal(got["samples"], [[16], [33], [66]])


@vv.case("design-sampling", "code-verification", basis="exact-algebra")
def test_a_null_fitted_to_one_drawing_is_lost_on_the_others():
    """Fails if a mask that only cancels the staircase of one drawing looks good.

    An on-axis point behind a clear round pupil and a vortex of even charge leaves no
    light inside the image of the pupil. So the start has a perfect null, and what a
    drawing shows is its own error. The field is linear in the coefficients, and the
    smallest change that cancels it at 32 samples is one linear solve.
    """
    start = _design(VortexMask(4, 64))
    free = start.stage("free").coeffs
    coarse = start.draw(SamplingPlan(32))
    x, y, pitch = SamplingPlan(32).pupil_axes()
    maps = jnp.asarray(start.stage("free").modes(x, y, pitch))

    def field_parts(coeffs):
        drawn = eqx.tree_at(
            lambda d: d.path.stages[0].op.transmission,
            coarse,
            jnp.tensordot(coeffs, maps, axes=1),
        )
        fields = _fields(drawn)
        return jnp.concatenate([fields.real, fields.imag])

    rows = jax.jacfwd(field_parts)(free)
    step = jnp.linalg.lstsq(rows, -field_parts(free), rcond=1e-10)[0]
    fitted = start.with_coeffs("free", free + step)
    plans = [SamplingPlan(n) for n in (32, 64, 128)]
    before = score_at_samplings(start, plans, _leakage)
    after = score_at_samplings(fitted, plans, _leakage)
    assert after[0] < 1e-6 * before[0]
    assert before[2] < before[1] < before[0]
    assert after[1] > 10 * before[1] and after[2] > 1000 * before[2]


@vv.case("design-sampling", "code-verification", basis="exact-algebra")
def test_the_worst_drawing_has_a_derivative():
    """An optimizer may work on several drawings at once. Against differences."""
    design = _design(DiscOcculter(2.0), lattice=5)
    plans = [SamplingPlan(16, 4.0), SamplingPlan(24, 4.0), SamplingPlan(16, 6.0)]

    def worst(coeffs):
        drawn = design.with_coeffs("free", coeffs)
        return jnp.log(jnp.max(score_at_samplings(drawn, plans, _leakage)))

    coeffs = design.stage("free").coeffs
    check_grads(jax.jit(worst), (coeffs,), order=1, eps=1e-5, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize(
    ("mask", "plans"),
    [
        (VortexMask(4, 64), [SamplingPlan(16, 4.0), SamplingPlan(16, 8.0)]),
        (DiscOcculter(2.0), [SamplingPlan(16), SamplingPlan(16, 8.0, (0.0, 0.0), 1)]),
        (
            DiscOcculter(2.0),
            [SamplingPlan(16, 8.0, (x, 0.3), 1) for x in (0.5, -0.5)],
        ),
        (
            DiscOcculter(2.0),
            [SamplingPlan(16, 8.0, (x, 0.0), 1) for x in (0.3, 0.1 + 0.2)],
        ),
    ],
    ids=["mask of a vortex", "guard", "whole pixel", "roundoff"],
)
def test_plans_that_draw_the_same_optics_are_refused(mask, plans):
    """Fails if equal scores could pass for agreement."""
    design = _design(mask)
    with pytest.raises(ValueError, match="draw the same"):
        score_at_samplings(design, plans, _leakage)
    with pytest.raises(ValueError, match="one drawing"):
        score_at_samplings(design, plans[:1], _leakage)


def test_an_occulter_reads_the_sampling_of_the_mask():
    """Fails if two real drawings are refused."""
    plans = [SamplingPlan(16, 4.0), SamplingPlan(16, 8.0)]
    assert score_at_samplings(_design(DiscOcculter(2.0)), plans, _leakage).shape == (2,)
