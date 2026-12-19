"""Field products: the complex image field and its derivatives."""

import ineedvalidation as vv
import jax.numpy as jnp
import numpy as np
import pytest

from physicaloptix.design import (
    DiscOcculter,
    Perturbation,
    Prescription,
    SamplingPlan,
    circular_outline,
    field_products,
)
from physicaloptix.elements import ModeBasis, SampledOptic
from physicaloptix.path import OpticalPath, Stage

WAVELENGTH_NM = 500.0
STEP_NM = 1.0


@pytest.mark.float64_only(reason="design functions require float64")
@vv.case("design-field-derivative", "code-verification", basis="exact-algebra")
def test_field_derivatives_match_signed_finite_differences():
    """Derivatives per plane equal central differences of the full path.

    Fails if a derivative is taken at the wrong plane, carries the wrong
    sign or unit, or is conjugated. The comparison perturbs the path itself:
    an extra pupil optic exp(+2 pi i h B / wavelength), or (1 + h B) for an
    amplitude mode, is inserted before the named stage and the whole path is
    propagated from the entrance. A central difference of the phasor has
    relative truncation error (2 pi h / wavelength)^2 / 6 = 2.6e-5 at
    h = 1 nm; the tolerance is ten times that of the largest derivative. The
    amplitude map is linear, so its difference is exact to roundoff.
    """
    design = Prescription(
        circular_outline(3.0),
        (("occulter", DiscOcculter(3.0)), ("lyot", circular_outline(2.4))),
        WAVELENGTH_NM,
        6.0,
    )
    plan = SamplingPlan(64, n_image=48, image_step_lod=0.5)
    x, y, _ = plan.pupil_axes()
    modes = jnp.asarray(np.stack([x + 0 * y, x * y + 0.3 * y, x**2 - y]))
    zeros = jnp.zeros(3)
    opd = ModeBasis(B=modes, coeffs=zeros, kind="opd")
    products = field_products(
        design,
        plan,
        (
            Perturbation("entrance_opd", "entrance", opd),
            Perturbation("lyot_opd", "lyot", opd),
            Perturbation(
                "entrance_amplitude",
                "entrance",
                ModeBasis(B=modes, coeffs=zeros, kind="amplitude"),
            ),
        ),
    )
    assert products.derivative_units["lyot_opd"] == "per nm of optical path difference"

    drawn = design.draw(plan)
    grid = drawn.entrance.grid

    def image(before, factor):
        index = [s.name for s in drawn.path.stages].index(before)
        extra = Stage("extra", SampledOptic(factor, grid, drawn.entrance.plane))
        stages = drawn.path.stages
        path = OpticalPath((*stages[:index], extra, *stages[index:]))
        return np.asarray(path.propagate(drawn.entrance)[0].data)

    def phasor(mode, sign):
        return jnp.exp(sign * 2j * jnp.pi * STEP_NM * mode / WAVELENGTH_NM)

    truncation = 10 * (2 * np.pi * STEP_NM / WAVELENGTH_NM) ** 2 / 6
    for name, before in (("entrance_opd", "occulter"), ("lyot_opd", "lyot")):
        derivative = np.asarray(products.derivatives[name])
        for k in range(3):
            difference = (
                image(before, phasor(modes[k], +1))
                - image(before, phasor(modes[k], -1))
            ) / (2 * STEP_NM)
            np.testing.assert_allclose(
                derivative[k],
                difference,
                rtol=0,
                atol=truncation * np.abs(derivative).max(),
            )

    amplitude = np.asarray(products.derivatives["entrance_amplitude"])
    difference = image("occulter", 1 + 0.5 * modes[1] + 0j) - image(
        "occulter", 1 - 0.5 * modes[1] + 0j
    )
    np.testing.assert_allclose(
        amplitude[1], difference, rtol=0, atol=1e-12 * np.abs(amplitude).max()
    )
    np.testing.assert_allclose(
        np.asarray(products.nominal),
        image("occulter", jnp.ones_like(modes[0]) + 0j),
        rtol=0,
        atol=1e-13 * np.abs(np.asarray(products.nominal)).max(),
    )
