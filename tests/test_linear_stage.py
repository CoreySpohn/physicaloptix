"""The ``LinearStage`` contract: every declared adjoint is the weighted adjoint of its
forward, on grids of unequal size and cell area, and equals the transpose JAX derives.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import TEST_FRAME
from hwoutils.testing import ulps
from hypothesis import given, settings
from hypothesis import strategies as st
from optixstuff.grids import PixelGrid

from physicaloptix.core import Field, LinearStage, PlaneKind, adjoint_defect
from physicaloptix.core.stage import apply
from physicaloptix.elements import (
    CoordinateInversion,
    FocalPlaneMask,
    SampledOptic,
    mask_window,
    select_mask_transform,
)
from physicaloptix.transforms import (
    Fraunhofer,
    Fresnel,
    FullBandFraunhofer,
    WindowedFraunhofer,
)

OVERSAMPLE = 2

DOT_TOL = 1e-13 if jax.config.jax_enable_x64 else 1e-5


def _random_field(grid, plane, seed):
    rng = np.random.default_rng(seed)
    shape = grid.shape
    data = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    return Field(jnp.asarray(data), grid, plane)


def _focal(m, pitch_arcsec):
    return PixelGrid.regular((m, m), pitch_arcsec, "arcsec").to_lod(
        TEST_FRAME.reference_wavelength_nm, TEST_FRAME
    )


def _contract_ops():
    """Every stage that declares an adjoint, on grids of unequal size and cell area.

    Returns:
        ``{name: (op, input_field, output_field)}``; the output field is a random
        field in the output plane, the argument of the adjoint.
    """
    rng = np.random.default_rng(5)
    pupil = PixelGrid.pupil(12)
    focal = _focal(9, 0.05)
    base = Fraunhofer(pupil, focal, on_undersampled="record")
    window = mask_window(pupil, OVERSAMPLE, frame=TEST_FRAME, extent_lod=6.0)
    complex_mask = jnp.asarray(
        rng.uniform(0.2, 1.0, (24, 24))
        * np.exp(2j * np.pi * rng.uniform(size=(24, 24)))
    )
    pruned = np.ones((24, 24), complex)
    pruned[:3] = 0.0
    pruned[10:13, 8:20] = 0.3 * np.exp(0.7j)
    pruned[17:20, 12:19] = complex_mask[17:20, 12:19]
    optic = SampledOptic(
        jnp.asarray(
            rng.uniform(0.0, 1.0, (12, 12)) * np.exp(1j * rng.uniform(size=(12, 12)))
        ),
        pupil,
        PlaneKind.PUPIL,
        shift_px=jnp.asarray([0.6, -1.4]),
    )
    fresnel = Fresnel(
        grid=pupil,
        distance_m=0.02,
        beam_diameter_m=0.01,
        wavelength_nm=500.0,
        plane_in=PlaneKind.PUPIL,
        plane_out=PlaneKind.INTERMEDIATE,
        on_undersampled="record",
    )
    stages = {
        "fraunhofer": (base, pupil, PlaneKind.PUPIL, base.grid_out, PlaneKind.FOCAL),
        "windowed": (
            WindowedFraunhofer(base, ((2, 11), (1, 8))),
            pupil,
            PlaneKind.PUPIL,
            focal,
            PlaneKind.FOCAL,
        ),
        "full_band": (
            FullBandFraunhofer(pupil, TEST_FRAME, OVERSAMPLE),
            pupil,
            PlaneKind.PUPIL,
            FullBandFraunhofer(pupil, TEST_FRAME, OVERSAMPLE).grid_out,
            PlaneKind.FOCAL,
        ),
        "fresnel": (fresnel, pupil, PlaneKind.PUPIL, pupil, PlaneKind.INTERMEDIATE),
        "sampled_optic": (optic, pupil, PlaneKind.PUPIL, pupil, PlaneKind.PUPIL),
        "inversion": (
            CoordinateInversion(grid=pupil, axis="y"),
            pupil,
            PlaneKind.PUPIL,
            pupil,
            PlaneKind.PUPIL,
        ),
        "mask_pruned_fft": (
            FocalPlaneMask(
                select_mask_transform(
                    pupil, mask_window(pupil, OVERSAMPLE, frame=TEST_FRAME), OVERSAMPLE
                ),
                jnp.asarray(pruned),
            ),
            pupil,
            PlaneKind.PUPIL,
            pupil,
            PlaneKind.PUPIL,
        ),
        "mask_dense_window": (
            FocalPlaneMask(
                Fraunhofer(pupil, window, on_undersampled="record"),
                complex_mask[:12, :12],
            ),
            pupil,
            PlaneKind.PUPIL,
            pupil,
            PlaneKind.PUPIL,
        ),
    }
    return {
        name: (op, _random_field(g_in, p_in, 1), _random_field(g_out, p_out, 2))
        for name, (op, g_in, p_in, g_out, p_out) in stages.items()
    }


class TestAdjointContract:
    """Fails if a stage's declared adjoint is not the weighted adjoint of its forward,
    or differs from the transpose JAX derives for the same stage.
    """

    @pytest.mark.parametrize("name", list(_contract_ops()))
    def test_dot_identity_and_agreement_with_the_derived_transpose(self, name):
        """``<v, T u> = <T* v, u>`` to the lane floor on grids of unequal size and cell
        area, and ``T* v`` equals ``default_adjoint`` (``jax.linear_transpose``).

        Args:
            name: Stage key of ``_contract_ops``.
        """
        op, u, v = _contract_ops()[name]
        assert isinstance(op, LinearStage)
        assert adjoint_defect(op, u, v) < DOT_TOL
        explicit = op.adjoint(v, template=u).data
        derived = LinearStage.adjoint(op, v, template=u).data
        np.testing.assert_allclose(
            explicit,
            derived,
            rtol=0,
            atol=float(ulps(4 * 64, np.abs(derived).max())),
        )
        assert apply(op, u).grid is not None

    @settings(max_examples=15, deadline=None)
    @given(
        n_in=st.integers(8, 14),
        n_out=st.integers(5, 12),
        pitch=st.floats(0.02, 0.09),
        rows=st.tuples(st.integers(0, 3), st.integers(4, 8)),
        cols=st.tuples(st.integers(0, 3), st.integers(4, 8)),
    )
    def test_property_non_square_windowed_and_dense_transform(
        self, n_in, n_out, pitch, rows, cols
    ):
        """The weighted dot identity holds for any grid sizes, cell areas and a
        rectangular window of the Fourier transform.

        Args:
            n_in: Pupil samples per side.
            n_out: Focal samples per side.
            pitch: Focal pitch in arcsec.
            rows: Window row range.
            cols: Window column range.
        """
        pupil = PixelGrid.pupil(n_in)
        focal = _focal(n_out, pitch)
        base = Fraunhofer(pupil, focal, on_undersampled="record")
        u = _random_field(pupil, PlaneKind.PUPIL, 3)
        v = _random_field(focal, PlaneKind.FOCAL, 4)
        window = WindowedFraunhofer(base, (rows, cols))
        assert adjoint_defect(base, u, v) < DOT_TOL
        assert adjoint_defect(window, u, v) < DOT_TOL
