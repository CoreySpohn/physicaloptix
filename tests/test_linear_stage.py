"""The ``LinearStage`` contract: every declared adjoint is the weighted adjoint of its
forward, on grids of unequal size and cell area, and equals the transpose JAX derives.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import TEST_FRAME, adjoint_defect
from hwoutils.numerics import eps
from hwoutils.testing import ulps
from hwoutils.transforms import shift_image
from hypothesis import given, settings
from hypothesis import strategies as st
from optixstuff.grids import PixelGrid
from optixstuff.spectral import Band, Quadrature

from physicaloptix.core import Field, LinearStage, PlaneKind
from physicaloptix.core.stage import apply, inner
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


def _dot_generals(jaxpr):
    """Every ``dot_general`` equation of a jaxpr, including those in nested jaxprs."""
    found = []
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "dot_general":
            found.append(eqn)
        for value in eqn.params.values():
            inner_jaxpr = getattr(value, "jaxpr", value)
            if hasattr(inner_jaxpr, "eqns"):
                found.extend(_dot_generals(inner_jaxpr))
    return found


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
    unplanned_mask = FocalPlaneMask(
        select_mask_transform(
            pupil, mask_window(pupil, OVERSAMPLE, frame=TEST_FRAME), OVERSAMPLE
        ),
        jnp.asarray(pruned),
    )
    pruned_mask = FocalPlaneMask(
        unplanned_mask.transform,
        unplanned_mask.transmission,
        row_plan=unplanned_mask.varying_rows(),
    )
    assert 0 < pruned_mask.row_plan.shape[0] < 24
    optic = SampledOptic(
        shift_image(
            jnp.asarray(
                rng.uniform(0.0, 1.0, (12, 12))
                * np.exp(1j * rng.uniform(size=(12, 12)))
            ),
            -1.4,
            0.6,
            order=1,
        ),
        pupil,
        PlaneKind.PUPIL,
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
            pruned_mask,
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

    def test_windowed_adjoint_accepts_a_chromatic_field(self):
        """The adjoint of the windowed transform pads only the pupil axes, so a field
        with a leading node axis satisfies the weighted dot identity."""
        pupil = PixelGrid.pupil(12)
        focal = _focal(9, 0.05)
        op = WindowedFraunhofer(
            Fraunhofer(pupil, focal, on_undersampled="record"), ((2, 11), (1, 8))
        )
        rng = np.random.default_rng(8)
        spectrum = Quadrature(
            (Band(480.0, 520.0),), [[490.0, 500.0, 510.0]], [[1.0, 3.0, 6.0]]
        )

        def chromatic(grid, plane):
            shape = (3, *grid.shape)
            data = rng.normal(size=shape) + 1j * rng.normal(size=shape)
            return Field(jnp.asarray(data), grid, plane, spectrum)

        u, v = chromatic(pupil, PlaneKind.PUPIL), chromatic(focal, PlaneKind.FOCAL)
        assert adjoint_defect(op, u, v) < DOT_TOL

    def test_windowed_forward_and_adjoint_run_at_the_declared_matmul_precision(self):
        """CPU results do not show the precision, so the jaxpr does: every matrix
        product of the forward and of the adjoint carries the declared precision."""
        pupil = PixelGrid.pupil(12)
        focal = _focal(9, 0.05)
        base = Fraunhofer(
            pupil,
            focal,
            on_undersampled="record",
            matmul_precision=jax.lax.Precision.HIGHEST,
        )
        op = WindowedFraunhofer(base, ((2, 11), (1, 8)))
        u = _random_field(pupil, PlaneKind.PUPIL, 1)
        v = _random_field(focal, PlaneKind.FOCAL, 2)
        for fn, field in (
            (lambda d: op.apply(Field(d, pupil, PlaneKind.PUPIL)).data, u),
            (lambda d: op.adjoint(Field(d, focal, PlaneKind.FOCAL)).data, v),
        ):
            dots = _dot_generals(jax.make_jaxpr(fn)(field.data).jaxpr)
            assert dots
            assert all(e.params["precision"] is not None for e in dots)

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


class TestNullAndChromaticFields:
    """Fails if an adjoint breaks for a field the coronagraph suppresses, or for a
    chromatic field.
    """

    @staticmethod
    def _null_case():
        """A full-band mask that blocks a central 9 by 9 block of the focal plane, and
        the input it suppresses most: the singular vector of the mask stage with the
        smallest singular value (about 3e-6 against a largest of 1)."""
        pupil = PixelGrid.pupil(16)
        window = mask_window(pupil, OVERSAMPLE, frame=TEST_FRAME)
        transform = select_mask_transform(pupil, window, OVERSAMPLE, "fft")
        n = window.shape[0]
        values = np.ones((n, n))
        values[n // 2 - 4 : n // 2 + 5, n // 2 - 4 : n // 2 + 5] = 0.0
        mask = FocalPlaneMask(transform, jnp.asarray(values))
        basis = jnp.eye(256, dtype=complex).reshape(256, 16, 16)
        columns = jax.vmap(
            lambda d: apply(mask, Field(d, pupil, PlaneKind.PUPIL)).data
        )(basis)
        matrix = np.asarray(columns.reshape(256, 256).T, dtype=complex)
        null = np.linalg.svd(matrix)[2][-1].conj().reshape(16, 16)
        u = Field(jnp.asarray(null), pupil, PlaneKind.PUPIL)
        return mask, u, _random_field(pupil, PlaneKind.PUPIL, 9)

    def test_dot_identity_for_a_nulled_input(self, record_property):
        """The dot identity holds for an input the mask suppresses by about 3e-6.

        The defect is normalized by ``|T u|``, so its roundoff floor is the working
        epsilon divided by the suppression: the float64 lane is gated at ``64 eps``
        over the suppression, and the float32 defect is recorded as a measured number
        (its bound is above 1, so it is a measurement and not a pass).
        """
        mask, u, v = self._null_case()
        t_u = apply(mask, u)
        suppression = float(
            jnp.sqrt(jnp.real(inner(t_u, t_u))) / jnp.sqrt(jnp.real(inner(u, u)))
        )
        assert suppression < 1e-5
        defect = float(adjoint_defect(mask, u, v))
        record_property("nulled_input_defect", defect)
        record_property("suppression", suppression)
        assert np.isfinite(defect)
        if jax.config.jax_enable_x64:
            assert defect < 64 * float(eps(u.data.real.dtype)) / suppression

    @pytest.mark.parametrize("name", ["fraunhofer", "sampled_optic", "default"])
    def test_dot_identity_for_a_chromatic_field(self, name):
        """The adjoint of a stage acting on a three-node chromatic field satisfies the
        weighted dot identity, for the transform, the sampled optic and the derived
        default adjoint.

        Args:
            name: Which stage to test.
        """
        pupil = PixelGrid.pupil(12)
        focal = _focal(9, 0.05)
        spectrum = Quadrature(
            (Band(480.0, 520.0),), [[490.0, 500.0, 510.0]], [[1.0, 3.0, 6.0]]
        )
        rng = np.random.default_rng(12)

        def chromatic(grid, plane):
            data = rng.normal(size=(3, *grid.shape)) + 1j * rng.normal(
                size=(3, *grid.shape)
            )
            return Field(jnp.asarray(data), grid, plane, spectrum)

        if name == "sampled_optic":
            op = SampledOptic(
                jnp.asarray(rng.uniform(0.0, 1.0, (12, 12))), pupil, PlaneKind.PUPIL
            )
            u, v = chromatic(pupil, PlaneKind.PUPIL), chromatic(pupil, PlaneKind.PUPIL)
        else:
            op = Fraunhofer(
                pupil, focal, on_undersampled="record", reference_wavelength_nm=500.0
            )
            u, v = chromatic(pupil, PlaneKind.PUPIL), chromatic(focal, PlaneKind.FOCAL)
        if name == "default":
            t_u = apply(op, u)
            t_star_v = LinearStage.adjoint(op, v, template=u)
            gap = jnp.abs(inner(v, t_u) - inner(t_star_v, u))
            norm = jnp.sqrt(jnp.real(inner(t_u, t_u)) * jnp.real(inner(v, v)))
            assert float(gap / norm) < DOT_TOL
        else:
            assert float(adjoint_defect(op, u, v)) < DOT_TOL
