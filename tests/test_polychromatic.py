"""``PolychromaticPath`` on a 32 px, 2-node toy path.

The path holds every shared seam once: an OPD offset (``SampledPhaseScreen``),
a stop with a shift applied before sampling and a per-node science grid
(``ChromaticTable``). Truth sources and tolerance bases:

- Per-node independent paths built the direct way (each node its own plain
  ``PhaseScreen`` and ``Fraunhofer``), summed with unit-sum weights: the
  late-bound fold is the same arithmetic, so the images agree to the
  floating-point floor of the independent accumulation.
- Linearity of the sum: the gradient of a shared leaf through the whole fold
  equals the weight-summed gradients of the one-node folds (exact-algebra,
  with forward and reverse accumulation roundoff).
- ``jax.test_util.check_vjp`` per seam (finite-difference basis: central
  difference at eps 1e-6, truncation error about 1e-9 relative, measured
  2e-5 relative at the default eps 1e-4 for the source position; rtol 1e-6);
  the Lyot shift is checked at the non-integer shift (0.3, -0.4) because
  order-1 interpolation has a gradient kink at integer shifts.
- Checkpoint on and off are the same computation: equal values and gradients.
"""

from dataclasses import replace
from functools import cache

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import mask_window, select_mask_transform
from hwoutils.numerics import eps
from hwoutils.testing import ulps
from hwoutils.transforms import shift_image
from jax.test_util import check_vjp
from optixstuff.grids import Frame, PixelGrid
from optixstuff.spectral import Band, SpectralRow

from physicaloptix.core import ChromaticTable, Field, PlaneKind
from physicaloptix.core.grid import grid_axis
from physicaloptix.elements import (
    AngularMask,
    BandLimitedRoundMask,
    FocalPlaneMask,
    ModeBasis,
    PhaseScreen,
    SampledOptic,
    SampledPhaseScreen,
    WindowMask,
)
from physicaloptix.path import OpticalPath, Stage
from physicaloptix.plan import PlanDomain
from physicaloptix.polychromatic import PolychromaticPath
from physicaloptix.sources import PointSource
from physicaloptix.transforms import AffineFraunhofer, Fraunhofer, FullBandFraunhofer

NPUP = 32
NODES = (1800.0, 2400.0)
RAW_WEIGHTS = (1.0, 3.0)
DIAMETER_M = 6.5
NFOCAL = 24
X64 = jax.config.jax_enable_x64


def _grids(pitches_arcsec=None, nodes=NODES):
    if pitches_arcsec is None:
        pitches_arcsec = (0.04,) * len(nodes)
    return PixelGrid.pupil(NPUP), {
        wl: PixelGrid.regular((NFOCAL, NFOCAL), pitch, "arcsec").to_lod(
            wl, Frame(wl, DIAMETER_M, "circumscribed")
        )
        for wl, pitch in zip(nodes, pitches_arcsec, strict=True)
    }


def _pupil_amplitude():
    x = np.asarray(grid_axis(PixelGrid.pupil(NPUP)))
    xx, yy = np.meshgrid(x, x)
    amp = ((xx**2 + yy**2) <= 0.25).astype(float)
    amp[(np.abs(xx) < 0.05) & (yy > 0)] = 0.0
    return amp


def _fixed_opd_basis():
    rng = np.random.default_rng(0)
    return ModeBasis(
        B=jnp.asarray(20.0 * rng.standard_normal((1, NPUP, NPUP))), coeffs=jnp.ones(1)
    )


def _stop():
    x = np.asarray(grid_axis(PixelGrid.pupil(NPUP)))
    xx, yy = np.meshgrid(x, x)
    return jnp.asarray(((xx**2 + yy**2) <= 0.2).astype(float))


def _entrance():
    grid = PixelGrid.pupil(NPUP)
    energy = np.sum(_pupil_amplitude() ** 2) * grid.pixel_area
    return Field(
        data=jnp.asarray(np.full((NPUP, NPUP), energy**-0.5, dtype=complex)),
        grid=grid,
        plane=PlaneKind.PUPIL,
    )


@cache
def _fold(
    checkpoint=True,
    nodes=NODES,
    weights=RAW_WEIGHTS,
    pitches_arcsec=None,
    save_names=(),
):
    pupil, focal = _grids(pitches_arcsec, nodes)
    stages = (
        Stage(
            "entrance_pupil",
            SampledOptic(jnp.asarray(_pupil_amplitude()), pupil, PlaneKind.PUPIL),
        ),
        Stage(
            "fixed_opd", PhaseScreen(_fixed_opd_basis(), pupil, wavelength_nm=nodes[0])
        ),
        Stage("ote_offset", SampledPhaseScreen(jnp.zeros((NPUP, NPUP)), pupil)),
        Stage(
            "lyot_stop",
            SampledOptic(_stop(), pupil, PlaneKind.PUPIL),
        ),
        Stage(
            "science_focal",
            ChromaticTable(
                tuple(
                    Fraunhofer(pupil, focal[wl], on_undersampled="raise")
                    for wl in nodes
                ),
                nodes,
            ),
        ),
    )
    return PolychromaticPath(
        OpticalPath(stages),
        _entrance(),
        SpectralRow(
            Band(min(nodes), max(nodes)), nodes, weights if len(nodes) > 1 else (1.0,)
        ),
        DIAMETER_M,
        checkpoint=checkpoint,
        save_names=save_names,
    )


def _sources(spectral=(2.0, 0.5)):
    return (
        PointSource(jnp.asarray([0.021, -0.013])),
        PointSource(
            jnp.asarray([-0.05, 0.03]),
            flux=0.3,
            spectral_weights=jnp.asarray(spectral),
        ),
    )


def _with_seams(model, offset=None, shift=None):
    if offset is not None:
        model = eqx.tree_at(lambda m: m.path.stage("ote_offset").opd_nm, model, offset)
    if shift is not None:
        model = eqx.tree_at(
            lambda m: m.path.stage("lyot_stop").transmission,
            model,
            shift_image(_stop(), shift[1], shift[0], order=1),
        )
    return model


def _direct_node_image(wavelength_nm, source, offset, shift, nodes=NODES):
    """One node the direct way: plain per-node stages, no late binding."""
    pupil, focal = _grids(nodes=nodes)
    stop = SampledOptic(
        shift_image(_stop(), shift[1], shift[0], order=1), pupil, PlaneKind.PUPIL
    )
    stages = (
        Stage(
            "entrance_pupil",
            SampledOptic(jnp.asarray(_pupil_amplitude()), pupil, PlaneKind.PUPIL),
        ),
        Stage(
            "fixed_opd",
            PhaseScreen(_fixed_opd_basis(), pupil, wavelength_nm=wavelength_nm),
        ),
        Stage(
            "ote_offset",
            SampledPhaseScreen(offset, pupil, wavelength_nm=wavelength_nm),
        ),
        Stage("lyot_stop", stop),
        Stage("science_focal", Fraunhofer(pupil, focal[wavelength_nm])),
    )
    field = source.entrance_field(_entrance(), wavelength_nm, DIAMETER_M, (1, 1))
    return (
        np.asarray(_light(OpticalPath(stages), field)) * focal[wavelength_nm].pixel_area
    )


@eqx.filter_jit
def _light(path, field):
    return path.propagate(field)[0].intensity().data


@vv.case("airy-fraunhofer", "code-verification", basis="floating-point")
@pytest.mark.parametrize(
    ("nodes", "raw_weights", "spectral"),
    [
        (NODES, RAW_WEIGHTS, (2.0, 0.5)),
        ((1800.0, 2100.0, 2400.0), (1.0, 2.0, 4.0), (2.0, 0.5, 1.5)),
        ((1800.0,), (5.0,), (0.7,)),
    ],
    ids=["two-nodes", "three-nodes", "one-node"],
)
def test_parity_polychromatic_weights(nodes, raw_weights, spectral):
    """Two length-N pupil dots, squaring, and the weighted sources/nodes contribute
    at the peak image scale.

    The three-node case has distinct node weights and per-source spectral weights
    (one source has none), so every branch of the node switch, beyond index 1, is
    pinned to its own node, weight and spectral weight; the one-node case is the
    scan of length one. Same independent per-node truth and floating-point basis.
    """
    offset = jnp.asarray(np.random.default_rng(2).standard_normal((NPUP, NPUP)))
    shift = jnp.asarray([0.3, -0.4])
    model = _with_seams(_fold(nodes=nodes, weights=raw_weights), offset, shift)
    sources = _sources(spectral)
    product = model.image(sources)
    assert product.reconstruction == "band_limited"
    assert product.cutoff_cycles_per_sample is not None  # also without an evaluator
    image = product.data
    # Test-only copy of the old relative-weight calculation.
    weights = np.asarray(raw_weights) / np.sum(raw_weights)
    expected = 0.0
    for k, wl in enumerate(nodes):
        for source in sources:
            spectral_k = (
                1.0 if source.spectral_weights is None else source.spectral_weights[k]
            )
            expected = expected + (
                weights[k] * source.flux * spectral_k
            ) * _direct_node_image(wl, source, offset, shift, nodes)
    np.testing.assert_allclose(
        np.asarray(image),
        np.asarray(expected),
        rtol=0,
        atol=float(ulps(4 * NPUP + 4, np.max(expected))),
    )
    assert np.max(np.asarray(image)) > 0.0


def test_nodes_are_one_scan_so_the_live_set_is_one_node():
    """The traced fold holds one ``scan`` over the nodes, not one unrolled
    propagation per node (structure, no tolerance)."""
    model = _fold()
    jaxpr = jax.make_jaxpr(lambda m: m.image(_sources()).data)(model)
    names = [eqn.primitive.name for eqn in jaxpr.jaxpr.eqns]
    assert names.count("scan") == 1


def _temp_bytes(fn, *args):
    return jax.jit(fn).lower(*args).compile().memory_analysis().temp_size_in_bytes


@vv.case("airy-fraunhofer", "code-verification", basis="spike")
def test_compiled_temp_memory_is_flat_in_the_node_count():
    """The compiled scratch of the image and of its gradient does not grow with
    the number of nodes, because the scan holds one node's live set.

    Spike basis, measured on CPU before the test was written (2 versus 8 nodes,
    32 px, checkpoint on, two sources): forward temp 55,684 B at both counts
    (float32) and 110,980 B at both (float64); gradient temp 108,100 B and
    215,364 B at both. The ratio is 1.000 in both lanes, and a larger count adds
    only a few hundred bytes of branch table. An unrolled fold grows with the
    count (measured about 3.5x from 2 to 10 nodes in the forward). The bound is
    1.1, ten percent above the measured ratio and far below any per-node growth. The
    test compares 2 with 4 nodes: an unrolled fold already grows by about 1.6x there.
    """
    probe = jax.jit(lambda x: x + 1.0).lower(jnp.ones(2)).compile()
    if probe.memory_analysis() is None:
        pytest.skip("this backend's compiled executables give no memory_analysis")

    def temps(n_nodes):
        nodes = tuple(1800.0 + 100.0 * i for i in range(n_nodes))
        model = _fold(nodes=nodes, weights=(1.0,) * n_nodes)
        sources = _sources((1.0,) * n_nodes)
        offset = jnp.zeros((NPUP, NPUP))

        def loss(o):
            return jnp.sum(_with_seams(model, o).image(sources).data ** 2)

        return (
            _temp_bytes(lambda m: m.image(sources).data, model),
            _temp_bytes(jax.grad(loss), offset),
        )

    few, many = temps(2), temps(4)
    assert many[0] <= 1.1 * few[0]
    assert many[1] <= 1.1 * few[1]


@vv.case("airy-fraunhofer", "code-verification")
def test_image_requires_common_sky_grid_in_either_node_order():
    """Only coincident angular pixels admit a per-pixel wavelength sum.

    Truth is the geometry of the specified cameras and commutativity of
    two-term addition. Equal angular grids give sums that agree to the
    rounding of the fused weighted accumulation (one ulp per addition, two
    nodes). The 10 and 20 mas cameras address different sky pixels.
    """
    source = _sources()[0]
    with pytest.raises(ValueError, match=r"1800.*2400"):
        _fold(pitches_arcsec=(0.010, 0.020)).image(source)
    model = _fold(pitches_arcsec=(0.010, 0.010))
    image = model.image(source)
    reversed_image = replace(
        model,
        row=replace(
            model.row, wavelengths_nm=NODES[::-1], weights_nm=RAW_WEIGHTS[::-1]
        ),
    ).image(source)
    assert image.grid == reversed_image.grid
    np.testing.assert_allclose(
        np.asarray(image.data),
        np.asarray(reversed_image.data),
        rtol=0,
        atol=float(ulps(2, jnp.max(image.data))),
    )


def test_a_single_source_may_be_passed_bare():
    source = _sources()[0]
    model = _fold()
    np.testing.assert_array_equal(
        np.asarray(model.image(source).data), np.asarray(model.image((source,)).data)
    )


@cache
def _loss_fn(checkpoint, save_names=()):
    """A loss of all four seams as one program, which the tests share."""
    sources, folded = _sources(), _fold(checkpoint, save_names=save_names)
    weights = np.random.default_rng(1).standard_normal((NFOCAL, NFOCAL))

    @jax.jit
    def loss(offset, shift, position, flux):
        model = _with_seams(folded, offset, shift)
        src = (
            eqx.tree_at(
                lambda s: (s.position_arcsec, s.flux), sources[0], (position, flux)
            ),
            sources[1],
        )
        return jnp.sum(weights * model.image(src).data)

    return loss


@cache
def _slopes(checkpoint, save_names=()):
    """The derivatives of the loss in all four seams as one program."""
    return jax.jit(jax.grad(_loss_fn(checkpoint, save_names), argnums=(0, 1, 2, 3)))


_POINT = (
    jnp.asarray(np.random.default_rng(3).standard_normal((NPUP, NPUP))),
    jnp.asarray([0.3, -0.4]),
    jnp.asarray([0.021, -0.013]),
    jnp.asarray(1.2),
)


def test_checkpoint_on_and_off_agree_in_value_and_gradient():
    """Recomputation traverses two pupil dots per forward, two focal dots per adjoint,
    and the weighted pixel sum.
    """
    on, off = _loss_fn(True), _loss_fn(False)
    reference = off(*_POINT)
    np.testing.assert_allclose(
        on(*_POINT),
        reference,
        rtol=(2 * NPUP + 2 * int(np.ceil(np.log2(NFOCAL)))) * eps(reference.dtype),
        atol=0,
    )
    for g_on, g_off in zip(
        _slopes(True)(*_POINT), _slopes(False)(*_POINT), strict=True
    ):
        scale = np.max(np.abs(g_off))
        assert scale > 0.0
        np.testing.assert_allclose(
            g_on,
            g_off,
            rtol=0,
            atol=float(
                ulps(2 * (NPUP + NFOCAL) + 2 * int(np.ceil(np.log2(NFOCAL))), scale)
            ),
        )


def test_saving_named_fields_leaves_value_and_gradient_unchanged():
    """Saving the fields at the nonlinear seams replaces their recomputation by the
    same values, so value and gradient agree with full recomputation to the same bound
    as checkpointing itself.
    """
    names = ("lyot_stop", "science_focal")
    reference = _loss_fn(True)(*_POINT)
    np.testing.assert_allclose(
        _loss_fn(True, names)(*_POINT),
        reference,
        rtol=(2 * NPUP + 2 * int(np.ceil(np.log2(NFOCAL)))) * eps(reference.dtype),
        atol=0,
    )
    for g_saved, g_plain in zip(
        _slopes(True, names)(*_POINT), _slopes(True)(*_POINT), strict=True
    ):
        scale = np.max(np.abs(g_plain))
        assert scale > 0.0
        np.testing.assert_allclose(
            g_saved,
            g_plain,
            rtol=0,
            atol=float(
                ulps(2 * (NPUP + NFOCAL) + 2 * int(np.ceil(np.log2(NFOCAL))), scale)
            ),
        )


def test_shared_leaf_gradient_is_the_sum_of_per_node_gradients():
    """The two-node gradient of the shared offset and shift equals the
    unit-weight-normalized sum of the one-node gradients.

    Two pupil dots and two focal adjoint dots dominate each path; the pixel sum adds two
    logarithmic reduction depths.
    """
    weights = np.asarray(RAW_WEIGHTS) / np.sum(RAW_WEIGHTS)
    source = _sources()[0]
    probe = np.random.default_rng(1).standard_normal((NFOCAL, NFOCAL))
    offset, shift = _POINT[0], _POINT[1]

    def loss(places, model):
        return jnp.sum(probe * _with_seams(model, *places).image((source,)).data)

    slopes = eqx.filter_jit(jax.grad(loss))
    full = slopes((offset, shift), _fold())
    parts = [
        slopes((offset, shift), _fold(nodes=(wl,), weights=(1.0,))) for wl in NODES
    ]
    for i in range(2):
        summed = sum(
            w * np.asarray(part[i]) for w, part in zip(weights, parts, strict=True)
        )
        scale = np.max(np.abs(summed))
        assert scale > 0.0
        np.testing.assert_allclose(
            full[i],
            summed,
            rtol=0,
            atol=float(
                ulps(2 * (NPUP + NFOCAL) + 2 * int(np.ceil(np.log2(NFOCAL))), scale)
            ),
        )


@pytest.mark.parametrize(
    "seam", [0, 1, 2, 3], ids=["offset", "lyot", "position", "flux"]
)
@pytest.mark.float64_only(reason="finite differences")
def test_check_grads_per_seam(seam):
    def one(x):
        return _loss_fn(True)(*_POINT[:seam], x, *_POINT[seam + 1 :])

    def with_slope(x):
        slope = _slopes(True)(*_POINT[:seam], x, *_POINT[seam + 1 :])[seam]
        return one(x), lambda weight: (weight * slope,)

    check_vjp(one, with_slope, (_POINT[seam],), eps=1e-6, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize(
    "kind", ["Fraunhofer", "bound", "frame", "planned", "FullBand", "mask"]
)
def test_fixed_propagator_requires_per_node_binding(kind):
    """Fails if a node silently uses a propagator built for another wavelength.

    The stage is built for the first node: by a reference wavelength, by its own
    wavelength on a grid with the other node for a reference, by the frame of its
    lambda/D grid, or in the cached form ``plan`` returns. The band of both nodes and
    the second node alone are refused; the first node alone is served.
    """
    pupil, focal = _grids()
    first = focal[NODES[0]]
    transform = FullBandFraunhofer(pupil, first.frame, 1)
    op = {
        "Fraunhofer": lambda: Fraunhofer(
            pupil, first, reference_wavelength_nm=NODES[0]
        ),
        "bound": lambda: Fraunhofer(
            pupil,
            focal[NODES[1]],
            reference_wavelength_nm=NODES[1],
            wavelength_nm=NODES[0],
        ),
        "frame": lambda: Fraunhofer(pupil, first),
        "planned": lambda: Fraunhofer(pupil, first),
        "FullBand": lambda: transform,
        "mask": lambda: FocalPlaneMask(transform, jnp.ones(transform.grid_out.shape)),
    }[kind]()
    path = OpticalPath((Stage("fixed", op),))
    if kind == "planned":
        path = path.plan()
    alone = [SpectralRow(Band(wl, wl), (wl,), (1.0,)) for wl in NODES]
    for row in (_fold().row, alone[1]):
        with pytest.raises(ValueError, match=r"fixed.*ChromaticTable"):
            PolychromaticPath(path, _entrance(), row, DIAMETER_M)
    PolychromaticPath(path, _entrance(), alone[0], DIAMETER_M)


@pytest.mark.float64_only(reason="focal_field needs float64")
@pytest.mark.parametrize("kind", ["angular", "window"])
def test_a_mask_that_follows_the_wavelength_serves_every_node(kind):
    """Fails if a mask of fixed size on the sky is refused or bound to a wrong node.

    The opaque disk is 3 lambda/D wide at the first node. At each node the share of the
    light in a pixel is the power per square arcsec of ``focal_field`` times the area
    of the pixel, over the power on the pupil. The disk is 2.25 lambda/D wide at the
    second node and leaves more light there.
    """
    pupil = PixelGrid.pupil(NPUP)
    frame = Frame(NODES[0], DIAMETER_M, "circumscribed")
    if kind == "angular":
        profile = BandLimitedRoundMask(sigma_per_arcsec=30.0)
        mask = AngularMask(profile, FullBandFraunhofer(pupil, frame, 2))
    else:
        window = PixelGrid.focal(32, 0.125, frame)
        far = np.hypot(*(np.asarray(axis) for axis in window.coordinates())) > 1.5
        drawn = FocalPlaneMask(Fraunhofer(pupil, window), jnp.asarray(far * 1.0))
        mask = WindowMask(drawn)
    stages = (
        Stage("mask", mask),
        Stage("lyot_stop", SampledOptic(_stop(), pupil, PlaneKind.PUPIL)),
    )
    sky = PixelGrid.regular((16, 16), 0.02, "arcsec")
    entrance, source = _entrance(), PointSource([0.004, -0.002])
    to_sky = Stage("science", AffineFraunhofer(pupil, sky, DIAMETER_M))
    path = OpticalPath((*stages, to_sky))
    model = PolychromaticPath(path, entrance, NODES, (1.0, 1.0), DIAMETER_M)
    seen = model.node_fractions(source).data[0]
    power = np.sum(np.abs(entrance.data) ** 2) * pupil.pixel_area
    for share, node_nm in zip(seen, NODES, strict=True):
        field = OpticalPath(stages).focal_field(
            entrance,
            source.position_arcsec,
            node_nm,
            sky,
            band=Band(*NODES),
            diameter_m=DIAMETER_M,
        )
        want = np.abs(field.data) ** 2 * sky.pixel_area / power
        atol = float(ulps(8 * NPUP, want.max()))
        np.testing.assert_allclose(share, want, rtol=0, atol=atol)
    assert seen[1].sum() > 1.5 * seen[0].sum()


def test_validation():
    path = _fold().path
    entrance = _entrance()
    with pytest.raises(ValueError, match="equally many"):
        PolychromaticPath(path, entrance, NODES, (1.0,), DIAMETER_M)
    with pytest.raises(ValueError, match="nonnegative"):
        PolychromaticPath(path, entrance, NODES, (1.0, -1.0), DIAMETER_M)
    with pytest.raises(KeyError, match="not a table node"):
        PolychromaticPath(path, entrance, (1800.0, 2399.0), (1.0, 1.0), DIAMETER_M)
    row = SpectralRow(Band(NODES[0], NODES[0]), (NODES[0],), (1.0,))
    larger = ((1.01, 0.0), (0.0, 1.01))
    with pytest.raises(ValueError, match="orthonormal"):
        PolychromaticPath(
            path, entrance, row, DIAMETER_M, entrance_from_detector=larger
        )
    model = _fold()
    with pytest.raises(ValueError, match="at least one source"):
        model.image(())
    with pytest.raises(ValueError, match="spectral_weights"):
        model.image((PointSource([0.0, 0.0], spectral_weights=[1.0, 1.0, 1.0]),))


def test_save_names_are_validated():
    """An unknown stage name, or names without a checkpoint, are errors."""
    with pytest.raises(ValueError, match="unknown save_names"):
        _fold(save_names=("no_such_stage",))
    with pytest.raises(ValueError, match="checkpoint=True"):
        _fold(checkpoint=False, save_names=("science_focal",))
    assert _fold(save_names=("lyot_stop", "science_focal")).save_names == (
        "lyot_stop",
        "science_focal",
    )


def test_forward_mode_agrees_with_reverse_mode_and_taps_are_recorded():
    """The directional derivative of the render equals the inner product of its gradient
    with the direction (forward against reverse, to the lane tolerance), and a tapped
    stage is recorded.
    """
    loss = _loss_fn(False)
    offset = _POINT[0]
    tangent = jnp.asarray(np.random.default_rng(5).standard_normal(offset.shape))

    @jax.jit
    def along(o, tangent):
        return jax.jvp(lambda o: loss(o, *_POINT[1:]), (o,), (tangent,))[1]

    np.testing.assert_allclose(
        along(offset, tangent),
        np.vdot(_slopes(False)(*_POINT)[0], tangent),
        rtol=1e-10 if X64 else 1e-3,
    )
    model = _fold(checkpoint=False)
    _, taps = model.path.at_wavelength(NODES[0]).propagate(
        _entrance(), taps=("lyot_stop",)
    )
    assert "lyot_stop" in taps


def test_saved_fields_differentiate_on_a_single_node():
    """A one-node band with saved complex fields differentiates (no complex
    ``reduce_precision`` on the residual) and matches full recomputation.
    """
    probe = np.random.default_rng(3).standard_normal((NFOCAL, NFOCAL))

    def grad(save_names):
        model = _fold(nodes=(NODES[0],), weights=(1.0,), save_names=save_names)
        source = _sources()[:1]

        def loss(offset):
            return jnp.sum(probe * _with_seams(model, offset).image(source).data)

        return np.asarray(jax.jit(jax.grad(loss))(_POINT[0]))

    saved = grad(("lyot_stop", "science_focal"))
    plain = grad(())
    scale = np.max(np.abs(plain))
    assert scale > 0.0
    np.testing.assert_allclose(
        saved, plain, rtol=0, atol=float(ulps(2 * (NPUP + NFOCAL), scale))
    )


@pytest.mark.float64_only(reason="gradient equality to a few ulp")
def test_planned_image_matches_the_plain_path_in_value_and_shift_gradient():
    """The plan, made outside the trace with a free stop and a focal mask with
    varying rows, gives the same image and shift gradient as the plain path."""
    probe = np.random.default_rng(2).standard_normal((NFOCAL, NFOCAL))
    shift = jnp.asarray([0.3, -0.4])
    planned_model, plain_model = _masked(True, free=("lyot_stop",)), _masked(False)
    assert planned_model.path.stage("lyot_stop").box is None
    assert all(
        op.row_plan is not None for op in planned_model.path.stage("focal_mask").ops
    )

    sources = _sources()

    def value_and_grad(model):
        def loss(s):
            return jnp.sum(probe * _with_seams(model, shift=s).image(sources).data)

        return jax.tree.map(np.asarray, jax.jit(jax.value_and_grad(loss))(shift))

    planned, plain = value_and_grad(planned_model), value_and_grad(plain_model)
    scale = float(np.max(np.abs(plain[1])))
    assert scale > 0.0
    np.testing.assert_allclose(
        planned[0], plain[0], rtol=0, atol=float(ulps(256, abs(plain[0])))
    )
    np.testing.assert_allclose(
        planned[1], plain[1], rtol=0, atol=float(ulps(256, scale))
    )


MASK_ROWS = (NPUP // 2 - 3, NPUP // 2 + 3)


def _masked(planned, checkpoint=True, save_names=(), free=(), nodes=NODES):
    """The toy path with a per-node full-band focal mask in front of the shifted stop.

    Most mask rows are constant along x and a few central ones vary, so the plan prunes
    rows; ``planned`` applies ``plan`` with the stages
    named in ``free``.
    """
    pupil, _ = _grids(nodes=nodes)
    n = 2 * NPUP
    rng = np.random.default_rng(21)

    def mask(wavelength_nm):
        frame = Frame(wavelength_nm, DIAMETER_M, "circumscribed")
        window = mask_window(pupil, 2, frame=frame)
        transform = select_mask_transform(pupil, window, 2, "fft")
        values = np.ones((n, n)) * rng.uniform(0.5, 1.0, size=(n, 1))
        values[n // 2 - 3 : n // 2 + 3] = rng.uniform(0.2, 1.0, size=(6, n))
        return FocalPlaneMask(transform, jnp.asarray(values))

    model = _fold(checkpoint, nodes, (1.0,) * len(nodes))
    stages = list(model.path.stages)
    stages.insert(
        3, Stage("focal_mask", ChromaticTable(tuple(mask(k) for k in nodes), nodes))
    )
    model = replace(
        model, path=OpticalPath(tuple(stages)), save_names=tuple(save_names)
    )
    if planned:
        model = model.plan(PlanDomain(free=free))
    return model


def _set_masks(model, masks):
    return eqx.tree_at(
        lambda m: tuple(op.transmission for op in m.path.stage("focal_mask").ops),
        model,
        tuple(masks),
    )


def _masks(model):
    return tuple(op.transmission for op in model.path.stage("focal_mask").ops)


def _products(model, offset, shift, tangents):
    """Derivative products of the render of a model, as one program: the batched forward
    product (vmap of jvp over drift modes), jvp of jvp, grad of jvp (offset and stop
    shift), vmap of grad over states, and the Gauss-Newton product (linearize, then
    linear_transpose)."""
    source = _sources()[0]

    def render(o, s):
        return _with_seams(model, o, s).image(source).data

    def forward(o, s, t):
        return jax.jvp(lambda x: render(x, s), (o,), (t,))[1]

    @jax.jit
    def products(offset, shift, tangents):
        batched = jax.vmap(lambda t: forward(offset, shift, t))(tangents)
        second = jax.jvp(
            lambda o: forward(o, shift, tangents[0]), (offset,), (tangents[1],)
        )[1]

        def scalar(o, s):
            return jnp.sum(forward(o, s, tangents[0]) ** 2)

        design = jax.grad(scalar, argnums=(0, 1))(offset, shift)
        states = jax.vmap(jax.grad(lambda o: jnp.sum(render(o, shift) ** 2)))(
            offset + 0.1 * tangents
        )
        _, lin = jax.linearize(lambda o: render(o, shift), offset)
        gauss_newton = jax.linear_transpose(lin, offset)(lin(tangents[2]))[0]
        return batched, second, design, states, gauss_newton

    return jax.tree.map(np.asarray, products(offset, shift, tangents))


_PRODUCT_NAMES = (
    "vmap_jvp",
    "jvp_jvp",
    "grad_jvp_offset",
    "grad_jvp_shift",
    "vmap_grad",
    "gauss_newton",
)


@pytest.fixture(scope="module")
def _masked_product_tangents():
    offset = _POINT[0]
    return jnp.asarray(np.random.default_rng(11).standard_normal((3, *offset.shape)))


@pytest.fixture(scope="module")
def _unplanned_masked_products(_masked_product_tangents):
    """The unplanned checkpoint-off definition, evaluated once for both cases."""
    model = _masked(False, False)
    return _products(model, _POINT[0], _POINT[1], _masked_product_tangents)


@pytest.mark.medium(reason="six derivative products of a planned model, two cases")
@pytest.mark.parametrize(
    "save_names", [(), ("focal_mask", "science_focal")], ids=["recompute", "save_names"]
)
def test_planned_masked_path_derivative_products_equal_the_unplanned_definition(
    save_names, _masked_product_tangents, _unplanned_masked_products
):
    """The planned model with the focal mask (pruned rows, windowed transform),
    checkpoint on, with and without ``save_names``, has the same derivative products as
    the unplanned checkpoint-off definition: vmap of jvp over modes, jvp of jvp, grad of
    jvp, vmap of grad over states and the Gauss-Newton product. This is what the pruned
    mask's custom JVP, ``jax.checkpoint`` with named saves and the guards must compose
    to.
    """
    offset, shift = _POINT[0], _POINT[1]
    got = _products(
        _masked(True, True, save_names, free=("lyot_stop",)),
        offset,
        shift,
        _masked_product_tangents,
    )
    want = _unplanned_masked_products
    tol = 1e-10 if X64 else 1e-3
    for name, g, w in zip(
        _PRODUCT_NAMES, jax.tree.leaves(got), jax.tree.leaves(want), strict=True
    ):
        scale = float(np.max(np.abs(w)))
        assert scale > 0.0, name
        np.testing.assert_allclose(g, w, rtol=0, atol=scale * tol, err_msg=name)


def test_planned_guards_keep_compiled_temp_memory_flat_in_the_node_count():
    """The planner's run-time guards keep no per-node copy of a mask or stop
    transmission: compiled forward and gradient temp memory of the planned masked model
    (checkpoint on, nothing saved) is flat from 2 to 4 nodes.

    Basis of the 1.1 bound, measured as the temp ratio of 4 nodes over 2 nodes (float64,
    this toy model): guards on a scalar leaf, forward 1.004 and gradient 1.003; guards
    threaded through the full transmission array, forward 1.32 and gradient 1.004.
    The forward ratio discriminates, and 1.1 sits between the two with room for
    compiler noise on either side.
    """
    probe = jax.jit(lambda x: x + 1.0).lower(jnp.ones(2)).compile()
    if probe.memory_analysis() is None:
        pytest.skip("this backend's compiled executables give no memory_analysis")

    def temps(n_nodes):
        nodes = tuple(1800.0 + 100.0 * i for i in range(n_nodes))
        model = _masked(True, nodes=nodes)
        sources = _sources((1.0,) * n_nodes)

        def loss(o):
            return jnp.sum(_with_seams(model, o).image(sources).data ** 2)

        return (
            _temp_bytes(lambda m: m.image(sources).data, model),
            _temp_bytes(jax.grad(loss), jnp.zeros((NPUP, NPUP))),
        )

    few, many = temps(2), temps(4)
    assert many[0] <= 1.1 * few[0]
    assert many[1] <= 1.1 * few[1]


def _fit_loss(model_planned, model_plain, leaf):
    """Value and gradient of one loss in a free leaf, planned and unplanned."""
    probe, sources = (
        np.random.default_rng(2).standard_normal((NFOCAL, NFOCAL)),
        _sources(),
    )

    def loss(model, value):
        model = (
            _set_masks(model, value)
            if leaf == "mask"
            else eqx.tree_at(
                lambda m: m.path.stage("lyot_stop").transmission, model, value
            )
        )
        return jnp.sum(probe * model.image(sources).data)

    return (
        eqx.filter_jit(jax.value_and_grad(lambda v: loss(model_planned, v))),
        eqx.filter_jit(jax.value_and_grad(lambda v: loss(model_plain, v))),
    )


def test_a_mask_declared_free_can_be_fitted_for_two_steps():
    """With the mask declared free the plan keeps its Babinet form: two gradient steps
    that vary every row (so every constant row varies along x) raise no guard error, and
    the gradient at each step equals the unplanned one. Undeclared, the same first step
    raises and names the remedy.
    """
    plain = _masked(False)
    free = _masked(True, free=("focal_mask",))
    declared = _masked(True)
    assert all(op.row_plan is None for op in free.path.stage("focal_mask").ops)
    assert all(op.row_plan is not None for op in declared.path.stage("focal_mask").ops)
    vg_free, vg_plain = _fit_loss(free, plain, "mask")
    rng = np.random.default_rng(31)
    value = _masks(plain)
    for _ in range(2):
        got, want = vg_free(value), vg_plain(value)
        np.testing.assert_allclose(got[0], want[0], rtol=1e-10 if X64 else 1e-4, atol=0)
        for g, w in zip(got[1], want[1], strict=True):
            scale = float(np.max(np.abs(w)))
            assert scale > 0.0
            np.testing.assert_allclose(
                g, w, rtol=0, atol=scale * (1e-9 if X64 else 1e-3)
            )
        value = tuple(
            np.asarray(v - 0.05 * g / np.abs(g).max() * (1 + 0.1 * rng.random(g.shape)))
            for v, g in zip(*jax.tree.map(np.asarray, (value, want[1])), strict=True)
        )
    vg_declared, _ = _fit_loss(declared, plain, "mask")
    with pytest.raises(RuntimeError, match="declared free"):
        vg_declared(value)


def test_a_stop_declared_free_can_be_fitted_and_an_undeclared_one_refuses():
    """A stop declared free is not windowed or frozen: its transmission differentiates
    to the unplanned gradient, also after a step that fills the whole stop. An
    undeclared stop refuses under differentiation and the message names the remedy.
    """
    plain = _masked(False)
    free = _masked(True, free=("lyot_stop",))
    declared = _masked(True)
    assert free.path.stage("lyot_stop").box is None
    assert declared.path.stage("lyot_stop").box is not None
    stop = plain.path.stage("lyot_stop").transmission
    vg_free, vg_plain = _fit_loss(free, plain, "stop")
    for value in (stop, stop + 0.2):
        got, want = vg_free(value), vg_plain(value)
        np.testing.assert_allclose(got[0], want[0], rtol=1e-10 if X64 else 1e-4, atol=0)
        scale = float(np.max(np.abs(want[1])))
        assert scale > 0.0
        np.testing.assert_allclose(
            got[1], want[1], rtol=0, atol=scale * (1e-9 if X64 else 1e-3)
        )
    vg_declared, _ = _fit_loss(declared, plain, "stop")
    with pytest.raises(ValueError, match="stage 'lyot_stop'"):
        vg_declared(stop)


def test_planning_under_a_trace_falls_back_to_the_unplanned_path():
    """Planning inside a traced function sees no concrete structure, so the plan sets no
    row plan and no stop box (checked on the stages built inside the trace) and the
    image equals the unplanned one; planned outside the trace the same model does get
    both (plan outside ``jit`` to keep the rewrites).
    """
    model = _masked(False)
    sources = _sources()
    domain = PlanDomain()

    def run(m):
        planned = m.plan(domain)
        unplanned = (
            all(op.row_plan is None for op in planned.path.stage("focal_mask").ops),
            planned.path.stage("lyot_stop").box is None,
        )
        return planned.image(sources).data, jnp.asarray(unplanned)

    got, unplanned = jax.jit(run)(model)
    assert np.all(unplanned)
    want = model.image(sources).data
    scale = float(np.max(np.abs(want)))
    np.testing.assert_allclose(got, want, rtol=0, atol=scale * (1e-12 if X64 else 1e-5))
    concrete = model.plan(domain)
    assert any(op.row_plan is not None for op in concrete.path.stage("focal_mask").ops)
    assert concrete.path.stage("lyot_stop").box is not None


def test_free_names_must_be_stages_of_the_path():
    with pytest.raises(ValueError, match="unknown stage"):
        _masked(False).plan(PlanDomain(free=("no_such_stage",)))
