"""``PolychromaticPath`` on a 32 px, 2-node toy path.

The path holds every shared seam once: an OPD offset (``SampledPhaseScreen``),
a stop with a shift (``SampledOptic.shift_px``) and a per-node science grid
(``ChromaticTable``). Truth sources and tolerance bases:

- Per-node independent paths built the direct way (each node its own plain
  ``PhaseScreen`` and ``Fraunhofer``), summed with unit-sum weights: the
  late-bound fold is the same arithmetic, so the images agree to the
  floating-point floor of the independent accumulation.
- Linearity of the sum: the gradient of a shared leaf through the whole fold
  equals the weight-summed gradients of the one-node folds (exact-algebra,
  with forward and reverse accumulation roundoff).
- ``jax.test_util.check_grads`` per seam (finite-difference basis: central
  difference at eps 1e-6, truncation error about 1e-9 relative, measured
  2e-5 relative at the default eps 1e-4 for the source position; rtol 1e-6);
  the Lyot shift is checked at the non-integer shift (0.3, -0.4) because
  order-1 interpolation has a gradient kink at integer shifts.
- Checkpoint on and off are the same computation: equal values and gradients.
"""

from dataclasses import replace

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.numerics import eps
from hwoutils.testing import ulps
from jax.test_util import check_grads
from optixstuff.grids import Frame, PixelGrid

import physicaloptix.elements.base as base_module
import physicaloptix.operators as operators
import physicaloptix.path as path_module
from physicaloptix.core import ChromaticTable, Field, PlaneKind
from physicaloptix.core.grid import grid_axis
from physicaloptix.elements import (
    ModeBasis,
    PhaseScreen,
    SampledOptic,
    SampledPhaseScreen,
)
from physicaloptix.path import OpticalPath, Stage
from physicaloptix.polychromatic import PolychromaticPath
from physicaloptix.sources import PointSource
from physicaloptix.transforms import Fraunhofer

NPUP = 32
NODES = (1800.0, 2400.0)
RAW_WEIGHTS = (1.0, 3.0)
DIAMETER_M = 6.5
NFOCAL = 24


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
    return jnp.asarray(amp)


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
    amp = _pupil_amplitude()
    grid = PixelGrid.pupil(NPUP)
    energy = jnp.sum(amp**2) * grid.pixel_area
    return Field(
        data=jnp.full((NPUP, NPUP), 1.0 / jnp.sqrt(energy), dtype=complex),
        grid=grid,
        plane=PlaneKind.PUPIL,
    )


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
            "entrance_pupil", SampledOptic(_pupil_amplitude(), pupil, PlaneKind.PUPIL)
        ),
        Stage(
            "fixed_opd", PhaseScreen(_fixed_opd_basis(), pupil, wavelength_nm=nodes[0])
        ),
        Stage("ote_offset", SampledPhaseScreen(jnp.zeros((NPUP, NPUP)), pupil)),
        Stage(
            "lyot_stop",
            SampledOptic(_stop(), pupil, PlaneKind.PUPIL, shift_px=jnp.zeros(2)),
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
        nodes,
        weights,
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
        model = eqx.tree_at(lambda m: m.path.stage("lyot_stop").shift_px, model, shift)
    return model


def _direct_node_image(wavelength_nm, source, offset, shift, nodes=NODES):
    """One node the direct way: plain per-node stages, no late binding."""
    pupil, focal = _grids(nodes=nodes)
    stop = SampledOptic(_stop(), pupil, PlaneKind.PUPIL, shift_px=shift)
    stages = (
        Stage(
            "entrance_pupil", SampledOptic(_pupil_amplitude(), pupil, PlaneKind.PUPIL)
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
    out, _ = OpticalPath(stages).propagate(field)
    return out.intensity().data * out.grid.pixel_area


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
def test_image_equals_independent_per_node_paths_summed(nodes, raw_weights, spectral):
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
    image = product.data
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
        atol=float(ulps(4 * NPUP + 4, jnp.max(expected))),
    )
    assert float(jnp.max(image)) > 0.0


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
    1.1, ten percent above the measured ratio and far below any per-node growth.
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

    few, many = temps(2), temps(8)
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
        model, wavelengths_nm=NODES[::-1], weights=RAW_WEIGHTS[::-1]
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


def _loss_fn(checkpoint, save_names=()):
    sources = _sources()
    weights = jnp.asarray(np.random.default_rng(1).standard_normal((NFOCAL, NFOCAL)))

    def loss(offset, shift, position, flux):
        model = _with_seams(_fold(checkpoint, save_names=save_names), offset, shift)
        src = (
            eqx.tree_at(
                lambda s: (s.position_arcsec, s.flux), sources[0], (position, flux)
            ),
            sources[1],
        )
        return jnp.sum(weights * model.image(src).data)

    return loss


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
    grads_on = jax.grad(on, argnums=(0, 1, 2, 3))(*_POINT)
    grads_off = jax.grad(off, argnums=(0, 1, 2, 3))(*_POINT)
    for g_on, g_off in zip(grads_on, grads_off, strict=True):
        scale = jnp.max(jnp.abs(g_off))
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
    saved = _loss_fn(True, ("lyot_stop", "science_focal"))
    plain = _loss_fn(True)
    reference = plain(*_POINT)
    np.testing.assert_allclose(
        saved(*_POINT),
        reference,
        rtol=(2 * NPUP + 2 * int(np.ceil(np.log2(NFOCAL)))) * eps(reference.dtype),
        atol=0,
    )
    grads_saved = jax.grad(saved, argnums=(0, 1, 2, 3))(*_POINT)
    grads_plain = jax.grad(plain, argnums=(0, 1, 2, 3))(*_POINT)
    for g_saved, g_plain in zip(grads_saved, grads_plain, strict=True):
        scale = jnp.max(jnp.abs(g_plain))
        assert scale > 0.0
        np.testing.assert_allclose(
            g_saved,
            g_plain,
            rtol=0,
            atol=float(
                ulps(2 * (NPUP + NFOCAL) + 2 * int(np.ceil(np.log2(NFOCAL))), scale)
            ),
        )


def test_structured_fold_leaves_value_and_every_gradient_unchanged(monkeypatch):
    """The structured fold (custom JVP, adjoint transpose) is the same function as the
    plain sequential fold: the value and the gradients with respect to the offset (a
    phasor leaf), the stop shift (a stage leaf), and the source position and flux (the
    field entering the path) agree.
    """
    adjoint = _loss_fn(False)
    with monkeypatch.context() as patch:
        patch.setattr(path_module, "fold", operators.plain_fold)
        plain = _loss_fn(False)
        reference = plain(*_POINT)
        grads_plain = jax.grad(plain, argnums=(0, 1, 2, 3))(*_POINT)
    np.testing.assert_allclose(
        adjoint(*_POINT),
        reference,
        rtol=(2 * NPUP + 2 * int(np.ceil(np.log2(NFOCAL)))) * eps(reference.dtype),
        atol=0,
    )
    grads_adjoint = jax.grad(adjoint, argnums=(0, 1, 2, 3))(*_POINT)
    for g_adjoint, g_plain in zip(grads_adjoint, grads_plain, strict=True):
        scale = jnp.max(jnp.abs(g_plain))
        assert scale > 0.0
        np.testing.assert_allclose(
            g_adjoint,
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
    probe = jnp.asarray(np.random.default_rng(1).standard_normal((NFOCAL, NFOCAL)))
    offset, shift = _POINT[0], _POINT[1]

    def loss(model, offset, shift):
        return jnp.sum(probe * _with_seams(model, offset, shift).image((source,)).data)

    full = jax.grad(loss, argnums=(1, 2))(_fold(), offset, shift)
    parts = [
        jax.grad(loss, argnums=(1, 2))(
            _fold(nodes=(wl,), weights=(1.0,)), offset, shift
        )
        for wl in NODES
    ]
    for i in range(2):
        summed = sum(w * part[i] for w, part in zip(weights, parts, strict=True))
        scale = jnp.max(jnp.abs(summed))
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
@pytest.mark.float64_only(reason="finite-difference check_grads")
def test_check_grads_per_seam(seam):
    loss = _loss_fn(True)

    def one(x):
        args = list(_POINT)
        args[seam] = x
        return loss(*args)

    check_grads(
        one, (_POINT[seam],), order=1, modes=["rev"], eps=1e-6, atol=1e-6, rtol=1e-6
    )


def test_validation():
    path = _fold().path
    entrance = _entrance()
    with pytest.raises(ValueError, match="one weight per node"):
        PolychromaticPath(path, entrance, NODES, (1.0,), DIAMETER_M)
    with pytest.raises(ValueError, match="non-negative"):
        PolychromaticPath(path, entrance, NODES, (1.0, -1.0), DIAMETER_M)
    with pytest.raises(KeyError, match="not a table node"):
        PolychromaticPath(path, entrance, (1800.0, 2399.0), (1.0, 1.0), DIAMETER_M)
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


def test_structured_fold_supports_forward_mode_and_taps_use_the_plain_fold():
    """Forward mode through the path rule matches the finite-difference slope of the
    value, and taps and save names are served by the plain fold.
    """
    loss = _loss_fn(False)
    offset = _POINT[0]
    tangent = jnp.asarray(np.random.default_rng(5).standard_normal(offset.shape))
    _, forward = jax.jvp(lambda o: loss(o, *_POINT[1:]), (offset,), (tangent,))
    reverse = jax.grad(lambda o: loss(o, *_POINT[1:]))(offset)
    np.testing.assert_allclose(forward, jnp.vdot(reverse, tangent), rtol=1e-4)
    model = _fold(checkpoint=False)
    _, taps = model.path.at_wavelength(NODES[0]).propagate(
        _entrance(), taps=("lyot_stop",)
    )
    assert "lyot_stop" in taps


def test_saved_fields_differentiate_on_a_single_node():
    """A one-node band with saved complex fields differentiates (no complex
    ``reduce_precision`` on the residual) and matches full recomputation.
    """
    probe = jnp.asarray(np.random.default_rng(3).standard_normal((NFOCAL, NFOCAL)))

    def grad(save_names):
        def loss(offset):
            model = _with_seams(
                _fold(nodes=(NODES[0],), weights=(1.0,), save_names=save_names),
                offset=offset,
            )
            return jnp.sum(probe * model.image(_sources()[:1]).data)

        return jax.grad(loss)(_POINT[0])

    saved = grad(("lyot_stop", "science_focal"))
    plain = grad(())
    scale = jnp.max(jnp.abs(plain))
    assert scale > 0.0
    np.testing.assert_allclose(
        saved, plain, rtol=0, atol=float(ulps(2 * (NPUP + NFOCAL), scale))
    )


def _shift_calls(monkeypatch):
    calls = []
    real = base_module.shift_image

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(base_module, "shift_image", counting)
    return calls


def test_lyot_shift_is_interpolated_once_per_image(monkeypatch):
    """The shifted stop is interpolated once per image, planned or not, not per node
    and source."""
    calls = _shift_calls(monkeypatch)
    model = _with_seams(_fold(), shift=jnp.asarray([0.3, -0.4]))
    jax.make_jaxpr(lambda m: m.plan().image(_sources()).data)(model)
    assert len(calls) == 1
    calls.clear()
    jax.make_jaxpr(lambda m: m.image(_sources()).data)(model)
    assert len(calls) == 1


@pytest.mark.float64_only(reason="gradient equality to a few ulp")
def test_planned_image_matches_the_plain_path_in_value_and_shift_gradient():
    """The plan gives the same image and shift gradient as the plain path."""
    probe = jnp.asarray(np.random.default_rng(2).standard_normal((NFOCAL, NFOCAL)))
    shift = jnp.asarray([0.3, -0.4])

    def value_and_grad(shift, planned):
        def loss(s):
            model = _with_seams(_fold(), shift=s)
            model = model.plan() if planned else model
            return jnp.sum(probe * model.image(_sources()).data)

        return jax.value_and_grad(loss)(shift)

    planned, plain = value_and_grad(shift, True), value_and_grad(shift, False)
    scale = float(jnp.max(jnp.abs(plain[1])))
    assert scale > 0.0
    np.testing.assert_allclose(
        planned[0], plain[0], rtol=0, atol=float(ulps(256, abs(plain[0])))
    )
    np.testing.assert_allclose(
        planned[1], plain[1], rtol=0, atol=float(ulps(256, scale))
    )


def test_gauss_newton_product_equals_the_plain_fold(monkeypatch):
    """``linearize`` then ``linear_transpose`` of the render (the Gauss-Newton product)
    through the structured fold equals the same product through the plain fold.
    """
    sources = _sources()
    vec = jnp.asarray(np.random.default_rng(7).standard_normal((NPUP, NPUP)))

    def product():
        def render(offset):
            model = _with_seams(_fold(False), offset, _POINT[1])
            return model.image(sources[0]).data

        offset = _POINT[0]
        _, jvp = jax.linearize(render, offset)
        return jax.linear_transpose(jvp, offset)(jvp(vec))[0]

    got = product()
    with monkeypatch.context() as patch:
        patch.setattr(path_module, "fold", operators.plain_fold)
        want = product()
    scale = float(jnp.max(jnp.abs(want)))
    assert scale > 0.0
    np.testing.assert_allclose(
        got, want, rtol=0, atol=scale * (1e-10 if jax.config.jax_enable_x64 else 1e-4)
    )


def _fold_derivative_products(offset, shift, tangents):
    """Higher-order products of the render through whichever fold is installed.

    Returns the batched forward product (vmap of jvp over a batch of drift modes), the
    second-order product (jvp of jvp), and the gradient of a forward product with
    respect to the offset and the stop shift (reverse over forward).
    """
    sources = _sources()

    def render(o, s):
        return _with_seams(_fold(False), o, s).image(sources[0]).data

    def forward(o, s, t):
        return jax.jvp(lambda x: render(x, s), (o,), (t,))[1]

    batched = jax.vmap(lambda t: forward(offset, shift, t))(tangents)
    second = jax.jvp(
        lambda o: forward(o, shift, tangents[0]), (offset,), (tangents[1],)
    )[1]

    def scalar(o, s):
        return jnp.sum(forward(o, s, tangents[0]) ** 2)

    return batched, second, jax.grad(scalar, argnums=(0, 1))(offset, shift)


def test_higher_order_products_equal_the_plain_fold(monkeypatch):
    """The field-factor build (vmap of jvp over drift modes), jvp of jvp and grad of jvp
    (Gauss-Newton and design products) through the structured fold equal the plain fold.
    """
    offset, shift = _POINT[0], _POINT[1]
    tangents = jnp.asarray(
        np.random.default_rng(11).standard_normal((3, *offset.shape))
    )
    got = _fold_derivative_products(offset, shift, tangents)
    with monkeypatch.context() as patch:
        patch.setattr(path_module, "fold", operators.plain_fold)
        want = _fold_derivative_products(offset, shift, tangents)
    tol = 1e-10 if jax.config.jax_enable_x64 else 1e-3
    for name, g, w in zip(
        ("vmap_jvp", "jvp_jvp", "grad_jvp_offset", "grad_jvp_shift"),
        jax.tree.leaves(got),
        jax.tree.leaves(want),
        strict=True,
    ):
        scale = float(jnp.max(jnp.abs(w)))
        assert scale > 0.0, name
        np.testing.assert_allclose(g, w, rtol=0, atol=scale * tol, err_msg=name)
