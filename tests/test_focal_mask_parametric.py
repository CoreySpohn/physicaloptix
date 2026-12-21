"""Angular mask modes on three independently sampled focal planes."""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import two_pi
from hwoutils.leaves import canonical, is_param
from hwoutils.testing import ulps
from jax.test_util import check_grads
from optixstuff.grids import Frame, PixelGrid
from optixstuff.spectral import Band, SpectralRow
from scipy.interpolate import BSpline
from scipy.ndimage import map_coordinates

from physicaloptix import (
    ChromaticTable,
    Field,
    Fraunhofer,
    MaskBasis,
    MaskModes,
    ModeBasis,
    OpticalPath,
    ParametricFocalMask,
    PlaneKind,
    PointSource,
    PolychromaticPath,
    Stage,
    mask_basis,
)
from physicaloptix.core.grid import grid_axis
from physicaloptix.elements import FocalPlaneMask, mask_window, select_mask_transform
from physicaloptix.plan import PlanDomain, plan

NODES = (800.0, 1000.0, 1250.0)
CENTER = (0.012, -0.007)
HALF_WIDTH = 0.12
DIAMETER = 6.5


@pytest.fixture(scope="module")
def band():
    pupil = PixelGrid.pupil(16)
    masks, science, axes = [], [], []
    for wl in NODES:
        frame = Frame(wl, DIAMETER, "circumscribed")
        window = mask_window(pupil, 2, frame=frame)
        axis = grid_axis(window.to_arcsec(wl))
        axes.append(axis)
        radius = np.hypot(axis - CENTER[0], axis[:, None] - CENTER[1])
        occulter = 1 - 0.8 * np.maximum(1 - (radius / 0.041) ** 2, 0) ** 3
        transform = select_mask_transform(pupil, window, 2, "fft")
        masks.append(FocalPlaneMask(transform, jnp.asarray(occulter)))
        grid = PixelGrid.regular((12, 12), 0.012, "arcsec").to_lod(wl, frame)
        science.append(Fraunhofer(pupil, grid, on_undersampled="raise"))
    axis = grid_axis(pupil)
    entrance = Field(
        jnp.asarray(np.hypot(axis, axis[:, None]) < 0.48, dtype=complex),
        pupil,
        PlaneKind.PUPIL,
    )
    design = ChromaticTable(tuple(masks), NODES)
    path = OpticalPath(
        (
            Stage("focal_mask", design),
            Stage("science", ChromaticTable(tuple(science), NODES)),
        )
    )
    model = PolychromaticPath(
        path,
        entrance,
        SpectralRow(Band(min(NODES), max(NODES)), NODES, (1, 2, 1)),
        DIAMETER,
    )
    return model, axes


def _stage(band, opd=False):
    model, axes = band
    modes = MaskModes(
        half_width_arcsec=HALF_WIDTH,
        radial_extent_arcsec=0.10,
        radial=4,
        tensor_per_axis=3,
        opd=opd,
    )
    basis = mask_basis(modes, axes, NODES, center_arcsec=CENTER)
    return ParametricFocalMask(model.path.stage("focal_mask"), basis)


def _model(band, stage):
    return eqx.tree_at(lambda m: m.path.stage("focal_mask"), band[0], stage)


def _draw(stage, amp_scale=0.05, opd_scale=20.0):
    rng = np.random.default_rng(0)
    a = rng.normal(0, amp_scale, stage.basis.size)
    w = rng.normal(0, opd_scale, a.shape) if stage.basis.modes.opd else None
    return replace(stage, amplitude=a, opd_nm=w)


def _planned(stage):
    rows = stage.varying_rows()
    ops = tuple(
        replace(op, row_plan=r) for op, r in zip(stage.design.ops, rows, strict=True)
    )
    return replace(stage, design=ChromaticTable(ops, NODES))


def _image(model):
    return model.image(PointSource([0.021, -0.013])).data


@pytest.mark.parametrize("opd", [False, True])
def test_zero_coefficients(band, opd):
    """Detect a constant gain or phase offset, including a spatially uniform phase."""
    stage = _stage(band, opd)
    for q, op in enumerate(stage.design.ops):
        t = stage.transmission(q)
        assert jnp.iscomplexobj(t) == opd
        np.testing.assert_array_equal(t, op.transmission)
    assert stage.amplitude.shape == (stage.basis.size,)
    assert not stage.amplitude.weak_type
    if opd:
        assert not stage.opd_nm.weak_type
    expected = _image(band[0])
    np.testing.assert_allclose(
        _image(_model(band, stage)), expected, rtol=0, atol=ulps(8, expected.max())
    )


@pytest.mark.parametrize("opd, dtype", [(False, jnp.float32), (True, jnp.complex64)])
def test_transmission_uses_coefficient_precision(band, opd, dtype):
    """Detect a host sample table widening a narrowed stage's transmission."""
    stage = _draw(_stage(band, opd))
    narrow = canonical(stage, precision="float32")
    for q in range(len(NODES)):
        expected = stage.transmission(q)
        actual = narrow.transmission(q)
        assert actual.dtype == dtype
        np.testing.assert_allclose(actual, expected, rtol=2e-7, atol=2e-7)


@pytest.mark.float64_only(reason="field superposition residual at 1e-12")
def test_amplitude_affine_in_field(band):
    """Detect nonlinear fractional gain or a disconnected amplitude coefficient."""
    stage = _stage(band)
    model = _model(band, stage)

    @jax.jit
    def fields(a):
        path = eqx.tree_at(lambda p: p.stage("focal_mask").amplitude, model.path, a)
        return jnp.stack(
            [path.at_wavelength(w).propagate(model.entrance)[0].data for w in NODES]
        )

    origin = np.asarray(fields(stage.amplitude))
    responses = np.stack([fields(e) - origin for e in jnp.eye(stage.basis.size)])
    assert np.all(np.linalg.norm(responses.reshape(stage.basis.size, -1), axis=1) > 0)
    for scale in (1, 10):
        a = _draw(stage).amplitude * scale
        signal = fields(a) - origin
        residual = signal - np.tensordot(a, responses, axes=1)
        assert np.linalg.norm(residual) <= 1e-12 * np.linalg.norm(signal)


def _reference_modes(modes, axis, center):
    cubic = BSpline.basis_element(np.arange(-2, 3), extrapolate=False)

    def spline(u):
        return 1.5 * np.nan_to_num(cubic(u))

    x = axis - center[0]
    y = axis - center[1]
    r = np.hypot(x, y[:, None])
    h = modes.half_width_arcsec
    step = (modes.radial_extent_arcsec or h) / (modes.radial + 1)
    maps = []
    for j in range(modes.radial):
        mode = spline(r / step - j)
        if j:
            mode += spline(r / step + j)
        maps.append(mode)
    step = 2 * h / (modes.tensor_per_axis + 3)
    centers = -h + (2 + np.arange(modes.tensor_per_axis)) * step
    for cy in centers:
        for cx in centers:
            maps.append(spline((y[:, None] - cy) / step) * spline((x - cx) / step))
    return np.stack(maps)


def _reference_table(design, maps, amplitude, opd_nm):
    ops = []
    for op, modes, wavelength_nm in zip(
        design.ops, maps, design.wavelengths_nm, strict=True
    ):
        t = op.transmission * (1 + jnp.tensordot(amplitude, modes, axes=1))
        if opd_nm is not None:
            w = jnp.tensordot(opd_nm, modes, axes=1)
            t = t * jnp.exp(1j * two_pi * (w / wavelength_nm))
        ops.append(replace(op, transmission=t))
    return ChromaticTable(tuple(ops), design.wavelengths_nm)


@pytest.mark.parametrize("opd", [False, True])
@pytest.mark.float64_only(reason="independent science image to 1e-12 relative")
def test_independent_spline_image(band, opd):
    """Detect misplaced knots, swapped tensor axes and phase sign or unit errors."""
    stage = _draw(_stage(band, opd))
    maps = [_reference_modes(stage.basis.modes, axis, CENTER) for axis in band[1]]
    reference = _reference_table(stage.design, maps, stage.amplitude, stage.opd_nm)
    for q, op in enumerate(reference.ops):
        np.testing.assert_allclose(
            stage.transmission(q), op.transmission, rtol=1e-12, atol=0
        )
    expected = _image(_model(band, reference))
    error = _image(_model(band, stage)) - expected
    assert np.linalg.norm(error) <= 1e-12 * np.linalg.norm(expected)


def test_row_plan_guard(band):
    """Fails if planning omits support or the image bypasses or misnames the guard."""
    stage = _stage(band, opd=True)
    # A design feature beyond the spline box forces the union to include both.
    t = stage.design.ops[0].transmission.at[0, 3].set(0.75)
    stage = eqx.tree_at(lambda m: m.design.ops[0].transmission, stage, t)
    for q, axis in enumerate(band[1]):
        maps = _reference_modes(stage.basis.modes, axis, CENTER)
        expected = np.flatnonzero(np.any(maps != 0, axis=(0, 2)))
        assert stage.basis.rows[q] == tuple(expected)
        rows = np.union1d(expected, stage.design.ops[q].varying_rows())
        assert stage.varying_rows()[q] == tuple(rows)
    model = _model(band, stage)
    planned = replace(model, path=plan(model.path))
    rows = stage.varying_rows()
    for op, expected in zip(
        planned.path.stage("focal_mask").design.ops, rows, strict=True
    ):
        np.testing.assert_array_equal(op.row_plan, expected)

    @jax.jit
    def image(a, w):
        varied = eqx.tree_at(
            lambda m: (
                m.path.stage("focal_mask").amplitude,
                m.path.stage("focal_mask").opd_nm,
            ),
            planned,
            (a, w),
        )
        return _image(varied)

    rng = np.random.default_rng(0)
    for _ in range(100):
        a, w = rng.normal(size=(2, stage.basis.size))
        jax.block_until_ready(image(a, w))
    outside = next(i for i in range(t.shape[0]) if i not in rows[0])
    edited = eqx.tree_at(
        lambda m: m.path.stage("focal_mask").design.ops[0].transmission,
        planned,
        t.at[outside, 0].set(0.5),
    )
    with pytest.raises(eqx.EquinoxRuntimeError, match="focal_mask"):
        jax.block_until_ready(_image(edited))

    replanned = plan(edited.path).stage("focal_mask")
    assert outside in replanned.varying_rows()[0]
    for op, expected in zip(
        replanned.design.ops, replanned.varying_rows(), strict=True
    ):
        np.testing.assert_array_equal(op.row_plan, expected)


def test_free_parametric_mask_clears_the_row_plan(band):
    """Fails if declaring the mask free keeps any node planned or alters the image.

    The unpruned image agrees with the pruned image to eight ULPs of its peak.
    """
    planned = _model(band, _planned(_draw(_stage(band, opd=True))))
    free = replace(planned, path=plan(planned.path, PlanDomain(free=("focal_mask",))))
    assert all(op.row_plan is None for op in free.path.stage("focal_mask").design.ops)
    expected = _image(planned)
    np.testing.assert_allclose(
        _image(free), expected, rtol=0, atol=ulps(8, expected.max())
    )


@pytest.mark.float64_only(reason="first and second finite differences of intensity")
def test_planned_image_gradients(band):
    """Detect a dropped coefficient tangent or incorrect complex mask derivative."""
    stage = _draw(_planned(_stage(band, opd=True)))
    model = _model(band, stage)
    weights = np.random.default_rng(0).normal(size=(12, 12))
    maps = [_reference_modes(stage.basis.modes, axis, CENTER) for axis in band[1]]

    @jax.jit
    def loss(a, w):
        varied = eqx.tree_at(
            lambda m: (
                m.path.stage("focal_mask").amplitude,
                m.path.stage("focal_mask").opd_nm,
            ),
            model,
            (a, w),
        )
        return jnp.sum(_image(varied) * weights)

    def reference_loss(a, w):
        design = band[0].path.stage("focal_mask")
        reference = _reference_table(design, maps, a, w)
        return jnp.sum(_image(_model(band, reference)) * weights)

    args = (stage.amplitude, stage.opd_nm)
    actual = jax.grad(loss, argnums=(0, 1))(*args)
    expected = jax.jit(jax.grad(reference_loss, argnums=(0, 1)))(*args)
    for grad, reference in zip(actual, expected, strict=True):
        assert np.all(np.abs(reference) > 1e-12)
        assert np.all(np.abs(grad) > 1e-12)
        np.testing.assert_allclose(grad, reference, rtol=1e-10, atol=1e-13)
    check_grads(loss, args, order=2, modes=["rev"], eps=1e-4, atol=1e-8, rtol=1e-6)


@pytest.mark.parametrize("index", [0, 1], ids=["radial", "tensor"])
def test_angular_consistency(band, index):
    """Detect per-node peak normalization and wavelength-dependent coordinates."""
    axes = band[1]
    modes = MaskModes(half_width_arcsec=HALF_WIDTH, radial=1, tensor_per_axis=1)
    # Center on a blue pixel near a red cell corner so their sampled peaks differ.
    center = (axes[0][17], axes[0][14])
    basis = mask_basis(modes, axes, NODES, center_arcsec=center)
    one = jnp.eye(2)[index]
    coords = (axes[2] - axes[0][0]) / (axes[0][1] - axes[0][0])
    yx = np.array(np.meshgrid(coords, coords, indexing="ij"))

    def error(blue, red):
        return np.max(np.abs(map_coordinates(blue, yx, order=3) - red))

    # Calibrate the interpolation floor on the analytic spline itself.
    refs = [_reference_modes(modes, axes[q], center)[index] for q in (0, 2)]
    bound = 1.1 * error(*refs)
    blue, red = (np.asarray(basis.map(one, q)) for q in (0, 2))
    assert error(blue, red) <= bound
    assert error(blue / blue.max(), red / red.max()) > 10 * bound


def test_focal_mask_basis_unchanged(band):
    """Fails if either tensor axis or the mirrored radial basis loses unit peak.

    Four roundings at peak cover the rearranged host polynomial and cast.
    """
    basis = _stage(band).basis
    _, axes = band
    modes = basis.modes

    def old(u):
        # Test-only copy of the former unit-maximum cubic.
        u = np.minimum(np.abs(u), 2.0)
        return np.where(u <= 1, 1 + 0.75 * u**2 * (u - 2), 0.25 * (2 - u) ** 3)

    h = modes.half_width_arcsec
    step = 2 * h / (modes.tensor_per_axis + 3)
    centers = -h + (2 + np.arange(modes.tensor_per_axis)) * step
    radial_step = modes.radial_extent_arcsec / (modes.radial + 1)
    tol = ulps(4, basis.radial.dtype.type(1))
    for k, axis in enumerate(axes):
        x, y = axis - CENTER[0], axis - CENTER[1]
        for values, samples in ((basis.tensor_x[k], x), (basis.tensor_y[k], y)):
            expected = old((samples[None] - centers[:, None]) / step)
            np.testing.assert_allclose(
                values, np.where(abs(samples) < h, expected, 0), rtol=0, atol=tol
            )
        r = np.hypot(x, y[:, None])
        for j, values in enumerate(basis.radial[k]):
            expected = old(r / radial_step - j)
            if j:
                expected += old(r / radial_step + j)
            np.testing.assert_allclose(
                values,
                np.where(r < modes.radial_extent_arcsec, expected, 0),
                rtol=0,
                atol=tol,
            )


def test_basis_edges_and_peaks():
    """Detect a nonunit peak, incorrect support or a radial cusp at the center."""
    modes = MaskModes(half_width_arcsec=1, radial_extent_arcsec=0.75)
    knot_step = modes.radial_extent_arcsec / (modes.radial + 1)
    probe = 1e-4 * knot_step
    # Include every analytic peak and two closely spaced samples at each edge.
    centers = (np.arange(10) + 2) * (2 / 13) - 1
    positive = np.unique(
        np.r_[
            np.linspace(0, 1.01, 151),
            abs(centers),
            np.arange(9) * (0.75 / 9),
            probe,
            1 - 1e-8,
            1,
            0.75 - 1e-8,
            0.75,
        ]
    )
    axis = np.r_[-positive[:0:-1], positive]
    basis = mask_basis(modes, [axis], [1000])
    radial = np.asarray(basis.radial[0])
    np.testing.assert_allclose(radial, radial[:, ::-1, :], atol=1e-12, rtol=0)
    np.testing.assert_allclose(radial, radial[:, :, ::-1], atol=1e-12, rtol=0)
    centerline = radial[1, len(axis) // 2]
    slope = (centerline[axis == probe].item() - centerline[axis == 0].item()) / probe
    assert abs(slope) <= 1e-3 / knot_step
    for edge, functions in (
        (0.75, radial[:, len(axis) // 2]),
        (1, basis.tensor_x[0]),
        (1, basis.tensor_y[0]),
    ):
        functions = np.asarray(functions)
        np.testing.assert_allclose(functions.max(axis=1), 1, atol=1e-12, rtol=0)
        for sign in (-1, 1):
            u = axis * sign
            assert np.max(abs(functions[:, u >= edge])) <= 1e-12
            inner = functions[:, u == edge - 1e-8]
            assert np.max(abs((functions[:, u == edge] - inner) / 1e-8)) <= 1e-12


@pytest.mark.float64_only(reason="operator norm estimate with a 1e-6 margin")
def test_norm_bound(band):
    """Detect a bound ignoring amplitude growth or omitting the largest node."""
    stage = _draw(_planned(_stage(band, opd=True)), 0.3, 60)
    stage = eqx.tree_at(
        lambda m: m.design.ops[-1].transmission, stage, replace_fn=lambda t: 2.5 * t
    )
    prepared = stage.prepare("focal_mask")
    bound = jax.jit(
        lambda a: eqx.tree_at(lambda m: m.amplitude, stage, a).node_norm_bound()
    )(stage.amplitude)
    peaks = [jnp.abs(op.transmission).max() for op in prepared.ops]
    peak = peaks[-1]
    assert peak > max(1, *peaks[:-1])
    np.testing.assert_allclose(bound, peak, rtol=0, atol=ulps(8, peak))
    for wl in NODES:
        op = prepared.at_wavelength(wl)
        assert _power_iteration(op, band[0].entrance) <= bound + 1e-6


def _power_iteration(op, template):
    rng = np.random.default_rng(0)
    shape = template.data.shape
    start = rng.normal(size=shape) + 1j * rng.normal(size=shape)

    def iterate(_, x):
        z = op.adjoint(op(Field(x, template.grid, template.plane))).data
        return z / jnp.linalg.norm(z)

    v = jax.lax.fori_loop(0, 30, iterate, jnp.asarray(start, dtype=template.data.dtype))
    return jnp.linalg.norm(op(Field(v, template.grid, template.plane)).data)


def test_zero_transmission_bound_depends_on_window(band):
    """Detect using the zero window peak as the bound for a cropped Babinet mask."""
    template = band[0].entrance
    frame = Frame(NODES[0], DIAMETER, "circumscribed")
    modes = MaskModes(half_width_arcsec=HALF_WIDTH, radial=1, tensor_per_axis=0)
    for extent_lod in (None, 4):
        window = mask_window(template.grid, 2, frame=frame, extent_lod=extent_lod)
        transform = select_mask_transform(template.grid, window, 2)
        design = ChromaticTable(
            (FocalPlaneMask(transform, jnp.zeros(window.shape)),), NODES[:1]
        )
        axis = grid_axis(window.to_arcsec(NODES[0]))
        stage = ParametricFocalMask(design, mask_basis(modes, [axis], NODES[:1]))
        bound = stage.node_norm_bound()
        if extent_lod is None:
            assert bound == 0
        else:
            assert bound >= 1
            op = stage.prepare().at_wavelength(NODES[0])
            assert _power_iteration(op, template) <= bound + 1e-6


def test_path_fit_selection(band):
    """Detect broken late binding, traced lookup or fitting fixed basis arrays."""
    stage = _draw(_stage(band))
    model = _model(band, stage)
    assert isinstance(
        model.path.at_wavelength(NODES[1]).stage("focal_mask"), FocalPlaneMask
    )
    eager = _image(model)
    np.testing.assert_allclose(
        jax.jit(_image)(model), eager, rtol=0, atol=ulps(32, eager.max())
    )
    assert isinstance(stage.basis, MaskBasis)
    assert not jax.tree.leaves(eqx.filter(stage.basis, is_param))
    selected = jax.tree.map(lambda _: False, model)
    selected = eqx.tree_at(
        lambda m: m.path.stage("focal_mask").amplitude, selected, True
    )
    params = eqx.filter(model, selected)
    fixed = eqx.filter(model, selected, inverse=True)
    grad = eqx.filter_grad(lambda p: _image(eqx.combine(p, fixed)).sum())(params)
    assert np.linalg.norm(grad.path.stage("focal_mask").amplitude) > 0


def test_design_without_declared_rows(band):
    """Detect retaining any plans when one node uses an MFT."""
    stage = _planned(_stage(band))
    op = stage.design.ops[-1]
    transform = Fraunhofer(op.transform.grid_in, op.transform.grid_out)
    ops = (*stage.design.ops[:-1], FocalPlaneMask(transform, op.transmission))
    stage = replace(stage, design=ChromaticTable(ops, NODES))
    assert stage.varying_rows() is None
    replanned = plan(_model(band, stage).path).stage("focal_mask")
    assert all(op.row_plan is None for op in replanned.design.ops)


def test_replanning_traced_design_clears_stale_rows(band):
    """Detect retaining stale plans or dropping a traced edit outside those plans."""
    stage = _draw(_stage(band, opd=True))
    model = _model(band, stage)
    planned = replace(model, path=plan(model.path))
    op = planned.path.stage("focal_mask").design.ops[-1]
    assert op.row_plan is not None and 0 not in op.row_plan
    assert jnp.all(op.transmission[0] == op.transmission[0, 0])
    edited = op.transmission.at[0, 0].set(0.5)

    @jax.jit
    def replan_image(t):
        traced = eqx.tree_at(
            lambda m: m.path.stage("focal_mask").design.ops[-1].transmission,
            planned,
            t,
        )
        path = plan(traced.path)
        assert all(op.row_plan is None for op in path.stage("focal_mask").design.ops)
        return _image(replace(traced, path=path))

    unplanned = eqx.tree_at(
        lambda m: m.path.stage("focal_mask").design.ops[-1].transmission, model, edited
    )
    expected = _image(unplanned)
    assert np.max(np.abs(expected - _image(model))) > ulps(8, expected.max())
    np.testing.assert_allclose(
        replan_image(edited), expected, rtol=0, atol=ulps(32, expected.max())
    )


@pytest.mark.parametrize("nr, nt", [(0, 2), (2, 0)])
def test_single_family(nr, nt):
    """Detect empty-family contraction errors and rows lacking x support."""
    modes = MaskModes(half_width_arcsec=1, radial=nr, tensor_per_axis=nt)
    axis = np.linspace(-1, 1, 15)
    basis = mask_basis(modes, [axis], [900], dtype=jnp.float32)
    assert basis.size == nr + nt**2
    assert (
        basis.radial.dtype
        == basis.tensor_y.dtype
        == basis.tensor_x.dtype
        == jnp.float32
    )
    expected = _reference_modes(modes, axis, (0, 0)).sum(axis=0)
    actual = basis.map(jnp.ones(basis.size, dtype=jnp.float32), 0)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=ulps(8, actual.max()))
    displaced = mask_basis(modes, [axis], [900], center_arcsec=(5, 0))
    assert displaced.rows == ((),)


@pytest.mark.parametrize("dtype", [jnp.int32, jnp.float16, jnp.complex64, "invalid"])
def test_mask_basis_rejects_other_dtypes(dtype):
    """Detect silently accepting unsupported sample precisions."""
    modes = MaskModes(half_width_arcsec=1, radial=1, tensor_per_axis=0)
    with pytest.raises(ValueError, match=r"dtype.*float32 or float64"):
        mask_basis(modes, [[-0.5, 0.5]], [900], dtype=dtype)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"radial": -1}, "radial"),
        ({"tensor_per_axis": -1}, "tensor_per_axis"),
        ({"radial": 0, "tensor_per_axis": 0}, "at least one"),
        ({"half_width_arcsec": 0}, "half_width"),
        ({"radial_extent_arcsec": 0}, "extent"),
        ({"radial_extent_arcsec": 2}, "extent"),
    ],
)
def test_mode_validation(kwargs, message):
    """Detect accepting an empty, negative or out-of-box basis."""
    with pytest.raises(ValueError, match=message):
        MaskModes(**({"half_width_arcsec": 1} | kwargs))


def test_mode_scalars_are_hashable_python_values():
    """Detect a NumPy scalar width or flag making the static spec unhashable."""
    modes = MaskModes(
        half_width_arcsec=np.array(0.7),
        radial_extent_arcsec=np.array(0.5),
        opd=np.bool_(True),
    )
    assert hash(modes) == hash(
        MaskModes(half_width_arcsec=0.7, radial_extent_arcsec=0.5, opd=True)
    )
    assert type(modes.half_width_arcsec) is float and modes.opd is True


def test_stage_validation(band):
    """Detect mismatched wavelengths, invalid design elements and coefficient shapes."""
    stage = _stage(band)
    with pytest.raises(KeyError, match="not a table node"):
        stage.at_wavelength(np.nextafter(NODES[0], np.inf))
    with pytest.raises(ValueError, match="wavelength"):
        replace(stage, design=ChromaticTable(stage.design.ops, NODES[::-1]))
    with pytest.raises(ValueError, match="FocalPlaneMask"):
        replace(stage, design=band[0].path.stage("science"))
    with pytest.raises(ValueError, match="amplitude"):
        replace(stage, amplitude=jnp.ones((1, stage.basis.size)))
    with pytest.raises(ValueError, match="opd_nm"):
        replace(stage, opd_nm=jnp.zeros(stage.basis.size))
    enabled = _stage(band, opd=True)
    with pytest.raises(ValueError, match="opd_nm"):
        replace(enabled, opd_nm=None)
    with pytest.raises(ValueError, match="opd_nm"):
        replace(enabled, opd_nm=jnp.ones(enabled.basis.size + 1))

    small = mask_basis(stage.basis.modes, np.zeros((3, 4)), NODES)
    with pytest.raises(ValueError, match="window"):
        replace(stage, basis=small)

    complex_op = replace(
        stage.design.ops[0],
        transmission=stage.design.ops[0].transmission.astype(complex),
    )
    with pytest.raises(ValueError, match="real"):
        replace(
            stage, design=ChromaticTable((complex_op, *stage.design.ops[1:]), NODES)
        )


def test_sampled_basis_constants():
    """Detect exposing supplied samples as fit leaves or dropping their axis order."""
    modes = MaskModes(half_width_arcsec=1, radial=0, tensor_per_axis=1)
    row = jnp.asarray([[[0.25, 0.5]]])
    col = jnp.asarray([[[0.75, 1.0]]])
    basis = MaskBasis(
        modes=modes,
        center_arcsec=(0, 0),
        wavelengths_nm=(1000,),
        radial=jnp.empty((1, 0, 2, 2)),
        tensor_y=row,
        tensor_x=col,
        rows=((0, 1),),
    )
    assert not jax.tree.leaves(eqx.filter(basis, is_param))
    assert isinstance(basis.radial, np.ndarray)
    assert isinstance(basis.tensor_y, np.ndarray)
    assert isinstance(basis.tensor_x, np.ndarray)
    np.testing.assert_array_equal(
        basis.map(jnp.ones(1), 0), row[0, 0, :, None] * col[0, 0, None, :]
    )


def test_basis_map_requires_a_concrete_int(band):
    """Detect a traced index transferring whole tables to the device."""
    stage = _stage(band)
    with pytest.raises(TypeError, match="concrete Python int"):
        jax.jit(lambda node: stage.basis.map(stage.amplitude, node))(0)


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("radial", np.zeros((1, 1, 2)), "radial.*shape"),
        ("tensor_y", np.zeros((1, 1)), "tensor_y.*shape"),
        ("tensor_x", np.zeros((1, 1, 2, 2)), "tensor_x.*shape"),
        ("radial", np.zeros((2, 1, 2, 2)), "radial.*node count"),
        ("tensor_y", np.zeros((2, 1, 2)), "tensor_y.*node count"),
        ("tensor_x", np.zeros((2, 1, 2)), "tensor_x.*node count"),
        ("radial", np.zeros((1, 2, 2, 2)), "radial.*mode count"),
        ("tensor_y", np.zeros((1, 2, 2)), "tensor_y.*mode count"),
        ("tensor_x", np.zeros((1, 2, 2)), "tensor_x.*mode count"),
        ("radial", np.zeros((1, 1, 2, 3)), "window"),
        ("tensor_y", np.zeros((1, 1, 3)), "window"),
        ("tensor_x", np.zeros((1, 1, 3)), "window"),
        ("rows", (), "rows.*one entry per node"),
        ("rows", ((1, 0),), "rows.*sorted and unique"),
        ("rows", ((0, 0, 1),), "rows.*sorted and unique"),
        ("rows", ((-1, 0, 1),), "rows.*in-range integers"),
        ("rows", ((0, 1, 2),), "rows.*in-range integers"),
        ("rows", ((0, 1.0),), "rows.*in-range integers"),
        ("rows", ((1,),), "rows.*miss active"),
        ("rows", ((0,),), "rows.*miss active"),
        ("wavelengths_nm", (0,), "wavelengths.*finite and positive"),
        ("wavelengths_nm", (-1,), "wavelengths.*finite and positive"),
        ("wavelengths_nm", (np.nan,), "wavelengths.*finite and positive"),
        ("wavelengths_nm", (np.inf,), "wavelengths.*finite and positive"),
    ],
)
def test_basis_validation(field, value, message):
    """Detect malformed table shapes, unsupported wavelengths or unsafe row metadata."""
    samples = dict(
        modes=MaskModes(half_width_arcsec=1, radial=1, tensor_per_axis=1, opd=True),
        center_arcsec=(0, 0),
        wavelengths_nm=(900,),
        radial=[[[[1, 0], [0, 0]]]],
        tensor_y=[[[0, 1]]],
        tensor_x=[[[1, 0]]],
        rows=((0, 1),),
    )
    samples[field] = value
    with pytest.raises(ValueError, match=message):
        MaskBasis(**samples)


def test_masked_path_has_a_finite_bound(band):
    """Detect a mask stage that leaves a linearized path without a finite gain.

    Fails if ``ParametricFocalMask`` or its bound node stops declaring field
    linearity, spectrum preservation and a norm bound, which marks every
    linearization through a mask as unbounded.
    """
    stage = _draw(_planned(_stage(band, opd=True)))
    path = _model(band, stage).path
    entrance = band[0].entrance
    n = entrance.grid.shape[0]
    x = jnp.arange(n) / n
    basis = ModeBasis(
        jnp.stack([jnp.ones((n, n)), jnp.cos(2 * np.pi * x) * jnp.ones((n, 1))]),
        jnp.zeros(2),
    )
    for node in NODES:
        lin = path.at_wavelength(node).linearize(entrance, basis, wavelength_nm=node)
        assert lin.response.remainder.bounded
        assert np.isfinite(float(lin.response.remainder.path_gain))
