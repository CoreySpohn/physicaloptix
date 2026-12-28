"""``reference_node_fractions``: the mask-out reference fraction after the last lossy
stop.

Truth source: the full conjugate-grid detector sum. The pupil field after the stop and
the support is formed by hand (entrance samples times the renderer transmission times
the support array), propagated by ``Fraunhofer`` onto a complete conjugate focal grid
(``N`` samples at one lambda/D, where ``n_focal * du * dx = 1``), and its focal energy
``sum |E|^2 du^2`` is divided by the entrance energy ``sum |E0|^2 dx^2``. Parseval makes
that the pupil energy ratio, and it shares no code with the function under test (no path
fold, no ``entrance_energy``, no stage preparation). Tolerance basis: spike, ``TOL``,
the 1e-4 of the acceptance test over a measured floating-point floor (3e-7 in float32).
Each test records its failing mutants: the same comparison on a deliberately broken
input must miss by more than ten times the tolerance.

The relay is pupil, a focal transform pair around an occulting mask, the placed stop and
a wavelength-dependent support that clips the stop on one side, so the energy depends on
the stop placement through the support and a reference taken before the support differs.
"""

import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.testing import ulps
from optixstuff import Placement
from optixstuff.grids import Frame, PixelGrid
from optixstuff.spectral import Band, Quadrature
from slopes import check_slopes
from test_support_outline import FRAME, D, N, demo_outline

from physicaloptix.core import Field, PlaneKind
from physicaloptix.core.chromatic import ChromaticTable
from physicaloptix.core.grid import grid_axis
from physicaloptix.elements import CoordinateInversion, PlacedStop, SampledOptic
from physicaloptix.path import OpticalPath, Stage, reference_node_fractions
from physicaloptix.transforms import Fraunhofer, Fresnel

X64 = jax.config.jax_enable_x64
PITCH = D / N
NODES = (1000.0, 1100.0, 1200.0)
# tol: spike, the acceptance threshold of the reference fraction; the measured gap to
# the conjugate-grid sum is 3e-7 in float32 and 2e-15 in float64 (two MFT products of 48
# terms).
TOL = 1e-4
SCIENCE = (np.array([0.37, -0.22]) * 0.5, 0.20)  # shift (m), clock (rad)
CALIBRATION = (np.array([-0.10, 0.05]) * 0.5, -0.05)
GRAD_EPS = 1e-6 if X64 else 1e-3
GRAD_TOL = 1e-6 if X64 else 1e-2  # tol: spike, as in the renderer tests


@pytest.fixture(scope="module")
def parts():
    pupil = PixelGrid.pupil(N)
    focal = PixelGrid.focal(N, 1.0, Frame(NODES[0], 1.0, "circumscribed"))
    axis = np.asarray(grid_axis(pupil))
    xx, yy = np.meshgrid(axis, axis)
    disk = (xx**2 + yy**2 <= 0.25).astype(float)
    entrance = Field(jnp.asarray(disk), pupil, PlaneKind.PUPIL)
    supports = []
    for node in NODES:
        # asymmetric clipping: a disk off-centre toward -x, wider at longer wavelength
        radius = 0.36 * node / NODES[1]
        keep = ((xx + 0.03) ** 2 + (yy - 0.02) ** 2) <= radius**2
        supports.append(
            SampledOptic(jnp.asarray(keep.astype(float)), pupil, PlaneKind.PUPIL)
        )
    return {
        "pupil": pupil,
        "focal": focal,
        "entrance": entrance,
        "supports": tuple(supports),
        "xx": xx,
        "yy": yy,
    }


def _placement(state):
    shift, clock = state
    return Placement(shift_m=shift, clock_rad=clock, frame=FRAME)


def _stop(parts, placement):
    return PlacedStop(demo_outline(), placement, parts["pupil"], pupil_diameter_m=D)


def _relay(
    parts, placement, nodes=NODES, with_mask=True, transparent=False, flip=False
):
    stages = []
    if with_mask:
        axis = np.asarray(grid_axis(parts["focal"]))
        fx, fy = np.meshgrid(axis, axis)
        occulter = jnp.asarray(
            np.ones_like(fx) if transparent else (fx**2 + fy**2 > 3.0**2).astype(float)
        )
        stages += [
            Stage(
                "to_focal",
                Fraunhofer(parts["pupil"], parts["focal"], on_undersampled="record"),
            ),
            Stage(
                "focal_mask", SampledOptic(occulter, parts["focal"], PlaneKind.FOCAL)
            ),
            Stage(
                "to_lyot",
                Fraunhofer(
                    parts["focal"],
                    parts["pupil"],
                    plane_in=PlaneKind.FOCAL,
                    plane_out=PlaneKind.PUPIL,
                    on_undersampled="record",
                ),
            ),
        ]
        for axis in FLIPS if flip else ():  # a reflection before the stop
            stages.append(
                Stage(f"flip_{axis}", CoordinateInversion(parts["pupil"], axis=axis))
            )
    stages.append(Stage("lyot_stop", _stop(parts, placement)))
    stages.append(Stage("si_support", ChromaticTable(parts["supports"], nodes)))
    return OpticalPath(tuple(stages))


FLIPS = ("x", "y")
DROPPED = ("to_focal", "focal_mask", "to_lyot")


def _fractions(parts, state, entrance_scale=1.0, **kwargs):
    relay = _relay(parts, _placement(state))
    kwargs.setdefault("through", "si_support")
    kwargs.setdefault("without", DROPPED)
    entrance = Field(
        entrance_scale * parts["entrance"].data,
        parts["entrance"].grid,
        PlaneKind.PUPIL,
    )
    return reference_node_fractions(relay, entrance, NODES, **kwargs)


def _oracle(parts, state, apply_support=True):
    """Focal energy on the complete conjugate grid over the entrance energy, by hand."""
    placement = _placement(state)
    t = _stop(parts, placement).transmission()
    detector = Fraunhofer(parts["pupil"], parts["focal"], on_undersampled="record")
    entrance = parts["entrance"].data
    dx2 = parts["pupil"].pixel_area
    du2 = parts["focal"].pixel_area
    out = []
    for support in parts["supports"]:
        data = entrance * t * (support.transmission if apply_support else 1.0)
        focal = detector.forward(Field(data, parts["pupil"], PlaneKind.PUPIL))
        out.append(
            jnp.sum(jnp.abs(focal.data) ** 2)
            * du2
            / (jnp.sum(jnp.abs(entrance) ** 2) * dx2)
        )
    return jnp.stack(out)


@vv.case("reference-fraction", "code-verification", basis="spike")
def test_the_reference_fraction_equals_the_conjugate_grid_sum_at_two_states(
    parts, record_property
):
    """Fails if the fraction after the support, mask out, differs from the full
    conjugate-grid detector sum at the science state or at a distinct calibration state,
    if the two states give one number (the ratio of the two survives), or if the energy
    is taken before the support (the stop alone) or with the mask in: each mutant misses
    by over ten times ``TOL``."""
    science = _fractions(parts, SCIENCE)
    calibration = _fractions(parts, CALIBRATION)
    for result, state in ((science, SCIENCE), (calibration, CALIBRATION)):
        gap = float(jnp.max(jnp.abs(result - _oracle(parts, state))))
        record_property("gap", float(gap))
        assert gap < TOL
    spread = float(jnp.max(jnp.abs(science - calibration)))
    record_property("state_difference", float(spread))
    assert spread > 10 * TOL
    assert (
        float(jnp.ptp(science)) > 10 * TOL
    )  # the nodes differ: the support is chromatic
    before_support = _fractions(parts, SCIENCE, through="lyot_stop")
    miss = float(jnp.max(jnp.abs(before_support - science)))
    record_property("mutant_before_support", float(miss))
    assert miss > 10 * TOL
    relay = _relay(parts, _placement(SCIENCE))
    mask_in = reference_node_fractions(
        relay, parts["entrance"], NODES[:1], through="si_support"
    )
    miss = float(jnp.abs(mask_in[0] - science[0]))
    record_property("mutant_mask_in", float(miss))
    assert miss > 10 * TOL


@vv.case("reference-fraction", "code-verification", basis="exact-algebra")
def test_the_fraction_does_not_depend_on_the_entrance_amplitude(parts, record_property):
    """Fails if the denominator is not the energy of the illuminated entrance pupil:
    tripling the entrance amplitude leaves every fraction unchanged to
    ``ulps(8, 1)``, and a denominator fixed at one (the mutant) changes them by a
    factor of about seven."""
    base = _fractions(parts, SCIENCE)
    scaled = _fractions(parts, SCIENCE, entrance_scale=3.0)
    np.testing.assert_allclose(
        np.asarray(scaled), np.asarray(base), rtol=0, atol=float(ulps(8, 1.0))
    )
    relay = _relay(parts, _placement(SCIENCE))
    out, _ = (
        OpticalPath(
            tuple(s for s in relay.stages if s.name in ("lyot_stop", "si_support"))
        )
        .at_wavelength(NODES[0])
        .propagate(Field(3.0 * parts["entrance"].data, parts["pupil"], PlaneKind.PUPIL))
    )
    mutant = jnp.sum(jnp.abs(out.data) ** 2) * parts["pupil"].pixel_area
    record_property("mutant_ratio", float(mutant / base[0]))
    assert float(jnp.abs(mutant - base[0])) > 10 * TOL


def _lopsided(parts):
    """The entrance disk with a notch off both axes, so a reflection moves energy."""
    notch = (parts["xx"] - 0.28) ** 2 + (parts["yy"] + 0.22) ** 2 > 0.12**2
    return Field(parts["entrance"].data * notch, parts["pupil"], PlaneKind.PUPIL)


def _science_fractions(parts, shift, clock, flip=True):
    """Energy after the support over the entrance energy, through the full relay with
    a transparent mask: the science path, whose transform pair reverses the frame."""
    relay = _relay(
        parts,
        Placement(shift_m=shift, clock_rad=clock, frame=FRAME),
        transparent=True,
        flip=flip,
    )
    entrance = _lopsided(parts)
    out = []
    for node in NODES:
        field, _ = relay.at_wavelength(node).propagate(entrance)
        out.append(
            jnp.sum(jnp.abs(field.data) ** 2) / jnp.sum(jnp.abs(entrance.data) ** 2)
        )
    return jnp.stack(out)


def _state_fractions(parts, shift, clock, flip=False, lopsided=False):
    relay = _relay(
        parts, Placement(shift_m=shift, clock_rad=clock, frame=FRAME), flip=flip
    )
    dropped = DROPPED + tuple(f"flip_{a}" for a in FLIPS) if flip else DROPPED
    entrance = _lopsided(parts) if lopsided else parts["entrance"]
    return reference_node_fractions(
        relay, entrance, NODES, through="si_support", without=dropped
    )


@pytest.mark.medium
@vv.case("reference-fraction", "code-verification", basis="spike")
def test_the_fraction_is_traced_in_shift_and_clock_off_nominal(parts, record_property):
    """Fails if the reverse slope disagrees with finite differences of the
    fraction in the stop shift and clock at the off-nominal science state, if the
    autodiff derivative differs from the autodiff derivative of the conjugate-grid
    oracle by more than ``GRAD_TOL`` of the oracle derivative, or if that oracle
    derivative is not itself nonzero (the support clips the stop at that state). The
    mutants, a placement detached from the trace and an energy taken before the
    support, miss the oracle derivative by more than ten times that."""
    shift, clock = jnp.asarray(SCIENCE[0]), jnp.asarray(SCIENCE[1])

    def fractions(shift, clock):
        return _state_fractions(parts, shift, clock)

    check_slopes(
        fractions,
        (shift, clock),
        modes=("rev",),
        eps=GRAD_EPS,
        atol=GRAD_TOL,
        rtol=GRAD_TOL,
    )

    def oracle(shift, clock):
        return _oracle(parts, (shift, clock))

    expected = jax.jacfwd(oracle, argnums=(0, 1))(shift, clock)
    actual = jax.jacrev(fractions, argnums=(0, 1))(shift, clock)
    scale = max(float(jnp.max(jnp.abs(e))) for e in expected)
    record_property("oracle_derivative_scale", float(scale))
    assert scale > 1e-3
    for a, e in zip(actual, expected, strict=True):
        record_property("derivative_gap", float(jnp.max(jnp.abs(a - e))))
        assert float(jnp.max(jnp.abs(a - e))) < GRAD_TOL * scale

    def detached(shift, clock):
        placement = jax.lax.stop_gradient(
            Placement(shift_m=shift, clock_rad=clock, frame=FRAME)
        )
        relay = _relay(parts, placement)
        return reference_node_fractions(
            relay, parts["entrance"], NODES, through="si_support", without=DROPPED
        )

    cut = jax.jacrev(detached, argnums=(0, 1))(shift, clock)
    cut_miss = max(
        float(jnp.max(jnp.abs(a - e))) for a, e in zip(cut, expected, strict=True)
    )
    record_property("mutant_detached", float(cut_miss))
    assert cut_miss > 10 * GRAD_TOL * scale

    def early(shift, clock):
        relay = _relay(parts, Placement(shift_m=shift, clock_rad=clock, frame=FRAME))
        return reference_node_fractions(
            relay, parts["entrance"], NODES, through="lyot_stop", without=DROPPED
        )

    other = jax.jacrev(early, argnums=(0, 1))(shift, clock)
    early_miss = max(
        float(jnp.max(jnp.abs(a - e))) for a, e in zip(other, expected, strict=True)
    )
    record_property("mutant_before_support", float(early_miss))
    assert early_miss > 10 * GRAD_TOL * scale


def test_a_quadrature_gives_the_fractions_on_its_node_table(parts):
    """Fails if a ``Quadrature`` is not read as its (band, node) table of wavelengths:
    the result has the table's shape and equals the fractions of the flattened nodes."""
    quad = Quadrature.build((Band(1000.0, 1200.0),), order=3)
    nodes = tuple(float(w) for w in np.asarray(quad.nodes_nm).ravel())
    relay = OpticalPath(
        (
            Stage("lyot_stop", _stop(parts, _placement(SCIENCE))),
            Stage(
                "si_support",
                ChromaticTable(tuple(parts["supports"][0] for _ in nodes), nodes),
            ),
        )
    )
    table = reference_node_fractions(
        relay, parts["entrance"], quad, through="si_support"
    )
    flat = reference_node_fractions(
        relay, parts["entrance"], nodes, through="si_support"
    )
    assert table.shape == tuple(quad.nodes_nm.shape)
    np.testing.assert_array_equal(np.asarray(table).ravel(), np.asarray(flat))


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"through": "missing"}, KeyError, "no stage named"),
        ({"through": "focal_mask", "without": ("focal_mask",)}, ValueError, "named in"),
        ({"through": "to_focal", "without": ()}, ValueError, "pupil plane"),
        ({"through": "si_support", "without": ("to_focal",)}, ValueError, "plane"),
    ],
    ids=["unknown_stage", "through_dropped", "ends_in_focal", "broken_chain"],
)
def test_the_relay_is_refused_when_it_is_not_a_pupil_chain(parts, kwargs, error, match):
    """Fails if a missing stage, a dropped final stage, a chain that ends in a focal
    plane or a drop that breaks the plane chain is accepted."""
    relay = _relay(parts, _placement(SCIENCE))
    with pytest.raises(error, match=match):
        reference_node_fractions(relay, parts["entrance"], NODES, **kwargs)


def test_a_mask_of_one_wavelength_is_refused_at_another(parts):
    """Fails if a kept stage acts at a node that it was not built for.

    The samples of the mask are steps in lambda/D of the first node. At the second one
    they are other angles, and the light behind them would be that of the first.
    """
    relay = _relay(parts, _placement(SCIENCE))
    with pytest.raises(ValueError, match=r"'to_focal'.*fixed at 1000 nm.*1100 nm"):
        reference_node_fractions(
            relay, parts["entrance"], NODES[:2], through="si_support"
        )


def test_a_chromatic_or_focal_entrance_is_refused(parts):
    """Fails if an entrance with a spectrum or outside the pupil plane is accepted."""
    relay = _relay(parts, _placement(SCIENCE))
    focal = Field(parts["entrance"].data, parts["pupil"], PlaneKind.FOCAL)
    with pytest.raises(ValueError, match="pupil plane"):
        reference_node_fractions(relay, focal, NODES, through="si_support")
    quad = Quadrature.build((Band(1000.0, 1200.0),), order=3)
    chromatic = Field(
        jnp.stack([parts["entrance"].data] * 3),
        parts["pupil"],
        PlaneKind.PUPIL,
        quad,
    )
    with pytest.raises(ValueError, match="monochromatic"):
        reference_node_fractions(relay, chromatic, NODES, through="si_support")


def _framed_fractions(parts, shift, clock, reversed_frame):
    """Energy through the stop and support with no dropped stages: the entrance as is,
    or reversed in both axes first, by hand."""
    relay = _relay(
        parts,
        Placement(shift_m=shift, clock_rad=clock, frame=FRAME),
        with_mask=False,
    )
    entrance = _lopsided(parts)
    data = entrance.data[::-1, ::-1] if reversed_frame else entrance.data
    entrance = Field(data, parts["pupil"], PlaneKind.PUPIL)
    out = []
    for node in NODES:
        field, _ = relay.at_wavelength(node).propagate(entrance)
        out.append(
            jnp.sum(jnp.abs(field.data) ** 2) / jnp.sum(jnp.abs(entrance.data) ** 2)
        )
    return jnp.stack(out)


@pytest.mark.medium
@vv.case("reference-fraction", "code-verification", basis="spike")
@pytest.mark.parametrize("flip", [False, True], ids=["pair_only", "pair_and_inversion"])
def test_the_mask_out_reference_keeps_the_science_stop_frame(
    parts, flip, record_property
):
    """Fails if the reference puts the stop in a different frame from the science path
    when the dropped run reverses the coordinates: with a transparent mask the full
    relay (transform pair, then optionally an inversion of both axes, stop, support) is
    the science path on an entrance with a notch, and the reference equals its fraction
    and its derivatives in the stop shift and clock at the off-nominal state (the stop
    and the clipping support are both asymmetric). The pair alone reverses the frame
    and the pair with the inversions restores it, so the mutant that always keeps one
    frame (reversed for the pair alone, unreversed with the inversions) misses the
    fraction by over ten times ``TOL``."""
    shift, clock = jnp.asarray(SCIENCE[0]), jnp.asarray(SCIENCE[1])
    reference = _state_fractions(parts, shift, clock, flip=flip, lopsided=True)
    science = _science_fractions(parts, shift, clock, flip=flip)
    gap = float(jnp.max(jnp.abs(reference - science)))
    record_property("gap", gap)
    assert gap < TOL
    expected = jax.jacrev(
        lambda sh, ck: _science_fractions(parts, sh, ck, flip=flip), argnums=(0, 1)
    )(shift, clock)
    actual = jax.jacrev(
        lambda sh, ck: _state_fractions(parts, sh, ck, flip=flip, lopsided=True),
        argnums=(0, 1),
    )(shift, clock)
    scale = max(float(jnp.max(jnp.abs(e))) for e in expected)
    assert scale > 1e-3
    for a, e in zip(actual, expected, strict=True):
        assert float(jnp.max(jnp.abs(a - e))) < GRAD_TOL * scale
    wrong = _framed_fractions(parts, shift, clock, reversed_frame=flip)
    miss = float(jnp.max(jnp.abs(wrong - science)))
    record_property("mutant_wrong_frame", miss)
    assert miss > 10 * TOL


@vv.case("reference-fraction", "code-verification", basis="exact-algebra")
@pytest.mark.parametrize("focus", [False, True], ids=["out_of_the_pupil", "past_focus"])
def test_a_run_without_optics_can_be_dropped(parts, focus):
    """Fails if a run is taken for a reversal by the number of its hops.

    Nothing stands in the run, so the light through it and the reference without it
    pass the same share of the stop. A hop of 1 m out of the pupil and one of -1 m back
    return the field. A lens to the focus, a hop past it and a lens to the next pupil
    reverse it, in three stages. The reversed pupil misses the share by over five
    times ``TOL``, so a wrong count shows.
    """
    pupil, focal = parts["pupil"], parts["focal"]
    beam = dict(beam_diameter_m=0.05, wavelength_nm=NODES[0])
    past = dict(plane_out=PlaneKind.INTERMEDIATE, **beam)
    back = dict(plane_in=PlaneKind.INTERMEDIATE, plane_out=PlaneKind.PUPIL)
    if focus:
        run = (
            Fraunhofer(pupil, focal, on_undersampled="record"),
            Fresnel(focal, distance_m=0.0, plane_in=PlaneKind.FOCAL, **past),
            Fraunhofer(focal, pupil, on_undersampled="record", **back),
        )
    else:
        run = (
            Fresnel(pupil, distance_m=1.0, **past),
            Fresnel(pupil, distance_m=-1.0, **back, **beam),
        )
    stages = [Stage(f"run_{i}", op) for i, op in enumerate(run)]
    names = tuple(stage.name for stage in stages)
    stop = Stage("lyot_stop", _stop(parts, _placement(SCIENCE)))
    relay, entrance = OpticalPath((*stages, stop)), _lopsided(parts)
    known = dict(quadrature=NODES[:1], through="lyot_stop")
    through = reference_node_fractions(relay, entrance, **known)
    dropped = reference_node_fractions(relay, entrance, without=names, **known)
    assert float(jnp.abs(dropped - through)[0]) < TOL
    turned = Field(entrance.data[::-1, ::-1], parts["pupil"], PlaneKind.PUPIL)
    wrong = reference_node_fractions(relay, turned, without=names, **known)
    assert float(jnp.abs(wrong - through)[0]) > 5 * TOL


@vv.case("reference-fraction", "code-verification", basis="exact-algebra")
def test_the_fraction_is_relative_to_the_illuminated_pupil(parts, record_property):
    """Fails if the denominator is the energy of the whole entrance rectangle instead of
    the entrance after its pupil stage. The entrance is a uniform rectangle, the
    ``entrance_pupil`` stage the disk (fill factor pi/4), and the reference is the
    stop's transmitted fraction of the pupil energy, formed by hand. The rectangle
    denominator is smaller by the fill factor, so its fraction is low by that factor and
    misses by over ten times ``TOL``."""
    disk = jnp.asarray(parts["entrance"].data)
    rectangle = Field(jnp.ones_like(disk), parts["pupil"], PlaneKind.PUPIL)
    stop = _stop(parts, _placement(SCIENCE))
    stages = (
        Stage("entrance_pupil", SampledOptic(disk, parts["pupil"], PlaneKind.PUPIL)),
        Stage("lyot_stop", stop),
    )
    t = stop.transmission()
    fill = float(jnp.sum(jnp.abs(disk) ** 2) / disk.size)
    assert fill < 0.9
    want = float(jnp.sum(jnp.abs(disk * t) ** 2) / jnp.sum(jnp.abs(disk) ** 2))
    got = reference_node_fractions(
        OpticalPath(stages), rectangle, NODES[:1], through="lyot_stop"
    )
    record_property("gap", float(abs(got[0] - want)))
    assert abs(float(got[0]) - want) < TOL
    rectangle_denominator = want * fill
    assert abs(rectangle_denominator - want) > 10 * TOL
