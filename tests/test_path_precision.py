"""Precision of optical paths: closure of each operation and the contrast floors."""

import equinox as eqx
import ineedvalidation as vv
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.leaves import canonical
from hwoutils.testing import assert_precision_closed, precision_pair, ulps
from optixstuff import SimplePupil
from optixstuff.grids import PixelGrid

from physicaloptix._sky import entrance_energy
from physicaloptix.core import Field, PlaneKind
from physicaloptix.core.grid import grid_axis
from physicaloptix.elements import MultiScaleVortex, PhaseScreen, SampledOptic
from physicaloptix.elements.modes import zernike_basis
from physicaloptix.path import OpticalPath, Stage
from physicaloptix.sources import point_source
from physicaloptix.system import BeamSplitter, Branch, OpticalSystem, SplitterPort
from physicaloptix.transforms import Fraunhofer


@pytest.mark.float64_only(reason="trace a float32 path with x64 available")
@pytest.mark.parametrize(
    "forward",
    [
        lambda s, f: s.trunk.propagate(f),
        lambda s, f: s.split(f),
        lambda s, f: SplitterPort(s.split, "reflect")(f),
        lambda s, f: s.propagate(f),
        lambda s, f: entrance_energy(f),
        lambda s, f: f.normalized(entrance_energy(f)),
    ],
    ids=[
        "path",
        "split",
        "port",
        "system",
        "energy",
        "normalized",
    ],
)
def test_path_precision(small_path, chromatic_field, forward):
    """Fails if spectral interpolation, a pupil screen, or a camera widens.

    For a 24-sample pupil each Fourier axis has 24 complex products. Allow
    four real roundings per product and accumulation, two axes, and twice
    the field error for intensity. Compare at each output leaf's peak.
    """
    split = BeamSplitter.dichroic(
        wavelengths_nm=[400.0, 600.0],
        transmittance=[0.25, 0.75],
        grid=chromatic_field.grid,
        plane=chromatic_field.plane,
    )
    system = OpticalSystem(
        OpticalPath(small_path.stages[:1]),
        split,
        (Branch("science", "transmit", OpticalPath(small_path.stages[1:])),),
    )
    args = system, chromatic_field
    assert_precision_closed(forward, *canonical(args, precision="float32"))
    precision_pair(forward, args, bound=ulps(16 * 24, np.float32(1)))


NPUP = 64
DIAMETER_M = 6.0
PUPIL = SimplePupil(
    circumscribed_diameter_m=DIAMETER_M, collecting_area_m2=np.pi * DIAMETER_M**2 / 4
)


def _disk(grid, radius):
    x = np.asarray(grid_axis(grid))
    xx, yy = np.meshgrid(x, x)
    return jnp.asarray((xx**2 + yy**2 <= radius**2).astype(float))


def _train(name):
    """One of the three monochromatic trains on a 64-sample circular pupil."""
    grid = PixelGrid.pupil(NPUP)
    disk = _disk(grid, 0.5)
    stop = Stage("stop", SampledOptic(disk, grid, PlaneKind.PUPIL))
    if name == "vortex":
        stages = (
            Stage(
                "vortex",
                MultiScaleVortex.build(
                    charge=2, npup=NPUP, q=64, scaling_factor=4, window_size=16
                ),
            ),
            Stage("lyot", SampledOptic(_disk(grid, 0.45), grid, PlaneKind.PUPIL)),
        )
    elif name == "aberrated":
        # 3 nm RMS in the fifth Noll mode.
        basis = zernike_basis(grid, 6, rms_nm=1.0)
        basis = eqx.tree_at(lambda b: b.coeffs, basis, jnp.zeros(6).at[4].set(3.0))
        stages = (stop, Stage("wfe", PhaseScreen(basis, grid, wavelength_nm=600.0)))
    else:
        stages = (stop,)
    return OpticalPath(stages), Field(disk.astype(complex), grid, PlaneKind.PUPIL)


@vv.case(
    "on-axis-contrast-floor", "code-verification", basis="spike", srq="on-axis contrast"
)
@pytest.mark.medium(reason="propagate in both precisions")
@pytest.mark.float64_only(reason="precision_pair needs x64")
@pytest.mark.parametrize(
    ("train", "inner_lod", "outer_lod", "offset_lod", "pitch_lod", "bound"),
    [
        ("bare", 3.0, 10.0, 6.0, 0.5, 6.2e-9),
        ("aberrated", 3.0, 10.0, 6.0, 0.5, 5.8e-9),
        ("vortex", 3.0, 10.0, 6.0, 0.5, 6.3e-11),
        ("square", 0.0, 2.5, 2.0, 0.25, 2.5e-7),
        ("band", 0.0, 1.0, 0.8, 0.4, 5.8e-8),
    ],
)
def test_float32_contrast_floor(
    request, train, inner_lod, outer_lod, offset_lod, pitch_lod, bound
):
    """Fails if float32 propagation changes working-region intensity beyond its bound.

    At 600 nm the 64-sample circular pupil and 0.5 lambda/D pitch give
    3-10 lambda/D annulus errors of 3.06e-9 (bare), 2.86e-9 (3 nm RMS, Noll 5), and
    3.13e-11 (charge 2, q=64, scale factor 4, window 16, 0.90 D Lyot stop),
    relative to the bare telescope's peak at a source offset of 6 lambda/D.
    The 16-sample square pupil at 600 nm (pitch 0.25) gives 1.21e-7 within
    2.5 lambda/D. The 24-sample disk over 450-550 nm (three nodes, pitch 0.4)
    gives 2.90e-8 within 1 lambda/D. Both include the stellar core and use
    the unocculted peak on their own grid, at offsets 2 and 0.8 lambda/D.
    Doubling each maximum pixel error and rounding up to two significant
    digits gives bounds of 6.2e-9, 5.8e-9, 6.3e-11, 2.5e-7, and 5.8e-8.
    """
    reference_nm, half_lod = 600.0, outer_lod + 4.0
    low_nm = reference_nm
    if train == "band":
        path = OpticalPath(request.getfixturevalue("small_path").stages[:1])
        field = request.getfixturevalue("chromatic_field")
        unocculted = path, field
        reference_nm, half_lod = 500.0, outer_lod + 2.0
        low_nm = float(np.min(field.spectrum.nodes_nm))
    elif train == "square":
        grid = PixelGrid.pupil(16)
        ones = jnp.ones((16, 16))
        path = OpticalPath((Stage("stop", SampledOptic(ones, grid, PlaneKind.PUPIL)),))
        field = Field(ones.astype(complex), grid, PlaneKind.PUPIL)
        unocculted = path, field
    else:
        path, field = _train(train)
        unocculted = _train("bare")
    npix = 2 * int(np.ceil(half_lod / pitch_lod))
    camera = PixelGrid.focal(npix, pitch_lod, PUPIL.frame(reference_nm))

    def intensity(path, field, offset):
        science = Fraunhofer(
            field.grid, camera, reference_wavelength_nm=reference_nm, low_nm=low_nm
        )
        source = point_source(
            field,
            position_lod=(offset, 0.0),
            reference_wavelength_nm=None if field.spectrum is None else reference_nm,
        )
        lyot, _ = path.propagate(source)
        return science.forward(lyot).intensity().data / entrance_energy(field)

    radius = camera.radius()
    region = (radius > inner_lod) & (radius < outer_lod)
    peak = float(intensity(*unocculted, offset_lod).max())
    assert peak > 0 and region.any()
    precision_pair(
        lambda p, f: intensity(p, f, 0.0)[region],
        (path, field),
        bound=bound,
        scale=peak,
    )
