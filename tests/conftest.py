"""Shared fixtures for physicaloptix tests."""

import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils import set_platform
from hypothesis import settings
from optixstuff import FocalResponse
from optixstuff.delivered_star import star_of
from optixstuff.grids import Frame, PixelGrid
from optixstuff.spectral import Band, Quadrature
from optixstuff.toy_optics import ToyCoronagraph
from priorities import Process

from physicaloptix.core import Field, PlaneKind
from physicaloptix.core.grid import grid_axis
from physicaloptix.core.stage import apply, inner
from physicaloptix.elements import ModeBasis, SampledOptic
from physicaloptix.path import OpticalPath, Stage
from physicaloptix.speckle import SpeckleProcess
from physicaloptix.transforms import Fraunhofer, FullBandFraunhofer

# Released hwoutils versions may not include the optional budget plugin yet.
pytest_plugins = []
if importlib.util.find_spec("hwoutils.testbudget") is not None:
    pytest_plugins.append("hwoutils.testbudget.plugin")
if importlib.util.find_spec("hwoutils.internal_refs") is not None:
    pytest_plugins.append("hwoutils.internal_refs")
if importlib.util.find_spec("hwoutils.precision_guard") is not None:
    pytest_plugins.append("hwoutils.precision_guard")
if importlib.util.find_spec("hwoutils.leaves_contract") is not None:
    pytest_plugins.append("hwoutils.leaves_contract")

# Drawn shapes are programs, so the quick tier draws the same examples every run: the
# unique-program count the CI gate compares must not move with the hypothesis seed.
settings.register_profile("quick", max_examples=25, deadline=None, derandomize=True)
settings.register_profile("nightly", max_examples=200, deadline=None)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "quick"))

# Each xdist worker reads and writes its own subdirectory of the compile cache,
# so no worker sees another's partially written entries. Serial runs keep the root.
_cache_root = os.environ.get("JAX_COMPILATION_CACHE_DIR")
if _cache_root and os.environ.get("PYTEST_XDIST_WORKER"):
    jax.config.update(
        "jax_compilation_cache_dir",
        str(Path(_cache_root) / os.environ["PYTEST_XDIST_WORKER"]),
    )

# Pin tests to CPU for determinism. Builder runs can opt into GPU separately.
set_platform("cpu")

TEST_FRAME = Frame(500.0, 1.0, "circumscribed")

EAC1_CACHE_ENV = "PHYSICALOPTIX_EAC1_CACHE"
_DATA_DIRS = (Path(__file__).parent / "data",)


def find_data_file(name):
    """Locate a reference data file in ``tests/data/``."""
    for directory in _DATA_DIRS:
        path = directory / name
        if path.exists():
            return path
    return None


@pytest.fixture(scope="session")
def dense_speckle_export():
    """The dense-basis (E_nom, G) reference export, if available locally."""
    path = find_data_file("speckle_dense_eac1.npz")
    if path is None:
        pytest.skip("dense-basis speckle export not found")
    return np.load(path)


@pytest.fixture(scope="session")
def eac1_cache():
    """The cds_pipeline EAC-1 AAVC reference cache (masks + reference PSFs).

    Looked up from ``$PHYSICALOPTIX_EAC1_CACHE``, then ``tests/data/``.
    Gate tests skip when no copy is available
    (e.g. CI).
    """
    env = os.environ.get(EAC1_CACHE_ENV)
    if env and Path(env).exists():
        return np.load(env)
    path = find_data_file("cds_eac1_ref.npz")
    if path is not None:
        return np.load(path)
    pytest.skip(f"cds EAC-1 reference cache not found (set {EAC1_CACHE_ENV})")


def _disk_pupil(npup=24):
    grid = PixelGrid.pupil(npup)
    x = np.asarray(grid_axis(grid))
    xx, yy = np.meshgrid(x, x)
    return grid, ((xx**2 + yy**2) <= 0.25).astype(float)


@pytest.fixture
def small_path():
    """Disk stop + Fraunhofer, native lambda/D output (no reference wavelength)."""
    grid, disk = _disk_pupil()
    return OpticalPath(
        stages=(
            Stage(
                "stop",
                SampledOptic(
                    transmission=jnp.asarray(disk), grid=grid, plane=PlaneKind.PUPIL
                ),
            ),
            Stage(
                "science",
                Fraunhofer(grid_in=grid, grid_out=PixelGrid.focal(32, 0.5, TEST_FRAME)),
            ),
        )
    )


@pytest.fixture
def opd_basis():
    """Unit-normal 4-mode OPD basis (nm); the seam test's tolerance assumes
    the unit normalization -- do not rescale B here."""
    rng = np.random.default_rng(0)
    return ModeBasis(
        B=jnp.asarray(rng.standard_normal((4, 24, 24))), coeffs=jnp.zeros(4)
    )


@pytest.fixture
def mono_field():
    grid, disk = _disk_pupil()
    return Field(
        data=jnp.asarray(disk).astype(complex), grid=grid, plane=PlaneKind.PUPIL
    )


@pytest.fixture
def chromatic_field():
    """Three-band field with wavelength-identical slices (a flat input)."""
    grid, disk = _disk_pupil()
    spectrum = Quadrature.build(
        (Band(500.0 * (1 - 0.2 / 2), 500.0 * (1 + 0.2 / 2)),), order=3
    )
    data = jnp.broadcast_to(jnp.asarray(disk).astype(complex), (3, 24, 24))
    return Field(data=data, grid=grid, plane=PlaneKind.PUPIL, spectrum=spectrum)


# --- a dark hole that boils (viz preparation and boiling tests) -------------


@pytest.fixture(scope="session")
def boiling_hole():
    """A star in three modes with its history, and what the viewer takes beside it.

    The pixels lie on samples of the field, three from its edge, so the light of each
    is known in closed form.
    """
    rng = np.random.default_rng(0)

    def noise(*shape):
        return rng.normal(size=(*shape, 22, 22)) + 1j * rng.normal(
            size=(*shape, 22, 22)
        )

    response = FocalResponse(
        1e-4 * noise(1),
        1e-5 * noise(1, 3),
        PixelGrid.focal(22, 0.25, TEST_FRAME),
        [2.0],
        wavelengths_nm=[TEST_FRAME.reference_wavelength_nm],
        wavelength_law="opd",
    )
    rest = ToyCoronagraph(Band(450.0, 550.0), TEST_FRAME.diameter_m, 2.0)
    drift = Process.from_knee(response.names, 1.0, 0.1)
    history = SpeckleProcess(response, drift).draw(
        jax.random.PRNGKey(0), np.linspace(0.0, 1.0, 21) * 10 * 86400.0
    )
    return SimpleNamespace(
        star=star_of(response, rest, reach_nm=10.0),
        response=response,
        history=history,
        view=dict(
            history=history,
            grid=PixelGrid.focal(16, 0.25, TEST_FRAME),
            wavelength_nm=float(TEST_FRAME.reference_wavelength_nm),
        ),
    )


def as_image(data):
    """Per-pixel energy fixture on a declared unit arcsecond grid."""
    from optixstuff.grids import Image, Measure

    data = jnp.asarray(data)
    return Image(
        data,
        PixelGrid.regular(data.shape[-2:], 1.0, "arcsec"),
        (),
        Measure.integral(),
        "stellar_flux_fraction",
    )


def speckle_grid(shape, step=0.25, reference=500.0):
    """Declared geometry for synthetic density-amplitude fixtures."""
    return PixelGrid.regular(
        shape, step, "lod", frame=Frame(reference, 1.0, "circumscribed")
    )


def adjoint_defect(op, u, v):
    """Normalized failure of ``<v, T u> = <T* v, u>`` for a stage ``T``.

    Args:
        op: A ``LinearStage``.
        u: A field in the input plane of ``op``.
        v: A field in the output plane of ``op``.

    Returns:
        ``|<v, T u> - <T* v, u>| / (|T u| |v|)`` with the weighted norms.
    """
    t_u = apply(op, u)
    t_star_v = op.adjoint(v, template=u)
    gap = jnp.abs(inner(v, t_u) - inner(t_star_v, u))
    norm = jnp.sqrt(jnp.real(inner(t_u, t_u))) * jnp.sqrt(jnp.real(inner(v, v)))
    return gap / norm


def mask_window(pupil_grid, oversample, *, frame, extent_lod=None):
    """The mask-plane window grid for a pupil grid.

    Args:
        pupil_grid: The pupil grid (``npix`` samples spanning ``npix * dx``).
        oversample: Window samples per lambda/D (a pitch of ``1 / oversample``).
        frame: Primary frame defining the mask-plane lambda/D unit.
        extent_lod: Full window width in lambda/D; ``None`` is the pupil
            raster's full Nyquist band, ``1 / pupil_grid.step`` lambda/D.

    Returns:
        The focal ``PixelGrid`` of the window.

    Raises:
        ValueError: The window holds fewer than two samples along an axis.
    """
    extent = 1.0 / pupil_grid.step if extent_lod is None else extent_lod
    n_mask = round(extent * oversample)
    if n_mask < 2:
        raise ValueError(
            f"mask-plane window of {extent} lambda/D at {oversample} "
            "samples per lambda/D holds fewer than two samples"
        )
    return PixelGrid.focal(n_mask, 1.0 / oversample, frame)


def select_mask_transform(pupil_grid, window, oversample, mask_transform="auto"):
    """The transform pair from the pupil grid to the mask-plane window.

    Args:
        pupil_grid: The pupil grid.
        window: The window grid from ``mask_window``.
        oversample: The window samples per lambda/D used to build it.
        mask_transform: ``"auto"`` (FFT on the full band, MFT otherwise),
            ``"fft"`` (full band only) or ``"mft"`` (any window).

    Returns:
        A ``FullBandFraunhofer`` or a ``Fraunhofer`` (sampling gate "raise").

    Raises:
        ValueError: ``mask_transform`` is unknown, or ``"fft"`` is requested
            for a window that does not match an integer-padded full band.
    """
    if mask_transform not in ("auto", "fft", "mft"):
        raise ValueError(
            f"mask_transform must be auto, fft or mft, got {mask_transform!r}"
        )
    padding, remainder = divmod(window.shape[0], pupil_grid.shape[0])
    if mask_transform != "mft" and padding and not remainder:
        fft = FullBandFraunhofer(pupil_grid, window.frame, padding)
        # The reciprocal pitch of an ordinary pupil size carries roundoff.
        if fft.grid_out.same_registration(window):
            return fft
    if mask_transform == "fft":
        raise ValueError(
            "mask_transform='fft' needs the full-band window with integer "
            f"pupil padding; use 'mft' for this window at oversample {oversample}"
        )
    return Fraunhofer(pupil_grid, window, on_undersampled="raise")
