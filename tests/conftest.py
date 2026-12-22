"""Shared fixtures for physicaloptix tests."""

import importlib.util
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils import set_platform
from hwoutils.epoch import Epoch
from hypothesis import settings
from optixstuff import FocalResponse
from optixstuff.grids import Frame, PixelGrid
from optixstuff.spectral import Band, Quadrature

from physicaloptix.core import Field, PlaneKind
from physicaloptix.core.grid import grid_axis
from physicaloptix.core.stage import apply, inner
from physicaloptix.elements import ModeBasis, SampledOptic
from physicaloptix.path import OpticalPath, Stage
from physicaloptix.transforms import Fraunhofer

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
EPOCH = Epoch(2451545.0)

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


# --- speckle-field protocol fixtures (viz preparation and boiling tests) ----

SPECKLE_NPIX = 16


class ProtocolFake:
    """The whole speckle-field protocol and nothing else.

    If the viz layer needs more than ``realize`` and ``pixel_scale_lod``, it
    is typed on a class rather than on the protocol, and a replayed cube or a
    maintained residual would need an adapter. ``calls`` counts evaluations,
    so a test can pin that preparation evaluates each epoch exactly once.
    """

    grid = PixelGrid.focal(SPECKLE_NPIX, 0.25, TEST_FRAME)

    def __init__(self):
        self.calls = 0

    def realize(self, *, wavelength_nm, elapsed_s=0.0):
        # Asymmetric in x/y AND time-varying: a uniform or static fixture
        # cannot tell a shared norm from a per-panel one, nor an x/y
        # conflation from a correct one.
        self.calls += 1
        y, x = np.ogrid[:SPECKLE_NPIX, :SPECKLE_NPIX]
        from optixstuff import SpeckleRealization
        from optixstuff.grids import Image, Measure

        image = Image(
            jnp.asarray(1e-9 * (1.0 + 0.5 * np.sin(elapsed_s)) * (1.0 + x + 3.0 * y)),
            self.grid,
            (),
            Measure.integral(),
            "stellar_flux_fraction",
        )
        return SpeckleRealization(image, 0)


@pytest.fixture
def protocol_fake():
    """A fresh ProtocolFake with its evaluation counter at zero."""
    return ProtocolFake()


@pytest.fixture
def analytic_speckle_field():
    """Factory for a small real AnalyticSpeckleField (the concrete protocol end)."""

    def build(*, coherent=False, seed=0):
        rng = np.random.default_rng(seed)
        shape = (SPECKLE_NPIX, SPECKLE_NPIX)
        e_nom = jnp.asarray(
            rng.normal(size=shape) + 1j * rng.normal(size=shape), dtype=complex
        )
        g = jnp.asarray(
            rng.normal(size=(3, *shape)) + 1j * rng.normal(size=(3, *shape)),
            dtype=complex,
        )
        return analytic_from_density(
            e_nom * 1e-4,
            g * 1e-5,
            amplitudes=jnp.asarray(rng.random((3, 2))),
            frequencies_hz=jnp.asarray([1e-3, 3e-3]),
            phases=jnp.asarray(rng.random((3, 2)) * 2.0 * np.pi),
            input_energy=1.0,
            grid=speckle_grid((e_nom * 0.0001).shape[-2:], 0.25, 500.0),
            reference_wavelength_nm=500.0,
            coherent=coherent,
        )

    return build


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


def analytic_from_density(
    e_nom,
    G,
    amplitudes,
    frequencies_hz,
    phases,
    *,
    input_energy,
    grid,
    reference_wavelength_nm,
    epoch_d=0.0,
    coherent=False,
    wavelengths_nm=None,
):
    """Construct a deterministic synthesis through the density producer boundary."""
    import equinox as eqx
    import jax

    from physicaloptix.speckle import SpeckleProcess

    mono = wavelengths_nm is None
    nodes = jnp.asarray([reference_wavelength_nm]) if mono else wavelengths_nm
    process = SpeckleProcess(
        FocalResponse(
            e_nom[None] if mono else e_nom,
            G[None] if mono else G,
            grid,
            jnp.broadcast_to(input_energy, nodes.shape),
            wavelengths_nm=nodes,
            wavelength_law="opd" if mono else None,
        ),
        1.0,
        1e-3,
        epoch_d=epoch_d,
        coherent=coherent,
        n_freq=max(2, amplitudes.shape[-1]),
        epoch=EPOCH,
    )
    field = process.draw(jax.random.PRNGKey(0))
    return eqx.tree_at(
        lambda f: (f.amplitudes, f.frequencies_hz, f.phases),
        field,
        (amplitudes, frequencies_hz, phases),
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
