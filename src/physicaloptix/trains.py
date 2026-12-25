"""Mirror-train construction: PSD surfaces and the equivalent-space Fresnel chain."""

import dataclasses
from importlib import resources

import jax
import jax.numpy as jnp
import numpy as np
import yaml
from hwoutils.constants import nm2m
from hwoutils.leaves import require_range

from physicaloptix.core import PlaneKind
from physicaloptix.elements import ModeBasis, PhaseScreen
from physicaloptix.path import OpticalPath, Stage
from physicaloptix.random_fields import StationaryGaussianField
from physicaloptix.transforms.fresnel import Fresnel

REFLECTION_OPD_FACTOR = 2.0
"""Surface height to optical path at near-normal incidence on reflection."""


def synthesize_psd_surface(seed, grid, *, rms_nm, k_min=1.0, k_max=None, slope=-2.5):
    """A band-limited power-law-PSD surface height map (nm) on a pupil grid.

    A Gaussian field has PSD ``k**slope`` between ``k_min`` and ``k_max``
    cycles/pupil. This caller subtracts the mean and rescales each draw to
    exactly ``rms_nm``; the result is no longer Gaussian. Deterministic per
    ``seed``. A generic polished-surface placeholder: swap in measured maps
    when metrology exists.

    Args:
        seed: Integer seed of the JAX random key; the map is deterministic per seed.
        grid: Pupil grid; its step sets the sample spacing in pupil diameters.
        rms_nm: Exact RMS of the returned map in nanometers.
        k_min: Lower edge of the power-law band in cycles per pupil; must be positive.
        k_max: Upper edge of the band in cycles per pupil; defaults to a quarter of the
            grid size.
        slope: Power-law exponent of the PSD.

    Returns:
        Zero-mean surface height map in nanometers on the grid, shape (ny, nx).
    """
    if k_min <= 0:
        raise ValueError(f"k_min must be positive, got {k_min}")
    if k_max is None:
        k_max = grid.shape[0] / 4

    def psd(k):
        band = (k >= k_min) & (k <= k_max)
        if not band.any():
            raise ValueError(f"no grid frequencies fall in [{k_min}, {k_max}]")
        power = np.zeros_like(k)
        power[band] = k[band] ** slope
        return power

    field = StationaryGaussianField.from_radial_psd(
        psd, np.ones(grid.shape, bool), spacing=grid.step
    )
    surface = np.array(field.sample(jax.random.key(seed)), dtype=float)
    surface -= surface.mean()
    return surface * (rms_nm / surface.std())


@dataclasses.dataclass(frozen=True)
class MirrorSpec:
    """One mirror of an equivalent-collimated-space train.

    ``alpha = lambda z / D**2`` is the conjugation parameter at the train's
    reference wavelength; ``surface_nm`` / ``drift_basis.B`` are SURFACE
    height maps in nm (the builder applies ``REFLECTION_OPD_FACTOR``).
    ``provenance`` records where alpha came from ("exact", "assumption",
    "representative").

    Attributes:
        name: Stage-name stem for this mirror's figure/drift stages.
        alpha: Conjugation parameter at the train's reference wavelength.
        surface_nm: Static SURFACE height map (nm), or ``None`` to omit the
            figure stage.
        drift_basis: A ``ModeBasis`` (SURFACE height, nm) of the caller's
            drift modes, or ``None`` to omit the drift stage.
        provenance: Where ``alpha`` came from ("exact", "assumption",
            "representative", or "unspecified").
    """

    name: str
    alpha: float
    surface_nm: object = None
    drift_basis: object = None
    provenance: str = "unspecified"


def build_mirror_train(
    specs, grid, *, wavelength_nm, beam_diameter_m, npad=1, on_undersampled="warn"
):
    """Chain mirrors into an ``OpticalPath`` of Fresnel hops + phase screens.

    Mirrors are ordered by ascending ``alpha``; an ``alpha == 0`` mirror acts
    at the pupil before any hop. Hop distances are alpha deltas converted by
    ``z = alpha * beam_diameter_m**2 / (wavelength_nm * nm2m)``, and a closing
    ``-alpha_max`` hop returns the chain to the pupil plane.

    Args:
        specs: Iterable of ``MirrorSpec``.
        grid: The (shared) propagation grid every stage uses.
        wavelength_nm: Reference wavelength (nm) for both the alpha-to-meters
            conversion and the phase-screen OPD-to-phase conversion.
        beam_diameter_m: Physical beam diameter (m) at every plane.
        npad: Real-domain zero-pad factor forwarded to each ``Fresnel`` hop.
        on_undersampled: Sampling-gate policy forwarded to each ``Fresnel``
            hop ("raise", "warn", or "record").

    Returns:
        The assembled ``OpticalPath``.
    """
    ordered = sorted(specs, key=lambda s: s.alpha)
    for spec in ordered:
        require_range(f"alpha of mirror {spec.name}", spec.alpha, 0.0)
        if spec.surface_nm is not None:
            require_range(f"surface_nm of mirror {spec.name}", spec.surface_nm)
    require_range("wavelength_nm", wavelength_nm, 0.0, open_low=True)
    z_unit = beam_diameter_m**2 / (wavelength_nm * nm2m)

    def hop(name, d_alpha, plane_in, plane_out):
        return Stage(
            name,
            Fresnel(
                grid=grid,
                distance_m=d_alpha * z_unit,
                beam_diameter_m=beam_diameter_m,
                wavelength_nm=wavelength_nm,
                plane_in=plane_in,
                plane_out=plane_out,
                npad=npad,
                on_undersampled=on_undersampled,
            ),
        )

    def screens(spec, plane):
        out = []
        if spec.surface_nm is not None:
            opd = REFLECTION_OPD_FACTOR * jnp.asarray(spec.surface_nm)
            basis = ModeBasis(B=opd[None], coeffs=jnp.ones(1))
            out.append(
                Stage(
                    f"{spec.name}_figure",
                    PhaseScreen(basis, grid, wavelength_nm=wavelength_nm, plane=plane),
                )
            )
        if spec.drift_basis is not None:
            basis = ModeBasis(
                B=REFLECTION_OPD_FACTOR * spec.drift_basis.B,
                coeffs=spec.drift_basis.coeffs,
                kind=spec.drift_basis.kind,
            )
            out.append(
                Stage(
                    f"{spec.name}_drift",
                    PhaseScreen(basis, grid, wavelength_nm=wavelength_nm, plane=plane),
                )
            )
        return out

    stages, current_alpha, plane = [], 0.0, PlaneKind.PUPIL
    for spec in ordered:
        if spec.alpha > 0:
            stages.append(
                hop(
                    f"hop_to_{spec.name}",
                    spec.alpha - current_alpha,
                    plane,
                    PlaneKind.INTERMEDIATE,
                )
            )
            current_alpha, plane = spec.alpha, PlaneKind.INTERMEDIATE
        stages.extend(screens(spec, plane))
    if current_alpha > 0:
        stages.append(hop("hop_to_exit_pupil", -current_alpha, plane, PlaneKind.PUPIL))
    return OpticalPath(stages=tuple(stages))


def load_train_yaml(path=None):
    """Load a train geometry config; ``None`` loads the bundled EAC-1 file.

    Args:
        path: Path to a train-geometry YAML file, or ``None`` to load the
            package's bundled EAC-1 config.

    Returns:
        The parsed config dict, with keys ``reference_wavelength_nm``,
        ``beam_diameter_m``, and ``mirrors`` (a list of per-mirror dicts).
    """
    if path is None:
        text = (
            resources.files("physicaloptix") / "data" / "eac1_ci_train.yaml"
        ).read_text()
    else:
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
    config = yaml.safe_load(text)
    for key in ("reference_wavelength_nm", "beam_diameter_m", "mirrors"):
        if key not in config:
            raise ValueError(f"train config missing {key!r}")
    return config
