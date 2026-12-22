"""physicaloptix -- physical optics (PSFs and diffraction) for the HWO suite.

A downstream consumer of optixstuff, parallel to coronagraphoto (image sim)
and jaxedith (ETC, fed performance curves): optixstuff stays free of physical
optics; diffraction lives here.

The propagation core uses shared ``optixstuff.grids.PixelGrid`` geometry,
with its own ``PlaneKind`` / ``Field`` data model, the continuous-FT MFT pair
(``cmft_fwd`` / ``cmft_bwd``) with the plane-aware ``Fraunhofer`` wrapper and
construction-time sampling gates, ``SampledOptic`` / ``ModeBasis`` and the
``MultiScaleVortex`` ladder, and the ``OpticalPath`` fold with static taps
and ``linearize`` (the unified (E_nom, G) entry point feeding the speckle
layer and ``physicaloptix.stats``) -- validated against the cds_pipeline
EAC-1 AAVC (acceptance gates in ``tests/validation/``).

``PathCoronagraph`` wraps an ``OpticalPath`` behind optixstuff's
``AbstractImagingCoronagraph`` with performance curves derived from the propagated
PSFs. The speckle layer (``SpeckleProcess`` / ``AnalyticSpeckleField``) is
the linear speckle generator (E_nom, G) and is backend-free.
"""

from optixstuff import NO_LINEAR_BOUND, OUT_OF_LINEAR_RANGE

from physicaloptix import field_factor, stats, tails
from physicaloptix._version import __version__
from physicaloptix.apertures import (
    eac1_pupil,
)
from physicaloptix.coatings import multilayer_response, sellmeier, thickness_kernel
from physicaloptix.command import CommandResponse, command_response
from physicaloptix.core import (
    AbstractChromaticOp,
    ChromaticTable,
    Field,
    LinearStage,
    PlaneKind,
)
from physicaloptix.diagnostics import (
    QuadratureAudit,
    mft_sampling_parameter,
    quadrature_audit,
    quadrature_audit_from_jacobians,
    quadrature_partner,
)
from physicaloptix.diff import diff_spec
from physicaloptix.elements import (
    AbstractCommandableElement,
    AbstractStopRenderer,
    AngularMask,
    DispersiveScreen,
    GeometricStop,
    GeometricStopRenderer,
    MaskBasis,
    MaskModes,
    ModeBasis,
    MultiScaleVortex,
    ParametricFocalMask,
    PhaseScreen,
    PlacedStop,
    SampledOptic,
    SampledPhaseScreen,
    TabulatedPhaseScreen,
    TiltFreeBasis,
    TiltFreeColouring,
    WindowMask,
    ZernikeWavefrontSensor,
    contour_loops,
    fourier_dm_basis,
    mask_basis,
    noll_to_nm,
    noll_zernike,
    segment_ptt_basis,
    tilt_free_basis,
    tilt_free_colouring,
    zernike_basis,
    zernike_name,
)
from physicaloptix.ifs import (
    LensletChain,
    detector_scene,
    psflet_pack,
)
from physicaloptix.interop import (
    CalibrationSettings,
    PathCoronagraph,
    RelayCoronagraph,
)
from physicaloptix.linearize import (
    Linearization,
    LinearRemainder,
    check_linearization,
    linearity_residual,
    linearize,
    linearize_stages,
    measure_remainder,
    remainder_bound,
)
from physicaloptix.multichannel import (
    ChannelLinearization,
    MultiChannelLinearization,
    linearize_shared,
    ncpa_differential_opd,
)
from physicaloptix.path import OpticalPath, Stage, reference_node_fractions
from physicaloptix.phasors import (
    opd_phasor,
    phase_slope_per_nm,
    quadratic_phasor,
    tilt_phasor,
)
from physicaloptix.plan import PlanDomain
from physicaloptix.polychromatic import PolychromaticPath
from physicaloptix.robustness import (
    SensitivityBudget,
    SensitivityOperators,
    pastis_matrix,
)
from physicaloptix.sources import PointSource, broadcast_to_spectrum, point_source
from physicaloptix.speckle import (
    AnalyticSpeckleField,
    ChromaticAnalyticSpeckleField,
    CrossBandMoments,
    Photometry,
    SpeckleMoments,
    SpeckleProcess,
    ou_exposure_neff,
    telescope_peak,
)
from physicaloptix.system import BeamSplitter, Branch, OpticalSystem, SplitterPort
from physicaloptix.trains import (
    REFLECTION_OPD_FACTOR,
    MirrorSpec,
    build_mirror_train,
    load_train_yaml,
    synthesize_psd_surface,
)
from physicaloptix.transforms import (
    Fraunhofer,
    Fresnel,
    WindowedFraunhofer,
    cmft_bwd,
    cmft_fwd,
)

__all__ = [
    "NO_LINEAR_BOUND",
    "OUT_OF_LINEAR_RANGE",
    "REFLECTION_OPD_FACTOR",
    "AbstractChromaticOp",
    "AbstractCommandableElement",
    "AbstractStopRenderer",
    "AnalyticSpeckleField",
    "AngularMask",
    "BeamSplitter",
    "Branch",
    "CalibrationSettings",
    "ChannelLinearization",
    "ChromaticAnalyticSpeckleField",
    "ChromaticTable",
    "CommandResponse",
    "CrossBandMoments",
    "DispersiveScreen",
    "Field",
    "Fraunhofer",
    "Fresnel",
    "GeometricStop",
    "GeometricStopRenderer",
    "LensletChain",
    "LinearRemainder",
    "LinearStage",
    "Linearization",
    "MaskBasis",
    "MaskModes",
    "MirrorSpec",
    "ModeBasis",
    "MultiChannelLinearization",
    "MultiScaleVortex",
    "OpticalPath",
    "OpticalSystem",
    "ParametricFocalMask",
    "PathCoronagraph",
    "PhaseScreen",
    "Photometry",
    "PlacedStop",
    "PlanDomain",
    "PlaneKind",
    "PointSource",
    "PolychromaticPath",
    "QuadratureAudit",
    "RelayCoronagraph",
    "SampledOptic",
    "SampledPhaseScreen",
    "SensitivityBudget",
    "SensitivityOperators",
    "SpeckleMoments",
    "SpeckleProcess",
    "SplitterPort",
    "Stage",
    "TabulatedPhaseScreen",
    "TiltFreeBasis",
    "TiltFreeColouring",
    "WindowMask",
    "WindowedFraunhofer",
    "ZernikeWavefrontSensor",
    "__version__",
    "broadcast_to_spectrum",
    "build_mirror_train",
    "check_linearization",
    "cmft_bwd",
    "cmft_fwd",
    "command_response",
    "contour_loops",
    "detector_scene",
    "diff_spec",
    "eac1_pupil",
    "field_factor",
    "fourier_dm_basis",
    "linearity_residual",
    "linearize",
    "linearize_shared",
    "linearize_stages",
    "load_train_yaml",
    "mask_basis",
    "measure_remainder",
    "mft_sampling_parameter",
    "multilayer_response",
    "ncpa_differential_opd",
    "noll_to_nm",
    "noll_zernike",
    "opd_phasor",
    "ou_exposure_neff",
    "pastis_matrix",
    "phase_slope_per_nm",
    "point_source",
    "psflet_pack",
    "quadratic_phasor",
    "quadrature_audit",
    "quadrature_audit_from_jacobians",
    "quadrature_partner",
    "reference_node_fractions",
    "remainder_bound",
    "segment_ptt_basis",
    "sellmeier",
    "stats",
    "synthesize_psd_surface",
    "tails",
    "telescope_peak",
    "thickness_kernel",
    "tilt_free_basis",
    "tilt_free_colouring",
    "tilt_phasor",
    "zernike_basis",
    "zernike_name",
]


def __getattr__(name):
    # physicaloptix.viz is a lazy namespace that imports no eyepiece itself,
    # so attribute access after a bare `import physicaloptix` loads it here.
    if name == "viz":
        import importlib

        return importlib.import_module("physicaloptix.viz")
    msg = f"module 'physicaloptix' has no attribute '{name}'"
    raise AttributeError(msg)
