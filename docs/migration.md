# Moving from 4.0 to 5.0

physicaloptix 5.0 renames the primary-aperture names to pupil names, removes the
instrument models, and binds a `PathCoronagraph` to the telescope. No aliases are kept.

## What changed

- `physicaloptix.instruments` is removed. The NIRCam and Roman models live in the
  `instrumentarium` package, for example `from instrumentarium import build_nircam, RomanCompact`.
  The PROPER-style operations are public as `physicaloptix.proper`; the private modules
  `_proper_ops` and `_proper_beam` no longer exist.
- `load_primary_yaml` is now `load_pupil_yaml`, `eac1_primary` is now `eac1_pupil`, and
  `rasterize_primary` is now `rasterize_pupil`. The bundled data file `eac1_primary.yaml` is
  now `eac1_pupil.yaml`. The first argument of `rasterize_pupil`, `rasterize_segments` and
  `segment_ptt_basis` is renamed from `primary` to `pupil`.
- `SegmentedPrimary` and `SimplePrimary` are renamed `SegmentedPupil` and `SimplePupil`
  (optixstuff 8). `PathCoronagraph.from_path(primary=)` becomes `pupil=`.
- A `PathCoronagraph` is used through an `optixstuff.Observatory`; `Instrument` no longer
  takes `primary`.
- `PathCalibration` gains static reads and `built_at`, so a pickled or hand-compared
  calibration from 4.0 has a different tree. Rebuild it.
- The calibration options of a `PathCoronagraph` and a `RelayCoronagraph` move onto one
  `physicaloptix.CalibrationSettings` object, `coro.settings`. The eight attributes `seed`,
  `low_nm`, `max_separation_lod`, `separation_step_lod`, `fov_margin_lod`, `rules`,
  `leakage_rule` and `n_sky_screens` are no longer read from the coronagraph, so `coro.seed`
  is now `coro.settings.seed`. To change one, replace the settings object, for example
  `replace(coro, settings=replace(coro.settings, seed=1))`. `PathCoronagraph.for_telescope`
  is now inherited from the base class instead of defined on the coronagraph.
- `linearity_residual` takes the linearization first: `linearity_residual(linearization, path,
  field, basis, eps)`, where 4.0 took `(path, field, basis, linearization, eps)`. It now refuses a
  path, field or basis the linearization was not built from, and raises `ValueError` (or
  `hwoutils.provenance.StampMismatchError` for the basis digest) naming the mismatch.
  `Linearization` gains a static `built_at` holding the digest of the basis; a product without
  it, such as one from 4.0, is checked on everything else and an `UnverifiedWarning` reports the
  basis as unverified. `check_linearization(linearization, path, field, basis)` runs the same
  checks and returns the unverified labels without warning. Rebuild the product to verify it. The
  check costs one extra propagation at `eps = 0`.
- A fact a build does not have stamps `absent`: `wavelength_nm` of a band build,
  `pupil_id` when none is declared, and `spectrum` of a build with no spectrum. Before,
  the first two stamped `unknown` and `spectrum` stamped the string `none`. A response or
  calibration stored before this change carries `none` for `spectrum`, which now compares
  against `absent` and raises `hwoutils.provenance.StampMismatchError` instead of
  reporting the label as unverified. Rebuild such a stored response.
- `SpeckleProcess` and the fields it draws take a required `epoch=`. Pass the scene epoch to
  keep a released field's meaning.
- `ncpa_differential_opd` raises `KeyError`, not `ValueError`, for a branch name the system does
  not have, the same error as `OpticalSystem.branch`.

## Before and after

```text
# 4.0
from physicaloptix.instruments import build_nircam
mask = rasterize_primary(primary, grid)
coronagraph = PathCoronagraph.from_path(path, field, primary=primary, ...)
process = SpeckleProcess(...)
coronagraph = replace(coronagraph, seed=1)
residual = linearity_residual(path, field, basis, linearization, eps)
try:
    ncpa_differential_opd(system, "a", "missing")
except ValueError:
    ...

# 5.0
from instrumentarium import build_nircam
mask = rasterize_pupil(pupil, grid)
coronagraph = PathCoronagraph.from_path(path, field, pupil=pupil, ...)
process = SpeckleProcess(..., epoch=scene.epoch)
coronagraph = replace(coronagraph, settings=replace(coronagraph.settings, seed=1))
residual = linearity_residual(linearization, path, field, basis, eps)
try:
    ncpa_differential_opd(system, "a", "missing")
except KeyError:
    ...
```

## Dependency floors

physicaloptix 5.0 requires `hwoutils>=4.0.0`, `optixstuff>=8.0.0` and `yippy>=5.0.0`.
