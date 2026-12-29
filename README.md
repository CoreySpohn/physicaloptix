# physicaloptix

<p align="center">
  <a href="https://pypi.org/project/physicaloptix/"><img src="https://img.shields.io/pypi/v/physicaloptix.svg?style=flat-square&logo=pypi" alt="PyPI"/></a>
  <a href="https://physicaloptix.readthedocs.io"><img src="https://readthedocs.org/projects/physicaloptix/badge/?version=latest&style=flat-square" alt="Documentation Status"/></a>
  <a href="https://github.com/CoreySpohn/physicaloptix/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/CoreySpohn/physicaloptix/ci.yml?branch=main&style=flat-square&logo=github&label=tests" alt="Tests"/></a>
  <a href="https://github.com/CoreySpohn/physicaloptix/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square" alt="License"/></a>
  <a href="https://github.com/CoreySpohn/physicaloptix/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/python-3.12%2B-blue.svg?style=flat-square&logo=python" alt="Python 3.12+"/></a>
</p>

Physical optics -- PSFs and diffraction -- for the HWO direct-imaging
simulation suite.

## What physicaloptix is

`physicaloptix` turns an [optixstuff](https://github.com/CoreySpohn/optixstuff)
hardware description into point-spread functions by wave-optics propagation.
It is a downstream consumer of optixstuff -- parallel to
[coronagraphoto](https://github.com/CoreySpohn/coronagraphoto) (2D image
simulation) and [jaxEDITH](https://github.com/CoreySpohn/jaxedith)
(exposure times from published curves) -- so optixstuff itself stays free of
diffraction code.

A `Field` holds the complex wave on a `PixelGrid`. Matrix products evaluate the
forward and inverse Fourier transforms. The vortex mask uses finer grids near
its center. An `OpticalPath` applies the stages in order. Fraunhofer and Fresnel
propagators check sampling at construction and warn by default.
The on-axis null is 3.05e-11, within 0.2 percent of the independent HCIPy
reference value of 3.04e-11 using the unrounded values in
[validation](docs/explanation/validation.md).

The key piece for a camera is `LiveOptics`: give it the entrance field and the
`OpticalPath` of the pupil relay, and it propagates the light of an observation
through them, so an edit of an element reaches the next image. `yippy.table.TableOptics`
reads a precomputed table in the same place.

## What physicaloptix is *not*

- **Not a hardware model.** The telescope / coronagraph / detector description
  lives in [optixstuff](https://github.com/CoreySpohn/optixstuff); physicaloptix
  consumes it.
- **Not a PSF interpolator.** That is [yippy](https://github.com/CoreySpohn/yippy)'s
  job (a sampled YIP table). physicaloptix is its functional sibling -- live
  propagation -- and both are optics that a camera reads.
- **Not a scene model.** Stars, planets, disks, and zodi live in
  [skyscapes](https://github.com/CoreySpohn/skyscapes).

## Architecture

Built on [JAX](https://github.com/google/jax) and
[Equinox](https://github.com/patrick-kidger/equinox), `physicaloptix` provides:

- **The field core** (`physicaloptix.core`) -- shared `optixstuff.grids.PixelGrid` (all-static, half-pixel
  offset, continuous-FT weights), `PlaneKind`-tagged `Field` pytrees, and
  one-row `optixstuff.spectral.Quadrature` rules for chromatic fields.
- **Propagators** (`physicaloptix.transforms`) -- the validated `cmft_fwd` /
  `cmft_bwd` continuous-FT MFT pair and the plane-aware `Fraunhofer` wrapper
  (plus `FullBandFraunhofer`, its zero-padded FFT form on the full band),
  with sampling diagnostics evaluated at construction time.
- **Elements** (`physicaloptix.elements`) -- grid-stamped `SampledOptic` for
  ingested masks and `MultiScaleVortex` for a focal mask on nested grids.
- **The optical path** (`physicaloptix.path`) -- `OpticalPath`, named plane-checked
  stages applied in order, with taps to record intermediate fields.
- **The speckle layer** -- `SpeckleProcess`, a linearized path (E_nom, G) with the
  drift of its modes (a `priorities.Process`), which draws histories of the wavefront
  and states the moments of its starlight. `star_of` of optixstuff makes the star of a camera from the same path.
- **Live optics** (`physicaloptix.live`) -- `LiveOptics`, the optics of a camera:
  it propagates the light of point sources, drawn starlight and uniform sky
  through the current path.

### Ecosystem position

```mermaid
flowchart TB
    optix["<b>optixstuff</b><br/>Pupil / optics / camera contracts"]
    physopt["<b>physicaloptix</b><br/>Owned propagation core / diffraction<br/>OpticalPath / LiveOptics"]
    yippy["<b>yippy</b><br/>Sampled-YIP PSF interpolation"]
    corono["<b>coronagraphoto</b><br/>2D image simulation"]
    jaxedith["<b>jaxEDITH</b><br/>Exposure times"]

    optix --> physopt
    optix --> yippy
    physopt -- LiveOptics --> corono
    yippy -- TableOptics --> corono
```

## Installation

```bash
pip install physicaloptix
```

## Status

Early development. The owned core propagates a full apodized vortex
coronagraph chain (see `tests/validation/`), and `LiveOptics` gives a camera
its light. Each path propagates a scalar field. `LiveOptics` can combine two or
four Jones pupil paths. The chain propagates broadband on a fixed angular grid, and
`yippy.write_optics` writes it as a yield input package.

## Verification and validation

The propagation core is verified against closed-form physics in tests that
run everywhere (the Airy pattern absolutely, the Mawet ideal-null theorem at
the 1e-11 contrast regime, Talbot and Gaussian-beam laws, gradient
correctness against finite differences) and validated against an independent
HCIPy computation to a 0.2 percent on-axis null
agreement at 3e-11 contrast. The evidence, tolerances, and how to reproduce
them are documented on the
[validation page](https://physicaloptix.readthedocs.io/en/latest/explanation/validation.html).
The deep-contrast path requires float64 (`jax_enable_x64`).
