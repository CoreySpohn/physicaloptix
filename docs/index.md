# physicaloptix

An Earth twin is about ten billion times fainter than its star and a few diffraction widths from it.
Whether a coronagraph lets that planet through depends on what the optics do to a wavefront, and the
answer comes from propagating light through the instrument. physicaloptix does that in JAX: it turns a
description of an optical system into point-spread functions by wave-optics propagation, for the
coronagraph and exposure-time libraries of the Habitable Worlds Observatory (HWO) suite. Because the
whole path is a JAX function it can be differentiated, compiled, and mapped over wavelength or field angle.

A `Field` records the wave, its plane and its `PixelGrid`. Matrix products evaluate the forward
and inverse Fourier transforms. The vortex mask uses finer grids near its center. An `OpticalPath`
applies the stages in order. Fraunhofer and Fresnel propagators check sampling at construction
and warn by default. For a camera,
{class}`~physicaloptix.live.LiveOptics` takes the entrance field and the
{class}`~physicaloptix.OpticalPath` of the pupil relay and propagates the light of an observation through
them. The [verification and validation page](explanation/validation) lists the
analytic anchors and cross-code comparisons behind the numbers.

The [Earth twin tutorial](tutorials/earth_twin) follows an Earth-like planet at 1 AU around a
Sun-like star at 10 pc as far as the coronagraph throughput and contrast curves. It uses a clear
7.2 m aperture of the EAC1 diameter at 550 nm.

## What physicaloptix is

- **A propagation engine.** Wavefronts through pupil and focal planes via the continuous-FT MFT pair, with
  the sampling checked at construction rather than trusted at runtime.
- **Optics for a camera.** {class}`~physicaloptix.live.LiveOptics` is the live-propagation counterpart to
  [yippy](https://yippy.readthedocs.io/en/latest/examples/Basics.html)'s sampled tables; a camera reads either.
- **A speckle model.** {func}`~physicaloptix.linearize.linearize` reduces any path to the linear `(E_nom, G)`
  speckle generator that feeds {class}`~physicaloptix.SpeckleProcess` and `physicaloptix.stats`. The same
  product is what the [tiptilt](https://tiptilt.readthedocs.io/en/latest/) wavefront-control library builds its
  dark-hole loop on.
- **Figures from one preparation.** The optional `physicaloptix.viz` package
  (`pip install 'physicaloptix[viz]'`) draws fields, paths, and speckle statistics through eyepiece.

## What physicaloptix is not

- **Not a hardware model.** The telescope, coronagraph interface and detector description live in
  [optixstuff](https://optixstuff.readthedocs.io/en/latest/explanation/architecture.html); physicaloptix consumes it.
- **Not a PSF interpolator.** That is yippy's job (a sampled YIP table). Both back the same
  optics of a camera.
- **Not a scene or an image simulator.** Stars, planets, disks and zodi are
  [skyscapes](https://skyscapes.readthedocs.io/en/latest/explanation/the_scene.html); images and count rates are
  [coronagraphoto](https://coronagraphoto.readthedocs.io/en/latest/tutorials/count_rates_and_exposure_time.html); exposure times are
  [jaxedith](https://jaxedith.readthedocs.io/en/latest/).

## Where physicaloptix sits in the stack

```mermaid
flowchart LR
    opt["<b>optixstuff</b><br/>optical path and exposure time"]
    po(["<b>physicaloptix</b><br/>live propagation"])
    yip["<b>yippy</b><br/>sampled YIP tables"]
    tip["<b>tiptilt</b><br/>wavefront control"]
    cor["<b>coronagraphoto</b><br/>2D image sim"]
    jed["<b>jaxedith</b><br/>exposure times"]

    opt --> po
    opt --> yip
    po -.LiveOptics.-> cor
    yip -.TableOptics.-> cor
    po -."(E_nom, G)".-> tip
    po -.star and history.-> cor
    tip -.history.-> cor
```

physicaloptix and yippy are interchangeable coronagraph backends: one propagates on demand, the other
interpolates a precomputed table. A camera reads either.

## Quickstart

```python
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
from optixstuff.grids import PixelGrid
from optixstuff import SimplePupil

primary = SimplePupil(
    circumscribed_diameter_m=1.0, collecting_area_m2=0.7853981633974483
)
from physicaloptix import Field, Fraunhofer, OpticalPath, PlaneKind, Stage

# a pupil grid, a matching focal grid, and a clear circular aperture on it
pupil = PixelGrid.pupil(48)
focal = PixelGrid.focal(96, 0.2, primary.frame(500.0))
x = np.asarray(pupil.coordinates().x[0])
xg, yg = np.meshgrid(x, x)
aperture = (np.hypot(xg, yg) <= 0.5).astype(complex)
flat = Field(data=jnp.asarray(aperture), grid=pupil, plane=PlaneKind.PUPIL)

# a one-stage path is a bare telescope; propagate to get the Airy PSF
tele = OpticalPath(stages=(Stage("sci", Fraunhofer(grid_in=pupil, grid_out=focal)),))
airy, _ = tele.propagate(flat)
```

[Your first PSF](tutorials/first_psf) is the full runnable version, which adds a vortex
coronagraph that nulls an on-axis star.

## Where to go next

- **New here:** start with [Your first PSF](tutorials/first_psf), then work through the tutorials in order.
  Each uses only ideas introduced before it. If a term is unfamiliar, the
  [glossary](reference/glossary) defines it, and the [conventions](reference/conventions) page states the units and
  grid choices they all assume.
- **Doing a task:** the how-to guides cover [a gray mask for your own mirror](how-to/find_a_gray_mask),
  [splitting a beam](how-to/split_the_beam),
  [reading out a detector](how-to/read_out_a_detector), [IFS template packs](how-to/build_a_psflet_pack), and the three figure guides:
  [a boiling dark hole](how-to/draw_a_boiling_dark_hole),
  [a field along its path](how-to/draw_a_field_along_its_path) and [a ray train](how-to/draw_a_ray_train).
- **Understanding the design:** [architecture](explanation/architecture),
  [near and far field](explanation/near_and_far_field), [live optics](explanation/live_optics),
  [raster values](explanation/raster_values), [cross-band statistics](explanation/cross-band-statistics),
  [related work](explanation/related-work) and
  [validation](explanation/validation).
- **Looking something up:** the [API reference](autoapi/index), the [glossary](reference/glossary) and the
  [conventions](reference/conventions).

```{toctree}
:maxdepth: 1
:caption: Get started
:hidden:

installation
tutorials/first_psf
```

```{toctree}
:maxdepth: 1
:caption: Tutorials
:hidden:

tutorials/grids_and_fields
tutorials/propagators_and_sampling
tutorials/building_a_coronagraph
tutorials/earth_twin
tutorials/wavefront_error_and_elements
tutorials/speckles_from_first_principles
tutorials/speckle_layer_in_code
tutorials/cross_band_in_code
```

```{toctree}
:maxdepth: 1
:caption: How-to guides
:hidden:

how-to/find_a_gray_mask
how-to/split_the_beam
how-to/read_out_a_detector
how-to/build_a_psflet_pack
how-to/draw_a_boiling_dark_hole
how-to/draw_a_field_along_its_path
how-to/draw_a_ray_train
```

```{toctree}
:maxdepth: 1
:caption: Explanation
:hidden:

explanation/architecture
explanation/near_and_far_field
explanation/live_optics
explanation/raster_values
explanation/cross-band-statistics
explanation/validation
explanation/related-work
```

```{toctree}
:maxdepth: 1
:caption: Reference
:hidden:

reference/conventions
reference/glossary
contributing
```

```{toctree}
:maxdepth: 2
:caption: API Reference
:hidden:

autoapi/index
```
