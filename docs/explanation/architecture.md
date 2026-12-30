---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Architecture

A coronagraph is easy to draw and hard to simulate: the mask lives at a focal plane, the stop at a pupil, and a
dozen numerical choices sit between them. This page explains how physicaloptix puts the pieces together, using
one small coronagraph as the running instance: the core types, how they compose into a propagation, and where
the library's responsibilities start and stop. The instance comes first, drawn plane by plane, and the sections after
it name the pieces it used. For runnable code, start with the
[tutorials](../tutorials/grids_and_fields); for where these design ideas come from and how the library compares
to hcipy, dLux, poppy, prysm, and chromatix, see [related work](related-work).

```{code-cell} python
:tags: [remove-cell]

import matplotlib

matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
```

```{code-cell} python
import jax

jax.config.update("jax_enable_x64", True)

import hwostyle
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from optixstuff import SimplePupil
from optixstuff.grids import PixelGrid

import physicaloptix as po
import physicaloptix.viz
from physicaloptix.viz import field_columns
from physicaloptix import (
    Field,
    Fraunhofer,
    MultiScaleVortex,
    OpticalPath,
    PlaneKind,
    SampledOptic,
    Stage,
)

hwostyle.use("light")
plt.rcParams["figure.constrained_layout.use"] = True

N = 64
primary = SimplePupil(circumscribed_diameter_m=7.208, collecting_area_m2=40.8)
pupil = PixelGrid.pupil(N)
focal = PixelGrid.focal(96, 0.25, primary.frame(550.0))
x = np.asarray(pupil.coordinates().x[0])
xg, yg = np.meshgrid(x, x)
star = Field(
    data=jnp.asarray((np.hypot(xg, yg) <= 0.5).astype(complex)),
    grid=pupil,
    plane=PlaneKind.PUPIL,
)
```

## The one-sentence model

A physicaloptix simulation is a **field pushed through a path**. A
{class}`~physicaloptix.Field` is a complex wavefront living on a
{class}`~optixstuff.grids.PixelGrid`; an {class}`~physicaloptix.OpticalPath` is a
sequence of {class}`~physicaloptix.Stage` operations. Calling
`path.propagate(field)` folds the field through every stage and returns the
field at the end. Everything else is a kind of stage, a kind of grid, or a way
to build one of those.

Because the whole thing is built on [JAX](https://github.com/google/jax) and
[Equinox](https://github.com/patrick-kidger/equinox), a path is a PyTree and
`propagate` is a pure function. You can `jax.jit` it, `jax.vmap` it over
wavelength or field angle, and take gradients through it with respect to any
leaf; a mirror shape, a mask parameter, a source position.

## A worked instance: four planes, one path

Let's start from a vortex coronagraph on a small grid and follow the starlight. The mask lives at a *focal* plane,
yet the {term}`Lyot stop` after it lives at a *pupil*. So the mask stage has to re-image the pupil: it propagates
the entrance pupil to a focal plane, applies the phase mask there, and propagates back to a re-imaged pupil. That
pupil, focal, pupil, focal sequence is the defining structure of a Lyot coronagraph.

```mermaid
flowchart LR
    A["1 entrance pupil<br/>aperture"] -->|forward| B["2 focal plane<br/>vortex mask"]
    B -->|inverse| C["3 re-imaged pupil<br/>Lyot stop"]
    C -->|forward| D["4 science<br/>focal plane"]
```

The path below is that coronagraph on the 64-pixel pupil defined above, with the Lyot radius of the
[tutorial](../tutorials/building_a_coronagraph), 0.4 of the aperture's diameter. A coronagraph `OpticalPath` lists only three stages,
`vortex`, `lyot` and a final `Fraunhofer`, even though four planes are involved, because the mask stage hides the
hop through the focal plane.

```{code-cell} python
path = OpticalPath(
    stages=(
        Stage("vortex", MultiScaleVortex.build(charge=6, npup=N, q=64, scaling_factor=4, window_size=16)),
        Stage(
            "lyot",
            SampledOptic(
                transmission=jnp.asarray((np.hypot(xg, yg) <= 0.4).astype(float)),
                grid=pupil,
                plane=PlaneKind.PUPIL,
            ),
        ),
        Stage("sci", Fraunhofer(grid_in=pupil, grid_out=focal)),
    )
)
for stage in path.stages:
    print(f"{stage.name:>6}: {type(stage.op).__name__}")
```

To draw the field at all four planes, including the focal plane inside the mask stage, we propagate the entrance
pupil to a focal grid of our own choosing (the plane where the mask sits), and read the other planes from the path
with `taps`. Each plane has its own grid, and the cell prints them.

```{code-cell} python
mask_grid = PixelGrid.focal(96, 0.1, primary.frame(550.0))
at_mask = OpticalPath(stages=(Stage("mask plane", Fraunhofer(grid_in=pupil, grid_out=mask_grid)),))
bare = OpticalPath(stages=(Stage("sci", Fraunhofer(grid_in=pupil, grid_out=focal)),))
mask_field = at_mask.propagate(star)[0]
science, taps = path.propagate(star, taps=("vortex", "lyot"))
bare_peak = float(np.max(np.abs(np.asarray(bare.propagate(star)[0].data)) ** 2))
mask_peak = float(np.max(np.abs(np.asarray(mask_field.data)) ** 2))

planes = {
    "1 entrance pupil": star,
    "2 focal plane, at the mask": Field(data=mask_field.data / np.sqrt(mask_peak), grid=mask_grid, plane=PlaneKind.FOCAL),
    "3 re-imaged pupil": taps["vortex"],
    "4 science focal plane": Field(data=science.data / np.sqrt(bare_peak), grid=focal, plane=PlaneKind.FOCAL),
}
print(f"{'plane':<28} {'kind':<8} {'pixels':>6} {'pixel':>8}")
for name, fld in planes.items():
    unit = "D" if fld.plane == PlaneKind.PUPIL else "lambda/D"
    print(f"{name:<28} {fld.plane.name:<8} {fld.grid.shape[0]:6d} {fld.grid.step:8.4f} {unit}")
```

The figure draws amplitude over phase at each plane, with what carries the light between planes written in the gaps.
Plane 1 is the clear aperture. Plane 2 is the star's Airy pattern sitting on the mask's center, which is where the
vortex's phase winds. Plane 3 is the pupil after the mask: the starlight has been flung outside the geometric pupil.
Plane 4 is the science image after the Lyot stop has blocked that ring.

```{code-cell} python
res = field_columns(
    planes,
    gaps=("Fraunhofer", "mask,\ninverse\ntransform", "Lyot stop,\nFraunhofer"),
    titles={key: key for key in planes},
    intensity=("2 focal plane, at the mask", "4 science focal plane"),
    intensity_range=(1e-12, 1.0),
    labels_on="figure",
    blank_hatch="////",
)
for label in res.artists["text"]:  # the gap labels, kept inside the 0.64 inch gaps
    label.set_fontsize(7)
```

The star in plane 4 is down to the numerical floor of this 64-pixel grid, many orders below the bare Airy pattern, and
a planet off the axis would pass through plane 2 away from the mask's center and keep its light. The mask is built with
`MultiScaleVortex.build(charge, npup, q=..., scaling_factor=..., window_size=...)`: `charge` is the physical
{term}`vortex charge`, while `q`, `scaling_factor` and `window_size` are numerical knobs that set the multi-resolution
focal-grid ladder the mask uses to stay sampled through its central phase singularity. The
[tutorial](../tutorials/building_a_coronagraph) explains the mask's phase with a figure.

## The data model: `PixelGrid`, `Field`, `PlaneKind`

In the instance above, the table printed one grid per plane. A `PixelGrid` is an all-static sampling of a plane. It carries its pixel count and
pitch and the coordinate weights the propagators need; nothing about it is
traced, so it can be compared and validated at construction time. Two
factories cover the common cases: a pupil-plane grid spanning the aperture,
and a focal-plane grid sampled in units of $\lambda/D$.

A `Field` is the complex array of the wavefront, stamped with the `PixelGrid` it
lives on and a `PlaneKind` tag; `PUPIL`, `INTERMEDIATE`, or `FOCAL`. The tag
is not decoration: propagators declare which plane they consume and which they
produce, so a mis-wired train (a focal-plane mask handed a pupil field, say)
fails when the path is built rather than producing a quietly wrong number at
runtime. For chromatic work, a one-row `optixstuff.spectral.Quadrature` carries the
wavelengths so one path can be propagated polychromatically.

## Propagation: the continuous-Fourier MFT pair

The core numerical operation is a matrix discrete Fourier transform written as
a *continuous* Fourier transform; a pair of forward and inverse transforms
(`cmft_fwd` / `cmft_bwd`) that map between a pupil grid and a focal grid at an
arbitrary, caller-chosen focal sampling. Unlike an FFT, the output sampling is
decoupled from the input array size, so you can oversample the core of a PSF
without padding the pupil.

{class}`~physicaloptix.Fraunhofer` wraps this pair for far-field (focal-plane)
propagation; {class}`~physicaloptix.Fresnel` handles near-field propagation
over a finite distance, which is what converts a pure phase error into an
amplitude error as it propagates. Both evaluate their sampling adequacy when
the stage is constructed and handle a grid that undersamples the transform by
their `on_undersampled` policy: `"warn"` (the default) emits a warning,
`"raise"` refuses to construct the stage, and `"record"` only stores the
metric. A warning allows propagation to proceed with a risk of aliasing.

Call `forward(field)` on `Fraunhofer`, `FullBandFraunhofer`, and `Fresnel`
to propagate, and `backward(field)` for the adjoint. `OpticalPath` calls
`forward` for these propagators and calls optical elements directly.

## Elements: masks, optics, and wavefront error

Everything that sits in a path between propagators is an element:

- {class}`~physicaloptix.SampledOptic`: a grid-stamped amplitude or phase
  screen (a Lyot stop, an apodizer).
- {class}`~physicaloptix.PlacedStop`: a stop, or a mirror, drawn from its outline. Each
  sample passes the share of it that is open, exact for lines and arcs. Its shift,
  turn, size and shear, and the offset of its edges, are free values for a fit.
- {class}`~physicaloptix.MultiScaleVortex`: a charge-`n` vortex focal-plane
  mask, evaluated on a multi-resolution grid ladder so the sharp phase ramp at
  its center is well sampled.
- {class}`~physicaloptix.PhaseScreen` over a {class}`~physicaloptix.ModeBasis`:
  wavefront error and wavefront control both enter this way. A basis is a
  stack of modes (Zernike, band-limited Fourier / deformable-mirror,
  segment piston-tip-tilt) plus a coefficient vector. Because the coefficients
  are ordinary PyTree leaves, a screen is differentiable and swappable with
  `equinox.tree_at`; the same mechanism a gradient-based dark-hole solver
  uses to drive it.
- {class}`~physicaloptix.DispersiveTilt`: an image that moves with the wavelength, as
  behind a wedge of glass or under an atmosphere. The angle is a polynomial in the
  wavelength, and its coefficients are free values for a fit.

### Leakage through an angular mask

To fit leakage in the shadow, pass a `CorrectedMask` to `AngularMask` as its profile.
At a point where the design blocks all light, the field follows the complex leak
between the two wavelengths. The mix term changes only partial transmission.

```{code-cell} ipython3
from physicaloptix.elements import BandLimitedRoundMask, CorrectedMask

design = BandLimitedRoundMask(sigma_per_arcsec=1.0)
profile = CorrectedMask(design, [400, 600], [0.4, 0.4], [0.1j, 0.3j])
print(profile.transmission(0.0, 0.0, 500.0).round(3))  # 0.2j
```

For a fractional error map or a small opaque disc, set `pupil_xy_m` to the
two widths that limit spatial frequencies. Each axis passes frequencies
up to its width divided by the wavelength, in cycles per radian.

## Paths, systems, and the coronagraph slot

A single-branch `OpticalPath` is a tuple of `Stage`s. When a design splits the
beam, a science arm and a wavefront-sensing arm behind a dichroic, an
{class}`~physicaloptix.OpticalSystem` with a
{class}`~physicaloptix.BeamSplitter` propagates the shared trunk once into
named branches, with energy-conservation checks at the split. The
[split-the-beam how-to](../how-to/split_the_beam) works
this through; the [detector readout](../how-to/read_out_a_detector) and
[lenslet pack](../how-to/build_a_psflet_pack) how-tos cover the other subsystems.

{class}`~physicaloptix.live.LiveOptics` is what a camera reads. It takes an entrance
field and the `OpticalPath` of the pupil relay, and each read propagates through
the current path, so there is no snapshot to refresh after an edit.
[Live optics](live_optics) has its measured errors.

## The speckle layer

Deep contrast is limited by residual starlight, speckles, not by the ideal
PSF. {func}`~physicaloptix.linearize.linearize` reduces any path to its first-order
model about an operating point: a nominal field `E_nom` and a Jacobian `G`
that maps small wavefront perturbations to focal-field changes. A
{class}`~physicaloptix.SpeckleProcess` holds that pair with the drift of the modes, a
`Process` of [priorities](https://github.com/CoreySpohn/priorities). It draws histories of the wavefront, and it states the moments of the
starlight that they make. `star_of` of `optixstuff.delivered_star` makes the star
of a camera from the same pair, and the telescope of the camera plays the history.
The pair also feeds the statistical tools in `physicaloptix.stats`. The [speckle theory tutorial](../tutorials/speckles_from_first_principles) builds
this picture up from first principles, and the [speckle-layer-in-code tutorial](../tutorials/speckle_layer_in_code)
drives the `linearize` / `stats` / `SpeckleProcess` API end to end. A chromatic process,
`e_nom` / `G` with a leading wavelength axis, gets its own joint statistics
through {meth}`~physicaloptix.SpeckleProcess.cross_band_moments`, derived in
[cross-band speckle statistics](cross-band-statistics) and driven in code by the
[cross-band tutorial](../tutorials/cross_band_in_code). The `tiptilt` library has
histories that no spectrum can draw, such as walks and creeps, and it closes a
wavefront-control loop on the same linear model.

## Scope: what lives elsewhere

physicaloptix is deliberately narrow. It does the diffraction and nothing else:

- The **hardware description**, telescope aperture, coronagraph choice,
  detector, filters, lives in
  [optixstuff](https://optixstuff.readthedocs.io/en/latest/explanation/architecture.html). physicaloptix consumes it.
- **Sampled PSF tables** are [yippy](https://yippy.readthedocs.io/en/latest/examples/Basics.html)'s job.
  physicaloptix is the live-propagation sibling; a camera reads the optics of either.
- **Image simulation** (assembling a scene onto a detector) is
  [coronagraphoto](https://coronagraphoto.readthedocs.io/en/latest/tutorials/count_rates_and_exposure_time.html), and
  **exposure-time and yield** calculations are
  [jaxedith](https://jaxedith.readthedocs.io/en/latest/).
- **Scenes**, stars, planets, disks, zodiacal light, live in
  [skyscapes](https://skyscapes.readthedocs.io/en/latest/explanation/the_scene.html).
- **Wavefront control and aberration generation** live in
  [tiptilt](https://tiptilt.readthedocs.io/en/latest/), which consumes the
  `(E_nom, G)` linearization to close a dark-hole loop and to produce drifting
  wavefront-error realizations. physicaloptix provides the propagation and the
  linearization; tiptilt drives them.

Keeping these boundaries sharp is what keeps physicaloptix a propagation engine
rather than a monolith: it can be tested against diffraction ground truth in
isolation, and reused by any tool that needs a PSF.
