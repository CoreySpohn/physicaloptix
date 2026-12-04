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

# Turn a propagated PSF into a noisy frame

A propagated PSF is a noiseless intensity. A camera records electrons with shot noise, dark current and read
noise. This page hands a physicaloptix PSF to an {class}`optixstuff.Detector`, which owns the readout model,
and draws frames at two exposure times so the rings emerge from the noise as the signal grows.
The detector models themselves, and the exposure-time arithmetic built on them, are described by
[optixstuff](https://optixstuff.readthedocs.io/en/latest/).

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
from matplotlib.colors import LogNorm
from optixstuff import Detector, FramePlan, Rates, SimplePupil
from optixstuff.grids import PixelGrid
from optixstuff.spectral import Quadrature

from physicaloptix import Field, Fraunhofer, OpticalPath, PlaneKind, Stage

hwostyle.use("light")
plt.rcParams["figure.constrained_layout.use"] = True

WL = 550.0  # nm
primary = SimplePupil(circumscribed_diameter_m=7.208, collecting_area_m2=40.8)
NPUP, NFOC, PSCALE = 64, 128, 0.25
pupil = PixelGrid.pupil(NPUP)
focal = PixelGrid.focal(NFOC, PSCALE, primary.frame(WL))
x = np.asarray(pupil.coordinates().x[0])
xg, yg = np.meshgrid(x, x)
flat = Field(
    data=jnp.asarray((xg**2 + yg**2 <= 0.25).astype(complex)),
    grid=pupil,
    plane=PlaneKind.PUPIL,
)
half = NFOC * PSCALE / 2
```

## Normalize the PSF to the star's peak

The camera needs rates in photons per second, so the PSF is first scaled to a stellar peak. We use the
telescope's own Airy pattern and divide by its peak, so the brightest pixel is 1.

```{code-cell} python
telescope = OpticalPath(stages=(Stage("img", Fraunhofer(grid_in=pupil, grid_out=focal)),))
airy, _ = telescope.propagate(flat)
psf = np.asarray(jnp.abs(airy.data) ** 2)
psf = psf / psf.max()
```

## Make a rate record and a detector

A {class}`optixstuff.Rates` record names where the photons come from. Here the whole PSF is stellar,
at 2000 photons per second in the peak pixel (a value chosen so the read-noise-limited and
shot-noise-limited regimes both show up below). The detector has a quantum efficiency, a dark current and a
read noise; its pixel scale only matters for photometry of extended sources.

```{code-cell} python
stellar_peak_phot_per_s = 2.0e3
rates = Rates(
    Quadrature.monochromatic(WL),
    "photon",
    star_leakage=jnp.asarray(psf)[None, None] * stellar_peak_phot_per_s,
)
detector = Detector(
    pixel_scale_arcsec=0.01,
    shape=psf.shape,
    qe=0.9,
    read_noise_e_rms=5.0,
    dark_current_e_per_pixel_s=0.02,
)
electrons = detector.electrons(rates)
```

## Draw frames at two exposure times

`detector.draw` takes a random key, the electron rates and a {class}`optixstuff.FramePlan` (frame time and
number of frames) and returns Poisson shot noise with Gaussian read noise on top.

```{code-cell} python
key = jax.random.PRNGKey(0)
reads = {}
for t_exp in (1.0, 30.0):
    key, draw_key = jax.random.split(key)
    reads[t_exp] = np.asarray(detector.draw(draw_key, electrons, FramePlan(t_exp, 1))[0])

fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4))
im0 = axes[0].imshow(
    psf,
    origin="lower",
    cmap=hwostyle.cmaps.intensity,
    norm=LogNorm(1e-6, 1),
    extent=[-half, half] * 2,
    interpolation="none",
)
axes[0].set_title("noiseless intensity")
fig.colorbar(im0, ax=axes[0], shrink=0.8, label="normalized")
for ax, t_exp in zip(axes[1:], (1.0, 30.0)):
    im = ax.imshow(
        np.clip(reads[t_exp], 1.0, None),  # a log scale cannot show negative reads
        origin="lower",
        cmap=hwostyle.cmaps.intensity,
        norm=LogNorm(1.0, 6e4),
        extent=[-half, half] * 2,
        interpolation="none",
    )
    ax.set_title(f"{t_exp:.0f} s read")
    fig.colorbar(im, ax=ax, shrink=0.8, label=r"$e^-$")
for ax in axes:
    ax.set_xlabel(r"$\lambda/D$")
```

At the short exposure the read-noise floor hides the rings, and some pixels read negative because Gaussian read
noise sits on a near-zero mean; the log scale shows those at its floor. At the long exposure the shot-noise-limited signal has grown faster than the fixed read
noise and the rings appear. `detector.draw` is a pure JAX function of the rates and the key, so a loop over
exposure times or pointings can be `vmap`ped.

## What you can do now

You can hand any physicaloptix intensity to an optixstuff detector once it carries a photon rate. Combining
rates for the planet, the star's leakage and the backgrounds into an exposure time is the job of the
exposure-time calculators ([jaxedith](https://jaxedith.readthedocs.io/en/latest/)), and
image simulation with a scene is [coronagraphoto](https://coronagraphoto.readthedocs.io/en/latest/).
