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

# Build a PSFlet template pack for an integral-field spectrograph

An integral-field spectrograph puts a lenslet array at the focal plane. Each lenslet samples one spatial point
and a disperser spreads its light into a small spectrum on the detector, whose footprint is the lenslet's
PSFlet. A spectral extraction pipeline needs a template of that PSFlet at every wavelength. This page builds one
with {class}`~physicaloptix.LensletChain`, the wave-optics model of a single lenslet, and tabulates templates
with {func}`~physicaloptix.psflet_pack`.

```{code-cell} python
:tags: [remove-cell]

import matplotlib

matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
```

```{code-cell} python
import jax

jax.config.update("jax_enable_x64", True)

import json

import hwostyle
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from optixstuff.grids import PixelGrid

from physicaloptix import LensletChain, psflet_pack
from physicaloptix.ifs import psflet_template

hwostyle.use("light")
plt.rcParams["figure.constrained_layout.use"] = True
```

## Describe one lenslet

A chain starts from the telescope exit pupil field and the lenslet geometry: the lenslet pitch in $\lambda/D$ at
a reference wavelength, and the sampling of the micro-pupil each lenslet forms. We use a clear circular
exit pupil.

```{code-cell} python
pupil = PixelGrid.pupil(64)
c = pupil.coordinates().x[0]
disk = jnp.asarray((c[:, None] ** 2 + c[None, :] ** 2 <= 0.25).astype(float))
chain = LensletChain(
    disk,
    pupil,
    pitch_lod_ref=0.5,  # lenslet pitch [lambda/D] at the reference wavelength
    lam_ref_nm=1000.0,
    micropupil_px=1.5,  # detector pixels across the micro-pupil
    n_tile=48,
    illumination="psf",
)
```

## Evaluate the template at three wavelengths

`psflet_template` runs on the host with a concrete wavelength and detector sample offsets, so call it outside
`jit` and `vmap`.

```{code-cell} python
offsets = jnp.arange(-6.0, 6.001, 0.25)  # detector sample offsets [px]
wavelengths = [700.0, 1000.0, 1300.0]

fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.4))
for ax, wl in zip(axes, wavelengths):
    plane, _ = psflet_template(chain, wl, offsets, n_quad=4)
    plane = np.asarray(plane)
    im = ax.imshow(
        plane / plane.max(),
        origin="lower",
        cmap=hwostyle.cmaps.intensity,
        norm=LogNorm(1e-3, 1),
        interpolation="none",
    )
    px = float(chain.px_per_diffraction(wl))
    ax.set_title(f"{wl:.0f} nm\n{px:.2f} px per diffraction unit", fontsize=9)
    ax.set_xticks([]), ax.set_yticks([])
fig.colorbar(im, ax=axes, shrink=0.8, label="normalized")
```

The diffraction spot scales with wavelength while the detector pitch is fixed, so the PSFlet at 1300 nm spans more
pixels than at 700 nm. That mapping from wavelength to footprint is what an integral-field spectrograph turns into a
spectrum for each spatial sample.

## Tabulate the pack

`psflet_pack` evaluates the chain over a list of wavelengths and records how much of each lenslet's energy the
micro-pupil and spectrograph stop capture.

```{code-cell} python
pack = psflet_pack(chain, wavelengths, half_extent=6.0, step=0.25, n_quad=4)
meta = json.loads(pack.meta_json)

print(f"templates : {pack.templates.shape}  (field, wavelength, y, x)")
print(f"wavelengths: {list(np.asarray(pack.wavelengths_nm))}")
print("capture efficiency (fraction of tile energy through the stop):")
for entry in meta["capture"]:
    print(f"  {entry['wavelength_nm']:.0f} nm : {entry['stop_capture']:.3f}")
```

The pack is an `optixstuff.PsfletPack`, a self-describing record of template arrays and provenance, and its
`meta_json` records the chain geometry that generated it. The pack declares `template_origin="centroid"`, so
template offsets are measured from the PSFlet centroid: add the stored `centroids` offset to the dispersion-model
centroid to place a template on the detector. A stop tilt that displaces a PSFlet by 0.3 pixel in $x$ gives
`centroids = (0.3, 0)` pixels and a template centered on zero.

## What you can do now

You can generate PSFlet templates at the wavelengths of an integral-field spectrograph and read the capture
efficiency of its stop. Building a detector scene from these PSFlets and extracting spectra is the job of the
pipeline that consumes the pack. The [architecture page](../explanation/architecture) places the lenslet chain in
the rest of the library.
