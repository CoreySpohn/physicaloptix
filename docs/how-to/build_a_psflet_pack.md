---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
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
from eyepiece.style import neutral as ep_neutral
from optixstuff.grids import PixelGrid

from physicaloptix import LensletChain, psflet_pack
from physicaloptix.ifs import psflet_template

hwostyle.use("light")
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

## Follow the light through one lenslet

The chain relays the field in three steps, and each has a method that returns the complex field on its own
grid. The lenslet tile is the exit pupil's focal-plane field windowed to one lenslet; the micro-pupil is a
second transform of that tile, on the plane where an optional pinhole sits; the stop is the field after
the spectrograph's stop. The three intensities at the reference wavelength show where the light goes, and
`energies` gives the fraction that survives each step.

```{code-cell} python
tile_f = chain.local_field(1000.0)
mp_f = chain.micropupil_field(1000.0)
stop_f = chain.stop_field(1000.0)
e_tile, e_mp, e_stop = (float(e) for e in chain.energies(1000.0))
print(f"energy through the micro-pupil: {e_mp / e_tile:.3f} of the tile, through the stop: {e_stop / e_tile:.3f}")

fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), layout="constrained")
for ax, name, f in zip(axes, ("lenslet tile", "micro-pupil", "after the stop"), (tile_f, mp_f, stop_f)):
    ax.imshow(np.abs(np.asarray(f)) ** 2, origin="lower", cmap=hwostyle.cmaps.intensity)
    ax.set_title(name, fontsize=9)
    ax.set_xlabel("sample")
axes[0].set_ylabel("sample")
plt.show()
```

## Evaluate the template at three wavelengths

`psflet_template` runs on the host with a concrete wavelength and detector sample offsets, so call it outside
`jit` and `vmap`.

```{code-cell} python
offsets = jnp.arange(-6.0, 6.001, 0.25)  # detector sample offsets [px]
wavelengths = [700.0, 1000.0, 1300.0]

fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), layout="constrained")
planes = {}
for ax, wl in zip(axes, wavelengths):
    plane, _ = psflet_template(chain, wl, offsets, n_quad=4)
    plane = np.asarray(plane)
    planes[wl] = plane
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
_ = fig.colorbar(im, ax=axes, shrink=0.8, label="normalized")
plt.show()
```

The diffraction spot scales with wavelength while the detector pitch is fixed, so the PSFlet at 1300 nm spans more
pixels than at 700 nm. That mapping from wavelength to footprint is what an integral-field spectrograph turns into a
spectrum for each spatial sample.

The widths can be read off a row through each template's peak. A diffraction spot grows in proportion to
wavelength, and integrating over a detector pixel adds a fixed width, so the full width at half maximum should
grow by equal steps for equal steps in wavelength.

```{code-cell} python
def fwhm(profile, step):
    above = np.nonzero(profile >= 0.5 * profile.max())[0]
    return (above[-1] - above[0] + 1) * step


step = 0.25
widths = {}
fig, ax = plt.subplots(figsize=(3.8, 2.6), layout="constrained")
for wl, shade in zip(wavelengths, (0.75, 0.5, 0.15)):
    plane = planes[wl]
    iy, ix = np.unravel_index(plane.argmax(), plane.shape)
    row = plane[iy] / plane.max()
    widths[wl] = fwhm(row, step)
    ax.plot((np.arange(row.size) - ix) * step, row, color=ep_neutral(shade), label=f"{wl:.0f} nm")
ax.set_xlabel("offset from the peak (detector pixels)")
ax.set_ylabel("template / peak")
ax.legend(fontsize=8)
plt.show()
for wl in wavelengths:
    print(f"{wl:.0f} nm: FWHM {widths[wl]:.2f} px")
print(f"growth per 300 nm: {widths[1000.0] - widths[700.0]:.2f} px, then {widths[1300.0] - widths[1000.0]:.2f} px")
```

## Tabulate the pack

`psflet_pack` evaluates the chain over a list of wavelengths and records how much of each lenslet's energy the
micro-pupil and spectrograph stop capture.

```{code-cell} python
pack = psflet_pack(chain, wavelengths, half_extent=6.0, step=0.25, n_quad=4)
meta = json.loads(pack.meta_json)

print(f"templates : {pack.templates.shape}  (field, wavelength, y, x)")
print(f"wavelengths (nm): {[round(float(w)) for w in np.asarray(pack.wavelengths_nm)]}")
print("capture efficiency (fraction of tile energy through the stop):")
for entry in meta["capture"]:
    print(f"  {entry['wavelength_nm']:.0f} nm : {entry['stop_capture']:.3f}")
```

The pack is an `optixstuff.PsfletPack`, a self-describing record of template arrays and provenance, and its
`meta_json` records the chain geometry that generated it. The pack declares `template_origin="centroid"`, so
template offsets are measured from the PSFlet centroid: add the stored `centroids` offset to the dispersion-model
centroid to place a template on the detector. A stop tilt that displaces a PSFlet by 0.3 pixel in $x$ gives
`centroids = (0.3, 0)` pixels and a template centered on zero.

## What you can do now, and the next page

You can generate PSFlet templates at the wavelengths of an integral-field spectrograph, follow the light through
the lenslet, and read the capture efficiency of its stop. Building a detector scene from these PSFlets and
extracting spectra is the job of the pipeline that consumes the pack. The next page,
[Edit an element and recalibrate](edit_and_recalibrate), changes an element of a coronagraph path and refreshes
its measured products. The [architecture page](../explanation/architecture) places the lenslet chain in the rest
of the library.
