---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Turn a propagated PSF into a noisy frame

A propagated PSF is a noiseless intensity. A camera records electrons with shot noise, dark current and read
noise. This page hands a physicaloptix PSF to a detector of
[chargedup](https://chargedup.readthedocs.io/en/latest/), which owns the readout model, and draws frames at two
exposure times so the rings emerge from the noise as the signal grows.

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
from chargedup import DetectorHardware
from chargedup.integration import IntegratingDetector
from matplotlib.colors import LogNorm
from optixstuff import FramePlan, SimplePupil
from optixstuff.grids import PixelGrid

from eyepiece.style import neutral as ep_neutral

from physicaloptix import Field, Fraunhofer, OpticalPath, PlaneKind, Stage

hwostyle.use("light")

WL = 550.0  # nm
primary = SimplePupil(circumscribed_diameter_m=7.2, collecting_area_m2=33.6)  # the shared 7.2 m example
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

## Make a detector

The star sends 2000 photons per second into the peak pixel, a value chosen so the read-noise-limited and
shot-noise-limited regimes both show up below. The detector has a quantum efficiency, a dark current and a
read noise. Its `quantum_yield` says how many electrons a photon of a wavelength gives.
Each detector pixel takes one sample of the PSF, so the hardware gets the angle that a sample spans, about
0.0039 arcsec. For a finer input image, `detector.gather` integrates over the detector pixels.

```{code-cell} python
stellar_peak_phot_per_s = 2.0e3
hardware = DetectorHardware(
    pixel_scale_arcsec=PSCALE * np.degrees(WL * 1e-9 / primary.circumscribed_diameter_m) * 3600,
    shape=psf.shape,
    qe=0.9,
    read_noise_e_rms=5.0,
    dark_current_e_per_pixel_s=0.02,
)
detector = IntegratingDetector(hardware)
electrons_per_s = jnp.asarray(psf) * stellar_peak_phot_per_s * detector.quantum_yield(WL)
```

## Draw frames at two exposure times

`detector.draw` takes a random key, the mean photoelectrons in each pixel and a {class}`optixstuff.FramePlan`
(frame time and number of frames). It adds the dark current, and returns electrons with their Poisson noise and
Gaussian read noise on top.

```{code-cell} python
key = jax.random.PRNGKey(0)
reads = {}
for t_exp in (1.0, 30.0):
    key, draw_key = jax.random.split(key)
    plan = FramePlan(t_exp, 1)
    reads[t_exp] = np.asarray(detector.draw(draw_key, electrons_per_s * plan.live_time_s, plan))

fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.9), layout="constrained")
im0 = axes[0].imshow(
    psf,
    origin="lower",
    cmap=hwostyle.cmaps.intensity,
    norm=LogNorm(1e-6, 1),
    extent=[-half, half] * 2,
    interpolation="none",
)
axes[0].set_title("noiseless intensity", fontsize=9)
_ = fig.colorbar(im0, ax=axes[0], shrink=0.8, label="normalized")
for ax, t_exp in zip(axes[1:], (1.0, 30.0)):
    im = ax.imshow(
        np.clip(reads[t_exp], 1.0, None),  # a log scale cannot show negative reads
        origin="lower",
        cmap=hwostyle.cmaps.intensity,
        norm=LogNorm(1.0, 6e4),
        extent=[-half, half] * 2,
        interpolation="none",
    )
    ax.set_title(f"{t_exp:.0f} s read", fontsize=9)
    _ = fig.colorbar(im, ax=ax, shrink=0.8, label=r"electrons")
for ax in axes:
    ax.set_xlabel(r"x ($\lambda/D$)")
axes[0].set_ylabel(r"y ($\lambda/D$)")
plt.show()
```

At the short exposure the read-noise floor hides the rings. At the long exposure the signal has grown
faster than the fixed read noise and the rings appear. `detector.draw` is a pure JAX function of the electrons and the key,
so a loop over pointings can be `vmap`ped.

## Read the noise off the frames

Two numbers describe each pixel: the expected electrons $\mu = (\mathrm{QE}\,r + d)\,t$ for photon rate $r$,
dark rate $d$ and exposure $t$, and the noise $\sqrt{\mu + \sigma_\mathrm{read}^2}$ (shot noise plus read
noise in quadrature). The left panel cuts a row through the core of the 30 s frame and compares it with that
expectation; the right panel is a histogram of far-wing pixels where $\mu$ is small, so the spread is mostly the read
noise and about half the reads are negative (the log scale above had to clip them).

```{code-cell} python
e_map = np.asarray(electrons_per_s)  # expected electrons per second, (y, x)
row = NFOC // 2
xs = (np.arange(NFOC) - NFOC / 2 + 0.5) * PSCALE
dark = hardware.dark_current_e_per_pixel_s
read_noise = hardware.read_noise_e_rms
mu = e_map[row] * 30.0 + dark * 30.0
sigma = np.sqrt(mu + read_noise**2)
far = (np.abs(xs)[None, :] > 10) & (np.abs(xs)[:, None] > 10)
print(f"peak expected electrons at 30 s: {np.max(e_map) * 30.0:.0f} (QE x rate x time = {detector.quantum_yield(WL) * stellar_peak_phot_per_s * 30.0:.0f} before the dark term)")
for t_exp in (1.0, 30.0):
    patch = reads[t_exp][far]
    print(f"{t_exp:.0f} s far wings: std {patch.std():.2f} e (read noise {read_noise:.2f}), {100 * (patch < 0).mean():.0f} percent of reads negative")

fig, (a0, a1) = plt.subplots(1, 2, figsize=(6.8, 2.7), layout="constrained")
inner = np.abs(xs) < 4
a0.fill_between(xs[inner], (mu - sigma)[inner], (mu + sigma)[inner], color=hwostyle.roles.model, alpha=0.3, label=r"expected $\pm 1\sigma$")
a0.plot(xs[inner], reads[30.0][row][inner], ".", ms=4, color=hwostyle.roles.measured, label="30 s read")
a0.set_yscale("symlog", linthresh=10)
a0.set_xlabel(r"x ($\lambda/D$)")
a0.set_ylabel("electrons")
a0.legend(fontsize=7)
for t_exp, shade in ((1.0, 0.7), (30.0, 0.2)):
    a1.hist(reads[t_exp][far], bins=np.arange(-20, 20, 1.0), color=ep_neutral(shade), alpha=0.7, label=f"{t_exp:.0f} s")
a1.set_xlabel("electrons in far-wing pixels")
a1.set_ylabel("pixels")
a1.legend(fontsize=7)
plt.show()
```

## What you can do now, and the next page

You can hand any physicaloptix intensity to a detector once it is in photons per second, and check
the frame against the expected electrons and noise. The next page, [Draw a boiling dark hole](draw_a_boiling_dark_hole),
lets the speckles themselves vary. Combining
rates for the planet, the star's leakage and the backgrounds into an exposure time is the subject of the
[count rates and exposure time](https://coronagraphoto.readthedocs.io/en/latest/tutorials/count_rates_and_exposure_time.html)
page of coronagraphoto, which also makes images of a scene.
