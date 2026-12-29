---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Split the beam into a science arm and a sensing arm

A coronagraph instrument sends most of its light to the science camera and taps a fraction for a
wavefront sensor. This page builds that split with a {class}`~physicaloptix.BeamSplitter` inside an
{class}`~physicaloptix.OpticalSystem`, and checks that the energy of the two arms adds up to what the
shared trunk delivered.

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
from optixstuff import SimplePupil
from optixstuff.grids import PixelGrid

from physicaloptix import (
    BeamSplitter,
    Branch,
    Field,
    Fraunhofer,
    OpticalPath,
    OpticalSystem,
    PlaneKind,
    SampledOptic,
    Stage,
)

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

## Choose the split

A lossless splitter puts the two ports in quadrature,

$$ t = \sqrt{1 - R}, \qquad r = \mathrm{i}\,\sqrt{R}, $$

so a fraction $R$ of the intensity goes to the reflect port and $1 - R$ to the transmit port.
`BeamSplitter.energy(R, ...)` builds a gray (achromatic) split of this kind, for $R$ in [0, 1], and
`BeamSplitter.dichroic(wavelengths_nm=..., transmittance=..., grid=..., plane=...)` builds a wavelength-dependent
one for a color split. A dichroic interpolates its transmittance to the wavelengths of the field, so it needs a
chromatic field. A splitter with amplitude maps of shape `(nlam, y, x)` requires the field to have
`nlam` channels. We reflect 10 percent.

```{code-cell} python
split = BeamSplitter.energy(0.1, grid=pupil, plane=PlaneKind.PUPIL)
print(split)
```

## Wire the trunk and the branches

The trunk holds everything before the split, here a circular stop. Each branch is an
{class}`~physicaloptix.OpticalPath` that starts at the splitter's output plane and is tied to a port by name. Both
arms below go straight to a focal plane; in an instrument the science arm would continue to a
coronagraph and the sensing arm to a wavefront sensor. The trunk must end, and each branch begin, in the
splitter's plane. Branch names must be unique and not `"trunk"`, and each port is `"transmit"` or `"reflect"`.
`OpticalSystem` raises ValueError otherwise.

```{code-cell} python
stop = SampledOptic(
    transmission=jnp.asarray((xg**2 + yg**2 <= 0.45**2).astype(float)),
    grid=pupil,
    plane=PlaneKind.PUPIL,
)
trunk = OpticalPath(stages=(Stage("stop", stop),))
arm = OpticalPath(stages=(Stage("img", Fraunhofer(grid_in=pupil, grid_out=focal)),))
system = OpticalSystem(
    trunk=trunk,
    split=split,
    branches=(Branch("science", "transmit", arm), Branch("wfs", "reflect", arm)),
)
outs, _ = system.propagate(flat)
```

`system.propagate` runs the trunk once, splits its field, and runs each branch on its port. It returns one
field per branch name.

## See what the trunk delivers

The trunk's output is the field both arms start from. It is the entrance aperture with a stop that clips
the outer 10 percent of the diameter; the splitter then scales it by $t$ for the transmit port and by $r$
for the reflect port, so each port carries the same pupil at a different amplitude.

```{code-cell} python
trunk_out = trunk.propagate(flat)[0]
fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.8), layout="constrained")
for ax, (name, field) in zip(axes, (("entrance aperture", flat), ("after the trunk stop", trunk_out))):
    im = ax.imshow(
        np.abs(np.asarray(field.data)) ** 2, origin="lower", cmap="gray", vmin=0, vmax=1, extent=[-0.5, 0.5] * 2
    )
    ax.set_title(name, fontsize=9)
    ax.set_xlabel("x (pupil diameters)")
axes[0].set_ylabel("y (pupil diameters)")
fig.colorbar(im, ax=axes, shrink=0.8, label="intensity")
plt.show()
print(f"pupil energy before the stop: {float(flat.energy()):.4f}, after: {float(trunk_out.energy()):.4f}")
```

## Check the energy ledger

The two arms carry the same image morphology, and their energies are in the ratio $(1 - R)/R$. Each arm's
energy is measured on its own grid, then compared with the trunk's.

```{code-cell} python
e_trunk = float(trunk_out.energy())
e_sci = float(outs["science"].energy())
e_wfs = float(outs["wfs"].energy())
print(f"science / trunk = {e_sci / e_trunk:.4f}, split {0.9:.4f}")
print(f"wfs / trunk     = {e_wfs / e_trunk:.4f}, split {0.1:.4f}")
print(f"science / wfs   = {e_sci / e_wfs:.2f}, expected {0.9 / 0.1:.2f}")
```

Each arm holds slightly less than its share of the trunk because the focal window has a half-width of
`NFOC * PSCALE / 2` = 128 × 0.25 / 2 = 16 $\lambda/D$
and clips the far diffraction wings; both arms lose the same fraction, which is why their ratio is exactly
9.

The arms are drawn below on one shared logarithmic scale, in units of the science arm's peak, so the 9:1
difference shows in the brightness itself: the whole reflect image sits a factor of nine lower.

```{code-cell} python
peak = float(np.abs(np.asarray(outs["science"].data)).max() ** 2)
fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0), layout="constrained")
for ax, name in zip(axes, ("science", "wfs")):
    img = np.abs(np.asarray(outs[name].data)) ** 2 / peak
    im = ax.imshow(
        img,
        origin="lower",
        cmap=hwostyle.cmaps.intensity,
        norm=LogNorm(1e-6, 1),
        extent=[-half, half] * 2,
        interpolation="none",
    )
    ax.set_title(f"{name} arm, peak {img.max():.2f}", fontsize=9)
    ax.set_xlabel(r"x ($\lambda/D$)")
axes[0].set_ylabel(r"y ($\lambda/D$)")
_ = fig.colorbar(im, ax=axes, shrink=0.8, label="intensity / science peak")
plt.show()
```

## What you can do now, and the next page

You can split a shared trunk into named branches, see the field each port starts from, and verify that the
split conserves energy. The structure of paths and systems is described in the
[architecture page](../explanation/architecture). The next page, [Turn a propagated PSF into a noisy
frame](read_out_a_detector), turns an arm's intensity into a detector frame.
