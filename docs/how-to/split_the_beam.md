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

## Choose the split

A lossless splitter puts the two ports in quadrature,

$$ t = \sqrt{1 - R}, \qquad r = \mathrm{i}\,\sqrt{R}, $$

so a fraction $R$ of the intensity goes to the reflect port and $1 - R$ to the transmit port.
`BeamSplitter.energy(R, ...)` builds a gray (achromatic) split of this kind, and
`BeamSplitter.dichroic(...)` builds a wavelength-dependent one for a color split. We reflect 10 percent.

```{code-cell} python
split = BeamSplitter.energy(0.1, grid=pupil, plane=PlaneKind.PUPIL)
print(split)
```

## Wire the trunk and the branches

The trunk holds everything before the split, here a circular stop. Each branch is an
{class}`~physicaloptix.OpticalPath` that starts at the splitter's output plane and is tied to a port by name. Both
arms below go straight to a focal plane; in an instrument the science arm would continue to a
coronagraph and the sensing arm to a wavefront sensor.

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

## Check the energy ledger

The two arms carry the same image morphology, and their energies are in the ratio $(1 - R)/R$.

```{code-cell} python
e_sci = float(jnp.sum(jnp.abs(outs["science"].data) ** 2))
e_wfs = float(jnp.sum(jnp.abs(outs["wfs"].data) ** 2))
print(f"science / wfs energy = {e_sci / e_wfs:.2f}, expected {0.9 / 0.1:.2f}")

fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.6))
for ax, name in zip(axes, ("science", "wfs")):
    img = np.abs(np.asarray(outs[name].data)) ** 2
    im = ax.imshow(
        img / img.max(),
        origin="lower",
        cmap=hwostyle.cmaps.intensity,
        norm=LogNorm(1e-6, 1),
        extent=[-half, half] * 2,
        interpolation="none",
    )
    ax.set(title=f"{name} arm", xlabel=r"$\lambda/D$")
fig.colorbar(im, ax=axes, shrink=0.8, label="normalized intensity")
```

The images are normalized to their own peaks so the shapes can be compared; the energies printed above carry
the 9:1 split.

## What you can do now

You can split a shared trunk into named branches and verify that the split conserves energy. The structure of
paths and systems is described in the [architecture page](../explanation/architecture). To turn an arm's
intensity into a noisy frame, continue with [Turn a propagated PSF into a noisy frame](read_out_a_detector).
