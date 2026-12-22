---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Edit an element of a coronagraph and recalibrate it

You have built a {class}`~physicaloptix.PathCoronagraph`, and now you want to change one element, for
example a Lyot stop, and see the effect. The coronagraph serves some products by following its path every
time and others from a snapshot taken when it was built, so an edit changes the first kind at once and leaves the second
describing the old path. This page makes the difference visible and shows how to refresh the snapshot.

```{code-cell} python
:tags: [remove-cell]

import matplotlib

matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
```

```{code-cell} python
import jax

jax.config.update("jax_enable_x64", True)

import equinox as eqx
import hwostyle
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from eyepiece.style import neutral as ep_neutral
from optixstuff import SimplePupil
from optixstuff.grids import PixelGrid

from physicaloptix import (
    Field,
    MultiScaleVortex,
    OpticalPath,
    PathCoronagraph,
    PlaneKind,
    Stage,
)
from physicaloptix.elements import SampledOptic

hwostyle.use("light")
```

## Start from a coronagraph

The path is a charge-6 vortex and a circular Lyot stop on a small grid, wrapped at 550 nm. The
small grid keeps the page fast; it is the same construction as in
[Building a coronagraph](../tutorials/building_a_coronagraph).

```{code-cell} python
D, WL, N = 7.2, 550.0, 64  # the shared 7.2 m diameter, as a clear circle here
primary = SimplePupil(circumscribed_diameter_m=D, collecting_area_m2=np.pi * D**2 / 4)
pupil = PixelGrid.pupil(N)
x = np.asarray(pupil.coordinates().x[0])
xg, yg = np.meshgrid(x, x)
flat = Field(
    data=jnp.asarray((np.hypot(xg, yg) <= 0.5).astype(complex)),
    grid=pupil,
    plane=PlaneKind.PUPIL,
)
lyot = SampledOptic(
    transmission=jnp.asarray((np.hypot(xg, yg) <= 0.4).astype(float)),
    grid=pupil,
    plane=PlaneKind.PUPIL,
)
core = OpticalPath(
    stages=(
        Stage("vortex", MultiScaleVortex.build(charge=6, npup=N, q=64, scaling_factor=4, window_size=16)),
        Stage("lyot", lyot),
    )
)
coro = PathCoronagraph.from_path(
    core, flat, pupil=primary, reference_wavelength_nm=WL,
    max_separation_lod=8.0, wavelength_nm=WL,
)
target = PixelGrid.focal(64, 0.25, primary.frame(WL))
```

## Edit one leaf

Equinox modules are immutable, so `eqx.tree_at` builds a copy with one leaf replaced. Here the copy transmits
half the amplitude through the Lyot stop, which is a quarter of the intensity.

```{code-cell} python
edited = eqx.tree_at(
    lambda c: c.core_path.stages[-1].op.transmission, coro, replace_fn=lambda t: t / 2
)
before = np.asarray(coro.core_path.stages[-1].op.transmission)
after = np.asarray(edited.core_path.stages[-1].op.transmission)
print(f"Lyot transmission: original {before.max():.2f}, edited {after.max():.2f}")

fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.6), layout="constrained")
for ax, name, t in zip(axes, ("original Lyot stop", "edited Lyot stop"), (before, after)):
    im = ax.imshow(t, origin="lower", cmap="gray", vmin=0, vmax=1, extent=[-0.5, 0.5] * 2)
    ax.set_title(name, fontsize=9)
    ax.set_xlabel("x (pupil diameters)")
axes[0].set_ylabel("y (pupil diameters)")
_ = fig.colorbar(im, ax=axes, shrink=0.8, label="amplitude transmission")
plt.show()
```

## Compare a live product and a measured one

The star image (`stellar_map`), a single off-axis source (`off_axis_psf`), a set of sources (`source_psfs`) and the sky map (`uniform_sky_map`)
follow the path every time they are called. The aperture records (`curves`, `performance_record`) and the
radial sky products (`uniform_sky_response`, `uniform_sky_profile`) are measured once.

```{code-cell} python
star_before = float(jnp.sum(coro.stellar_map(WL, 0.0, grid=target).data))
star_after = float(jnp.sum(edited.stellar_map(WL, 0.0, grid=target).data))
print(f"live star flux, edited / original = {star_after / star_before:.3f}")
print(f"measured sky response at 6 lambda/D, original = {float(coro.uniform_sky_response(6.0)):.4f}")
print(f"measured sky response at 6 lambda/D, edited   = {float(edited.uniform_sky_response(6.0)):.4f}")
```

The live star changed by the factor the edit implies, and the measured sky response did not move: it still
describes the original path.

## Ask what is stale

The snapshot records which parts of the model it was measured through, and the build facts of that measurement.
`stale_calibration()` compares them with the model as it is now and names the ones that differ.
A reader that is live passes the freshness check, and a reader that is measured raises an error that names the remedy.

```{code-cell} python
print("stale:", edited.stale_calibration())
edited.require_fresh_calibration(reader="stellar_map")  # live reader: passes
try:
    edited.require_fresh_calibration(reader="curves")
except Exception as err:
    print(type(err).__name__ + ":", err)
```

A fit that frees the Lyot stop and evaluates only the live readers is valid as it stands. The same fit through a
cached reader is refused where the product is frozen.

## Measure the edited path

`recalibrated()` measures the edited path again with the same random seed and returns a new coronagraph.

```{code-cell} python
fresh = edited.recalibrated()
print("stale after recalibration:", fresh.stale_calibration())

seps = np.linspace(0.5, 7.5, 40)
fig, ax = plt.subplots(figsize=(4.6, 3.0), layout="constrained")
for model, label, style, shade in ((coro, "original", "-", 0.2), (fresh, "edited and recalibrated", "--", 0.6)):
    tau = [float(model.curves().evaluate("throughput", s)) for s in seps]
    ax.plot(seps, tau, ls=style, color=ep_neutral(shade), label=label)
ax.set_xlabel(r"separation ($\lambda/D$)")
ax.set_ylabel("core throughput")
ax.legend(fontsize=8)
plt.show()

ratio = float(fresh.curves().evaluate("throughput", 5.0) / coro.curves().evaluate("throughput", 5.0))
print(f"throughput at 5 lambda/D, edited / original = {ratio:.3f}")

sky_ratio = float(fresh.uniform_sky_response(6.0) / coro.uniform_sky_response(6.0))
stale_ratio = float(edited.uniform_sky_response(6.0) / coro.uniform_sky_response(6.0))
labels = ["live star flux", "measured sky response\n(before recalibrating)", "measured sky response\n(after recalibrating)"]
vals = [star_after / star_before, stale_ratio, sky_ratio]
fig, ax = plt.subplots(figsize=(4.6, 2.6), layout="constrained")
ax.barh(labels, vals, color=[ep_neutral(0.3), ep_neutral(0.7), ep_neutral(0.3)])
ax.axvline(0.25, color="k", lw=1, ls=":")
ax.set_xlabel("edited / original")
plt.show()
```

The dotted line is the quarter of the intensity that the edit implies. The live product sits on it at once; the measured
one sits at 1 until `recalibrated()` moves it there.

The throughput curve of the recalibrated coronagraph is the original one scaled by the same factor as the star, because
the stop transmits a quarter of the intensity, and the printed ratio says so.

## What you can do now, and the next page

You can edit any leaf of a coronagraph, tell which products follow the edit and which keep the old
measurement, and refresh the measurement when you need it. The other conventions that govern a coronagraph's
products, including their normalizations, are in the [conventions reference](../reference/conventions). The next page, [Draw a field along its path](draw_a_field_along_its_path), shows the field at each stage of a train like this one.
