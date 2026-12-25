---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
  execution_timeout: 600
---

# Find a gray mask for your own mirror

A vortex or a black spot takes away the starlight of a round mirror. A mirror of hexagons has a ragged rim
and gaps, and their light goes past the mask. A plate in front of the mask that is clear in some places and gray in
others, an {term}`apodizer`, can shape the light so that it does not. Which places have to be gray? This page lets
{func}`physicaloptix.design.solve` find out, for a mirror of seven segments, and then checks the answer in three
ways: on finer samples, in an image, and on a planet.

```{code-cell} ipython3
:tags: [remove-cell]
import matplotlib

matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
```

```{code-cell} ipython3
import hwostyle
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from optixstuff import Band, SegmentedPupil
from optixstuff.grids import PixelGrid

from physicaloptix.design import (
    AnnulusRegion,
    DiscOcculter,
    FitPolicy,
    LatticeApodizer,
    LeakageCap,
    Prescription,
    Problem,
    SamplingPlan,
    circular_outline,
    score_at_samplings,
    solve,
)
from physicaloptix.live import LiveOptics

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")
```

## The parts

The mirror has one segment in the middle and six around it, each 2.5 m from corner to corner. The gaps of 40 mm are
wider than on a real telescope. That keeps the number of samples low, as we will see.

```{code-cell} ipython3
mirror = SegmentedPupil(n_rings=1, segment_point_to_point_m=2.5, segment_gap_m=0.04)
diameter_m = mirror.circumscribed_diameter_m
print(f"circle around the mirror {diameter_m:.2f} m, circle inside it {mirror.inscribed_diameter_m:.2f} m")
```

A {class}`~physicaloptix.design.Prescription` lists what the light meets behind the edge of the mirror, in order. Here
that is

1. the **apodizer**. {class}`~physicaloptix.design.LatticeApodizer` is a square net of points, 25 along each side, with a
   transmission between 0 and 1 at each and straight lines between them. `"d2"` says that left and right, and top
   and bottom, are mirror images, as they are on this mirror. We start with a clear plate,
2. the **mask**, a black disc with a radius of 3.2 $\lambda/D$,
3. the **stop**, a round opening somewhat smaller than the circle inside the mirror.

```{code-cell} ipython3
n_samples = 180
clear = LatticeApodizer.from_aperture(mirror.outline, diameter_m, 25, "d2", n_samples)
parts = (
    ("apodizer", clear),
    ("mask", DiscOcculter(radius_lod=3.2)),
    ("stop", circular_outline(0.46 * mirror.inscribed_diameter_m)),
)
start = Prescription(mirror.outline, parts, wavelength_nm=550.0, diameter_m=diameter_m)
print(f"{clear.coeffs.size} gray values to find")
```

## What we ask for

A {class}`~physicaloptix.design.LeakageCap` is an upper limit on the starlight in a region of the sky. Ours says that from
3.8 to 8 $\lambda/D$ the *brightest* place may have 1e-9 of the peak of the star. `allowance` is how much
of the limit an error of the numbers may use up, at most a tenth. A {class}`~physicaloptix.design.Problem` holds
the limits and the name of the part that may change.

```{code-cell} ipython3
hole = LeakageCap("hole", "max", AnnulusRegion(3.8, 8.0), limit=1e-9, allowance=1e-10)
problem = Problem((hole,), free_stage="apodizer")
```

There are many plates that keep the limit, a black one for example. `solve` takes the one that lets the most light through.

A {class}`~physicaloptix.design.FitPolicy` says how it calculates. The samples have to be finer than the smallest part, or the
gaps could not be seen. `start.feature_scale_diam()` is the width of that part in diameters of the mirror, so one sample
in it takes at least one over that many samples:

```{code-cell} ipython3
print(f"at least {1 / start.feature_scale_diam():.0f} samples across the mirror")
policy = FitPolicy(
    plan=SamplingPlan(n_samples, mask_samples_per_lod=6.0),
    field_margin=0.8,
    margin_basis="a guess, checked on finer samples below",
)
```

`field_margin` keeps a reserve: the fit aims at 0.8 of the allowed field, that is at $0.8^2 = 0.64$ of the allowed light,
because other samples will give a slightly brighter hole. `margin_basis` is a note to yourself about where that number
comes from. It ends up in the record.

## The fit

```{code-cell} ipython3
design, record = solve(start, problem, policy)
brightest = dict(record.fit_model_interval)["hole"]
print(f"{record.outcome} after {record.rounds} rounds")
print(f"brightest starlight in the hole: {brightest.upper:.2e}, aimed at {dict(record.fit_bound)['hole']:.2e}")
print(f"light that passes, over that of a clear plate: {record.objective_value:.2f} in amplitude")
```

`met_on_fit_model` means that the plate keeps the limit *on these samples*. With `fit_not_reproduced` the brightest place is
above the number that the fit aimed at. It may still be below your limit, so compare the two numbers.

```{code-cell} ipython3
def optic_of(prescription, n_samples, mask_samples):
    """The design on some samples, as something that draws images."""
    drawn = prescription.draw(SamplingPlan(n_samples, mask_samples)).over_band()
    return LiveOptics(drawn.entrance, drawn.path, Band(545.0, 555.0), diameter_m)


plate = design.draw(SamplingPlan(256)).path.stages[0].op
side = diameter_m / 2
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), layout="constrained")
edge = np.asarray(design.draw(SamplingPlan(256)).entrance.data).real
for ax, values, title in ((axes[0], edge, "mirror"), (axes[1], edge * np.asarray(plate.transmission).real, "mirror and plate")):
    im = ax.imshow(values, cmap="gray", origin="lower", extent=(-side, side, -side, side), vmin=0, vmax=1)
    ax.set_title(title)
    ax.set_xlabel("x [m]")
fig.colorbar(im, ax=axes, label="transmission of the amplitude")
plt.show()
```

## Is it real?

A fit can use the samples instead of the light: a pattern that is dark for 180 samples and for no others. So draw the finished
plate on other samples and look again. {func}`~physicaloptix.design.score_at_samplings` does that with any number that you
care about. Take it for the design before and after the fit, and use sample counts without a common factor:

```{code-cell} ipython3
lod_arcsec = optic_of(design, n_samples, 6.0).lod_arcsec(550.0)
grid = PixelGrid.regular((101, 101), 0.2 * lod_arcsec, "arcsec")  # odd, so that a sample lies on the star
x, y = (np.asarray(axis) / lod_arcsec for axis in grid.coordinates())
in_hole = jnp.asarray((np.hypot(x, y) > 3.8) & (np.hypot(x, y) < 8.0))


def images(optic):
    """The star through all parts, over its peak without the mask."""
    star = optic.columns(jnp.zeros(2), None, jnp.array([550.0]), grid).data[0]
    peak = optic.without_mask().columns(jnp.zeros(2), None, jnp.array([550.0]), grid).data[0, 50, 50]
    return star / peak


def brightest_place(drawn):
    """The largest contrast in the hole for one drawing."""
    over_band = drawn.over_band()
    return jnp.max(images(LiveOptics(over_band.entrance, over_band.path, Band(545.0, 555.0), diameter_m)) * in_hole)


plans = [SamplingPlan(180, 6.0), SamplingPlan(257, 8.0), SamplingPlan(359, 11.0)]
for name, one in (("clear plate", start), ("gray plate", design)):
    print(f"{name:12s}", *(f"{float(value):.2e}" for value in score_at_samplings(one, plans, brightest_place)))
```

The gray plate keeps its hole on the finer samples, and the clear one never had it. If your numbers grow from left to
right, fit again with more samples or a smaller `field_margin`.

```{code-cell} ipython3
half = 50.5 * 0.2
fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.4), layout="constrained")
for ax, one, title in ((axes[0], start, "clear plate"), (axes[1], design, "gray plate")):
    seen = np.asarray(images(optic_of(one, 257, 8.0)))
    im = ax.imshow(np.maximum(seen, 1e-14), origin="lower", cmap=hwostyle.cmaps.intensity, norm=LogNorm(1e-12, 1e-3), extent=(-half, half, -half, half))
    for radius in (3.8, 8.0):
        ax.add_patch(plt.Circle((0, 0), radius, fill=False, color="w", ls=":", lw=1))
    ax.set_title(title)
    ax.set_xlabel(r"x [$\lambda/D$]")
fig.colorbar(im, ax=axes, label="contrast")
plt.show()
```

## What is left of a planet

The plate, the mask and the stop take light from the planet too. Add up what arrives within 0.7 $\lambda/D$ of a planet at
6 $\lambda/D$, for a planet that sends one photon to the mirror:

```{code-cell} ipython3
place = jnp.array([6.0 * lod_arcsec, 0.0])
near = np.hypot(x - 6.0, y) < 0.7
for name, one in (("clear plate", start), ("gray plate", design)):
    planet = np.asarray(optic_of(one, 257, 8.0).columns(place, None, jnp.array([550.0]), grid).data[0])
    print(f"{name:12s} {planet[near].sum() * grid.pixel_area:.3f} of the planet's light")
```

That share is the price of the hole. To see the trade, ask for a deeper hole, a wider one or one that starts closer to
the star, and compare. This design is for one wavelength: its mask is a disc of fixed size in $\lambda/D$ at 550 nm.

## Where to go next

- [Draw a coronagraph of your own](https://coronagraphoto.readthedocs.io/en/latest/how-to/draw_your_own_coronagraph.html) in
  coronagraphoto puts such a design in a camera, in front of a star with a planet.
- [Live optics](../explanation/live_optics.md) has the errors of the samples behind a vortex.
- {func}`physicaloptix.design.verify` judges a design on a ladder of samples and gives a verdict for each limit.
