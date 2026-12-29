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
{func}`~physicaloptix.design.solve.solve` find out, for a mirror of seven segments, and then checks the answer in three
ways: on finer samples, in an image, and on a planet.

```{code-cell} ipython3
:tags: [remove-cell]
import matplotlib

matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
```

```{code-cell} ipython3
from dataclasses import replace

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
from physicaloptix.path import OpticalPath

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
   and bottom, are mirror images, as they are on this mirror. Related nodes share one value. Groups whose basis
   functions miss the mirror stay opaque. This leaves fewer than 625 values to fit,
2. the **mask**, a black disc with a radius of 3.2 $\lambda/D$,
3. the **stop**, a round opening. `circular_outline` takes a radius in meters, here 0.46 times the inscribed diameter.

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
3.8 to 8 $\lambda/D$ the *brightest* place may have 1e-9 of the peak that the star has behind the bare mirror, without any
of the three parts. `allowance` is how much of the limit an error of the numbers may use up, at most a tenth. A {class}`~physicaloptix.design.Problem` holds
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
    margin_basis="a guess, to be checked on finer samples",
)
```

`field_margin` keeps a reserve: the fit aims at 0.8 of the allowed field, that is at $0.8^2 = 0.64$ of the allowed light,
because other samples will give a slightly brighter hole. It accepts a brightest place up to 2 percent above that, the
default `witness_tolerance` of the policy, so the number printed after "aimed at" below is $1.02 \times 0.64 \approx 0.653$ of
the limit. `margin_basis` is a note to yourself about where that number comes from. It ends up in the record.

`solve` needs double precision (`jax_enable_x64`) or it raises `PrecisionError`. Put the free part first
to avoid `ValueError`. For this fit use a `DiscOcculter` and end the path with a hard stop. Resolve each
pupil and mask feature with at least one sample. An unsupported mask, missing stop or unresolved feature
raises `MeasurementError`.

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
care about. Ours is the brightest place in the hole, counted from the same peak as the limit. It needs at least two
distinct drawings. Changing `n_pupil` between plans suffices.

`image` gives light per square arcsecond for unit incident power. `contrast` divides it by the central
value for the bare mirror.

```{code-cell} ipython3
lod_arcsec = 550e-9 / diameter_m * 180 / np.pi * 3600
grid = PixelGrid.regular((101, 101), 0.2 * lod_arcsec, "arcsec")  # odd, so that a sample lies on the star
x, y = (np.asarray(axis) / lod_arcsec for axis in grid.coordinates())
in_hole = jnp.asarray((np.hypot(x, y) > 3.8) & (np.hypot(x, y) < 8.0))


def image(entrance, path, place=(0.0, 0.0)):
    """The image of a point at 550 nm."""
    optic = LiveOptics(entrance, path, Band(545.0, 555.0), diameter_m)
    return optic.columns(jnp.array(place), None, jnp.array([550.0]), grid).data[0]


def contrast(drawn):
    """The star behind all parts, over its peak behind the bare mirror."""
    drawn = drawn.over_band()  # the disc, for every wavelength of a band
    return image(drawn.entrance, drawn.path) / image(drawn.entrance, OpticalPath(()))[50, 50]


def brightest_place(drawn):
    """The largest contrast in the hole."""
    return jnp.max(contrast(drawn) * in_hole)


plans = [SamplingPlan(180, 6.0), SamplingPlan(359, 8.0), SamplingPlan(503, 8.0)]


def report(name, prescription):
    """The brightest place on each of the plans."""
    scores = score_at_samplings(prescription, plans, brightest_place)
    print(f"{name:24s}", *(f"{float(score):.1e}" for score in scores))


report("clear plate", start)
report("fitted on 180 samples", design)
```

The clear plate gives the same three times, so its light is real. The gray plate does not: its brightest starlight is about 4.3 times as high on fine samples
than on those of the fit. One sample in a gap was too few. Fit again with more:

```{code-cell} ipython3
finer = replace(policy, plan=SamplingPlan(359, mask_samples_per_lod=8.0))
better, record = solve(start, problem, finer)
print(record.outcome)
report("fitted on 359 samples", better)
```

Read the last row from left to right. On 180 samples the hole is above the limit, because so few samples draw the gaps badly. On the 359
of the fit it is below. The number that counts is the last one: the fit never saw 503 samples, and the hole is still below 1e-9
there. It is half as bright again as on 359 samples, so the reserve of `field_margin` was needed. If your last number is above
your limit, fit again with more samples, or keep a larger reserve with a smaller `field_margin`.

```{code-cell} ipython3
half = 50.5 * 0.2
fine = SamplingPlan(359, 8.0)
fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.4), layout="constrained")
for ax, one, title in ((axes[0], start, "clear plate"), (axes[1], better, "gray plate")):
    seen = np.maximum(np.asarray(contrast(one.draw(fine))), 1e-14)
    im = ax.imshow(seen, origin="lower", cmap=hwostyle.cmaps.intensity, norm=LogNorm(1e-12, 1e-3), extent=(-half, half, -half, half))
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
near = np.hypot(x - 6.0, y) < 0.7
for name, one in (("clear plate", start), ("gray plate", better)):
    drawn = one.draw(fine).over_band()
    planet = np.asarray(image(drawn.entrance, drawn.path, (6.0 * lod_arcsec, 0.0)))
    print(f"{name:12s} {planet[near].sum() * grid.pixel_area:.3f} of the planet's light")
```

That share is the price of the hole. To see the trade, ask for a deeper hole, a wider one or one that starts closer to
the star, and compare. This design is for one wavelength: its mask is a disc of fixed size in $\lambda/D$ at 550 nm.

## Where to go next

- [Draw a coronagraph of your own](https://coronagraphoto.readthedocs.io/en/latest/how-to/draw_your_own_coronagraph.html) in
  coronagraphoto puts such a design in a camera, in front of a star with a planet.
- [Live optics](../explanation/live_optics.md) has the errors of the samples behind a vortex.
- {func}`~physicaloptix.design.verify.verify` judges a design on a ladder of samples and gives a verdict for each limit.
