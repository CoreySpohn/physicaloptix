---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# What a raster value means

An aperture, a stop or an apodizer is a function of position. An array holds one
number per pixel. This page asks what that number should be, and shows three things:

1. A pixel can hold the value of the function at its center, or the mean of the
   function over its area. For a hard edge the two differ on every pixel the edge
   crosses.
2. A raster of pixel means has a simple far field: the true far field multiplied by
   a known, smooth factor. For one optic that factor is harmless.
3. A coronagraph is a cancellation between bright terms. The cancellation survives
   the factor only if every optic in the chain is drawn the same way, and a hard
   stop that multiplies a pixel-averaged field is not, on the pixels its edge
   crosses.

The page closes with what each raster in the library holds and with guidance for a
model built from geometry.

```{code-cell} python
:tags: [remove-cell]

import matplotlib
import matplotlib.ticker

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
from scipy.special import j1

from physicaloptix import Field, Fraunhofer, OpticalPath, PlaneKind, Stage

hwostyle.use("light")
```

## Two ways to fill a pixel

Take a clear circular aperture of unit diameter on a grid of `n` pixels across
that diameter. Its transmission is 1 inside the circle and 0 outside. Away from
the edge every rule gives the same raster. On a pixel that the edge crosses there
are two natural choices:

- the **center sample**: 1 if the pixel center is inside the circle, 0 otherwise;
- the **pixel mean**: the fraction of the pixel's area that lies inside the
  circle, a number between 0 and 1.

The function below builds both. The pixel mean is estimated by counting a fine
lattice of points inside each edge pixel.

```{code-cell} python
def circle_rasters(n, sub=64):
    """Center-sampled and pixel-mean rasters of a unit-diameter circle."""
    grid = PixelGrid.pupil(n)
    x = np.asarray(grid.coordinates().x[0])
    xg, yg = np.meshgrid(x, x)
    radius = np.hypot(xg, yg)
    step = x[1] - x[0]
    center = (radius <= 0.5).astype(float)
    mean = center.copy()
    offsets = ((np.arange(sub) + 0.5) / sub - 0.5) * step
    ox, oy = np.meshgrid(offsets, offsets)
    for i, j in zip(*np.nonzero(np.abs(radius - 0.5) < step)):
        mean[i, j] = np.mean(np.hypot(xg[i, j] + ox, yg[i, j] + oy) <= 0.5)
    return grid, center, mean


grid16, center16, mean16 = circle_rasters(16)
```

The upper right corner of the 16-pixel aperture shows the difference. The center
samples make a staircase. The pixel means grade the edge, and their sum times the
pixel area is the area of the circle.

```{code-cell} python
fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.2), layout="constrained")
theta = np.linspace(0, np.pi / 2, 200)
for ax, raster, title in ((axes[0], center16, "center samples"), (axes[1], mean16, "pixel means")):
    ax.imshow(raster, cmap="gray", vmin=0, vmax=1, origin="lower", extent=(-0.5, 0.5, -0.5, 0.5))
    ax.plot(0.5 * np.cos(theta), 0.5 * np.sin(theta), color=hwostyle.roles.measured, lw=1.5)
    ax.set_xlim(0.0, 0.5)
    ax.set_ylim(0.0, 0.5)
    ax.set_title(title)
    ax.set_xlabel("x (pupil diameters)")
axes[0].set_ylabel("y (pupil diameters)")
plt.show()

area = np.pi / 4
for name, raster in (("center samples", center16), ("pixel means", mean16)):
    print(f"{name:15s}: raster area / circle area = {raster.sum() / 16**2 / area:.4f}")
```

## The far field of a raster of pixel means

The mean of a function $A$ over the pixel centered at $x_j$ is the value at $x_j$
of $A$ smoothed by a box one pixel wide. A raster of pixel means is therefore a
blurred copy of the optic, sampled at the pixel centers. Both steps have a known
effect on the Fourier transform that carries a pupil to the focal plane:

- **The blur multiplies the transform by a sinc.** With the pupil in diameters,
  `n` pixels across one diameter, and the focal coordinates $(u, v)$ in
  $\lambda/D$, the box has width $1/n$ and its transform is
  $\operatorname{sinc}(u/n)\,\operatorname{sinc}(v/n)$, where
  $\operatorname{sinc}(t) = \sin(\pi t)/(\pi t)$.
- **The sampling repeats the result** every $n$ $\lambda/D$ in $u$ and in $v$.
  The repeats (aliases) are the far wings of the pattern folded back. For a hard
  aperture they are small and fall faster with `n` than the sinc correction does.

So the propagated raster is, to within the aliases,

$$ \hat A_{\mathrm{raster}}(u, v) \approx \hat A(u, v)\,
\operatorname{sinc}(u/n)\,\operatorname{sinc}(v/n). $$

The clear circle has a closed-form far field, the Airy amplitude
$\tfrac{\pi}{4}\,2 J_1(\pi\rho)/(\pi\rho)$ with $\rho = \sqrt{u^2 + v^2}$, so the
statement can be checked. The cell below propagates both rasters and compares each
with the Airy amplitude and with the Airy amplitude times the sinc factor, over
the annulus from 4 to 15 $\lambda/D$.

```{code-cell} python
primary = SimplePupil(circumscribed_diameter_m=1.0, collecting_area_m2=np.pi / 4)
focal = PixelGrid.focal(128, 0.25, primary.frame(550.0))
u = np.asarray(focal.coordinates().x[0])
ug, vg = np.meshgrid(u, u)
rho = np.hypot(ug, vg)
airy = (np.pi / 4) * 2 * j1(np.pi * rho) / (np.pi * rho)
annulus = (rho > 4) & (rho < 15)


def far_field(grid, raster):
    """Real focal amplitude of a real, centered pupil raster."""
    path = OpticalPath(stages=(Stage("sci", Fraunhofer(grid_in=grid, grid_out=focal)),))
    field = Field(data=jnp.asarray(raster.astype(complex)), grid=grid, plane=PlaneKind.PUPIL)
    return np.asarray(path.propagate(field)[0].data).real


def rms(values):
    return float(np.sqrt(np.mean(values[annulus] ** 2)))


print(f"rms Airy amplitude in the annulus: {rms(airy):.2e}")
print(" n   rule            minus Airy   minus Airy times sinc")
fields = {}
for n in (64, 128, 256):
    grid, center, mean = circle_rasters(n)
    box = np.sinc(ug / n) * np.sinc(vg / n)
    for name, raster in (("center samples", center), ("pixel means", mean)):
        out = far_field(grid, raster)
        fields[n, name] = out
        print(f"{n:3d}  {name:15s} {rms(out - airy):.2e}     {rms(out - airy * box):.2e}")
```

Read the table one rule at a time:

- **Center samples** are the least accurate, and the sinc factor does not describe
  their error: the staircase edge is a different aperture.
- **Pixel means** are closer to the Airy amplitude, and closer still to the Airy
  amplitude times the sinc factor. The remainder is the aliasing, and it falls
  faster with `n` than the sinc correction does.

A cut just above the $u$ axis at 64 pixels shows the same thing (the focal grid has
no sample on the axis itself). The difference between
the propagated pixel-mean raster and the Airy amplitude follows the curve that
the sinc factor predicts.

```{code-cell} python
row = np.argmin(np.abs(u - u[u > 0][0]))
cut = (u > 0.5) & (u < 15.5)
n = 64
predicted = airy[row] * (np.sinc(ug[row] / n) * np.sinc(vg[row] / n) - 1.0)
fig, ax = plt.subplots(figsize=(6.0, 3.8), layout="constrained")
ax.plot(u[cut], (fields[n, "pixel means"][row] - airy[row])[cut], color=hwostyle.roles.measured,
        lw=2.5, label="pixel-mean raster minus Airy")
ax.plot(u[cut], predicted[cut], color="k", lw=1.0, label="Airy times (sinc factor minus 1)")
ax.plot(u[cut], (fields[n, "center samples"][row] - airy[row])[cut], color="0.6", lw=1.0,
        label="center-sample raster minus Airy")
ax.axhline(0.0, color="0.8", lw=0.5)
ax.set_xlabel(r"u ($\lambda/D$)")
ax.set_ylabel("focal amplitude difference")
fig.legend(frameon=False, loc="outside lower center", ncols=1)
plt.show()
```

## One factor is harmless

For a single optic the sinc factor changes little, and what it changes is known:

- it is smooth and close to 1: the intensity factor
  $\operatorname{sinc}^2(u/n)$ is $1 - (\pi u/n)^2/3$ to leading order, 1.1
  percent below 1 at 15 $\lambda/D$ for 256 pixels;
- it multiplies everything that passes through the same raster alike;
- a source that is off axis because of a tilt across the pupil carries its own
  copy of the factor, centered on itself, so its core is unaffected.

A direct image through one pixel-mean aperture is therefore accurate to the
aliasing level, and the remaining factor can be divided out if it matters.

**A straight edge along the pixels is different: do not divide the factor out there.**
Along its axes the wings of a square fall only as $1/u$, so the repeats are as large as
what the blur takes away, and larger. With edges that lie between two pixels the sum has
a closed form, and the intensity at $u$ is $1 + (\pi u/n)^2/3$ of the true one: too
bright, by 7 percent at 29 $\lambda/D$ for 200 pixels. With edges through the middle of
a pixel it is $1 - 2(\pi u/n)^2/3$ and too faint. Starlight far from a star behind a
square mirror or stop is of this kind. For 1 percent at $u$ take $n = 18\,u$ pixels in
the first case and $26\,u$ in the second.

## A cancellation is not

A coronagraph makes a dark hole by cancellation. Light diffracted by the focal
mask arrives at the Lyot plane with an amplitude, at dark-hole spatial
frequencies, that is hundreds of times larger than what the Lyot stop finally
lets through; the apodizer and the stop are shaped so that the contributions
cancel. A common factor on every term leaves the cancellation intact. A factor on
some terms and not on others leaves a residue of about one minus the factor,
times the bright term.

The step where the factors can come apart is the product of two rasters. The
pixel mean of a product is not the product of the pixel means. For a stop $S$ and
a field $E$ on one pixel,

$$ \overline{S E} = \bar S\,\bar E + \operatorname{cov}(S, E), $$

and the covariance is zero only where the stop is uniform over the pixel, which is
everywhere except on the pixels its edge crosses. There, to first order in the
pixel width $h$,

$$ \overline{S E} \approx \bar S\,\bigl(E(x_c) + (x_s - x_c)\,E'(x_c)\bigr), $$

where $x_c$ is the pixel center and $x_s$ the centroid of the open part of the
pixel. In words: the open fraction should multiply the field **at the centroid of
the open part**, not at the pixel center and not averaged over the whole pixel.
A field that is bright but constant across the pixel contributes nothing to the
difference; the slope of the field matters.

A one-dimensional example isolates the cut pixel. The field is a smooth cosine.
The stop is open to the left of an edge that crosses a pixel 37 percent of the way
across, at every resolution. The true pixel value is the integral of the field
over the open part, divided by the pixel width.

```{code-cell} python
def cut_pixel_errors(n, fraction=0.37):
    """Errors of three rules for the mean of (stop times field) on the cut pixel."""
    h = 1.0 / n
    left = np.floor(0.3 * n) * h
    edge = left + fraction * h
    x_center = left + h / 2
    x_open = (left + edge) / 2

    def field(x):
        return np.cos(7.0 * x + 0.4)

    def integral(a, b):
        return (np.sin(7.0 * b + 0.4) - np.sin(7.0 * a + 0.4)) / 7.0

    true = integral(left, edge) / h
    whole_pixel_mean = integral(left, left + h) / h
    return (
        abs(fraction * whole_pixel_mean - true),
        abs(fraction * field(x_center) - true),
        abs(fraction * field(x_open) - true),
    )


sizes = np.array([16, 32, 64, 128, 256, 512])
errors = np.array([cut_pixel_errors(n) for n in sizes])
print("  n   coverage x pixel mean   coverage x center   coverage x open centroid")
for n, row_errors in zip(sizes, errors):
    print(f"{n:4d}   {row_errors[0]:.2e}                {row_errors[1]:.2e}            {row_errors[2]:.2e}")
```

The first two rules are the ones a chain of multiplied rasters applies: the open
fraction times a field that was averaged over the pixel, or sampled at its center.
Both are wrong by an amount proportional to the pixel width, and by nearly the
same amount, so their curves lie on top of each other. Sampling the field at
the centroid of the open part is wrong only by an amount proportional to the
square of the width.

```{code-cell} python
fig, ax = plt.subplots(figsize=(5.2, 3.4), layout="constrained")
labels = ("coverage times pixel mean", "coverage times center value", "coverage times value at open centroid")
colors = ("0.7", "k", hwostyle.roles.measured)
widths = (5.0, 1.2, 1.8)
for column, (label, color, width) in enumerate(zip(labels, colors, widths)):
    ax.loglog(sizes, errors[:, column], "o-", color=color, lw=width, label=label)
ax.set_xticks(sizes, [str(size) for size in sizes])
ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax.set_xlabel("pixels per unit length")
ax.set_ylabel("error of the cut pixel's value")
ax.legend(frameon=False)
plt.show()
```

The number of cut pixels along an edge grows in proportion to `n` while each
pixel's weight in a transform falls as $1/n^2$, so a per-pixel error
proportional to $1/n$ gives a field error proportional to $1/n^2$, and an
intensity error, where it adds to nothing brighter, proportional to $1/n^4$.

This is not a small effect at coronagraph contrast. In a study of one apodized
Lyot design built from geometry (a smooth apodizer, a hard occulter and a hard
Lyot stop, all multiplied as coverage rasters), the light of the field error, averaged over
a dark hole designed for $10^{-10}$ and measured against a much finer raster, was
$1.6 \times 10^{-9}$ at 128 pixels across the pupil, $8 \times 10^{-11}$ at 256
and $6 \times 10^{-12}$ at 512, in units of the unocculted peak. Applying the stop
at the open centroids, with the apodizer drawn as pixel means, lowered these by
factors of 14, 47 and 320. The numbers are preliminary and come from one design
family; the scaling is the one derived above.

## What each raster in the library holds

| Raster | What a pixel holds |
|---|---|
| `Outline.shares`, `SegmentedPupil.amplitude` | The pixel mean itself: the exact area fraction of the pixel inside the outline, for straight edges and circular arcs that are moved, turned, stretched and sheared, with slopes in all of it and in the offset of the edges. `SegmentedPupil.outline` is the outline of the segments |
| `PlacedStop` | The pixel mean less 1/24 of its second difference along each axis. This undoes the factor $\operatorname{sinc}(u/n)\,\operatorname{sinc}(v/n)$ of the pixel mean to fourth order. A fit of a stop from 256 samples then finds its edge as well as from 512 samples without it |
| `Prescription.draw` | The same fractions on the host, and for a hard stop the centroid of the open part of each pixel |
| `SampledOptic` | The array it was given. A delivered apodizer or stop is whatever its designer optimized |
| Phase screens, mode bases, source tilts | The value of the function at the pixel center, on both sides of the rim. A Zernike mode is held beyond the last pixel that its disk can light. The modes of a segment also count with its share of what is open in the pixel, so their pupil has to be the pixel mean of the same outline |

Two things are worth knowing:

- **A raster that counts points is not a pixel mean.** A count of k by k points places a
  straight edge to within 1/k of a pixel, and the misplacement is the same all along a
  straight edge, so it does not average out along the edge the way it does around a
  curve. In the library only `proper.ellipse_mask` counts points, 11 by 11 as PROPER does.
  A pupil that was made elsewhere may have been drawn that way.
- **A delivered design is exempt from all of this.** Its optimizer cancelled the
  field of the raster it was given, edge pixels included. That raster is the right
  model of that design at that sampling, and no drawing rule should be applied on
  top of it.

## Guidance for a model built from geometry

- Draw every amplitude optic in the chain as pixel means: apertures, stops,
  occulters and analytic apodizers alike. A smooth transmission sampled at pixel
  centers differs from its pixel mean only at second order, except where it has
  kinks (the nodes of a piecewise-linear apodizer), where the difference is first
  order on the pixels the kinks cross.
- Expect a first-order error on the pixels where a hard edge cuts a field that
  another optic has already structured, the Lyot stop above all. The error falls
  as the fourth power of the sampling in intensity, so doubling the sampling buys
  a factor of 16.
- Do not smooth a hard edge over more than one pixel to make it converge. In the
  study above, an edge kernel two pixels wide raised the error three to six times.
- Check convergence by redrawing the same geometry at twice the sampling and
  comparing the complex field in the dark hole, not only its intensity. The
  field difference is the quantity that adds to a design's residual.
- A design solved on a raster inherits that raster's error: a solver drives its
  own model to the requested contrast, so the true contrast is the request plus
  the model error, added in amplitude at worst. Solve with a margin and verify
  on a finer raster.

The [validation page](validation) shows the related ladder for a vortex
coronagraph, where the field inside the Lyot stop is near zero and the
aperture's own edge is the one that matters.
