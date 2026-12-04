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

# An Earth twin through a coronagraph

An Earth twin sits about $10^{-10}$ as bright as its star and only a few diffraction widths away from it.
Can a coronagraph built from the pieces of the earlier tutorials let that planet through, and how well?
This page answers for the planet the sibling libraries share, an Earth-like world at 1 AU around a Sun-like
star 10 pc away, and ends with the two curves an exposure-time calculation reads from a coronagraph.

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
from hwoutils import constants as const
from matplotlib.colors import LogNorm
from optixstuff import SimplePupil
from optixstuff.grids import PixelGrid

import physicaloptix as po
import physicaloptix.viz
from physicaloptix import (
    Field,
    Fraunhofer,
    MultiScaleVortex,
    OpticalPath,
    PathCoronagraph,
    PlaneKind,
    Stage,
)
from physicaloptix.apertures import eac1_pupil, rasterize_pupil
from physicaloptix.elements import SampledOptic

hwostyle.use("light")
plt.rcParams["figure.constrained_layout.use"] = True
```

## Where the planet is, in units of the diffraction width

A coronagraph works in angles measured in $\lambda/D$, so the first job is to say where the planet is
in those units. The planet is 1 AU from a star 10 pc away, so a circular orbit seen face-on has angular
radius $a/d$. The inclination of 60 degrees foreshortens one axis of the orbit by $\cos i$, so over
one orbit the projected separation runs from $a\cos i$ to $a$. (The eccentricity of 0.0167 changes
the orbit radius by under 2 percent; the orbit conventions are those of
[orbix](https://orbix.readthedocs.io/en/latest/).)

The telescope is the one the siblings share. Its circumscribed diameter is the one the packaged EAC1
geometry carries, and for this page we give it a clear circular aperture of that diameter; the
segmented aperture comes at the end. The band is centered on 550 nm, and we work at that single
wavelength.

```{code-cell} python
eac1 = eac1_pupil()
D = float(eac1.diameter("circumscribed"))  # meters
WL = 550.0  # nm
primary = SimplePupil(circumscribed_diameter_m=D, collecting_area_m2=np.pi * D**2 / 4)

a_over_d_arcsec = (const.AU2m / (10.0 * const.pc2m)) * const.rad2arcsec
lod_arcsec = (WL * const.nm2m / D) * const.rad2arcsec
inclination = np.deg2rad(60.0)
sep_far = a_over_d_arcsec / lod_arcsec
sep_near = sep_far * np.cos(inclination)

print(f"telescope diameter    = {D:.3f} m")
print(f"lambda/D at {WL:.0f} nm    = {1e3 * lod_arcsec:.2f} mas")
print(f"orbit angular radius  = {1e3 * a_over_d_arcsec:.0f} mas")
print(f"projected separation  = {sep_near:.2f} to {sep_far:.2f} lambda/D")
```

Over a year the planet traces an ellipse around the star, and in the units the focal grid uses
the ellipse is a few diffraction widths across. The star sits at the center.

```{code-cell} python
theta = np.linspace(0.0, 2 * np.pi, 400)
orbit_x = sep_far * np.cos(theta)
orbit_y = sep_far * np.sin(theta) * np.cos(inclination)
sep_orbit = np.hypot(orbit_x, orbit_y)

fig, ax = plt.subplots(figsize=(4.6, 4.0))
ax.plot(orbit_x, orbit_y, color=hwostyle.roles.planet, label="planet orbit")
ax.plot(0, 0, "*", ms=14, color=hwostyle.roles.star, label="star")
ax.set(
    xlabel=r"projected separation [$\lambda/D$]",
    ylabel=r"projected separation [$\lambda/D$]",
    aspect="equal",
    title=f"the planet is {sep_orbit.min():.1f} to {sep_orbit.max():.1f} $\\lambda/D$ out",
)
ax.legend(loc="upper right", fontsize=8)
```

## The bare telescope buries the planet

A clear circular aperture of diameter $D$ gives the Airy pattern, whose intensity far from the center
falls as $4/(\pi^4 r^3)$ with $r$ in units of $\lambda/D$. At the far end of the planet's orbit that is
a halo of order $10^{-4}$ of the star's peak, and the planet is a factor $10^{-10}$ below the peak. The
cell checks the estimate against the propagated pattern. The ring mean sits between a bright ring and a null, so
the two agree to a factor of two, not exactly.

```{code-cell} python
N = 128
pupil = PixelGrid.pupil(N)
x = np.asarray(pupil.coordinates().x[0])
xg, yg = np.meshgrid(x, x)


def disk(radius, grid, supersample=8):
    """A circular transmission of the given radius, antialiased at the edge."""
    xs = np.asarray(grid.coordinates().x[0])
    gx, gy = np.meshgrid(xs, xs)
    offsets = ((np.arange(supersample) + 0.5) / supersample - 0.5) * grid.step
    covered = np.zeros_like(gx)
    for oy in offsets:
        for ox in offsets:
            covered += (gx + ox) ** 2 + (gy + oy) ** 2 <= radius**2
    return covered / supersample**2


clear = disk(0.5, pupil)
flat = Field(data=jnp.asarray(clear.astype(complex)), grid=pupil, plane=PlaneKind.PUPIL)

NFOC, PSCALE = 160, 0.2
focal = PixelGrid.focal(NFOC, PSCALE, primary.frame(WL))
tele = OpticalPath(stages=(Stage("sci", Fraunhofer(grid_in=pupil, grid_out=focal)),))
airy = np.abs(np.asarray(tele.propagate(flat)[0].data)) ** 2
star_peak = airy.max()

r_lod = np.hypot(*np.meshgrid(*(2 * [np.asarray(focal.coordinates().x[0])])))
ring = (r_lod > sep_far - 0.25) & (r_lod < sep_far + 0.25)
halo_estimate = 4.0 / (np.pi**4 * sep_far**3)
print(f"Airy halo at {sep_far:.1f} lambda/D, estimate  = {halo_estimate:.1e} of the peak")
print(f"Airy halo at {sep_far:.1f} lambda/D, propagated = {airy[ring].mean() / star_peak:.1e} of the peak")
print(f"planet / halo = {1e-10 / (airy[ring].mean() / star_peak):.0e}")
```

```{code-cell} python
half = NFOC * PSCALE / 2
fig, ax = plt.subplots(figsize=(5.0, 4.2))
im = ax.imshow(
    airy / star_peak,
    origin="lower",
    cmap=hwostyle.cmaps.intensity,
    norm=LogNorm(1e-9, 1),
    extent=[-half, half] * 2,
    interpolation="none",
)
ax.plot(orbit_x, orbit_y, color="white", lw=1.0, ls="--")
ax.set(xlabel=r"$\lambda/D$", ylabel=r"$\lambda/D$", title="bare telescope, planet orbit dashed")
fig.colorbar(im, ax=ax, label="contrast to the star's peak")
```

Every point of the dashed orbit lies on a ring of the star's diffraction pattern at a million times the
planet's brightness. Removing that pattern is the coronagraph's job.

## A vortex coronagraph, stage by stage

The path is the one from [Building a coronagraph](building_a_coronagraph): a charge-6 vortex at the focal plane
(the charge of the EAC1 design), a Lyot stop that is a circle 80 percent of the aperture's radius, and a final
propagation to the science focal plane. The cell builds it and prints the path.

```{code-cell} python
lyot = disk(0.4, pupil)
core_path = OpticalPath(
    stages=(
        Stage(
            "vortex",
            MultiScaleVortex.build(
                charge=6, npup=N, q=64, scaling_factor=4, window_size=16
            ),
        ),
        Stage(
            "lyot",
            SampledOptic(
                transmission=jnp.asarray(lyot), grid=pupil, plane=PlaneKind.PUPIL
            ),
        ),
    )
)
sci_path = OpticalPath(
    stages=(*core_path.stages, Stage("sci", Fraunhofer(grid_in=pupil, grid_out=focal)))
)
for stage in sci_path.stages:
    print(f"{stage.name:>6}: {type(stage.op).__name__}")
```

Propagating the clear aperture through it, and dividing by the bare telescope's peak, gives the star
as the science camera sees it. The planet's orbit is drawn on top.

```{code-cell} python
star = np.abs(np.asarray(sci_path.propagate(flat)[0].data)) ** 2 / star_peak
ring_mean = star[ring].mean()

fig, ax = plt.subplots(figsize=(5.0, 4.2))
im = ax.imshow(
    star,
    origin="lower",
    cmap=hwostyle.cmaps.intensity,
    norm=LogNorm(1e-12, 1e-6),
    extent=[-half, half] * 2,
    interpolation="none",
)
ax.plot(orbit_x, orbit_y, color="white", lw=1.0, ls="--")
ax.set(xlabel=r"$\lambda/D$", ylabel=r"$\lambda/D$", title="vortex coronagraph, star on axis")
fig.colorbar(im, ax=ax, label="contrast to the bare peak")
halo_far = airy[ring].mean() / star_peak
print(f"mean residual on the planet's far ring = {ring_mean:.1e} of the bare peak")
print(f"the bare telescope had {halo_far:.1e} there, so the halo is down by {halo_far / ring_mean:.0e}")
```

The residual along the orbit is down by the factor printed above, to the level of the planet's own $10^{-10}$. That
is the ideal case: a perfect clear circle has no segments, no wavefront error and no stellar size, and this
128-pixel grid limits how deep the null can go, as the [validation page](../explanation/validation) explains.

## The planet loses light as well

The star is suppressed because the mask changes the wavefront near the axis, and a planet close to the
axis is changed by the mask too. The fraction of a point source's light that survives the coronagraph is
its throughput $\tau(s)$ at separation $s$. {class}`~physicaloptix.PathCoronagraph` measures it by
propagating off-axis sources through the path, and reduces the star's residual to a leakage density,
from which it reports a raw contrast,

$$ c_\mathrm{raw}(s) = \frac{\ell(s)\,A}{\tau(s)}, $$

the residual starlight per unit area, times the aperture area $A$ the planet is measured in, divided by
the throughput. A planet whose contrast to its star is higher than $c_\mathrm{raw}$ at its separation stands out
above the residual in that aperture.

```{code-cell} python
coro = PathCoronagraph.from_path(
    core_path,
    flat,
    pupil=primary,
    reference_wavelength_nm=WL,
    max_separation_lod=10.0,
    wavelength_nm=WL,
)
curves = coro.curves()
print(f"inner working angle = {curves.iwa_lod:.2f} lambda/D")
for s in (sep_near, sep_far):
    print(
        f"s = {s:.2f} lambda/D: throughput = {float(curves.evaluate('throughput', s)):.3f}, "
        f"raw contrast = {float(curves.evaluate('raw_contrast', s)):.1e}"
    )
```

The inner working angle is the first separation where the throughput reaches half its maximum, and the code applies
no cut: a planet inside it is dimmed, not forbidden. The curves show how the dimming and the residual change with
separation.

```{code-cell} python
seps = np.linspace(0.3, 9.5, 120)
tau = np.array([float(curves.evaluate("throughput", s)) for s in seps])
raw = np.array([float(curves.evaluate("raw_contrast", s)) for s in seps])

fig, (ax_t, ax_c) = plt.subplots(1, 2, figsize=(8.4, 3.4))
for ax in (ax_t, ax_c):
    ax.axvspan(sep_near, sep_far, color=hwostyle.roles.planet, alpha=0.15)
    ax.axvline(curves.iwa_lod, color="0.4", ls=":", lw=1)
    ax.set_xlabel(r"separation [$\lambda/D$]")
ax_t.plot(seps, tau, color="0.2")
ax_t.set(ylabel=r"throughput $\tau$", title="what survives of the planet")
ax_t.text(curves.iwa_lod + 0.1, 0.02, "IWA", fontsize=8, color="0.4")
ax_c.semilogy(seps, raw, color="0.2")
ax_c.set_ylim(1e-11, 1e-6)
ax_c.axhline(1e-10, color=hwostyle.roles.planet, lw=1.2)
ax_c.set(ylabel=r"raw contrast $c_\mathrm{raw}$", title="what is left of the star")
ax_c.text(7.0, 1.4e-10, "Earth twin", fontsize=8, color=hwostyle.roles.planet)
```

The shaded band is where the planet moves during its orbit. Where $c_\mathrm{raw}$ is below the horizontal
line the planet is the brighter of the two in its aperture, and the throughput tells how much of its light is kept.
The cell counts the share of the orbit where the planet wins.
```{code-cell} python
raw_orbit = np.asarray(curves.evaluate("raw_contrast", sep_orbit))
print(f"share of the orbit with raw contrast below 1e-10: {np.mean(raw_orbit < 1e-10):.2f}")
```

These two curves are the coronagraph's whole contribution to an exposure time:
`optixstuff.exposure_time` and the libraries built on it read throughput and raw contrast at the planet's separation and
turn them into photon rates. The exposure-time arithmetic is explained in
[optixstuff](https://optixstuff.readthedocs.io/en/latest/).

## What a segmented aperture adds

The aperture above is a clean circle. The real telescope has hexagonal segments with gaps, and the
packaged EAC1 geometry is that aperture. Rasterizing it on the same kind of grid and sending it
through a vortex of the same charge, with a Lyot stop sized to the inscribed circle, shows what the
segments do. The apodizer that the full coronagraph design adds is not modeled here, so this is a
statement about the aperture, not about the performance of the design.

```{code-cell} python
NS = 192
pupil_s = PixelGrid.pupil(NS)
xs = np.asarray(pupil_s.coordinates().x[0])
xsg, ysg = np.meshgrid(xs, xs)
segmented = Field(
    data=jnp.asarray(np.asarray(rasterize_pupil(eac1, NS)).astype(complex)),
    grid=pupil_s,
    plane=PlaneKind.PUPIL,
)
r_in = 0.5 * float(eac1.diameter("inscribed")) / D
lyot_s = (np.hypot(xsg, ysg) <= 0.9 * r_in).astype(float)
focal_s = PixelGrid.focal(NFOC, PSCALE, primary.frame(WL))
bare_s = OpticalPath(
    stages=(Stage("sci", Fraunhofer(grid_in=pupil_s, grid_out=focal_s)),)
)
peak_s = np.abs(np.asarray(bare_s.propagate(segmented)[0].data)).max() ** 2
seg_path = OpticalPath(
    stages=(
        Stage(
            "vortex",
            MultiScaleVortex.build(
                charge=6, npup=NS, q=64, scaling_factor=4, window_size=16
            ),
        ),
        Stage(
            "lyot",
            SampledOptic(
                transmission=jnp.asarray(lyot_s), grid=pupil_s, plane=PlaneKind.PUPIL
            ),
        ),
        Stage("sci", Fraunhofer(grid_in=pupil_s, grid_out=focal_s)),
    )
)
seg_star = np.abs(np.asarray(seg_path.propagate(segmented)[0].data)) ** 2 / peak_s
r_s = np.hypot(*np.meshgrid(*(2 * [np.asarray(focal_s.coordinates().x[0])])))
ring_s = (r_s > sep_far - 0.25) & (r_s < sep_far + 0.25)
print(f"clear circle: mean residual on the far ring = {ring_mean:.1e}")
print(f"segmented:    mean residual on the far ring = {seg_star[ring_s].mean():.1e}")
```

```{code-cell} python
fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(9.6, 3.6))
ax_a.imshow(np.asarray(segmented.data).real, origin="lower", cmap="gray")
ax_a.set(title="EAC1 aperture", xticks=[], yticks=[])
for ax, img, title in (
    (ax_b, star, "clear circle"),
    (ax_c, seg_star, "segmented"),
):
    im = ax.imshow(
        img,
        origin="lower",
        cmap=hwostyle.cmaps.intensity,
        norm=LogNorm(1e-12, 1e-4),
        extent=[-half, half] * 2,
        interpolation="none",
    )
    ax.plot(orbit_x, orbit_y, color="white", lw=0.8, ls="--")
    ax.set(title=title, xlabel=r"$\lambda/D$")
fig.colorbar(im, ax=[ax_b, ax_c], label="contrast to the bare peak", shrink=0.8)
```

The segmented aperture leaves a residual that is orders of magnitude brighter, with structure that follows the
segment edges, because the gaps and edges diffract starlight that the vortex theorem for a
clean circle does not cover. Real designs pair the mask with an apodizer or a tailored Lyot stop to recover
the depth, and the wavefront error of a real mirror adds to what is left.

## What you can do now

You can place a planet in units of $\lambda/D$ from its orbit and distance, build a vortex coronagraph path,
measure its throughput, inner working angle and raw contrast with
{class}`~physicaloptix.PathCoronagraph`, and see how much of the residual starlight is set by the aperture
rather than by the mask. The next page, [Wavefront error and elements](wavefront_error_and_elements),
adds the aberrations of a real mirror and shows how they set the floor.
