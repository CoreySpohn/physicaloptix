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

The page uses one wavelength, 550 nm, the center of the 525 to 575 nm band the sibling libraries share,
and a clear aperture of the EAC1 diameter. It stops at the coronagraph's curves: the photon rates, the
collecting area of 33.6 m$^2$, the quantum efficiency and the post-processing factor belong to the
[optixstuff exposure-time tutorial](https://optixstuff.readthedocs.io/en/latest/tutorials/exposure_time.html),
which reads the two curves built here.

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
import eyepiece as ep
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
from physicaloptix.viz import field_columns

hwostyle.use("light")
plt.rcParams["figure.constrained_layout.use"] = True
styles = ep.style.SourceStyles(
    ["planet", "star leakage", "local zodi", "exozodi", "detector", "residual", "thermal"]
)
planet_color = styles["planet"]["color"]
star_color = styles["star leakage"]["color"]
```

## Where the planet is, in units of the diffraction width

A coronagraph works in angles measured in $\lambda/D$, so the first job is to say where the planet is
in those units. The planet is 1 AU from a star 10 pc away, so a circular orbit seen face-on has angular
radius $a/d$. The inclination of 60 degrees foreshortens one axis of the orbit by $\cos i$, so over
one orbit the projected separation runs from $a\cos i$ to $a$. (The eccentricity of 0.0167 changes
the orbit radius by under 2 percent; the orbit conventions are those of
[orbix](https://orbix.readthedocs.io/en/latest/explanation/conventions.html).)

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
the ellipse is a few diffraction widths across. The star sits at the center, and the labels give the
fraction of an orbit elapsed from the far end. The axes are offsets on the focal grid used below, not a sky map
with east to the left.

```{code-cell} python
theta = np.linspace(0.0, 2 * np.pi, 400)
orbit_x = sep_far * np.cos(theta)
orbit_y = sep_far * np.sin(theta) * np.cos(inclination)
sep_orbit = np.hypot(orbit_x, orbit_y)

fig, ax = plt.subplots(figsize=(4.8, 4.2))
ax.plot(orbit_x, orbit_y, color=planet_color, label="planet orbit")
ax.plot(0, 0, "*", ms=14, color=star_color, label="star")
for phase, name in ((0, "0"), (90, "1/4"), (180, "1/2"), (270, "3/4")):
    px, py = sep_far * np.cos(np.deg2rad(phase)), sep_far * np.sin(np.deg2rad(phase)) * np.cos(inclination)
    ax.plot(px, py, "o", ms=4, color=planet_color)
    ax.annotate(name, (px, py), textcoords="offset points", xytext=(5, 5), fontsize=8)
ax.set(
    xlabel=r"focal-plane offset, $x$ [$\lambda/D$]",
    ylabel=r"focal-plane offset, $y$ [$\lambda/D$]",
    aspect="equal",
    title=f"the planet is {sep_orbit.min():.1f} to {sep_orbit.max():.1f} $\\lambda/D$ out",
)
ax.legend(loc="upper right", fontsize=8);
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
fig.colorbar(im, ax=ax, label="contrast to the star's peak");
```

Every point of the dashed orbit lies on a ring of the star's diffraction pattern at a million times the
planet's brightness. Removing that pattern is the coronagraph's job.

## A vortex coronagraph, stage by stage

The path is the one from [Building a coronagraph](building_a_coronagraph), on the same grid: a 128-pixel pupil, a
charge-6 vortex at the focal plane (the charge of the EAC1 design), a Lyot stop that is a circle 80 percent of the
aperture's radius, and a final propagation to the science focal plane. That page explains the mask with a figure of
its phase; here we use it. The two pages agree on the inner working angle printed further down because they build
the same path. The cell builds it and prints the stage names.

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

Let's follow the starlight through the stages. Each column shows the field after a stage, amplitude over phase:
the aperture, the field after the mask (the starlight has moved out of the pupil into a ring), the field after the
Lyot stop (almost nothing is left) and the science image.

```{code-cell} python
final, taps = sci_path.propagate(flat, taps=("vortex", "lyot"))
light = {
    "entrance": flat,
    "after the vortex": taps["vortex"],
    "after the stop": taps["lyot"],
    "image": Field(data=final.data / np.sqrt(star_peak), grid=focal, plane=PlaneKind.FOCAL),
}
res = field_columns(
    light,
    gaps=("vortex", r"$\times$ stop", r"$\mathcal{F}$"),
    titles={key: key for key in light},
    intensity=("image",),
    intensity_range=(1e-13, 1e-8),
    labels_on="figure",
    blank_hatch="////",
)
for label in res.artists["text"]:  # the gap labels, kept inside the gaps
    label.set_fontsize(7)
```

Dividing the image by the bare telescope's peak gives the star as the science camera sees it. The planet's orbit
is drawn on top.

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
fig.colorbar(im, ax=ax, label="contrast to the bare peak");
halo_far = airy[ring].mean() / star_peak
print(f"mean residual on the planet's far ring = {ring_mean:.1e} of the bare peak")
print(f"the bare telescope had {halo_far:.1e} there, so the halo is down by {halo_far / ring_mean:.0e}")
```

The residual along the orbit is down by the factor printed above, to the level of the planet's own $10^{-10}$.
That is the ideal case: a perfect clear circle has no segments, no wavefront error and no stellar size. The
residual that remains is the numerical floor of this grid (the mask is sampled, the pupil edge is antialiased
but not exact), and the [validation page](../explanation/validation) shows how that floor falls as the grid is refined.

## The planet loses light as well

The star is suppressed because the mask changes the wavefront near the axis, and a planet close to the
axis is changed by the mask too. The fraction of a point source's light that survives the coronagraph is
its throughput $\tau(s)$ at separation $s$. {class}`~physicaloptix.PathCoronagraph` measures it by
propagating off-axis sources through the path, and reduces the star's residual to a leakage density,
from which it reports a raw contrast,

$$ c_\mathrm{raw}(s) = \frac{\ell(s)\,A}{\tau(s)}, $$

where $\ell(s)$ is the fraction of the star's light per unit area, in $(\lambda/D)^{-2}$, averaged over position
angle at separation $s$, $A$ is the area in $(\lambda/D)^2$ of the aperture the planet is measured in, and $\tau$
is the throughput. So $\ell A$ is the fraction of the star's light inside the planet's aperture, and dividing by $\tau$
asks what planet contrast would put as much light there as the star leaks. The raw contrast is the leakage
before any post-processing: it is not yet a detection statement.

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
    ax.axvspan(sep_near, sep_far, color=planet_color, alpha=0.15)
    ax.axvline(curves.iwa_lod, color="0.4", ls=":", lw=1)
    ax.set_xlabel(r"separation [$\lambda/D$]")
ax_t.plot(seps, tau, color="0.2")
ax_t.set(ylabel=r"throughput $\tau$", title="what survives of the planet")
ax_t.text(curves.iwa_lod + 0.1, 0.02, "IWA", fontsize=8, color="0.4")
ax_c.semilogy(seps, raw, color="0.2")
ax_c.set_ylim(1e-11, 1e-6)
ax_c.axhline(1e-10, color=planet_color, lw=1.2)
ax_c.set(ylabel=r"raw contrast $c_\mathrm{raw}$", title="what is left of the star")
ax_c.text(7.0, 1.7e-10, "Earth twin", fontsize=8, color=planet_color, bbox={"fc": "white", "ec": "none", "pad": 1.5});
```

The shaded band is where the planet moves during its orbit. Where $c_\mathrm{raw}$ is below the horizontal
line the planet is the brighter of the two in its aperture, before any post-processing.

The two numbers on the curves do not match the ring mean measured on the image above, and the next cell shows why.
It rebuilds $c_\mathrm{raw}$ at the far end of the orbit by hand from the quantities the curves hold.

```{code-cell} python
frac = float(curves.evaluate("leakage_fraction", sep_far))
area = float(curves.evaluate("core_area_lod2", sep_far))
tau_far = float(curves.evaluate("throughput", sep_far))
density_curves = frac / area
density_image = ring_mean * np.pi / 4  # peak of an Airy image is pi/4 of the light per (lambda/D)^2
print(f"flux fraction in the planet's aperture = {frac:.2e}  (aperture area {area:.2f} lambda/D squared)")
print(f"raw contrast = fraction / throughput   = {frac / tau_far:.2e}  (the curve says {float(curves.evaluate('raw_contrast', sep_far)):.2e})")
print(f"density from the curves                = {density_curves:.1e} per (lambda/D)^2")
print(f"density from the image ring mean       = {density_image:.1e} per (lambda/D)^2")
```

The identity $c_\mathrm{raw}=\ell A/\tau$ holds exactly. The image ring mean and the curves' density differ by the
factor printed above, for two reasons. The ring mean is of the image at one pixel scale, while the curves tabulate
the leakage every 0.5 $\lambda/D$ and interpolate, and the residual has rings with a period near 1 $\lambda/D$ that the
table undersamples. The curves also average over the planet's aperture, which smooths the rings. Treat $c_\mathrm{raw}$
as a smooth summary of a rippled residual, good to a factor of order two at one separation. Dividing a ring mean by the
throughput would instead give a contrast per pixel, not the contrast in the planet's aperture.

## Whether the planet is detected is a different question

The cell below counts how much of the orbit has a raw contrast below the planet's, and then applies the
post-processing factor the sibling libraries share: after subtraction the residual left is $1/30$ of the raw
leakage. The ratio of the planet's contrast to that residual says how far above the residual the planet sits. It
does not say whether the planet is detected, because photon noise and the exposure time are missing.

```{code-cell} python
raw_orbit = np.asarray(curves.evaluate("raw_contrast", sep_orbit))
print(f"share of the orbit with raw contrast below 1e-10: {np.mean(raw_orbit < 1e-10):.2f}")
for label, s in (("near end", sep_near), ("far end", sep_far)):
    residual = float(curves.evaluate("raw_contrast", s)) / 30
    print(f"{label}: planet / (raw contrast / 30) = {1e-10 / residual:.0f}")
```

At the near end of the orbit the planet is dimmer than the raw leakage but sits above the post-processed
residual, so the raw-contrast share printed above understates how much of the orbit is usable. The signal-to-noise
ratio that decides it is built from throughput, raw contrast, the collecting area and the detector in
[optixstuff](https://optixstuff.readthedocs.io/en/latest/tutorials/exposure_time.html), and the
[jaxedith tutorial](https://jaxedith.readthedocs.io/en/latest/tutorials/exposure_time.html) turns it into an
exposure time for this same planet.

These two curves are the coronagraph's whole contribution to an exposure time:
`optixstuff.exposure_time` and the libraries built on it read throughput and raw contrast at the planet's separation and
turn them into photon rates.

## What a segmented aperture adds

This section is a warning before it is a result. It sends the segmented EAC1 aperture through the same vortex and a
Lyot stop sized to its inscribed circle, and nothing else: there is no apodizer and no stop designed for the
segments. The result is therefore not the performance of the EAC1 coronagraph design. That performance lives in the
design's own simulated images, which the public `eac1_aavc_2d` product of
[yippy](https://yippy.readthedocs.io/en/latest/examples/Basics.html) carries, and which the library reads as a coronagraph through the
same curves. What this section does show is how much the aperture alone matters.

The packaged EAC1 geometry has hexagonal segments with gaps. We rasterize it on a 192-pixel pupil grid, and the Lyot
stop is a circle of radius $0.9\,r_\mathrm{in}$, 90 percent of the inscribed radius (as a fraction of the circumscribed
diameter).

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
seg_ring = seg_star[ring_s].mean()
print(f"clear circle: mean residual on the far ring = {ring_mean:.1e}")
print(f"segmented:    mean residual on the far ring = {seg_ring:.1e}")
print(f"the segmented residual is {seg_ring / ring_mean:.0e} times the clear one, about {np.log10(seg_ring / ring_mean):.0f} orders of magnitude")
```

```{code-cell} python
fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(9.6, 3.6))
ax_a.imshow(np.asarray(segmented.data).real, origin="lower", cmap="gray", extent=[-0.5, 0.5, -0.5, 0.5])
ax_a.add_patch(plt.Circle((0, 0), 0.9 * r_in, fill=False, color=star_color, lw=1.2))
ax_a.set(title="EAC1 aperture and Lyot stop", xlabel="pupil position [D]", xticks=[-0.5, 0, 0.5], yticks=[])
for ax, img, title in (
    (ax_b, star, "clear circle"),
    (ax_c, seg_star, "segmented"),
):
    im = ax.imshow(
        img,
        origin="lower",
        cmap=hwostyle.cmaps.intensity,
        norm=LogNorm(1e-12, 1e-3),
        extent=[-half, half] * 2,
        interpolation="none",
    )
    ax.plot(orbit_x, orbit_y, color="white", lw=0.8, ls="--")
    ax.set(title=title, xlabel=r"$\lambda/D$")
fig.colorbar(im, ax=[ax_b, ax_c], label="contrast to the bare peak", shrink=0.8);
```

The segmented aperture leaves a residual that follows the segment edges. The vortex null is exact for a circular
aperture, because the integral of a symmetric field times the winding phase vanishes; segments and gaps break that
symmetry, and the starlight they diffract lands inside the Lyot stop. The 192-pixel grid resolves the gaps only
coarsely, so the printed ratio is an order of magnitude, not a converged value. The radial profiles below put the two
residuals on one axis.

```{code-cell} python
def radial_profile(img, rgrid, edges):
    idx = np.digitize(rgrid.ravel(), edges)
    flat_img = img.ravel()
    return np.array([flat_img[idx == k].mean() for k in range(1, len(edges))])


edges = np.linspace(0.0, 12.0, 49)
mid = 0.5 * (edges[1:] + edges[:-1])
fig, ax = plt.subplots(figsize=(5.4, 3.6))
ax.semilogy(mid, radial_profile(airy / star_peak, r_lod, edges), color="0.65", label="bare circle")
ax.semilogy(mid, radial_profile(star, r_lod, edges), color="0.4", label="vortex, clear circle")
ax.semilogy(mid, radial_profile(seg_star, r_s, edges), color="0.1", label="vortex, EAC1 segments")
ax.axvspan(sep_near, sep_far, color=planet_color, alpha=0.15)
ax.axhline(1e-10, color=planet_color, lw=1.2)
ax.set(xlabel=r"separation [$\lambda/D$]", ylabel="mean contrast to the bare peak", ylim=(1e-12, 1))
ax.legend(fontsize=8, loc="upper right");
```

The shaded band is the planet's orbit and the horizontal line its contrast. For the clear circle the residual hovers around
the planet's level across the orbit, and for the segments it stays several orders above it everywhere.

## What you can do now

You can place a planet in units of $\lambda/D$ from its orbit and distance, build a vortex coronagraph path,
measure its throughput, inner working angle and raw contrast with
{class}`~physicaloptix.PathCoronagraph`, and see how much of the residual starlight is set by the aperture
rather than by the mask, and tell a raw contrast from a detection. The next page, [Wavefront error and elements](wavefront_error_and_elements),
adds the aberrations of a real mirror and shows how they set the floor.
