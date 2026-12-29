---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# The speckle layer in code

A coronagraph's residual starlight is a field of speckles, and we want to ask statistical questions of it: how
bright is a typical pixel, how often does a speckle spike above its mean, how fast does the pattern change?
Running the full propagation for every draw would answer them one realization at a time.
[Speckles from first principles](speckles_from_first_principles) showed that a small wavefront error scatters a
linear field on top of the perfect one. This page drives the software that packages that fact: the
`linearize` to `(E_nom, G)` reduction, the closed-form `stats`, and the Monte-Carlo `SpeckleProcess` generator.
The through-line is that the closed form and the images of drawn histories are two views of one linear model, and they agree.

A path is linear in the field, so around an operating point the focal field is an affine function of a small
wavefront perturbation $\varepsilon$:

$$ E(\varepsilon) = E_\mathrm{nom} + G\,\varepsilon, \qquad
G_k = \frac{\partial E_\mathrm{focal}}{\partial \varepsilon_k}. $$

`E_nom` is the deterministic coronagraphic leakage, and each column `G_k` is the focal-field response to one
wavefront mode. That single pair generates every speckle quantity below.

```{code-cell} ipython3
:tags: [remove-cell]
import matplotlib

matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
```

```{code-cell} ipython3
import equinox as eqx
import eyepiece as ep
import hwostyle
import jax
import jax.numpy as jnp
import matplotlib
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from optixstuff import SimplePupil
from optixstuff.delivered_star import star_of
from optixstuff.grids import PixelGrid
from optixstuff.spectral import Band

import physicaloptix as po
import physicaloptix.viz  # eyepiece-backed shapes
from physicaloptix import (
    Field,
    Fraunhofer,
    MultiScaleVortex,
    OpticalPath,
    PlaneKind,
    SampledOptic,
    Stage,
    fourier_dm_basis,
    linearize,
    stats,
)

from physicaloptix.live import LiveOptics

jax.config.update("jax_enable_x64", True)  # the light of a dark hole needs it
hwostyle.use("light")
print("physicaloptix", po.__version__)

# One color per role. The brand roles pin the entities that recur across pages; the
# pinned contrast window is this page's own shared scale, so every map is read against one ruler.
MEASURED = hwostyle.roles.measured
MODEL = hwostyle.roles.model
CONTRAST_WINDOW = dict(vmin=1e-12, vmax=1e-7)
```

## The path we linearize

We build a charge-6 vortex coronagraph like the one in [building a coronagraph](building_a_coronagraph).
We use smaller grids and a Lyot stop of radius $0.42 D$. The telescope is a clear
circle of diameter $D = 1$ m observed at 500 nm, with its pupil antialiased on 64 pixels and the focal plane at
0.25 $\lambda/D$ per pixel. `linearize` records the photometric primitives (input energy, pixel scale) itself,
so the light of the star comes out as a share of what entered with no extra input; the bare telescope's sampled
PSF peak, from `telescope_peak`, is only needed for the contrast that the plots below use.

```{code-cell} ipython3
NPUP, NFOC, PSCALE = 64, 128, 0.25  # pupil and focal pixels, and lambda/D per focal pixel
WL = 500.0  # design wavelength [nm]
primary = SimplePupil(circumscribed_diameter_m=1.0, collecting_area_m2=np.pi / 4)

pupil = PixelGrid.pupil(NPUP)
focal = PixelGrid.focal(NFOC, PSCALE, primary.frame(WL))
x = np.asarray(pupil.coordinates().x[0])
xg, yg = np.meshgrid(x, x)

offsets = ((np.arange(4) + 0.5) / 4 - 0.5) * pupil.step
coverage = sum(((xg + ox) ** 2 + (yg + oy) ** 2 <= 0.25) for oy in offsets for ox in offsets)
aperture = (coverage / 16.0).astype(complex)  # clear disk, radius 0.5, antialiased
lyot = ((xg**2 + yg**2) <= 0.42**2).astype(float)
flat = Field(data=jnp.asarray(aperture), grid=pupil, plane=PlaneKind.PUPIL)

corona = OpticalPath(
    stages=(
        Stage("vortex", MultiScaleVortex.build(charge=6, npup=NPUP, q=64, scaling_factor=4, window_size=16)),
        Stage("lyot", SampledOptic(transmission=jnp.asarray(lyot), grid=pupil, plane=PlaneKind.PUPIL)),
        Stage("sci", Fraunhofer(grid_in=pupil, grid_out=focal)),
    )
)

# reference for contrast (sampled on the science grid in use)
PEAK = po.telescope_peak(flat, focal)
print(f"telescope PSF peak = {PEAK:.4g}")
```

## Linearizing: one call, the whole model

`linearize(path, field, basis, wavelength_nm=...)` propagates the operating
point once to get `E_nom`, then builds the sensitivity stack `G` one column per
basis mode. For an OPD basis the column is exact and analytic,
$G_k = \mathrm{i}\,(2\pi/\lambda)\,\mathrm{Path}(B_k\,E_\mathrm{in})$, so no
finite differencing is involved.

We perturb with a band-limited Fourier (deformable-mirror) basis over 2 to 9
$\lambda/D$: exactly the spatial frequencies that scatter starlight into that
annulus of the focal plane.

```{code-cell} ipython3
basis = fourier_dm_basis(pupil, n_actuators=20, k_min=2.0, k_max=9.0, rms_nm=1.0)
lin = linearize(corona, flat, basis, wavelength_nm=WL)

print(f"basis kind      : {basis.kind}")
print(f"modes (columns) : {lin.n_modes}")
print(f"E_nom           : {lin.response.e_nom[0].shape} {lin.response.e_nom[0].dtype}")
print(f"G               : {lin.response.G[0].shape} {lin.response.G[0].dtype}")
print(f"pixel scale     : {lin.response.grid.step} lambda/D per pixel")
print(f"input energy    : {lin.response.input_energy[0]:.4g} (the photometric reference)")
```

`E_nom` is complex, it carries the leakage field's phase, not just its
intensity, which is what makes the coherent pinning term below available at
all. Each column of `G` is a full focal field. Their squared magnitudes are the
per-mode speckle PSFs: a mode at frequency $k$ cycles per aperture lights up a
speckle at radius $k\,\lambda/D$.

```{code-cell} ipython3
# three modes at increasing control frequency, by their focal-plane radius
r_mode = []
for k in range(lin.n_modes):
    gk = np.abs(np.asarray(lin.response.G[0, k])) ** 2
    yy, xx = np.unravel_index(int(gk.argmax()), gk.shape)
    r_mode.append(np.hypot((xx - NFOC / 2) * PSCALE, (yy - NFOC / 2) * PSCALE))
order = np.argsort(r_mode)
picks = [order[len(order) // 6], order[len(order) // 2], order[-len(order) // 6]]


def focal_field(data):
    """Wrap a complex focal map as a Field so the row carries native units."""
    return Field(data=data, grid=focal, plane=PlaneKind.FOCAL)


fig, axes = plt.subplots(1, 4, figsize=(9.6, 3.0), layout="constrained")
# The leakage is an absolute contrast; the modal responses are each shown
# against their own peak, so the two get separate rows and separate scales.
leak = np.abs(np.asarray(lin.response.e_nom[0])) ** 2 / PEAK
im_leak = axes[0].imshow(
    leak, origin="lower", cmap=hwostyle.cmaps.intensity, norm=matplotlib.colors.LogNorm(**CONTRAST_WINDOW),
    extent=focal.extent(), interpolation="none",
)
axes[0].set_title(r"$|E_\mathrm{nom}|^2$ (leakage)")
fig.colorbar(im_leak, ax=axes[0], location="left", shrink=0.8, label="contrast (I / peak)")
po.viz.contrast_row(
    [focal_field(lin.response.G[0, k] / jnp.abs(lin.response.G[0, k]).max()) for k in picks],
    titles=[rf"$|G_k|^2$ at {r_mode[k]:.1f} $\lambda/D$" for k in picks],
    axes=axes[1:],
    vmin=1e-4,
    vmax=1.0,
    cbar_label="response (peak-normalized)",
)
plt.show()
```

## The closed form: coherent floor plus incoherent halo

With zero-mean, independent mode coefficients of per-mode variance $\sigma_k^2$, the mean focal intensity
splits cleanly into a deterministic coherent part and a stochastic incoherent halo:

$$ I_c = |E_\mathrm{nom}|^2, \qquad
I_s = \sum_k \sigma_k^2\,|G_k|^2, \qquad
\langle I \rangle = I_c + I_s. $$

`stats.coherent_intensity` gives the light of the still field. For the halo, multiply each mode's
squared response by its variance and sum over the mode axis. Independent modes have no cross terms
in the mean. We spread 100 pm of total wavefront error evenly over the modes. A budget that small is
what a space coronagraph asks of its wavefront control, and it puts the halo at the same level as the leakage,
which is where the interesting statistics are.

```{code-cell} ipython3
TOTAL_RMS = 0.1  # nm of wavefront error, in quadrature over modes
per_mode_rms = jnp.full((lin.n_modes,), TOTAL_RMS / np.sqrt(lin.n_modes))

Ic = np.asarray(stats.coherent_intensity(lin.response.e_nom[0])) / PEAK
Is = np.asarray(jnp.tensordot(per_mode_rms**2, jnp.abs(lin.response.G[0]) ** 2, axes=1)) / PEAK
mean_I = Ic + Is

mask = np.asarray(stats.dark_zone_mask(focal, inner_working_angle_lod=3.0, outer_working_angle_lod=9.0))
print(f"median contrast in the dark zone: {np.median(mean_I[mask]):.2e}")
print(f"median leakage I_c {np.median(Ic[mask]):.2e}, median halo I_s {np.median(Is[mask]):.2e}")
```

Here is a back-of-envelope estimate of the halo. A wavefront of rms $\sigma$ scatters a fraction
$(2\pi\sigma/\lambda)^2$ of the light out of the core, the light of the whole perfect image is its peak times
$4/\pi\,(\lambda/D)^2$, and the 2 to 9 $\lambda/D$ control annulus receives the light.

```{code-cell} ipython3
fraction = (2 * np.pi * TOTAL_RMS / WL) ** 2
area = np.pi * (9.0**2 - 2.0**2)
print(f"scattered fraction {fraction:.2e}, annulus {area:.0f} (lambda/D)^2")
print(f"estimated mean halo {fraction * (4 / np.pi) / area:.2e}; computed mean I_s in the zone {Is[mask].mean():.2e}")
```

The estimate and the computed halo agree to within a factor of two. The same arithmetic with 5 nm would put the
halo near $10^{-5}$, which is why nanometer-level error is not an option for an Earth twin.

```{code-cell} ipython3
def intensity_field(image):
    """A real intensity map as a Field: |sqrt(I)|^2 is I, on the focal grid."""
    return Field(data=jnp.sqrt(jnp.asarray(image)).astype(complex), grid=focal, plane=PlaneKind.FOCAL)


# annulus= rings the working angles on every panel through the draw_dark_zone helper.
po.viz.contrast_row(
    [intensity_field(img) for img in (Ic, Is, mean_I)],
    titles=[r"$I_c=|E_\mathrm{nom}|^2$", r"$I_s=\sum_k\sigma_k^2|G_k|^2$", r"$\langle I\rangle=I_c+I_s$"],
    annulus=(3.0, 9.0),
    **CONTRAST_WINDOW,
)
plt.show()
```

The coherent floor $I_c$ is the static leakage the design cannot remove, and the halo $I_s$ is the speckle field
the wavefront error scatters into the control annulus. Where the two are comparable they interfere, which the
mean does not show but the pixel statistics do.

## Pixel statistics: the modified Rician

At a single pixel the instantaneous intensity is not fixed at $I_c + I_s$. The field there is the deterministic
leakage $E_\mathrm{nom}$ plus a zero-mean Gaussian random field $G\varepsilon$, and the intensity of such a sum
follows the modified Rician distribution

$$ p(I) = \frac{1}{I_s}\,
\exp\!\left(-\frac{I + I_c}{I_s}\right)
I_0\!\left(\frac{2\sqrt{I\,I_c}}{I_s}\right), $$

whose bright tail is longer than that of a Gaussian. The term with $I_c$ is {term}`speckle pinning`.
`stats.pixel_light` gives this law, and also the one of a pixel whose speckles prefer an axis of the complex
plane. It answers with the density and with the chance of light above a threshold, however far out. We compare
its density against a histogram of instantaneous intensities from many
independent draws of the generator, at two pixels: one deep in the halo where $I_c \ll I_s$ (nearly exponential)
and one where $I_c$ is the larger (pinned). This is the one place in these tutorials where the law is
written out; [the first-principles page](speckles_from_first_principles) shows the same lopsided histograms
without it.

Give `to_speckle_process` one drift model. Use `decorr_hours` with `total_rms`, `knee_hz` with
`per_mode_rms`, or a `Process` from the `priorities` package as `drift`. Omitting the model or
combining models raises ValueError. Extra drift parameters with a supplied process raise TypeError.

To see an instant we need a star and a wavefront. `star_of` makes the star of the linearized path into an optic:
its field is `E_nom` plus the modes times `G`, and its light is the square of that. It wants a second optic for
all light but the star's, and the same path, live, serves. `reach_nm` says how far a mode may move before the
line is no longer to be trusted. The linearization holds a bound on the error of the field that helps to choose
it, and the cell prints it for one and for three sigma in every mode at once.

```{code-cell} ipython3
proc = lin.to_speckle_process(decorr_hours=2.0, total_rms=TOTAL_RMS)
# Entrance field, pupil relay, wavelength band in nm and diameter_m in meters.
rest = LiveOptics(flat, OpticalPath(corona.stages[:2]), Band(WL, WL), 1.0)  # planets, dust and sky
# Linear response, optic for other sources and per-mode reach in nm.
star = star_of(proc.response, rest, reach_nm=0.1)
for sigmas in (1, 3):
    bound = float(lin.response.remainder.bound(sigmas * per_mode_rms))
    print(f"error of the field at {sigmas} sigma in every mode: below {bound:.1e} of the light that entered")

sky = focal.to_arcsec(WL)
# Convert density per square arcsecond to pixel flux, then divide by the bare telescope peak flux.
to_contrast = sky.pixel_area * float(proc.photometry(telescope_peak=PEAK).contrast_scale)


def contrast(optic, wavefront):
    """The contrast of a star, in each pixel, for one wavefront."""
    # Source (x, y) and diameter in arcseconds, wavelengths in nm, sky grid and wavefront.
    seen = optic.columns(jnp.zeros(2), 0.0, jnp.array([WL]), sky, wavefront)
    return to_contrast * seen.data[0]


INSTANT = jnp.array([0.0, 1.0])  # a history has two times or more, and we look at the first


def draw(key):
    """The wavefront at time zero of one drawn history."""
    return proc.draw(key, INSTANT).over(0.0, 0.0)


# a deep halo pixel (Ic << Is) and a pinned pixel (Ic comparable to Is)
ratio = np.where(mask, Ic / np.maximum(Is, 1e-30), 0.0)
deep = np.unravel_index(int(np.where(mask, Is / np.maximum(Ic, 1e-30), 0.0).argmax()), Is.shape)
pinned = np.unravel_index(int(np.where(mask & (Is > 0.3 * np.median(Is[mask])), ratio, 0.0).argmax()), Is.shape)
print(f"deep pixel   I_c/I_s = {Ic[deep] / Is[deep]:.3f}")
print(f"pinned pixel I_c/I_s = {Ic[pinned] / Is[pinned]:.2f}")

keys = jax.random.split(jax.random.PRNGKey(0), 1000)
both = jax.lax.map(lambda key: jnp.stack([contrast(star, draw(key))[at] for at in (deep, pinned)]), keys)

fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), layout="constrained")
for ax, idx, label, samples in zip(axes, (deep, pinned), ("deep halo", "pinned"), np.asarray(both).T):
    ic_p, is_p = float(Ic[idx]), float(Is[idx])
    # These maps are already peak-referenced, so the flux-fraction divisor is 1 and the abscissa
    # is the intensity excess over the coherent floor.
    po.viz.plot_speckle_ensemble(
        samples - ic_p,
        laws="rician",
        i_c=ic_p,
        gamma=is_p,
        p=0.0,
        phi_c=0.0,
        normalization=1.0,
        ax=ax,
        log=False,
        hist_kw={"bins": 40, "label": "draws"},
    )
    ax.axvline(is_p, color=MODEL, ls=":", lw=1, label=r"$\langle\Delta\rangle=I_s$")
    ax.set_title(rf"{label}: $I_c/I_s = {ic_p / is_p:.2f}$", fontsize=9)
    ax.legend(fontsize=8)
plt.show()
```

The closed-form density and the sampled histogram lie on top of each other at both pixels, with nothing fit
between them: the `stats` functions and the histories of a `SpeckleProcess` are the same model. Static
light makes a pixel vary more: the variance of its light is $I_s^2 + 2 I_c I_s$, against $I_s^2$ where $I_c$ is zero.
In units of its own mean its tail is shorter, as the next numbers show.

How often does the star alone give a pixel five times its mean light? That is what a threshold on a single
instant has to survive, and the law answers it without a draw.

```{code-cell} ipython3
for label, at in (("deep halo", deep), ("pinned", pinned)):
    mean = float(Ic[at] + Is[at])
    law = stats.pixel_light(float(Ic[at]), float(Is[at]), 0.0, 0.0)
    print(f"{label}: chance of 5 times the mean {float(jnp.exp(law.log_chance_above(5 * mean))):.1e}")
```

This is the chance for an instant and for the drift that we stated. An exposure averages many instants, and light
that nobody has stated follows no law here.

## A history in time

`lin.to_speckle_process(...)` packaged `(E_nom, G)` with a temporal model. Its `draw(key, times_s)` returns a
`WavefrontHistory`: the modes at the times that we ask for. The temporal model is `proc.drift`, a `Process` of
`priorities`: each mode forgets where it was with a memory of `decorr_hours`, while small random pushes keep its
size. From one time to the next a mode keeps the share $e^{-t/\tau}$ of itself and gains fresh noise, exactly and
at any step. Give `draw` at least two increasing times in seconds. The history interpolates linearly.
For one mode with a slope of $-2$, a step of one eightieth of the decorrelation time keeps the rms
error in the mean light near one percent for an exposure of one decorrelation time.
`history.over(start_s, stop_s)` gives the wavefront of a window of time, or of one instant. We watch one hole boil
over two hours.

```{code-cell} ipython3
times_h = np.array([0.0, 0.7, 1.4, 2.1])
history = proc.draw(jax.random.PRNGKey(7), times_h * 3600.0)
totals = np.stack([contrast(star, history.over(t, t)) for t in history.times_s])
halo = [pe.withStroke(linewidth=2.5, foreground="white")]

fig, axes = plt.subplots(1, 4, figsize=(9.0, 2.6), layout="constrained", sharey=True)
for ax, t, tot in zip(axes, times_h, totals):
    im = ax.imshow(
        np.maximum(tot, 1e-30), origin="lower", cmap=hwostyle.cmaps.intensity,
        norm=matplotlib.colors.LogNorm(1e-11, 1e-7), extent=focal.extent(), interpolation="none",
    )
    ax.set_xlim(-12, 12), ax.set_ylim(-12, 12)
    ax.text(0.05, 0.93, f"{t:.1f} h", transform=ax.transAxes, va="top", path_effects=halo, fontsize=9)
    ax.set_xlabel(r"$\lambda/D$")
axes[0].set_ylabel(r"$\lambda/D$")
fig.colorbar(im, ax=axes, shrink=0.8, label="contrast")
plt.show()
```

The four frames look alike without being identical, and the eye cannot say how alike. Let's difference each later
frame against the first, on a symmetric signed scale, and measure the correlation between the frame at time zero
and the frame a lag later. The pattern decorrelates on the timescale set by `decorr_hours`, faster than the modes
do: the halo is quadratic in them, so it follows the square of their correlation, and the light that is mixed with
the leakage follows the correlation itself. Differential imaging leans on this correlation in time, and a
wavefront-control loop has to keep up with it.

```{code-cell} ipython3
lags_h = np.linspace(0.0, 6.0, 25)
lags_s = jnp.asarray(lags_h * 3600.0)


@jax.jit
def change(key):
    """The light of one history at each lag, over that of the still optics."""
    path = proc.draw(key, lags_s)
    return jax.lax.map(lambda t: contrast(star, path.over(t, t)) - Ic, lags_s)


corr = []
for seed in range(6):
    maps = np.asarray(change(jax.random.PRNGKey(100 + seed)))[:, mask]
    corr.append([np.corrcoef(maps[0], m)[0, 1] for m in maps])
corr = np.array(corr)
rho = np.asarray(proc.drift.correlation(lags_s)).mean(axis=0)
print("lag (h)         ", np.round(lags_h[::6], 1).tolist())
print("map correlation ", np.round(corr.mean(axis=0)[::6], 2).tolist())
print("mean mode rho   ", np.round(rho[::6], 2).tolist())

limit = np.abs(totals[1:] - totals[0]).max()
fig, axes = plt.subplots(1, 4, figsize=(9.0, 2.6), layout="constrained")
for ax, t, later in zip(axes[:3], times_h[1:], totals[1:]):
    dm = ax.imshow(later - totals[0], origin="lower", cmap="RdBu_r", vmin=-limit, vmax=limit, extent=focal.extent(), interpolation="none")
    ax.set_xlim(-12, 12), ax.set_ylim(-12, 12)
    ax.text(0.05, 0.93, f"{t:.1f} h minus 0 h", transform=ax.transAxes, va="top", path_effects=halo, fontsize=8)
    ax.set_xlabel(r"$\lambda/D$")
fig.colorbar(dm, ax=axes[:3], shrink=0.8, label="change in contrast")
axes[3].plot(lags_h, corr.mean(axis=0), "o-", color=MEASURED, ms=3, label="map correlation")
axes[3].plot(lags_h, rho, "--", color=MODEL, label="mode correlation")
axes[3].set_xlabel("lag (h)")
axes[3].set_ylabel("correlation with t = 0")
axes[3].legend(fontsize=7, loc="center right")
plt.show()
```

## Pinning in the map

The light of an instant over that of the still optics has two parts. One is the halo $|G\varepsilon|^2$, which is
positive. The other is the cross term $2\,\mathrm{Re}(E_\mathrm{nom}^{*}\,G\varepsilon)$, the
interference between the leakage and the speckle field. That term is what pins speckles to the bright leakage,
and it can go negative, digging some speckles below the still light while brightening others. A star without a
still field has the halo alone, so the same wavefront through both stars takes the two apart. We draw three maps
in order: the halo, the cross term, and the size of their sum.

```{code-cell} ipython3
wavefront = draw(jax.random.PRNGKey(11))
dark = eqx.tree_at(lambda optic: optic.field, star, jnp.zeros_like(star.field))
halo_map = np.asarray(contrast(dark, wavefront))
change_map = np.asarray(contrast(star, wavefront)) - Ic
cross = change_map - halo_map  # the pinning term, 2 Re(E_nom* G eps)

fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.0), layout="constrained")
# The two positive maps share one log norm. The cross term is signed, so it takes a diverging
# norm centered on zero; the sign is the whole content of that panel.
po.viz.contrast_row(
    [intensity_field(halo_map), intensity_field(np.abs(change_map))],
    titles=[r"halo $|G\varepsilon|^2$", "their sum (abs)"],
    axes=np.array([axes[0], axes[2]], dtype=object),
    vmin=1e-12,
    vmax=1e-7,
)
ep.plot.imshow_diverging(cross, ax=axes[1], extent=focal.extent(), cbar_label="contrast")
axes[1].set_title(r"cross term $2\,\mathrm{Re}(E_\mathrm{nom}^* G\varepsilon)$")
ep.plot.label_lod(axes[1])
plt.show()
```

The cross term is largest where the leakage is bright, at small radii: that is the pinning. An intensity-only PSF
table cannot produce it, because it has thrown away the phase of $E_\mathrm{nom}$. That is why the star carries
the complex field.

## The images and the closed form agree

The two views must be consistent: the mean image over many histories should be the leakage plus the closed-form
halo, $I_c + I_s$. This is the numerical check that the images and the analytic path are one model, not two
approximations that happen to look alike. `proc.moments()` states the variance of each pixel too.

```{code-cell} ipython3
many = jax.random.split(jax.random.PRNGKey(21), 400)
mc_mean = np.asarray(jnp.mean(jax.lax.map(lambda key: contrast(star, draw(key)), many), axis=0))
rel = np.abs(mc_mean[mask] - mean_I[mask]).mean() / mean_I[mask].mean()
print(f"mean relative error over the dark zone: {rel:.1%}")

fig, ax = plt.subplots(figsize=(3.8, 3.6), layout="constrained")
ax.scatter(mean_I[mask], mc_mean[mask], s=4, alpha=0.3, color=ep.style.neutral(0.5))
lim = [mean_I[mask].min(), mean_I[mask].max()]
ax.plot(lim, lim, "-", color=MODEL, lw=1, label="y = x")
ax.set_xscale("log")
ax.set_yscale("log")
ax.minorticks_off()
# The data span less than a decade, so a log axis alone would show one tick: place them by hand.
decades = range(int(np.floor(np.log10(lim[0]))), int(np.ceil(np.log10(lim[1]))) + 1)
ticks = [m * 10.0**e for e in decades for m in (1, 2, 3, 5) if 0.9 * lim[0] <= m * 10.0**e <= 1.1 * lim[1]]
for axis in (ax.xaxis, ax.yaxis):
    axis.set_ticks(ticks, labels=[f"{t:.0e}" for t in ticks])
ax.set_xlabel(r"closed form $(I_c + I_s)$ / peak")
ax.set_ylabel("Monte-Carlo mean / peak")
ax.legend()
plt.show()
```

## What you can do now, and the next page

You can linearize a path into `(E_nom, G)`, read the coherent floor and the incoherent halo from the closed
form, check them against the images of drawn histories, and watch a hole boil and decorrelate. Where this plugs in:

- A camera of [coronagraphoto](https://coronagraphoto.readthedocs.io/en/latest/how-to/play_delivered_starlight.html)
  takes the star as the optic of an instrument, and the history as a part of its telescope:
  `Telescope(area_m2, history=history)`. Its images and frames then boil.
- [tiptilt](https://tiptilt.readthedocs.io/en/latest/) has histories that no spectrum can draw, such as a walk or a
  creep, and closes a dark-hole control loop.
- [Draw a boiling dark hole](../how-to/draw_a_boiling_dark_hole) makes a strip and a movie of the same two objects.
- The [architecture page](../explanation/architecture) places the speckle layer in the wider stack.

The next page, [Cross-band speckle statistics in code](cross_band_in_code), extends the same model across
wavelength, where the channels share one random wavefront and are therefore correlated.
