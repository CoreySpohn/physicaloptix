---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Speckles from first principles

A coronagraph removes the star's own diffraction pattern, and what is left is not dark: it is a grain of
bright points, speckles, that look just like planets. Deep contrast is limited by those speckles, not by
the ideal PSF. This page builds the theory of where they come from, one figure per step, using only
physicaloptix propagation. By the end you will see why picometers are the currency of high contrast, why one
deformable mirror digs only half a dark hole, why a speckle can be pinned to the star's light, and why
quasi-static speckles are the worst noise source in direct imaging.

Notation: pupil amplitude $A(\mathbf{u})$, wavefront error $\phi(\mathbf{u})$ in radians, and focal field
$E(\mathbf{x}) = \mathcal{F}[A e^{i\phi}]$. The previous page,
[Wavefront error and elements](wavefront_error_and_elements), introduced the wavefront side of this.

```{code-cell} ipython3
:tags: [remove-cell]
import matplotlib

matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
```

## The setup

The telescope is a clear circular aperture of diameter $D = 6$ m at $\lambda = 500$ nm, so $\lambda/D$ is about
17 milliarcseconds. The pupil has 64 pixels across, with an antialiased edge, and the focal plane has 0.2
$\lambda/D$ per pixel. Colors follow one rule: a source of light keeps its color from page to page (the
planet, and the starlight that leaks around the coronagraph), and anything else is grey.

```{code-cell} ipython3
import equinox as eqx
import eyepiece as ep
import hwostyle
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from optixstuff import SimplePupil
from optixstuff.grids import PixelGrid

import physicaloptix as po
import physicaloptix.viz  # eyepiece-backed shapes
from physicaloptix import (
    Field,
    Fraunhofer,
    MultiScaleVortex,
    OpticalPath,
    PlaneKind,
    Stage,
    fourier_dm_basis,
)
from physicaloptix.elements import SampledOptic

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")

WL, DIAM = 500.0, 6.0  # wavelength [nm], aperture diameter [m]
NPUP, NFOC, PSCALE = 64, 128, 0.2
primary = SimplePupil(circumscribed_diameter_m=DIAM, collecting_area_m2=np.pi * DIAM**2 / 4)
pupil = PixelGrid.pupil(NPUP)
focal = PixelGrid.focal(NFOC, PSCALE, primary.frame(WL))
x = np.asarray(pupil.coordinates().x[0])
xg, yg = np.meshgrid(x, x)
offsets = ((np.arange(4) + 0.5) / 4 - 0.5) * pupil.step
aperture = (
    sum(((xg + ox) ** 2 + (yg + oy) ** 2 <= 0.25) for oy in offsets for ox in offsets) / 16.0
).astype(complex)
flat = Field(data=jnp.asarray(aperture), grid=pupil, plane=PlaneKind.PUPIL)

tele = OpticalPath(stages=(Stage("sci", Fraunhofer(grid_in=pupil, grid_out=focal)),))
airy, _ = tele.propagate(flat)
PEAK = float(np.max(np.abs(np.asarray(airy.data)) ** 2))
ext = focal.extent()
LOD_MAS = WL * 1e-9 / DIAM * (180 / np.pi) * 3600e3
print(f"lambda/D = {LOD_MAS:.1f} mas at {WL:.0f} nm and D = {DIAM:.0f} m")

# One color per source; the names are the same list the exposure-time pages use.
sources = ep.style.SourceStyles(
    ["planet", "star leakage", "local zodi", "exozodi", "detector", "residual", "thermal"]
)
STAR_COLOR = sources["star leakage"]["color"]
PLANET_COLOR = sources["planet"]["color"]
MEASURED, MODEL = hwostyle.roles.measured, hwostyle.roles.model
```

Every map below is in units of `PEAK`, the brightest pixel of the perfect telescope's image, so a map reads
as a contrast.

## Step 1: a scattered field added to the perfect one

For a small wavefront error $\phi \ll 1$ we can expand the exponential,

$$E = \mathcal{F}[A e^{i\phi}] \approx \mathcal{F}[A] + i\,\mathcal{F}[A\phi].$$

The first term is the perfect image. The second is a new field that exists only because the wavefront is not
flat. Propagation is linear in the field, so we can get the second term without any approximation of our own
by propagating the field $A\phi$ itself. Let's do that for a ripple of 5 nm amplitude and four cycles across
the aperture, and compare the sum with the exact propagation of $A e^{i\phi}$.

```{code-cell} ipython3
def ripple_phase(h_nm, k, axis="x", wl=WL):
    u = xg if axis == "x" else yg
    return 2 * np.pi * (h_nm * np.cos(2 * np.pi * k * u)) / wl


def as_field(array):
    return eqx.tree_at(lambda f: f.data, flat, jnp.asarray(array))


def focal_field(pupil_data):
    return np.asarray(tele.propagate(as_field(pupil_data))[0].data) / np.sqrt(PEAK)


h_demo, k_demo = 5.0, 4.0
phi = ripple_phase(h_demo, k_demo)
e_perfect = focal_field(aperture)
e_scattered = 1j * focal_field(aperture * phi)  # i F[A phi]
e_exact = focal_field(aperture * np.exp(1j * phi))
err = np.abs(e_exact - (e_perfect + e_scattered)).max()
print(f"phase amplitude {phi.max():.3f} rad")
print(f"largest |E_exact - (E_perfect + scattered)| = {err:.1e}, against a peak amplitude of 1")
print(f"largest scattered amplitude {np.abs(e_scattered).max():.1e}, so a contrast of {np.abs(e_scattered).max() ** 2:.1e}")
```

The sum matches the exact field to a part in a thousand of the peak, so the expansion is doing its job. Here are
the three fields as intensities on one scale.

```{code-cell} ipython3
fig, axes = plt.subplots(1, 3, figsize=(8.0, 2.9), layout="constrained")
panels = [
    (e_perfect, r"perfect: $|\mathcal{F}[A]|^2$"),
    (e_scattered, r"scattered: $|\mathcal{F}[A\phi]|^2$"),
    (e_exact, r"exact: $|\mathcal{F}[Ae^{i\phi}]|^2$"),
]
for ax, (field, title) in zip(axes, panels):
    im = ax.imshow(
        np.abs(field) ** 2,
        origin="lower",
        cmap=hwostyle.cmaps.intensity,
        norm=LogNorm(1e-8, 1),
        extent=ext,
        interpolation="none",
    )
    ax.set_xlim(-10, 10), ax.set_ylim(-10, 10)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel(r"$\lambda/D$")
axes[1].set_yticklabels([]), axes[2].set_yticklabels([])
axes[0].set_ylabel(r"$\lambda/D$")
fig.colorbar(im, ax=axes, shrink=0.8, label="contrast")
plt.show()
```

The scattered field is two spots on the horizontal axis and nothing at the center. The exact image is the
perfect one with those two spots added, which is all a speckle is.

## Step 2: one ripple makes one pair

Why two spots, and why there? A cosine ripple $\phi = a\cos(2\pi k u)$ is the sum of two plane waves tilted by
$\pm k$ cycles across the aperture, and a tilt of $k$ cycles moves the image by $k\,\lambda/D$. The wavefront's
spatial frequency is the speckle's angular separation. Let's draw the pupil ripple in nanometers of path, the field it scatters (the exact image minus the perfect one,
so the star's own halo does not hide it), and a cut through the pair.

```{code-cell} ipython3
scattered = focal_field(aperture * np.exp(1j * phi)) - e_perfect  # the field the ripple adds
scat_i = np.abs(scattered) ** 2
cut_row = scat_i[NFOC // 2 - 1 : NFOC // 2 + 1].mean(axis=0)
cut_x = (np.arange(NFOC) - (NFOC - 1) / 2) * PSCALE

fig, axes = plt.subplots(1, 3, figsize=(9.0, 2.9), layout="constrained")
opd = np.where(np.abs(aperture) > 0.5, phi * WL / (2 * np.pi), np.nan)
im0 = axes[0].imshow(opd, origin="lower", cmap="RdBu_r", vmin=-h_demo, vmax=h_demo, extent=[-0.5, 0.5, -0.5, 0.5])
fig.colorbar(im0, ax=axes[0], label="OPD [nm]", shrink=0.8)
axes[0].set(title=f"pupil: {h_demo:.0f} nm ripple, k = {k_demo:.0f}", xlabel="aperture diameters")
im1 = axes[1].imshow(
    scat_i, origin="lower", cmap=hwostyle.cmaps.intensity, norm=LogNorm(1e-9, 1e-3), extent=ext, interpolation="none"
)
fig.colorbar(im1, ax=axes[1], label="contrast", shrink=0.8)
axes[1].set(title=r"scattered field: a pair at $\pm k\,\lambda/D$", xlabel=r"$\lambda/D$", xlim=(-10, 10), ylim=(-10, 10))
axes[2].semilogy(cut_x, cut_row, color=MEASURED)
axes[2].set(title="cut through the pair", xlabel=r"$\lambda/D$", ylabel="contrast", xlim=(-10, 10))
for sep in (-k_demo, k_demo):
    axes[2].axvline(sep, color=MODEL, ls=":", lw=1)
plt.show()
```

The claim is an equivalence, so let's test it over a range of ripples. For each $k$ from 2 to 9 we find the
brightest pixel of the scattered field along the horizontal axis and read off its separation.

```{code-cell} ipython3
ks = np.arange(2.0, 10.0)
col_x = (np.arange(NFOC) - (NFOC - 1) / 2) * PSCALE
found = []
for k in ks:
    scattered_k = np.abs(focal_field(aperture * np.exp(1j * ripple_phase(5.0, k))) - e_perfect) ** 2
    row = scattered_k[NFOC // 2 - 1 : NFOC // 2 + 1].mean(axis=0)
    right = col_x > 1.0
    found.append(col_x[right][np.argmax(row[right])])
found = np.array(found)
print("k (cycles per aperture):", ks.astype(int).tolist())
print("separation found (lambda/D):", np.round(found, 1).tolist())

fig, ax = plt.subplots(figsize=(3.6, 3.2), layout="constrained")
ax.plot(ks, ks, "-", color=MODEL, lw=1, label="separation = k")
ax.plot(ks, found, "o", color=MEASURED, label="brightest scattered pixel")
ax.set_xlabel("ripple frequency k (cycles per aperture)")
ax.set_ylabel(r"speckle separation ($\lambda/D$)")
ax.legend(fontsize=8)
plt.show()
```

The points sit on the line to within a pixel. A real wavefront holds all the frequencies at once, and
its halo is the sum of the pairs, so the halo is the power spectrum of the wavefront error (Racine et al. 1999;
Fitzgerald and Graham 2006).

## Step 3: the contrast currency is picometers

How bright is the pair? For a ripple of amplitude $h$ the speckle contrast is, to first order,

$$c \approx \left(\frac{\pi h}{\lambda}\right)^2 .$$

Let's evaluate it at 550 nm, the middle of the band used elsewhere in the library, for three amplitudes.

```{code-cell} ipython3
for label, h in (("1 nm", 1.0), ("100 pm", 0.1), ("1 pm", 1e-3)):
    print(f"h = {label:>6}: c = {(np.pi * h / 550.0) ** 2:.1e}")
```

An Earth twin sits near $10^{-10}$, so the wavefront has to be controlled and known to the picometer.
Now the check against the propagation: the peak of the scattered intensity $|E - E_0|^2$ of the pair, with $E_0$ the
perfect field, for amplitudes from 1 pm to 160 nm. At
small phase the measured points follow the law and then roll off, as the first sideband saturates (a Bessel
$J_1$ nonlinearity).

```{code-cell} ipython3
hs = np.logspace(-3, 2.2, 14)  # 1 pm .. 160 nm
col = int(NFOC / 2 + k_demo / PSCALE)
e_perfect = focal_field(aperture)
peaks = []
for h in hs:
    im = np.abs(focal_field(aperture * np.exp(1j * ripple_phase(h, k_demo))) - e_perfect) ** 2
    peaks.append(im[NFOC // 2 - 2 : NFOC // 2 + 3, col - 2 : col + 3].max())
peaks = np.array(peaks)

fig, ax = plt.subplots(figsize=(4.6, 3.2), layout="constrained")
ax.loglog(hs, peaks, "o-", color=MEASURED, label="propagated speckle peak")
ax.loglog(hs, (np.pi * hs / WL) ** 2, "--", color=MODEL, label=r"$(\pi h/\lambda)^2$")
for h_mark, lab in ((1e-3, "1 pm"), (1.0, "1 nm")):
    ax.axvline(h_mark, color=ep.style.neutral(0.7), ls=":", lw=0.8)
    ax.text(h_mark, 0.45, f" {lab}", fontsize=8, transform=ax.get_xaxis_transform())
ax.set_xlabel("ripple amplitude h (nm)")
ax.set_ylabel("speckle contrast")
ax.legend(fontsize=8)
plt.show()
```

## Step 4: the coronagraph removes the core, not the speckles

The vortex train below suppresses the perfect field $\mathcal{F}[A]$. Its phase winds six times
around the axis. The other mask parameters set the sampling as in
[building a coronagraph](building_a_coronagraph). The Lyot stop of radius $0.45 D$ blocks the bright
edge ring. A wavefront error of about a nanometer rms scatters light that survives the stop.
We compare the residual perfect field, the response to $A\phi$ and their total.

```{code-cell} ipython3
lyot = SampledOptic(
    transmission=jnp.asarray(((xg**2 + yg**2) <= 0.45**2).astype(float)),
    grid=pupil,
    plane=PlaneKind.PUPIL,
)
vortex = MultiScaleVortex.build(charge=6, npup=NPUP, q=64, scaling_factor=4, window_size=16)
vortex_train = OpticalPath(
    stages=(
        Stage("vortex", vortex),
        Stage("lyot", lyot),
        Stage("sci", Fraunhofer(grid_in=pupil, grid_out=focal)),
    )
)

rng = np.random.default_rng(3)
opd = np.zeros_like(xg)
for k, amp, ph in zip((3.0, 4.2, 5.5, 6.3), (1.2, 1.0, 0.8, 0.6), rng.uniform(0, 2 * np.pi, 4)):
    ang = rng.uniform(0, np.pi)
    u = xg * np.cos(ang) + yg * np.sin(ang)
    opd += amp * np.cos(2 * np.pi * k * u + ph)
print(f"wavefront error: {np.sqrt(np.mean(opd[np.abs(aperture) > 0.5] ** 2)):.1f} nm rms, four ripples")
aberrated_phase = 2 * np.pi * opd / WL
aberrated = as_field(aperture * np.exp(1j * aberrated_phase))


def through_train(pupil_data):
    return np.asarray(vortex_train.propagate(as_field(pupil_data))[0].data) / np.sqrt(PEAK)


e_null = through_train(aperture)
e_scat = 1j * through_train(aperture * aberrated_phase)
e_total = through_train(aperture * np.exp(1j * aberrated_phase))
r_pix = np.hypot(*np.meshgrid(np.arange(NFOC) - (NFOC - 1) / 2, np.arange(NFOC) - (NFOC - 1) / 2)) * PSCALE
zone = (r_pix > 2) & (r_pix < 9)
for name, e in (("perfect field", e_null), ("scattered field", e_scat), ("total", e_total)):
    print(f"mean contrast, 2 to 9 lambda/D, {name:16s}: {np.mean(np.abs(e[zone]) ** 2):.1e}")
```

```{code-cell} ipython3
fig, axes = plt.subplots(1, 3, figsize=(8.0, 2.9), layout="constrained")
titles = ["perfect field (nulled)", "scattered field", "total"]
for ax, e, title in zip(axes, (e_null, e_scat, e_total), titles):
    im = ax.imshow(
        np.abs(e) ** 2,
        origin="lower",
        cmap=hwostyle.cmaps.intensity,
        norm=LogNorm(1e-12, 1e-4),
        extent=ext,
        interpolation="none",
    )
    ax.set_xlim(-12, 12), ax.set_ylim(-12, 12)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel(r"$\lambda/D$")
axes[1].set_yticklabels([]), axes[2].set_yticklabels([])
axes[0].set_ylabel(r"$\lambda/D$")
fig.colorbar(im, ax=axes, shrink=0.8, label="contrast")
plt.show()
```

The nulled perfect field is far below the other two, and the total is the scattered field. That is the sense in
which a coronagraph does not remove speckles: it removes the term it was designed for.

## Step 5: phase, amplitude and two mirrors

The scattered field has a phase relative to the perfect one. A phase ripple with a crest on the axis scatters into
the part of the field that is $90^\circ$ out of phase with the star, the imaginary quadrature, and an amplitude ripple
with a crest there into the part in phase with it, the real quadrature. In the intensity the two look identical, so the
difference only shows in the complex field. Let's draw the scattered field $E - E_0$ for both kinds of
ripple, real and imaginary parts, on one symmetric color scale.

```{code-cell} ipython3
amp_ripple = aperture * (1.0 + 0.02 * np.cos(2 * np.pi * k_demo * xg))
pha_ripple = aperture * np.exp(1j * ripple_phase(1.6, k_demo))  # about 0.02 rad
scattered = {
    "phase ripple (0.02 rad)": focal_field(pha_ripple) - e_perfect,
    "amplitude ripple (2 percent)": focal_field(amp_ripple) - e_perfect,
}
limit = max(np.abs(part).max() for e in scattered.values() for part in (e.real, e.imag))
for name, e in scattered.items():
    print(f"{name:30s} max |Re| = {np.abs(e.real).max():.1e}   max |Im| = {np.abs(e.imag).max():.1e}")

fig, axes = plt.subplots(2, 2, figsize=(5.8, 5.2), layout="constrained")
for row, (name, e) in enumerate(scattered.items()):
    for col, (part, pname) in enumerate(((e.real, "Re"), (e.imag, "Im"))):
        im = axes[row, col].imshow(
            part, origin="lower", cmap="RdBu_r", vmin=-limit, vmax=limit, extent=ext, interpolation="none"
        )
        axes[row, col].set_xlim(-10, 10), axes[row, col].set_ylim(-10, 10)
        axes[row, col].set_title(f"{pname}(E - E0), {name.split(' (')[0]}", fontsize=9)
        axes[row, col].set_xlabel(r"$\lambda/D$") if row else axes[row, col].set_xticklabels([])
        axes[row, col].set_ylabel(r"$\lambda/D$") if not col else axes[row, col].set_yticklabels([])
fig.colorbar(im, ax=axes, shrink=0.7, label="scattered amplitude (units of the peak amplitude)")
plt.show()
```

The phase ripple fills only the imaginary part, and the amplitude ripple only the real part. That holds for a crest on
the axis. Let's shift both ripples by a quarter of a period and print the field at the two speckles of the pair.

```{code-cell} ipython3
right = np.arange(NFOC) >= NFOC // 2
row, col = np.unravel_index(np.argmax(np.abs(scattered["phase ripple (0.02 rad)"]) * right), (NFOC, NFOC))
for label, wave in (("crest on the axis", np.cos), ("shifted by a quarter", np.sin)):
    for kind, factor in (("phase", 1j), ("amplitude", 1.0)):
        e = focal_field(aperture * (1 + factor * 0.02 * wave(2 * np.pi * k_demo * xg))) - e_perfect
        print(f"{kind:9s} {label:20s}: {e[row, col]:.4f} on the right, {e[-1 - row, -1 - col]:.4f} on the left")
```

The shifted ripples swap the two parts. What stays is how the two speckles go together. Under an amplitude error one is
the complex conjugate of the other, and under a phase error it is minus the conjugate. A deformable mirror in a pupil
plane writes a phase. With a cosine and a sine it can put any complex number on one speckle, and so cancel an error of
either kind there. The other speckle then has no choice left: where the error is one of amplitude, its field doubles.
So one mirror clears one side of the star at the price of brightening the other, and a full 360 degree dark hole needs a
second mirror, out of the pupil (Pueyo et al. 2009).

Propagation turns one kind of error into the other. A pure phase ripple carried a short distance grows an amplitude
component (the Talbot effect, shown quantitatively in the [propagators tutorial](propagators_and_sampling)), and
that phase-to-amplitude conversion is the physical lever the out-of-pupil mirror uses.

## Step 6: speckles pinned to the star's light

A speckle in a real coronagraph image is not alone. The starlight that leaks around the mask is a static
field $E_0$, and the wavefront error scatters a drift $\delta E$ on top of it,

$$I = |E_0 + \delta E|^2 = |E_0|^2 + \underbrace{2\,\mathrm{Re}(E_0^* \delta E)}_{\text{pinning cross term}} + |\delta E|^2 .$$

Where $E_0$ is bright, the intensity responds linearly to drift (a pinned speckle); where $E_0$ is nearly zero,
only the quadratic term survives. This linearity is what makes dark-hole maintenance tractable
(Pogorelyuk and Kasdin 2019). Let's find a bright pixel and a dark one in the aberrated coronagraph image of
the previous step, then drift the wavefront along a random direction of a band-limited basis and watch the two.

```{code-cell} ipython3
drift_basis = fourier_dm_basis(pupil, n_actuators=12, k_min=3.8, k_max=4.4)
n_dr = drift_basis.coeffs.shape[0]
direction = rng.standard_normal(n_dr)
direction = direction / np.linalg.norm(direction)
B_arr = np.asarray(drift_basis.B)


def drifted_intensity(eps_nm):
    opd_d = np.einsum("m,mij->ij", eps_nm * direction, B_arr)
    fld = aperture * np.exp(1j * aberrated_phase) * np.exp(1j * 2 * np.pi * opd_d / WL)
    return np.abs(through_train(fld)) ** 2


I0 = drifted_intensity(0.0)
r_map = np.hypot(*np.meshgrid(np.linspace(ext[0], ext[1], NFOC), np.linspace(ext[0], ext[1], NFOC)))
ann = (r_map > 3) & (r_map < 6)
bright = np.unravel_index(np.argmax(np.where(ann, I0, 0.0)), I0.shape)
dark = np.unravel_index(np.argmin(np.where(ann, I0, np.inf)), I0.shape)
print(f"{n_dr} drift modes between 3.8 and 4.4 cycles per aperture")
print(f"I0 at the bright pixel {I0[bright]:.1e}, at the dark pixel {I0[dark]:.1e}")
```

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(3.8, 3.4), layout="constrained")
im = ax.imshow(
    I0, origin="lower", cmap=hwostyle.cmaps.intensity, norm=LogNorm(1e-10, 1e-5), extent=ext, interpolation="none"
)
for idx, marker, label in ((bright, "o", "bright pixel"), (dark, "s", "dark pixel")):
    ax.plot(
        ext[0] + (idx[1] + 0.5) * PSCALE,
        ext[2] + (idx[0] + 0.5) * PSCALE,
        marker,
        mfc="none",
        mec=ep.style.neutral(0.95),
        ms=9,
        mew=1.5,
        label=label,
    )
ax.set_xlim(-8, 8), ax.set_ylim(-8, 8)
ax.set_xlabel(r"$\lambda/D$"), ax.set_ylabel(r"$\lambda/D$")
ax.legend(fontsize=8, loc="upper left")
fig.colorbar(im, ax=ax, label="contrast")
plt.show()
```

Now the drift. The bright pixel should change in proportion to the drift amplitude $\varepsilon$ (slope 1 on a
log-log plot). The dark pixel has almost no $E_0$ to multiply, so it should follow $\varepsilon^2$ (slope 2) once
the drift is larger than what is left of $E_0$ there, and only below that follow the linear law.

```{code-cell} ipython3
eps_grid = np.logspace(-3, 0.3, 40)
d_bright = np.array([abs(drifted_intensity(e)[bright] - I0[bright]) for e in eps_grid])
d_dark = np.array([abs(drifted_intensity(e)[dark] - I0[dark]) for e in eps_grid])

def slope(values, sel):
    return np.polyfit(np.log(eps_grid[sel]), np.log(values[sel]), 1)[0]


print(f"log-log slope of the bright pixel below 0.1 nm: {slope(d_bright, eps_grid < 0.1):.2f}")
print(f"log-log slope of the dark pixel above 0.05 nm:  {slope(d_dark, eps_grid > 0.05):.2f}")

fig, ax = plt.subplots(figsize=(4.6, 3.2), layout="constrained")
ax.loglog(eps_grid, d_bright, "o-", ms=3, color=ep.style.neutral(0.95), label=r"bright pixel ($E_0$ large)")
ax.loglog(eps_grid, d_dark, "s-", ms=3, color=ep.style.neutral(0.5), label=r"dark pixel ($E_0 \approx 0$)")
ax.loglog(eps_grid, d_bright[0] * eps_grid / eps_grid[0], color=MODEL, ls=":", lw=1, label="slope 1 and slope 2 guides")
ax.loglog(eps_grid, d_dark[-1] * (eps_grid / eps_grid[-1]) ** 2, color=MODEL, ls=":", lw=1)
ax.set_xlabel("drift amplitude (nm)")
ax.set_ylabel(r"$|\Delta I|$ (contrast)")
ax.legend(fontsize=8)
plt.show()
```

The dotted lines are slope 1 and slope 2. The bright pixel follows the first up to about 0.1 nm, and the dark pixel
follows the second from about 0.05 nm on. Each curve also has a dip. For this drift the cross term is negative at both
pixels, so it takes light away while $|\delta E|^2$ adds some, and where the two are equal nothing changes. That happens
near 0.01 nm at the dark pixel, whose $|E_0|$ is small, and near 1 nm at the bright one. Below its dip the dark pixel is
linear in the drift too, and changes about 900 times less than the bright one.

## Step 7: why speckle noise beats photon noise

If the drift is random, the intensity at a pixel is a random number with a lopsided distribution, which pinning makes wider.
Let's draw many random wavefront realizations from the same drift basis, with 0.15 nm rms per mode, and histogram
the intensity at the two pixels, in units of its mean. The law these histograms follow, the modified Rician, is written out and
tested in [The speckle layer in code](speckle_layer_in_code).

```{code-cell} ipython3
n_mc = 250
sigma_eps = 0.15  # nm rms per mode
eps_draws = rng.standard_normal((n_mc, n_dr)) * sigma_eps
cube = np.array(
    [
        np.abs(
            through_train(
                aperture
                * np.exp(1j * aberrated_phase)
                * np.exp(1j * 2 * np.pi * np.einsum("m,mij->ij", e, B_arr) / WL)
            )
        )
        ** 2
        for e in eps_draws
    ]
)
at_bright, at_dark = cube[:, bright[0], bright[1]], cube[:, dark[0], dark[1]]
print(f"bright pixel: mean {at_bright.mean():.2e}, std {at_bright.std():.2e}, max / mean {at_bright.max() / at_bright.mean():.1f}")
print(f"dark pixel:   mean {at_dark.mean():.2e}, std {at_dark.std():.2e}, max / mean {at_dark.max() / at_dark.mean():.1f}")

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), layout="constrained")
for ax, values, name in ((axes[0], at_dark, "dark pixel"), (axes[1], at_bright, "bright pixel")):
    ax.hist(values / values.mean(), bins=30, color=ep.style.neutral(0.6))
    ax.axvline(1.0, color=MODEL, ls=":", lw=1)
    ax.set_xlabel("intensity / its mean")
    ax.set_title(name, fontsize=9)
axes[0].set_ylabel("draws")
plt.show()
```

The scatter of a speckle is a fixed share of its light, 0.4 of it at the bright pixel and 1.0 at the dark one. The share
of photon noise falls as an exposure collects more photons, so in a long exposure the speckles are the larger noise,
unless they average out. That is a matter of time. Fast speckles average as
$1/\sqrt{N}$ into a smooth halo, but quasi-static speckles, thermal drift and non-common-path aberrations on
minute-to-hour timescales (Vigan et al. 2022), do not average, and they survive differential imaging. That is why
quasi-static speckle stability, not raw contrast, limits angular differential imaging (Marois et al. 2006;
LOCI: Lafreniere et al. 2007). Using the same draws as independent frames, here is how fast the noise falls when
frames are averaged and how a frozen speckle behaves instead.

```{code-cell} ipython3
Ns = np.unique(np.logspace(0, np.log10(n_mc), 12).astype(int))
resample = np.random.default_rng(5)
resid_fast = np.array(
    [np.std([resample.choice(at_bright, N).mean() for _ in range(400)]) for N in Ns]
)
print(f"noise after averaging {Ns[-1]} independent frames: {resid_fast[-1] / resid_fast[0]:.3f} of one frame")
print(f"1/sqrt(N) = {1 / np.sqrt(Ns[-1]):.3f}")

fig, ax = plt.subplots(figsize=(4.6, 3.2), layout="constrained")
ax.loglog(Ns, resid_fast, "o-", color=MEASURED, label=r"independent frames: $1/\sqrt{N}$")
ax.loglog(Ns, resid_fast[0] / np.sqrt(Ns), color=MODEL, ls=":", lw=1)
ax.axhline(np.std(at_bright), color=ep.style.neutral(0.4), ls="--", lw=1.2, label="frozen: does not average")
ax.set_xlabel("frames combined, N")
ax.set_ylabel("residual speckle noise")
ax.legend(fontsize=8)
plt.show()
```

## Step 8: wavelength separates speckles from planets

A wavefront ripple of $k$ cycles per aperture sits at $k\,\lambda/D$ in angle, so its separation on the sky
grows in proportion to the wavelength. A planet sits at a fixed angle. Let's draw the same scene at three
wavelengths in milliarcseconds: a ripple of 8 nm at $k = 3$, and a planet of contrast $2\times10^{-3}$ placed 110
mas from the star (a toy planet, far brighter than a real one so that it is visible against the speckles).

```{code-cell} ipython3
lams = (450.0, 550.0, 700.0)
planet_mas, planet_contrast, h_chrom, k_chrom = 110.0, 2e-3, 8.0, 3.0
images, speckle_sep = [], []
for lam in lams:
    lod_mas = lam * 1e-9 / DIAM * (180 / np.pi) * 3600e3
    tilt = np.exp(2j * np.pi * (planet_mas / lod_mas) * yg)  # planet at a fixed sky angle, straight up
    star = aperture * np.exp(1j * ripple_phase(h_chrom, k_chrom, wl=lam))
    field = focal_field(star + np.sqrt(planet_contrast) * aperture * tilt)
    images.append(np.abs(field - e_perfect) ** 2)  # an ideal coronagraph removes the perfect star
    speckle_sep.append(k_chrom * lod_mas)
print("wavelength (nm)  lambda/D (mas)  speckle at k lambda/D (mas)  planet (mas)")
for lam, sep in zip(lams, speckle_sep):
    print(f"{lam:14.0f}  {lam * 1e-9 / DIAM * (180 / np.pi) * 3600e3:13.1f}  {sep:27.1f}  {planet_mas:11.1f}")
```

The speckle sits at $k\,\lambda/D$ and the planet at its fixed angle. The images below show what is left when
an ideal coronagraph has removed the star's perfect image: the speckle pair along the horizontal axis and the
planet straight above the center. The rings mark where each speckle and the planet are.

```{code-cell} ipython3
fig, axes = plt.subplots(1, 3, figsize=(8.0, 2.9), layout="constrained", sharey=True)
for ax, lam, img, sep in zip(axes, lams, images, speckle_sep):
    lod_mas = lam * 1e-9 / DIAM * (180 / np.pi) * 3600e3
    im = ax.imshow(
        img,
        origin="lower",
        cmap=hwostyle.cmaps.intensity,
        norm=LogNorm(1e-7, 1e-2),
        extent=[e * lod_mas for e in ext],
        interpolation="none",
    )
    ring = np.linspace(0, 2 * np.pi, 100)
    for sx in (-sep, sep):
        ax.plot(sx + 12 * np.cos(ring), 12 * np.sin(ring), color=STAR_COLOR, lw=1.4)
    ax.plot(12 * np.cos(ring), planet_mas + 12 * np.sin(ring), color=PLANET_COLOR, lw=1.4)
    ax.set_xlim(-160, 160), ax.set_ylim(-160, 160)
    ax.set_title(f"{lam:.0f} nm", fontsize=9)
axes[0].set_ylabel("offset (mas)")
fig.supxlabel("offset (mas)", fontsize=10)
fig.colorbar(im, ax=axes, shrink=0.8, label="contrast")
plt.show()
```

The speckle pair moves outward from 450 nm to 700 nm and the planet stays where it is. Watching a source across
wavelength therefore separates speckles, which march radially, from planets, which stay put: the discriminant an
integral-field spectrograph exploits.

## What you can do now, and the next page

You can write the field behind a coronagraph as a perfect term plus a scattered term, predict the contrast of a
speckle from the size of a wavefront ripple, tell a phase error from one of amplitude by the two speckles of a pair, and
see why pinning and quasi-static drift make speckles worse than photon noise. The wavelength dependence is what
spectral differential imaging uses to pull planets out.

The next page, [The speckle layer in code](speckle_layer_in_code), packages all of this as one linear model,
`E(eps) = E_nom + G eps`, with the closed-form statistics, the modified Rician, and the generator that draws
boiling realizations. The
[architecture page](../explanation/architecture) places that layer in the wider stack, and the `tiptilt` control
library turns it into a dark-hole loop.

## References

- Racine et al. 1999: Speckle noise and the detection of faint companions.
- Fitzgerald and Graham 2006: Speckle statistics in adaptively corrected images.
- Marois et al. 2006: Angular differential imaging.
- Lafreniere et al. 2007: LOCI PSF subtraction.
- Pueyo et al. 2009: Optimal dark-hole generation via two deformable mirrors.
- Pogorelyuk and Kasdin 2019: Dark-hole maintenance under speckle drift.
- Vigan et al. 2022: Temporal stability of non-common-path aberrations on sky.
