---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Wavefront error and elements

A coronagraph that is perfect on paper nulls a perfectly flat wavefront. A real telescope never delivers
one: its mirrors are figured to a few nanometers, they warm and flex, and every deviation scatters a little
starlight into the dark region where we look for planets. How much error can a coronagraph take before the
scattered light is brighter than an Earth twin? To answer that we need a way to write a wavefront down,
a way to apply it to a field, and a way to see where the light goes.

In physicaloptix both wavefront error and wavefront control enter a path the same way: as a
{class}`~physicaloptix.PhaseScreen` built over a {class}`~physicaloptix.ModeBasis`, which represents a wavefront
as a fixed set of mode shapes $B_m$ (each in nanometers of optical path) scaled by coefficients $a_m$,

$$\mathrm{OPD}(\mathbf{u}) = \sum_m a_m\,B_m(\mathbf{u}), \qquad
\phi(\mathbf{u}) = \frac{2\pi}{\lambda}\,\mathrm{OPD}(\mathbf{u}).$$

This page builds mode bases, turns them into wavefront error, follows the error into an image, and ends on a
coronagraph whose null is lifted to a speckle floor. The next page,
[Speckles from first principles](speckles_from_first_principles), explains why the floor has the size it does.

```{code-cell} ipython3
:tags: [remove-cell]
import matplotlib

matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
```

## The setup

The telescope here is a toy: a clear circular aperture of diameter $D = 1$ m observed at $\lambda = 500$ nm,
so one $\lambda/D$ is about 103 milliarcseconds. The pupil is sampled on 128 pixels across one diameter and the
focal plane on 0.15 $\lambda/D$ per pixel. The aperture edge is antialiased by averaging 4 by 4 sub-pixel samples
in every pixel. A hard-edged mask staircases the circle, and the staircase scatters light of its own; the
perfect-wavefront curve at the end of the page would sit at the staircase's floor instead of the grid's.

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
from optixstuff.grids import Image, Measure, PixelGrid
from optixstuff.radial import radial_profile

from physicaloptix import (
    Field,
    Fraunhofer,
    MultiScaleVortex,
    OpticalPath,
    PhaseScreen,
    PlaneKind,
    Stage,
    fourier_dm_basis,
    zernike_basis,
)
from physicaloptix.elements import SampledOptic

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")

D_M, WL = 1.0, 500.0  # aperture diameter [m], wavelength [nm]
NPUP, NFOC, PSCALE = 128, 200, 0.15
primary = SimplePupil(circumscribed_diameter_m=D_M, collecting_area_m2=np.pi * D_M**2 / 4)
pupil = PixelGrid.pupil(NPUP)
focal = PixelGrid.focal(NFOC, PSCALE, primary.frame(WL))

u = np.asarray(pupil.coordinates().x[0])
ug, vg = np.meshgrid(u, u)
offsets = ((np.arange(4) + 0.5) / 4 - 0.5) * pupil.step
coverage = sum(
    ((ug + ox) ** 2 + (vg + oy) ** 2 <= 0.25) for oy in offsets for ox in offsets
)
aperture = (coverage / 16.0).astype(complex)
ap_mask = np.abs(aperture) > 0.5
flat = Field(data=jnp.asarray(aperture), grid=pupil, plane=PlaneKind.PUPIL)

ext = focal.extent()
sci = Stage("sci", Fraunhofer(grid_in=pupil, grid_out=focal))
tele = OpticalPath(stages=(sci,))
airy = tele.propagate(flat)[0]
peak_flat = float(np.max(np.abs(np.asarray(airy.data)) ** 2))
lod_mas = WL * 1e-9 / D_M * (180 / np.pi) * 3600e3
print(f"lambda/D = {lod_mas:.0f} mas at {WL:.0f} nm and D = {D_M:.0f} m")
print(f"pupil {pupil.shape} pixels, step {pupil.step:.4f} D; focal {focal.shape} pixels, step {PSCALE} lambda/D")
```

The only number we divide by in the contrast maps below is `peak_flat`, the brightest pixel of this perfect
telescope's image. A map in units of that peak reads directly as a contrast.

## A mode and the image it makes

{func}`~physicaloptix.zernike_basis` builds the classical low-order aberrations (defocus, astigmatism,
coma, and on up), each scaled so that a coefficient of 1 is one nanometer of root-mean-square (rms) wavefront
error over the full disk. A mode does not end at the rim, where the light does, so we mask the maps that we
draw. We put 60 nm of one mode at a time on the aperture and look at the image. Defocus
spreads a symmetric blur, astigmatism makes a cross, coma throws a one-sided flare, and trefoil a three-lobed
star.

```{code-cell} ipython3
zern = zernike_basis(pupil, 10, rms_nm=1.0)
show = {"defocus": 3, "astigmatism": 4, "coma": 6, "trefoil": 8}
print(f"{zern.n_modes} modes, B shape {tuple(zern.B.shape)} (mode, y, x), unit nm per unit coefficient")


def with_coeffs(basis, coeffs):
    return eqx.tree_at(lambda b: b.coeffs, basis, jnp.asarray(coeffs))


def image_of(basis, coeffs):
    """Contrast image of the clear aperture with the wavefront error `coeffs @ B`."""
    screen = PhaseScreen(with_coeffs(basis, coeffs), pupil, wavelength_nm=WL)
    out, _ = OpticalPath(stages=(Stage("wfe", screen), sci)).propagate(flat)
    return np.abs(np.asarray(out.data)) ** 2 / peak_flat


fig, axes = plt.subplots(2, 4, figsize=(8.0, 4.4), layout="constrained")
for col, (name, j) in enumerate(show.items()):
    coeffs = np.zeros(zern.n_modes)
    coeffs[j] = 60.0
    mode_map = np.where(ap_mask, 60.0 * np.asarray(zern.B[j]), np.nan)
    pm = axes[0, col].imshow(mode_map, origin="lower", cmap="RdBu_r", vmin=-150, vmax=150)
    axes[0, col].set_title(name, fontsize=9)
    fm = axes[1, col].imshow(
        image_of(zern, coeffs),
        origin="lower",
        cmap=hwostyle.cmaps.intensity,
        norm=LogNorm(1e-4, 1),
        extent=ext,
        interpolation="none",
    )
    axes[1, col].set_xlim(-8, 8), axes[1, col].set_ylim(-8, 8)
    axes[0, col].set_xticks([]), axes[0, col].set_yticks([])
    if col:
        axes[1, col].set_yticklabels([])
    axes[1, col].set_xlabel(r"$\lambda/D$")
axes[0, 0].set_ylabel("pupil")
axes[1, 0].set_ylabel(r"focal ($\lambda/D$)")
fig.colorbar(pm, ax=axes[0], shrink=0.8, label="optical path (nm)")
fig.colorbar(fm, ax=axes[1], shrink=0.8, label="contrast to the perfect peak")
plt.show()
```

## From a budget of modes to a wavefront

A realistic wavefront is a sum of many modes. Because each Zernike here carries one nanometer of rms per unit
coefficient and the modes are orthogonal over the aperture, the coefficient vector is directly a per-mode
error budget, and the total wavefront error adds in quadrature,

$$\sigma = \sqrt{\textstyle\sum_m a_m^2}.$$

Let's draw random coefficients, drop piston and tilt (which do not blur the image), scale the vector
to a 30 nm total, and check the sum rule against the rms of the map itself.

```{code-cell} ipython3
rng = np.random.default_rng(1)
coeffs = rng.standard_normal(zern.n_modes)
coeffs[:3] = 0.0  # drop piston and tilt
coeffs *= 30.0 / np.sqrt(np.sum(coeffs**2))  # scale to 30 nm rms total
opd = np.einsum("m,mij->ij", coeffs, np.asarray(zern.B))
sigma_sum = float(np.sqrt(np.sum(coeffs**2)))
sigma_map = float(np.sqrt(np.mean(opd[ap_mask] ** 2)))
phase_rms = 2 * np.pi * sigma_map / WL
print(f"sigma from the budget   {sigma_sum:.1f} nm")
print(f"sigma from the map      {sigma_map:.1f} nm")
print(f"as a phase at {WL:.0f} nm    {phase_rms:.3f} rad rms")
print(f"peak to valley          {np.ptp(opd[ap_mask]):.0f} nm")
```

The two sigmas agree, so the budget can be read off the coefficients without building the map. At 500 nm the
wavefront is a small phase of a few tenths of a radian, which is the regime where the expansions on the next
pages hold. Here is the map and the budget bar by bar.

```{code-cell} ipython3
fig, axes = plt.subplots(
    1, 2, figsize=(7.0, 3.0), layout="constrained", gridspec_kw={"width_ratios": [1, 1.5]}
)
im = axes[0].imshow(np.where(ap_mask, opd, np.nan), origin="lower", cmap="RdBu_r")
axes[0].set_title(f"wavefront error, {sigma_map:.0f} nm rms", fontsize=9)
axes[0].set_xticks([]), axes[0].set_yticks([])
fig.colorbar(im, ax=axes[0], label="optical path (nm)")
axes[1].bar(np.arange(4, zern.n_modes + 1), np.abs(coeffs[3:]), color=ep.style.neutral(0.5))
axes[1].set_xlabel("Zernike mode (Noll index)")
axes[1].set_ylabel("|coefficient| (nm rms)")
axes[1].set_title("per-mode error budget", fontsize=9)
plt.show()
```

## Wavefront error degrades the image

The Strehl ratio is the peak intensity relative to a perfect wavefront. For small errors it follows the
Marechal approximation,

$$S \approx \exp\!\left[-\left(\frac{2\pi\sigma}{\lambda}\right)^2\right],$$

with $\sigma$ the rms wavefront error. At 60 nm of defocus the exponent is $(2\pi \cdot 60/500)^2$, and the
cell below shows the propagated peak beside it. Sweeping one defocus mode from zero traces the whole curve.

```{code-cell} ipython3
def strehl(sigma_nm):
    c = np.zeros(zern.n_modes)
    c[3] = sigma_nm
    return image_of(zern, c).max()


sigmas = np.linspace(0, 120, 25)  # nm rms of defocus
strehls = np.array([strehl(s) for s in sigmas])
marechal = np.exp(-((2 * np.pi * sigmas / WL) ** 2))
i60 = int(np.argmin(np.abs(sigmas - 60.0)))
print(f"at {sigmas[i60]:.0f} nm: propagated {strehls[i60]:.3f}, Marechal {marechal[i60]:.3f}")
print(f"at {sigmas[-1]:.0f} nm: propagated {strehls[-1]:.3f}, Marechal {marechal[-1]:.3f}")
```

```{code-cell} ipython3
fig, axes = plt.subplots(
    1, 2, figsize=(7.2, 3.0), layout="constrained", gridspec_kw={"width_ratios": [1.4, 1]}
)
axes[0].plot(sigmas, strehls, "o", color=hwostyle.roles.measured, label="propagated peak")
axes[0].plot(sigmas, marechal, "--", color=hwostyle.roles.model, label="Marechal")
axes[0].set_xlabel("defocus (nm rms)")
axes[0].set_ylabel("Strehl ratio")
axes[0].legend(loc="lower left", fontsize=8)
c60 = np.zeros(zern.n_modes)
c60[3] = 60.0
im = axes[1].imshow(
    image_of(zern, c60),
    origin="lower",
    cmap=hwostyle.cmaps.intensity,
    norm=LogNorm(1e-4, 1),
    extent=ext,
    interpolation="none",
)
axes[1].set_xlim(-8, 8), axes[1].set_ylim(-8, 8)
axes[1].set_title("image at 60 nm defocus", fontsize=9)
axes[1].set_xlabel(r"$\lambda/D$")
fig.colorbar(im, ax=axes[1], label="contrast")
plt.show()
```

The propagated peaks follow the curve closely while the error is small and drift from it as the phase approaches
a radian. That is the limit of the approximation, not of the propagation.

## One ripple, one pair of speckles

A single sinusoidal ripple of $k$ cycles across the aperture scatters one pair of speckles to
$\pm k\,\lambda/D$ in the focal plane; the halo a coronagraph must fight is the sum of such pairs over every
spatial frequency in the wavefront error. Let's put a ripple of $h = 8$ nm at $k = 5$ cycles per aperture
on the pupil and compare the brightest speckle with the estimate $(\pi h/\lambda)^2$, which
[the next page](speckles_from_first_principles) derives.

```{code-cell} ipython3
k, h_nm = 5.0, 8.0
ripple = aperture * np.exp(1j * 2 * np.pi * (h_nm * np.cos(2 * np.pi * k * ug)) / WL)
out, _ = tele.propagate(Field(data=jnp.asarray(ripple), grid=pupil, plane=PlaneKind.PUPIL))
img = np.abs(np.asarray(out.data)) ** 2 / peak_flat

xs = (np.arange(NFOC) - (NFOC - 1) / 2) * PSCALE
near_k = np.abs(np.hypot(*np.meshgrid(xs - k, xs))) < 0.5
print(f"brightest speckle near +k   {img[near_k].max():.2e}")
print(f"estimate (pi h / lambda)^2  {(np.pi * h_nm / WL) ** 2:.2e}")

fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1), layout="constrained")
axes[0].imshow(
    np.where(ap_mask, h_nm * np.cos(2 * np.pi * k * ug), np.nan),
    origin="lower",
    cmap="RdBu_r",
    vmin=-10,
    vmax=10,
)
axes[0].set_title(f"pupil: {h_nm:.0f} nm ripple, k = {k:.0f}", fontsize=9)
axes[0].set_xticks([]), axes[0].set_yticks([])
im = axes[1].imshow(
    img,
    origin="lower",
    cmap=hwostyle.cmaps.intensity,
    norm=LogNorm(1e-7, 1),
    extent=ext,
    interpolation="none",
)
axes[1].plot([-k, k], [0, 0], "o", mfc="none", mec=ep.style.neutral(0.9), ms=9)
axes[1].set_xlim(-10, 10), axes[1].set_ylim(-10, 10)
axes[1].set_title(r"focal plane: a pair at $\pm k\,\lambda/D$", fontsize=9)
axes[1].set_xlabel(r"$\lambda/D$")
fig.colorbar(im, ax=axes[1], label="contrast")
plt.show()
```

### How much does each pixel change?

For a small change of field $dE$, the intensity changes by
$2\,\mathrm{Re}(E^* dE)$. At a perfect null this slope vanishes even though
a finite ripple puts light there. Here we draw two sine waves at a time
and find the largest absolute slope for each. The two wavelengths land on
the same sky grid and carry equal weight.

```{code-cell} ipython3
from optixstuff.spectral import Band, Quadrature
from optixstuff.wavefront_error_map import ripple_maps
from physicaloptix import ModeBasis, broadcast_to_spectrum, intensity_columns
from physicaloptix.transforms import AffineFraunhofer

rule = Quadrature.build((Band(480.0, 520.0),), order=2)
light = broadcast_to_spectrum(flat, rule)
sky = PixelGrid.regular((41, 41), 0.03, "arcsec")
focus = AffineFraunhofer(pupil, sky, D_M)
path = OpticalPath((Stage("focus", focus),))
for frequencies in ([[2., 0.], [3., 0.]], [[4., 0.], [5., 0.]]):
    maps_nm = ripple_maps((u * D_M, u * D_M), np.array(frequencies),
                          jnp.zeros((2, 2)), jnp.eye(2))
    batch = ModeBasis(maps_nm, jnp.zeros(2))
    slopes = intensity_columns(path, light, batch, stage="focus", weights=[0.5, 0.5])
    print(jnp.max(jnp.abs(slopes), axis=(1, 2)))
```

Each result has units of power per square arcsecond per nm. Supply the
full weights, including any spectral and exposure factors. A linear detector
can read each batch after the sum. For a nonlinear read, apply its derivative
at the nominal charge.

Draw a basis in the coordinates immediately before the named stage.
For a fractional change **on** an `AngularMask`, pass a function in place of
the basis. It receives the mask's x and y axes in arcseconds and the
wavelength in nm. For example, `lambda x, y, nm: ((x**2 + y**2) < 0.1**2)[None]`
scales the transmitted field inside a disk of radius 0.1 arcsec. Opaque
samples stay dark. In either case the path takes care of reflections.

## What the control basis can reach

A deformable mirror can only write the spatial frequencies its actuators resolve, and a frequency of $k$ cycles
per aperture lands at $k\,\lambda/D$. So a band-limited basis spanning $k_\mathrm{min}$ to $k_\mathrm{max}$
reaches an annulus of the focal plane, the dark hole it can dig.
{func}`~physicaloptix.fourier_dm_basis` builds exactly that: a cosine and a sine mode for every integer
frequency $(k_x, k_y)$ in the band. Here are three of its modes and the light each one scatters.
The focal panels show $|E - E_0|^2$, the field with the mode minus the field without it, so the bright
core does not hide the speckle pair.

```{code-cell} ipython3
k_min, k_max = 3.0, 9.0
dm = fourier_dm_basis(pupil, n_actuators=20, k_min=k_min, k_max=k_max, rms_nm=1.0)
spec = np.abs(np.fft.fft2(np.asarray(dm.B), axes=(1, 2)))
kidx = np.array([np.unravel_index(s.argmax(), s.shape) for s in spec])
freq = np.fft.fftfreq(NPUP, d=1.0 / NPUP)
mode_k = np.hypot(freq[kidx[:, 0]], freq[kidx[:, 1]])
print(f"{dm.n_modes} modes, cosine and sine pairs, spatial frequencies {mode_k.min():.1f} to {mode_k.max():.1f} cycles per aperture")

e0 = np.asarray(airy.data)
picks = [int(np.argmin(np.abs(mode_k - target) + (np.arange(dm.n_modes) % 2))) for target in (3.0, 5.0, 8.0)]
fig, axes = plt.subplots(2, 3, figsize=(6.4, 4.4), layout="constrained")
for col, m in enumerate(picks):
    c = np.zeros(dm.n_modes)
    c[m] = 5.0  # 5 nm of this one mode
    screen = PhaseScreen(with_coeffs(dm, c), pupil, wavelength_nm=WL)
    e1 = np.asarray(OpticalPath(stages=(Stage("wfe", screen), sci)).propagate(flat)[0].data)
    scattered = np.abs(e1 - e0) ** 2 / peak_flat
    pm = axes[0, col].imshow(
        np.where(ap_mask, 5.0 * np.asarray(dm.B[m]), np.nan), origin="lower", cmap="RdBu_r", vmin=-9, vmax=9
    )
    axes[0, col].set_title(f"k = {mode_k[m]:.1f}", fontsize=9)
    axes[0, col].set_xticks([]), axes[0, col].set_yticks([])
    fm = axes[1, col].imshow(
        scattered, origin="lower", cmap=hwostyle.cmaps.intensity, norm=LogNorm(1e-8, 1e-4), extent=ext, interpolation="none"
    )
    axes[1, col].set_xlim(-12, 12), axes[1, col].set_ylim(-12, 12)
    axes[1, col].set_xlabel(r"$\lambda/D$")
    if col:
        axes[1, col].set_yticklabels([])
axes[0, 0].set_ylabel("pupil")
axes[1, 0].set_ylabel(r"focal ($\lambda/D$)")
fig.colorbar(pm, ax=axes[0], shrink=0.8, label="optical path (nm)")
fig.colorbar(fm, ax=axes[1], shrink=0.8, label="scattered contrast")
plt.show()
```

Each mode makes its pair of speckles at its own radius. All the modes together tile the annulus.
Let's add up the scattered light of every mode, each driven with the same amplitude, to see the region the
whole basis reaches.

```{code-cell} ipython3
reach = np.zeros((NFOC, NFOC))
for m in range(dm.n_modes):
    c = np.zeros(dm.n_modes)
    c[m] = 1.0
    screen = PhaseScreen(with_coeffs(dm, c), pupil, wavelength_nm=WL)
    e1 = np.asarray(OpticalPath(stages=(Stage("wfe", screen), sci)).propagate(flat)[0].data)
    reach += np.abs(e1 - e0) ** 2 / peak_flat

fig, ax = plt.subplots(figsize=(4.0, 3.6), layout="constrained")
im = ax.imshow(
    np.maximum(reach, 1e-12), origin="lower", cmap=hwostyle.cmaps.intensity, norm=LogNorm(reach.max() * 1e-3, reach.max()),
    extent=ext, interpolation="none"
)
for radius in (k_min, k_max):
    ax.add_patch(plt.Circle((0, 0), radius, fill=False, color=ep.style.neutral(0.9), ls=":", lw=1))
ax.set_xlim(-14, 14), ax.set_ylim(-14, 14)
ax.set_xlabel(r"$\lambda/D$"), ax.set_ylabel(r"$\lambda/D$")
fig.colorbar(im, ax=ax, shrink=0.8, label="summed scattered contrast")
plt.show()
```

The dotted circles are $k_\mathrm{min}$ and $k_\mathrm{max}$. The light the basis can move fills the annulus
between them evenly and falls off outside it. Choosing the band is a control design decision; the correction loop that drives it lives in the `tiptilt` library, which consumes
these same `PhaseScreen` and `ModeBasis` elements.

## The coronagraph floor

Now let's feed a few nanometers of multi-mode error to a vortex coronagraph. We use a charge-6
{class}`~physicaloptix.MultiScaleVortex` and a circular Lyot stop of radius 0.45 $D$, and compare against the
same coronagraph with a flat wavefront. The error is 2 nm rms spread over the Fourier modes of the 14-actuator
mirror between 2 and 7 cycles per aperture. The call below asks for `k_max=8.0`, and `fourier_dm_basis` clamps
it to the mirror's Nyquist limit of 14 / 2 = 7.

```{code-cell} ipython3
vortex = MultiScaleVortex.build(charge=6, npup=NPUP, q=64, scaling_factor=4, window_size=16)
lyot = SampledOptic(
    transmission=jnp.asarray(((ug**2 + vg**2) <= 0.45**2).astype(float)),
    grid=pupil,
    plane=PlaneKind.PUPIL,
)
fourier = fourier_dm_basis(pupil, n_actuators=14, k_min=2.0, k_max=8.0)
err = rng.standard_normal(fourier.n_modes)
SIGMA_NM = 2.0
err *= SIGMA_NM / np.sqrt(np.sum(err**2))
err_screen = PhaseScreen(with_coeffs(fourier, err), pupil, wavelength_nm=WL)


def coro(pre):
    return OpticalPath(stages=(*pre, Stage("vortex", vortex), Stage("lyot", lyot), sci))


perfect = np.abs(np.asarray(coro(()).propagate(flat)[0].data)) ** 2 / peak_flat
aberr = np.abs(np.asarray(coro((Stage("wfe", err_screen),)).propagate(flat)[0].data)) ** 2 / peak_flat
r_grid = np.hypot(*np.meshgrid(xs, xs))
band = (r_grid > 2.0) & (r_grid < 8.0)
print(f"mean contrast, 2 to 8 lambda/D, flat wavefront   {perfect[band].mean():.1e}")
print(f"mean contrast, 2 to 8 lambda/D, {SIGMA_NM:.0f} nm rms error  {aberr[band].mean():.1e}")
print(f"ratio {aberr[band].mean() / perfect[band].mean():.0f}")
```

The flat wavefront is nulled to about $10^{-9}$ of the peak, which is the floor of this grid and not of the
coronagraph (a finer grid goes deeper). The aberrated field sits more than three decades above it. We can
estimate that without the propagation. A wavefront of rms $\sigma$ scatters a fraction $(2\pi\sigma/\lambda)^2$
of the starlight out of the core. The light of the whole perfect image is its peak times $4/\pi\,(\lambda/D)^2$,
and the scattered light lands in the annulus the basis spans, 2 to 7 $\lambda/D$. That annulus lies inside the
2 to 8 $\lambda/D$ annulus we average over, so the estimate divides by the area of the wider one.

```{code-cell} ipython3
scattered_fraction = (2 * np.pi * SIGMA_NM / WL) ** 2
annulus_area = np.pi * (8.0**2 - 2.0**2)  # (lambda/D)^2
estimate = scattered_fraction * (4 / np.pi) / annulus_area
print(f"scattered fraction (2 pi sigma / lambda)^2  {scattered_fraction:.2e}")
print(f"annulus area                                {annulus_area:.0f} (lambda/D)^2")
print(f"estimated mean contrast                     {estimate:.1e}")
print(f"propagated mean contrast                    {aberr[band].mean():.1e}")
print(f"estimate / propagated                       {estimate / aberr[band].mean():.1f}")
```

The estimate lands within a factor of about two of the propagated value, which is all it can promise: it
ignores the light the Lyot stop removes and the uneven way a random draw fills the annulus. Here are both
curves, azimuthally averaged, beside the aberrated focal plane.

```{code-cell} ipython3
edges = PSCALE * np.arange(NFOC + 1)
profiles = [
    radial_profile(Image(values, focal, (), Measure.intensive(), "contrast"), edges=edges)
    for values in (perfect, aberr)
]
(rr, perfect_mean, _), (_, aberr_mean, _) = profiles

fig, axes = plt.subplots(
    1, 2, figsize=(7.4, 3.2), layout="constrained", gridspec_kw={"width_ratios": [1.3, 1]}
)
axes[0].semilogy(rr, perfect_mean, color=ep.style.neutral(0.5), label="flat wavefront")
axes[0].semilogy(rr, aberr_mean, color=hwostyle.roles.measured, label=f"{SIGMA_NM:.0f} nm rms error")
axes[0].axhline(estimate, color=hwostyle.roles.model, ls=":", lw=1, label="estimate")
axes[0].axvspan(2, 8, color=ep.style.neutral(0.9), alpha=0.15, lw=0)
axes[0].set_xlim(0, 12), axes[0].set_ylim(1e-11, 1e-3)
axes[0].set_xlabel(r"separation ($\lambda/D$)")
axes[0].set_ylabel("azimuthal mean contrast")
axes[0].legend(fontsize=8)
im = axes[1].imshow(
    aberr, origin="lower", cmap=hwostyle.cmaps.intensity, norm=LogNorm(1e-9, 1e-4), extent=ext, interpolation="none"
)
axes[1].set_xlim(-10, 10), axes[1].set_ylim(-10, 10)
axes[1].set_xlabel(r"$\lambda/D$")
axes[1].set_title("aberrated focal plane", fontsize=9)
fig.colorbar(im, ax=axes[1], label="contrast")
plt.show()
```

Inside the shaded band, where the error was put, the aberrated curve climbs far above the flat one. Inside
2 $\lambda/D$ the mask and the Lyot stop hold it down, and beyond 8 $\lambda/D$ it falls as the diffraction wings
of the outermost speckles die away. A focal-plane mask removes the core of the star, not the halo that wavefront
error scatters around it.

## What you can do now, and the next page

You can write a wavefront as a nanometer budget over a mode basis, apply it with a
{class}`~physicaloptix.PhaseScreen`, read its Strehl ratio and its speckles, and predict the level of the
scattered halo to a factor of a few before propagating. Other bases exist for other jobs:
{func}`~physicaloptix.segment_ptt_basis` gives per-segment piston, tip and tilt for the entrance of a segmented primary, and a
`ModeBasis` can hold any set of shapes you supply.

The next page, [Speckles from first principles](speckles_from_first_principles), builds the scattered term one
step at a time and explains why picometers are the currency of high contrast. Closing the loop on a dark hole
with real wavefront sensing is the job of the `tiptilt` library.
