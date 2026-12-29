---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Cross-band speckle statistics in code

[The cross-band statistics page](../explanation/cross-band-statistics)
derives the joint law that governs a chromatic `SpeckleProcess`: every
wavelength channel is driven by the same real mode vector, so the channels
form a joint complex Gaussian field. Its pseudo-covariance is the mean
product of two centered field values without conjugating either one.
A nonzero pseudo-covariance makes the field improper. Impropriety measures
its magnitude divided by the product of the two rms field fluctuations.
The heterodyne term comes from interference with the nominal field.
$N_\mathrm{eff}$ counts the effective number of independent channels from
the spread of the intensity covariance eigenvalues. This page builds a small chromatic process and
drives `cross_band_moments`, its derived views and `joint_covariance` end to
end, checking the numbers against the closed forms as it goes. At the end it
compares a nominal field held fixed across the band with one scaled like $G$,
which the page builds by hand.

Notation follows the theory page: $x = (r, \lambda)$ for a pixel-wavelength
pair, $\Gamma_{ij}$ and $P_{ij}$ for the covariance and pseudo-covariance
kernels, and $\rho_{ij}$ for the band-pair correlation.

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
import matplotlib.pyplot as plt
import numpy as np
from optixstuff import FocalResponse, SimplePupil
from optixstuff.grids import PixelGrid
from optixstuff.spectral import Band, Quadrature
from priorities import Process

from physicaloptix import (
    Field,
    Fraunhofer,
    OpticalPath,
    PlaneKind,
    SpeckleProcess,
    Stage,
    broadcast_to_spectrum,
    fourier_dm_basis,
    linearize,
    stats,
)
from physicaloptix.coatings import thickness_kernel

jax.config.update("jax_enable_x64", True)  # deep contrast and small rho gaps need it
hwostyle.use("light")
MEASURED, MODEL = hwostyle.roles.measured, hwostyle.roles.model

primary = SimplePupil(circumscribed_diameter_m=1.0, collecting_area_m2=np.pi / 4)
NPUP, NFOC, PSCALE = 48, 96, 0.25  # small grids so the page runs quickly
band = Band(480.0, 650.0)
WLS = jnp.linspace(band.low_nm, band.high_nm, 8)
spectrum = Quadrature((band,), WLS[None], jnp.full((1, 8), band.width_nm / 8))
WL0 = float(WLS[0])

pupil = PixelGrid.pupil(NPUP)
focal = PixelGrid.focal(NFOC, PSCALE, primary.frame(WL0))
x = np.asarray(pupil.coordinates().x[0])
xg, yg = np.meshgrid(x, x)
aperture = ((xg**2 + yg**2) <= 0.25).astype(complex)
flat = Field(data=jnp.asarray(aperture), grid=pupil, plane=PlaneKind.PUPIL)

chromatic_field = broadcast_to_spectrum(flat, spectrum)
path = OpticalPath(stages=(Stage("sci", Fraunhofer(grid_in=pupil, grid_out=focal)),))

# a band-limited control basis over the 2-4 lambda/D annulus
basis = fourier_dm_basis(pupil, n_actuators=8, k_min=2.0, k_max=4.0, rms_nm=1.0)
print(f"basis modes: {basis.n_modes}, wavelengths (nm): {np.round(np.asarray(WLS), 1).tolist()}")
```

## The achromatic baseline

`linearize` accepts `wavelengths_nm` directly and builds the full per-band
stack in one call: `e_nom` becomes `(w, y, x)` and `G` becomes `(w, m, y, x)`,
with the default per-mode dispersion `i 2 pi / lambda` (the OPD law) at every
wavelength. Because the telescope here is achromatic and the focal grid stays
in native $\lambda/D$ units, this is exactly the achromatic limit the theory
page anchors on: the speckles alone, without a still field, should give $\rho_{ij} \equiv 1$ and
$N_\mathrm{eff} \equiv 1$ where the variance is positive.

`cross_band_moments` requires a chromatic process and raises ValueError on
a monochromatic one. `moments()` requires a monochromatic process and raises
NotImplementedError on a chromatic one. At nonzero `tau_s`, `correlation`,
`n_eff` and `impropriety` raise ValueError. Read `cov_map`, `gamma_pixel_map`
and `p_pixel_map` instead.

```{code-cell} ipython3
lin = linearize(path, chromatic_field, basis, wavelengths_nm=WLS)
print(f"e_nom {lin.response.e_nom.shape}, G {lin.response.G.shape}")

def halo_of(process):
    """The speckles alone, without the still light that they interfere with."""
    still = process.response.e_nom
    return eqx.tree_at(lambda p: p.response.e_nom, process, jnp.zeros_like(still))


proc = halo_of(lin.to_speckle_process(decorr_hours=2.0, total_rms=5.0))
cbm = proc.cross_band_moments()
rho = np.asarray(cbm.correlation())
n_eff = np.asarray(cbm.n_eff())
print(f"rho range:   [{rho.min():.9f}, {rho.max():.9f}]")
print(f"n_eff range: [{n_eff.min():.9f}, {n_eff.max():.9f}]")

mask = np.asarray(
    stats.dark_zone_mask(
        focal, inner_working_angle_lod=2.0, outer_working_angle_lod=4.0
    )
)
print(f"dark-zone pixels in the controlled annulus: {int(mask.sum())}")
```

## A genuinely chromatic element

With the nominal field set to zero, one shared dispersion curve scales
every speckle intensity by the same wavelength-dependent factor. Two
different curves can decorrelate the bands. For example, when a beam
sees a coating, some spatial content responds through the plain
OPD-to-phase law, some through what the coating does when a layer is too thick. `linearize`
exposes exactly this through its `dispersion` keyword, a `(m, w)` table of
per-mode complex factors that overrides the default. We build one here: half
the modes keep the OPD law, and half take the derivative of the logarithm of a small quarter-wave
coating stack's complex reflection with respect to layer thickness
(`coatings.thickness_kernel`), rescaled to a comparable magnitude so neither
channel trivially dominates. The two curves are drawn first: the OPD law falls as $1/\lambda$ and is a pure
imaginary number, and the coating's response has its own magnitude trend and a phase of its own.

```{code-cell} ipython3
m = basis.n_modes
n_h, n_l = 2.35, 1.45  # a simple high/low index pair (titania/silica-like)
d_h, d_l = 550.0 / (4.0 * n_h), 550.0 / (4.0 * n_l)  # quarter-wave at 550 nm
indices = [n_h, n_l] * 4
thicknesses = [d_h, d_l] * 4
coat = thickness_kernel(WLS, indices, thicknesses, 0, output="r", n_substrate=1.50)
opd_factor = 1j * 2.0 * jnp.pi / WLS
scale = float(jnp.abs(opd_factor).mean() / jnp.abs(coat).mean())

half = m // 2
dispersion = jnp.zeros((m, WLS.shape[0]), dtype=complex)
dispersion = dispersion.at[:half].set(
    jnp.broadcast_to(opd_factor, (half, WLS.shape[0]))
)
dispersion = dispersion.at[half:].set(
    jnp.broadcast_to(coat * scale, (m - half, WLS.shape[0]))
)

fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6), layout="constrained")
opd_curve, coat_curve = np.asarray(opd_factor), np.asarray(coat * scale)
axes[0].plot(np.asarray(WLS), np.abs(opd_curve) / np.abs(opd_curve).mean(), "o-", color=ep.style.neutral(0.5), label="OPD law")
axes[0].plot(np.asarray(WLS), np.abs(coat_curve) / np.abs(coat_curve).mean(), "s-", color=MEASURED, label="coating kernel")
axes[0].set_xlabel("wavelength (nm)")
axes[0].set_ylabel("magnitude / its mean")
axes[0].legend(fontsize=8)
axes[1].plot(np.asarray(WLS), np.degrees(np.angle(opd_curve)), "o-", color=ep.style.neutral(0.5), label="OPD law")
axes[1].plot(np.asarray(WLS), np.degrees(np.angle(coat_curve)), "s-", color=MEASURED, label="coating kernel")
axes[1].set_xlabel("wavelength (nm)")
axes[1].set_ylabel("phase (degrees)")
plt.show()

lin2 = linearize(
    path, chromatic_field, basis, wavelengths_nm=WLS, dispersion=dispersion
)
proc2 = halo_of(lin2.to_speckle_process(decorr_hours=2.0, total_rms=5.0))
cbm2 = proc2.cross_band_moments()
rho2 = np.asarray(cbm2.correlation())

ys, xs = np.nonzero(mask)
py, px = ys[len(ys) // 2], xs[len(ys) // 2]  # one representative dark-zone pixel
py, px = int(py), int(px)
print(f"sample pixel {(py, px)}, rho(lam_0, lam):\n{np.round(rho2[0, :, py, px], 5).tolist()}")
```

Mixing the two dispersion curves genuinely decorrelates the bands, by up to a
tenth of a percent at this pixel, and it is non-stationary: the drop
from $\lambda_0$ is not a function of $|\lambda - \lambda_0|$ alone. The
matrix on the left is $\rho(\lambda_i, \lambda_j)$ at the sample pixel; the
curve on the right is one row of it.

```{code-cell} ipython3
fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), layout="constrained")
im = axes[0].imshow(
    rho2[:, :, py, px], origin="lower", cmap="viridis", vmin=0.998, vmax=1.0
)
axes[0].set_title(r"$\rho(\lambda_i, \lambda_j)$ at the sample pixel", fontsize=9)
axes[0].set_xlabel("channel j"), axes[0].set_ylabel("channel i")
fig.colorbar(im, ax=axes[0])
axes[1].plot(np.asarray(WLS), rho2[0, :, py, px], "o-", color=MEASURED)
axes[1].set_xlabel("wavelength [nm]")
axes[1].set_ylabel(r"$\rho(\lambda_0, \lambda)$")
axes[1].set_title("decorrelation from the reference band", fontsize=9)
plt.show()
```

## Effective channels and impropriety

$N_\mathrm{eff}$ measures how much independent information the second curve adds.
Here the first half of the modes follows the OPD law and the second
half follows the coating curve. Equal rms in the cosine and sine modes
alone does not guarantee cancellation of the pseudo-covariance.
Compare the measured impropriety in the dark zone with that near the peak.

```{code-cell} ipython3
n_eff2 = np.asarray(cbm2.n_eff())
eta2 = np.asarray(cbm2.impropriety())
off = ~np.eye(WLS.shape[0], dtype=bool)

print(f"n_eff in the dark zone: {n_eff2[mask].min():.3f} to {n_eff2[mask].max():.3f}")
print(f"ceiling m(m+3)/2 for m = {int(m)} modes: {int(m * (m + 3) // 2)}")
print(f"impropriety median in the dark zone: {np.median(eta2[off][:, mask]):.4f}")

core = np.unravel_index(
    np.abs(np.asarray(lin2.response.e_nom[0])).argmax(), lin2.response.e_nom.shape[1:]
)
core = (int(core[0]), int(core[1]))
print(f"impropriety at the exact PSF core {core}: {eta2[off][:, core[0], core[1]].mean():.4f}")
```

The covariance rank is at most $m(m+3)/2$ for $m$ control modes.
Here the wavelengths differ by a
smooth rescaling of one set of modes, so $N_\mathrm{eff}$ stays close to 1. The
three maps below show where the cross-band structure lives, for the first and
last channels.

```{code-cell} ipython3
ext = 5.0
n = lin2.response.e_nom.shape[-1]
half = n * PSCALE / 2
maps = [
    ("correlation", rho2[0, -1], "viridis"),
    ("effective channels", n_eff2, "cividis"),
    ("impropriety", eta2[0, -1], "magma"),
]
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), layout="constrained")
for ax, (name, img, cm) in zip(axes, maps):
    im = ax.imshow(
        img, origin="lower", extent=[-half, half, -half, half],
        cmap=cm,
    )
    ax.set_xlim(-ext, ext)
    ax.set_ylim(-ext, ext)
    ax.set_title(name, fontsize=9)
    ax.set_xlabel(r"$x$ ($\lambda/D$)")
    fig.colorbar(im, ax=ax, shrink=0.8)
axes[0].set_ylabel(r"$y$ ($\lambda/D$)")
plt.show()
```

## The full spatio-spectral covariance

`joint_covariance` returns the complete `(band, pixel) x (band, pixel)`
object over a chosen pixel set; the per-pixel maps above are its
coincident-pixel diagonal. The set is a concrete boolean mask of the
focal-grid shape with at most 4096 / w pixels for w channels, and the process
must be chromatic; otherwise the call raises ValueError. The mask is read on
the host, so the call cannot be jitted. Checking that identity on two dark-zone pixels
confirms the two routes, one einsum path over all pixels at once, a
second over a selected few, agree exactly.

```{code-cell} ipython3
small_mask = np.zeros(mask.shape, dtype=bool)
small_mask[py, px] = True
small_mask[ys[len(ys) // 3], xs[len(ys) // 3]] = True

joint = np.asarray(proc2.joint_covariance(jnp.asarray(small_mask)))
cov_map = np.asarray(cbm2.cov_map)
for k, (yy, xx) in enumerate(zip(*np.nonzero(small_mask))):
    diff = np.abs(joint[:, k, :, k] - cov_map[:, :, yy, xx]).max()
    print(f"pixel {k} at {(int(yy), int(xx))}: max diff between the two routes = {diff:.2e}")
```

## A nominal field fixed across the band, closed form vs code

[The theory page](../explanation/cross-band-statistics) derives that a
frozen-field construction, which holds `E_nom` fixed across
channels, strictly decorrelates bands where the speckles interfere with it:
with $c_i = \lambda_0/\lambda_i$, a heterodyne weight $K_1$, and a
speckle-only weight $K_2$ at the reference band,

$$
\rho_{ij} = \frac{c_i c_j K_2 + K_1}{\sqrt{(c_i^2 K_2 + K_1)(c_j^2 K_2 + K_1)}}.
$$

We rebuild a monochromatic linearization at $\lambda_0$, stack it two ways,
the frozen field and the field scaled by $c_i$ like $G$, and compare the coded
$\rho$ against this closed form evaluated from the monochromatic `moments()`
output at the same pixel.

```{code-cell} ipython3
lin0 = linearize(path, flat, basis, wavelength_nm=WL0)
per_mode_rms = jnp.full((basis.n_modes,), 5.0 / jnp.sqrt(basis.n_modes))

factors = WL0 / WLS
g_stack = factors[:, None, None, None] * lin0.response.G
e_frozen = jnp.broadcast_to(lin0.response.e_nom[0], (WLS.size, *lin0.response.e_nom[0].shape))
e_scaled = factors[:, None, None] * lin0.response.e_nom

frozen = FocalResponse(
    e_frozen, g_stack, lin0.response.grid, jnp.broadcast_to(lin0.response.input_energy, WLS.shape),
    wavelengths_nm=WLS, wavelength_law=None
)
scaled = FocalResponse(
    e_scaled, g_stack, lin0.response.grid, jnp.broadcast_to(lin0.response.input_energy, WLS.shape),
    wavelengths_nm=WLS, wavelength_law=None
)
drift = Process.from_knee(frozen.names, per_mode_rms, 1e-3)
proc_frozen, proc_scaled = SpeckleProcess(frozen, drift), SpeckleProcess(scaled, drift)
rho_f = np.asarray(proc_frozen.cross_band_moments().correlation())
rho_s = np.asarray(proc_scaled.cross_band_moments().correlation())

mono = lin0.to_speckle_process(per_mode_rms=per_mode_rms, knee_hz=1e-3)
mm = mono.moments()
e_pixel, _ = mono.response.per_pixel()
K1 = 4.0 * np.abs(np.asarray(e_pixel)[0]) ** 2 * np.asarray(mm.var_x_pixel_map)
K2 = np.asarray(mm.gamma_pixel_map) ** 2 + np.abs(np.asarray(mm.p_pixel_map)) ** 2
c = WL0 / np.asarray(WLS)
pred = (c[0] * c[-1] * K2[py, px] + K1[py, px]) / np.sqrt(
    (c[0] ** 2 * K2[py, px] + K1[py, px]) * (c[-1] ** 2 * K2[py, px] + K1[py, px])
)

print(f"frozen E_nom:  coded rho(lam_0, lam_last) = {rho_f[0, -1, py, px]:.6f}")
print(f"closed form:   predicted rho(lam_0, lam_last) = {pred:.6f}")
print(f"scaled E_nom: coded rho(lam_0, lam_last) = {rho_s[0, -1, py, px]:.6f}")

fig, ax = plt.subplots(figsize=(5.5, 4))
ax.plot(np.asarray(WLS), rho_f[0, :, py, px], "o-", label="frozen E_nom")
ax.plot(np.asarray(WLS), rho_s[0, :, py, px], "s--", label="scaled E_nom")
ax.set_xlabel("wavelength [nm]")
ax.set_ylabel(r"$\rho(\lambda_0, \lambda)$")
ax.set_title("a fixed nominal field, and one scaled like $G$")
ax.legend()
plt.show()
```

Which of the two curves describes an instrument depends on the source of
its still light. The closed form and
the coded output agree to the digits printed, and the
scaled `E_nom` gives $\rho \equiv 1$ exactly. `linearize` stores the nominal
field that the path gives in each channel. On this achromatic path that field
is the same in every channel, as the frozen one is, so the still light of
`lin` decorrelates the bands too. The hand-scaled field models the first-order
contribution of a static OPD error in the absence of other still light.

## What you can do now, and the next page

- `linearize(..., wavelengths_nm=...)` builds the full chromatic `(E_nom, G)`
  stack in one call, with an optional `dispersion` table standing in for the
  default OPD law: this is how a genuinely chromatic element such as a
  coating enters the model.
- For the speckles alone, a shared dispersion curve preserves correlation.
  Mixing two curves can decorrelate bands. Here the resulting
  $\rho(\lambda_i, \lambda_j)$ is non-stationary, as the closed form predicts.
- `n_eff` and `impropriety` are pixel-dependent diagnostics: the mixed
  example gives small impropriety in the dark zone and larger values near
  the core.
- `joint_covariance` and `cross_band_moments` are two views of the same
  object, verified to agree on their shared coincident-pixel diagonal.
- A nominal field that is the same in every channel, which is what `linearize`
  gives on an achromatic path, decorrelates bands where the speckles interfere
  with it, exactly as the closed form predicts. A nominal field that scales like
  `G` does not.

You can now build a chromatic speckle process, read its correlation,
effective-channel and impropriety maps, and check them against the closed form.
The next page, [the cross-band statistics explanation](../explanation/cross-band-statistics),
derives every number met here from a worked two-channel instance.
