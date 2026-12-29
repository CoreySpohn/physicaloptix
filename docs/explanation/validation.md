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

# Verification and validation

The [source repository](https://github.com/CoreySpohn/physicaloptix) includes the tests.
The bounds below are test tolerances. Values labeled measured describe
individual runs.

## How the evidence is organized

| Tier | Truth source | Where it runs |
|------|-------------|---------------|
| A, code verification | Closed-form physics, mathematical identities, property-based invariants, gradient checks, convergence-order pins | Everywhere: CI, every fresh clone, no data needed |
| B, cross-code benchmark | Independent HCIPy computation | Requires separate reference results |
| C, physical validation | Laboratory or testbed data | Outside the scope of these checks |

The installed package omits the tests. A source checkout without the
reference results runs Tier A and skips Tier B.

## Tier A: analytic anchors

### The Fourier core

The continuous-FT matrix Fourier transform pair is the foundation: its
normalization is what lets multi-scale vortex levels add coherently and gives
absolute photometry.

- **Adjoint identity** $\langle F f, g\rangle_u = \langle f, B g\rangle_x$
  under the grids' integration weights, property-based over random grid shapes
  and samplings (hypothesis), to a relative $10^{-12}$.
- **Parseval and round trip** on complete conjugate grids at $10^{-12}$.
- **The Airy pattern, absolutely.** A gray-edge circular pupil transforms to
  $(\pi/4)\,2J_1(\pi r)/(\pi r)$: the peak matches to a relative $10^{-6}$
  (the absolute area normalization), the full **complex** field profile to a
  relative $3\times10^{-4}$ over $\pm6\,\lambda/D$ (catching phase-convention
  errors intensity comparisons cannot), and 83.8 percent of the energy falls
  inside the first null. The profile error **converges at second order** in
  pupil resolution.
- **Exact Fourier identities.** An anisotropic pupil tilt shifts the focal
  field by exactly the tilt (asserted at $10^{-12}$; a transposed axis cannot
  pass), a sinusoidal phase grating leaves exactly $J_0(a)$ of the on-axis
  amplitude including near-extinction at the Bessel zero $a = 2.4048$, and a
  real even pupil transforms to a real field at roundoff.
- **The sampling gate formula** (`mft_sampling_parameter`) reproduces the
  Nyquist-critical value on FFT-conjugate grids, scales exactly with focal
  extent and with the chromatic blue-end wavelength ratio, and is symmetric in
  its two directions.

The Airy anchor can be run on this page. A clear circular pupil is propagated to the focal plane and compared with
the closed form $(\pi/4)\,2J_1(\pi r)/(\pi r)$; the bound applies to the residual.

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
from optixstuff import SimplePupil
from optixstuff.grids import PixelGrid
from scipy.special import j1

from physicaloptix import Field, Fraunhofer, OpticalPath, PlaneKind, Stage

hwostyle.use("light")
plt.rcParams["figure.constrained_layout.use"] = True

primary = SimplePupil(circumscribed_diameter_m=1.0, collecting_area_m2=np.pi / 4)
pupil = PixelGrid.pupil(256)
x = np.asarray(pupil.coordinates().x[0])
xg, yg = np.meshgrid(x, x)
offsets = ((np.arange(8) + 0.5) / 8 - 0.5) * pupil.step
covered = np.zeros_like(xg)
for oy in offsets:
    for ox in offsets:
        covered += (xg + ox) ** 2 + (yg + oy) ** 2 <= 0.25
aperture = Field(
    data=jnp.asarray((covered / 64).astype(complex)), grid=pupil, plane=PlaneKind.PUPIL
)
focal = PixelGrid.focal(121, 0.1, primary.frame(550.0))
path = OpticalPath(stages=(Stage("sci", Fraunhofer(grid_in=pupil, grid_out=focal)),))
field = np.asarray(path.propagate(aperture)[0].data)

row = field.shape[0] // 2
r = np.abs(np.asarray(focal.coordinates().x[0]))
x_r = np.pi * np.maximum(r, 1e-12)  # the r = 0 sample is the limit 2 J1(x) / x = 1
analytic = (np.pi / 4) * 2 * j1(x_r) / x_r
cut = np.abs(field[row])
err = np.abs(cut - np.abs(analytic))

fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(8.0, 3.2))
ax_a.semilogy(r, cut**2, ".", ms=4, label="propagated")
ax_a.semilogy(np.sort(r), np.abs(analytic[np.argsort(r)]) ** 2, "-", lw=1, label="closed form")
ax_a.set(xlabel=r"$r$ [$\lambda/D$]", ylabel="intensity (absolute)", ylim=(1e-8, 1))
ax_a.legend(fontsize=8)
ax_b.semilogy(r, err / (np.pi / 4), ".", ms=4)
ax_b.set(xlabel=r"$r$ [$\lambda/D$]", ylabel="amplitude error / peak")
print(f"peak amplitude {cut.max():.5f}, pi/4 = {np.pi / 4:.5f}")
print(f"largest amplitude error over the cut, relative to the peak = {err.max() / (np.pi / 4):.1e}")
```

### The vortex coronagraph, from a theorem

An even-charge vortex on an unobstructed circular pupil diffracts all on-axis
light outside the geometric pupil (Mawet et al. 2005; Foo et al. 2005), so
behind an undersized Lyot stop the focal plane is analytically dark; and odd
charges do not null.

- Charges 2, 4, and 6 behind a 0.80 Lyot stop reach a 3-10 $\lambda/D$
  annulus mean contrast below $5\times10^{-12}$ / $10^{-11}$ (measured
  $1.2\text{-}3.3\times10^{-12}$), peak contrast below $2\times10^{-10}$,
  with residual Lyot-plane power around $2\times10^{-6}$ of the incident.
- The **charge-1 negative control** leaks at $5\times10^{-5}$: a
  seven-order-of-magnitude discrimination a ladder or sign regression could
  not survive.
- The charge-2 exterior Lyot field matches the closed form
  $-(R/r)^2 e^{2i\theta}$ in amplitude, phase structure, and global sign.
- The floor is shown to be **aperture-edge representation, not the vortex
  machinery**: it improves by one to two orders when the pupil edge is
  area-supersampled and is flat in the ladder depth.

The deep-null machinery is therefore verified at the $10^{-11}$-contrast
regime in any environment, before any reference data enters.

The theorem makes a prediction that can be run here: behind an undersized Lyot stop (0.8 of the aperture
radius) the annulus from 3 to 10 $\lambda/D$ goes dark as the pupil is resolved better, for every even charge, and
the floor depends on how the aperture edge is represented. The cell measures the annulus mean contrast, relative to
the bare telescope's peak, for charge 6 with a hard-edged pupil mask and with an area-supersampled one at several
resolutions, and adds the odd charge-1 control at one resolution.

```{code-cell} python
from physicaloptix import MultiScaleVortex
from physicaloptix.elements import SampledOptic


def pupil_and_edge(n, supersample):
    grid = PixelGrid.pupil(n)
    xs = np.asarray(grid.coordinates().x[0])
    gx, gy = np.meshgrid(xs, xs)
    if supersample == 1:
        return grid, gx, gy, (gx**2 + gy**2 <= 0.25).astype(float)
    offs = ((np.arange(supersample) + 0.5) / supersample - 0.5) * grid.step
    cover = np.zeros_like(gx)
    for oy in offs:
        for ox in offs:
            cover += (gx + ox) ** 2 + (gy + oy) ** 2 <= 0.25
    return grid, gx, gy, cover / supersample**2


v_focal = PixelGrid.focal(120, 0.2, primary.frame(550.0))
v_r = np.hypot(*np.meshgrid(*(2 * [np.asarray(v_focal.coordinates().x[0])])))
annulus = (v_r > 3) & (v_r < 10)


def annulus_contrast(n, supersample, charge):
    grid, gx, gy, amp = pupil_and_edge(n, supersample)
    fld = Field(data=jnp.asarray(amp.astype(complex)), grid=grid, plane=PlaneKind.PUPIL)
    bare = OpticalPath(stages=(Stage("sci", Fraunhofer(grid_in=grid, grid_out=v_focal)),))
    peak = np.abs(np.asarray(bare.propagate(fld)[0].data)).max() ** 2
    train = OpticalPath(
        stages=(
            Stage("vortex", MultiScaleVortex.build(charge=charge, npup=n, q=64, scaling_factor=4, window_size=16)),
            Stage("lyot", SampledOptic(transmission=jnp.asarray((gx**2 + gy**2 <= 0.4**2).astype(float)), grid=grid, plane=PlaneKind.PUPIL)),
            Stage("sci", Fraunhofer(grid_in=grid, grid_out=v_focal)),
        )
    )
    return float((np.abs(np.asarray(train.propagate(fld)[0].data)) ** 2 / peak)[annulus].mean())


sizes = [64, 96, 128, 192, 256]
hard = [annulus_contrast(n, 1, 6) for n in sizes]
soft = [annulus_contrast(n, 8, 6) for n in sizes]
odd = annulus_contrast(128, 8, 1)
for n, h, so in zip(sizes, hard, soft):
    print(f"{n:4d} pixels: hard edge {h:.1e}, supersampled edge {so:.1e}")
print(f"charge 1 control at 128 pixels: {odd:.1e}")

fig, ax = plt.subplots(figsize=(5.2, 3.5))
ax.loglog(sizes, hard, "o-", color="0.65", label="charge 6, hard-edged pupil")
ax.loglog(sizes, soft, "o-", color="0.15", label="charge 6, supersampled pupil")
ax.axhline(odd, color=hwostyle.roles.star, ls="--", lw=1.2, label="charge 1 (no null), 128 pixels")
ax.set(xlabel="pixels across the aperture", ylabel="3 to 10 $\\lambda/D$ mean contrast")
ax.legend(fontsize=8);
```

The theorem's null deepens with resolution, and the supersampled edge sits one to two orders below the hard edge at
every size, which is the aperture-edge statement above. The charge-1 control does not null.

### Near field (Fresnel)

The angular-spectrum propagator agrees with these closed forms.

- The **analytic Gaussian beam** in amplitude and phase to a relative
  $10^{-4}$, the Rayleigh broadening law, and energy conservation to
  $10^{-9}$ across distances.
- The **Talbot phase-to-amplitude conversion law**
  $2a\sin(\pi\alpha\nu_0^2)$ across a frequency-by-distance sweep, the
  physics that lets an out-of-pupil deformable mirror control amplitude,
  including the regime guard showing it inert at primary-diameter scale and
  order-unity at relay scale.
- **Plane-wave eigenfunctions**: a frequency-lattice carrier emerges
  multiplied by exactly the transfer-function phase (asserted at $10^{-12}$,
  even and odd grid sizes, both the paraxial and exact methods, both
  directions), pinning the frequency bookkeeping at machine precision.
- An independent direct chirp-convolution reference, the
  paraxial-versus-exact gap scaling as $\beta^2$, and the guard-band padding
  mechanism proven equal to a native larger grid.

### Mode bases and wavefront sensing

- **Noll identity**: Zernike mode $j$ equals the explicit
  Noll-indexed polynomial (tilts, defocus, both astigmatisms, spherical) in
  every cell to 16 roundings, with a swapped-parity control proving a
  sine/cosine swap would fail.
- **Far field of a mode**: the wave of modes 4, 8, 11 and 27
  on a clear round pupil, against the closed transform of Noll (1976, Eq. 8), to
  $2\times10^{-4}$ of the wave of a piston at 128 samples and
  $5\times10^{-5}$ at 256. Piston and tilts of one segment, against the
  transform of a hexagon by its edges.
- **Orthonormality**: over the exact disk, each cell counted
  with its share inside, the Gram matrix of the first eleven modes differs from
  the identity by $8.3\times10^{-3}$, $2.2\times10^{-3}$ and
  $5.7\times10^{-4}$ at 64, 128 and 256 samples, of order 1.9. Modes that stop
  at the rim give $3.6\times10^{-2}$ to $8.9\times10^{-3}$, of order one.
  A permutation preserves orthogonality. The Noll identity checks ordering.
- **A dark hole on another drawing**: modes that null a star
  at 16 places on 128 samples leave a contrast below $10^{-9}$ on 97, from
  $4\times10^{-6}$. Modes with an edge of their own leave $7\times10^{-8}$.

### The differentiability contract

- Forward and reverse automatic differentiation agree with second-order finite differences for dark-zone intensity
  losses through the Fraunhofer chain, the **multi-scale vortex plus Lyot
  chain**, the two-deformable-mirror Fresnel relay, and the
  fractional-amplitude mode map.
- The `linearize` sensitivity column for a Fourier mode equals the
  shift-theorem closed form $i(2\pi/\lambda)(a/2)[F_0(u-f)+F_0(u+f)]$ at
  roundoff: the speckle-pair Jacobian column that electric-field-conjugation
  style control rests on.
- The analytic linearization equals `jvp` autodiff **through the vortex**,
  and gradients are finite through every propagator family (the
  half-pixel-offset grids keep the vortex singularity off-sample by
  construction).
- Analytic, `jvp` and `jacfwd` sensitivities agree to $10^{-12}$.
  The linearization residual scales quadratically with perturbation size.
  Each optical path gives the same trunk response.

### Compilation contract

The compiled vortex chain and Fresnel hop equal their eager
counterparts to 128 and 32 roundings of the largest value, and batched execution (a stack of deformable
mirror commands, the cmft leading batch axis) equals the per-item loop.

### Statistics

The law of the light in a pixel agrees with an integral over
the phase of its field, and with the noncentral chi square, which is the
modified Rician law of a pixel without a preferred axis. Its mean is checked with a
Monte-Carlo ensemble of speckle-generator draws. The chance of light above a
threshold keeps nine digits, also at 1e-15 of all draws.

- **Ensemble moments**: the speckle process
  computes its own closed-form ensemble moments (the improper, non-circular
  complex-Gaussian mean and variance of the contrast field, including the
  speckle-pinning cross term). An ensemble of $2\times10^4$ draws matches
  those moments per pixel to within five times the estimators' standard errors.

- **The drift of the modes** is a `Process` of `priorities`, which sets their covariance.
  Its means over windows equal SciPy's integrals over time to $10^{-12}$, its
  spectra with a knee follow the closed form of their correlation (a Bessel function),
  with the variance of a mean over 0.1 to 100 memories right to $10^{-4}$, and 4,000
  drawn histories agree with its covariance. A history
  samples that drift. The moments of modes that share a part or a
  noise are those of the independent parts.

- **Images of drawn histories**: the closed forms are
  compared with the images of the star itself, behind a Lyot coronagraph with a
  figure error, in 8000 drawn histories. Over the dark hole the mean light and the
  mean variance agree within 3 of their errors, which are 1.1 and 2.5 percent, and
  each pixel within 5 of its own. The same history moves the live optic, which
  propagates the whole wavefront, and the two images agree to 2 percent of the mean
  light.

### Chromatic optics

`DispersiveScreen` generalizes the fixed OPD-to-phase law to a per-mode
complex dispersion kernel $D_k(\lambda)$, tabulated and linearly
interpolated at the field's wavelengths; chromatic `linearize` and the
coating transfer-matrix model carry that kernel through full optical paths.
- **OPD equivalence.** With $D(\lambda) = i\,2\pi/\lambda$ tabulated at
  the field wavelengths, `DispersiveScreen` reproduces `PhaseScreen`
  to an absolute tolerance of $10^{-12}$ for one and five wavelengths.
- **Per-band agreement.** The chromatic `linearize` stack matches separate
  monochromatic calls to an absolute tolerance of $10^{-12}$ on an achromatic
  path and with a dispersive screen tabulated at the band nodes.
- **Screen coefficients.** For an input screen,
  `dispersion=screen.kernel_at(wavelengths)` gives the same derivatives
  as `jacfwd` through the screen coefficients to within $10^{-12}$.
- **Wavelength scaling.** On an achromatic path in native $\lambda/D$
  units, the OPD response obeys $G(\lambda) = G(\lambda_0)\lambda_0/\lambda$.
  A phase response increasing with wavelength breaks this scaling.
- **Coating closed forms**. A
  bare interface reduces to the Fresnel amplitude
  $r=(n_0-n_s)/(n_0+n_s)$; an index-matched slab is pure propagation,
  giving $r=0$ and $t=\exp(+i\,2\pi n d/\lambda)$ in the library's
  $e^{+ikz}$ convention, with the same slab giving
  $d(\log t)/dd = +i\,2\pi n/\lambda$. A single
  quarter-wave layer matches
  $r=(n_0 n_s - n_1^2)/(n_0 n_s + n_1^2)$; an N-pair quarter-wave stack
  matches the admittance-recursion closed form for peak reflectance; and a
  three-layer real-index stack conserves energy,
  $|r|^2 + (n_s/n_0)|t|^2 = 1$, at $\mathrm{rtol}=10^{-10}$ across 31
  wavelengths.
- **Signed hcipy cross-check.**
  The complex bare-interface
  Fresnel amplitude agrees with `hcipy.fresnel_reflection_coefficients` for
  three index pairs as complex numbers, so a conjugated sign convention
  would fail and not only a magnitude mismatch, at $\mathrm{rtol}=10^{-10}$;
  it skips silently when hcipy is not importable.

### Multi-mirror train

`trains.build_mirror_train` chains several mirrors with real `Fresnel` hops
between conjugate planes, so a figure error on an out-of-pupil mirror
partially converts from phase to amplitude before it reaches the exit pupil
(the Talbot effect). The checks are the per-hop `Fresnel` anchors above,
whole-train physical invariants and a plane-aware-Jacobian cross-check.

The comparison uses a four-mirror train at several conjugation distances
(alpha up to $9.4\times10^{-4}$) with independently synthesized PSD surfaces:

- **Talbot conversion law, frequency-resolved.** A single-frequency ripple
  carried through a one-mirror train and measured at the exit pupil recovers
  the amplitude fraction $|\sin(\pi\alpha\nu^2)|$ and the complementary phase
  fraction $|\cos(\pi\alpha\nu^2)|$ to 5 percent, the same closed form the
  bare `Fresnel` hop is anchored to.
- **Raw-contrast invariance under quadrature redistribution.** The multi-hop
  ("honest") train and a single lumped achromatic pupil-plane OPD screen
  carrying the same total surface error produce the same RAW dark-hole
  contrast (no correction applied) to 2 percent across a three-wavelength 20
  percent band and a 4-12 lambda/D annulus: the Talbot effect redistributes power
  between quadratures, it does not create or destroy it.
- **Achromatic-conjugation floor bounds.** After an ideal achromatic phase
  conjugation at one reference wavelength, the lumped model is exactly
  correctable at every wavelength (floor below $10^{-25}$), while the honest
  train leaves a floor between 0.5 and 10 percent of the raw contrast at
  every wavelength: the
  amplitude-quadrature residue a pupil-plane-only corrector cannot reach, the
  physical signature the whole multi-mirror model exists to capture.

A single `Fresnel` hop measures the Talbot conversion above. The cell carries a
pure phase ripple through one hop at a range of $\alpha$ and measures what fraction of the ripple has become amplitude
and what fraction is still phase, against $|\sin(\pi\alpha\nu^2)|$ and $|\cos(\pi\alpha\nu^2)|$. The band marks the
conjugation distances of the four-mirror train, for a ripple of the same frequency.

```{code-cell} python
from physicaloptix import Fresnel

t_pupil = PixelGrid.pupil(96)
tx = np.asarray(t_pupil.coordinates().x[0])
tgx, tgy = np.meshgrid(tx, tx)
t_amp = (tgx**2 + tgy**2 <= 0.25).astype(float)
nu, ripple = 4.0, 0.02
rip = Field(
    data=jnp.asarray(t_amp * np.exp(1j * ripple * np.cos(2 * np.pi * nu * tgx))),
    grid=t_pupil, plane=PlaneKind.PUPIL,
)
ref = Field(data=jnp.asarray(t_amp.astype(complex)), grid=t_pupil, plane=PlaneKind.PUPIL)
core = tgx**2 + tgy**2 <= 0.16
carrier = np.cos(2 * np.pi * nu * tgx)
t_alphas = np.linspace(0.002, 0.06, 15)
amp_frac, phase_frac = [], []
for alpha in t_alphas:
    hop = Fresnel(
        grid=t_pupil, distance_m=alpha * 6.0**2 / 500e-9, beam_diameter_m=6.0, wavelength_nm=500.0,
        plane_in=PlaneKind.PUPIL, plane_out=PlaneKind.INTERMEDIATE, on_undersampled="record",
    )
    ratio = np.asarray(hop.forward(rip).data) / np.asarray(hop.forward(ref).data)
    amp_frac.append(abs(2 * np.mean((np.abs(ratio) - 1)[core] * carrier[core])) / ripple)
    phase_frac.append(abs(2 * np.mean(np.angle(ratio)[core] * carrier[core])) / ripple)

a_fine = np.linspace(0, 0.06, 200)
fig, ax = plt.subplots(figsize=(5.6, 3.5))
ax.plot(a_fine, np.abs(np.sin(np.pi * a_fine * nu**2)), color="0.7", label=r"$|\sin(\pi\alpha\nu^2)|$")
ax.plot(a_fine, np.abs(np.cos(np.pi * a_fine * nu**2)), color="0.7", ls="--", label=r"$|\cos(\pi\alpha\nu^2)|$")
ax.plot(t_alphas, amp_frac, "o", color="0.15", ms=4, label="measured, amplitude")
ax.plot(t_alphas, phase_frac, "s", color=hwostyle.roles.star, ms=4, label="measured, phase")
ax.axvspan(0, 9.4e-4, color="0.85", lw=0)
ax.set(xlabel=r"$\alpha = z\lambda/D^2$", ylabel="fraction of the ripple", xlim=(0, 0.06))
ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2);
```

The measured points follow the closed form to within about 0.1 of the ripple, a looser match than the 5 percent the
comparison gives at the train distances, because these distances are far larger. The shaded band is where the train's own conjugation distances lie, at the
left edge of the plot: for the ripple frequency drawn here, the amplitude conversion in the train is small but
nonzero, and it grows with the square of the ripple frequency, which is why the train's floor after an achromatic
correction is a few percent of the raw contrast and not zero.

`linearize(..., perturbation_stage=...)`
differentiates a downstream stage's own mode coefficients rather than
injecting the perturbation at the input plane:

- **Finite-difference agreement.** A `jacfwd` column for a stage after a
  Fresnel hop matches a one-sided finite difference of the full path
  propagation at $\mathrm{atol}=10^{-6}$.
- **Input-plane-vs-stage-route discrimination.** For a mode basis AT the
  pupil, injecting it at the input plane and using `perturbation_stage` agree
  at $\mathrm{atol}=10^{-10}$;
  for a mode basis on a stage downstream of a Fresnel hop, the two routes
  diverge by more than 0.1 percent relative: the
  commutator error that motivates the plane-aware route in the first place,
  not just its absence when the two happen to coincide.
- **jvp==jacfwd chromatic cross-check.** On a three-band chromatic path,
  `jvp` and `jacfwd` through the same downstream stage's coefficients agree
  at $\mathrm{atol}=10^{-11}$ while the bands genuinely differ from each
  other; `linearize_stages`'
  concatenated multi-stage `G` matches the equivalent single-stage calls
  slice for slice at $\mathrm{atol}=10^{-12}$.

These trains have not been compared with another multi-surface propagation code.
Multi-mirror validation rests on the per-hop analytic anchors (Talbot conversion,
energy conservation) and the whole-train invariants above.

## Tier B: comparison with HCIPy

The benchmark compares an apodized vortex on a segmented aperture with
an independent computation using [HCIPy](https://docs.hcipy.org). The
reference arrays are separate from the software.

- **Aperture.** Counting 16 by 16 points in each pixel reproduces the
  reference pupil to within one part in 256. Differences occur only at
  segment edges. The library computes the open area fraction directly.
- **Telescope PSF.** Scale-fit residual below $10^{-9}$: machine precision
  once the overall normalization is fit.
- **Off-axis PSFs.** Planets at 7 and 15 $\lambda/D$ match to residuals
  below $10^{-4}$ (measured near $10^{-5}$).
- **On-axis null floor.** $3.048\times10^{-11}$ against the reference
  $3.043\times10^{-11}$: 0.2 percent agreement on a $3\times10^{-11}$
  contrast floor. The pointwise null *shape* at this depth is
  implementation-specific (the residual fields differ at the
  $\sim3\times10^{-12}$ contrast level); the aggregate floor that drives
  yield estimates agrees.
- **Broadband.** The band-averaged floor holds the monochromatic null and a
  chromatic off-axis source stays at fixed sky angle while speckles march
  radially.
- **Linearization export.** `linearize` reproduces a stored dense-basis
  sensitivity export of the full chain: frequencies to $10^{-12}$, nominal
  field to $10^{-9}$ of peak, sensitivity columns to $10^{-10}$ of peak.

## Numerical requirements

The table compares float32 propagation with the float64 on-axis stellar intensity on the same prepared optics.
The floor is the largest absolute pixel difference in the stated region,
divided by the float64 peak of the unocculted off-axis PSF for the same
entrance pupil, spectrum, and native grid. Radius $r$, pixel pitch, and
source offset are in $\lambda/D$ at the reference wavelength.

| Optical path | Pupil samples | Wavelength | Pixel pitch | Region | Reference offset | Measured float32 contrast floor |
|--------------|--------------:|------------|------------:|--------|-----------------:|--------------------------------:|
| Bare circular stop | 64 | 600 nm | 0.5 | $3 < r < 10$ | 6 | $3.06\times10^{-9}$ |
| Circular stop with 3 nm RMS in Noll mode 5 | 64 | 600 nm | 0.5 | $3 < r < 10$ | 6 | $2.86\times10^{-9}$ |
| Charge-2 vortex ($q=64$, scale factor 4, window 16) with a Lyot stop of diameter $0.90D$ | 64 | 600 nm | 0.5 | $3 < r < 10$ | 6 | $3.13\times10^{-11}$ |
| Bare square stop | 16 | 600 nm | 0.25 | $r < 2.5$ | 2 | $1.21\times10^{-7}$ |
| Band-averaged circular stop | 24 | 450-550 nm, three nodes, 500 nm reference | 0.4 | $r < 1$ | 0.8 | $2.90\times10^{-8}$ |

Use float64 when you need agreement finer than the floor for your path.
Vortex mask construction also depends on precision. Building the same vortex
independently in each precision gave a total contrast difference of
$8.07\times10^{-11}$. A path accepts no target contrast,
so callers choose the precision. Sampling regimes rejected at construction
(`on_undersampled="raise"`) are outside the validated range.

## Not covered

- **Laboratory measurements.** These comparisons use analytic results and
  an independent simulation.
- **Polarization.** `LiveOptics` accepts two or four Jones pupil elements
  through `polarizations`. The checks here do not cover those paths.
- **Other designs.** The HCIPy comparison covers one design family.

## Reproducing

From the root of the source checkout, run

```bash
uv run pytest tests/
```

Without the separate reference results, this command skips Tier B.
