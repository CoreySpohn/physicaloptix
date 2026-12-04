---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Cross-band speckle statistics

Spectral differential imaging and spectral deconvolution both lean on one
question: how alike are the speckles at two wavelengths? A fitted correlation
length answers it with a free parameter. A chromatic
{class}`~physicaloptix.SpeckleProcess` answers it from the optics, because
every wavelength channel is driven by the **same** real mode trajectory: a
wavefront error in nanometers is one physical surface, and only the
per-channel response $G(\lambda)$ differs across the band. Two channels are
therefore not two independent noise draws with a correlation bolted on. They
are one field over the joint space of pixel and wavelength, driven by a single
random vector.

This page starts from a concrete case, two channels driven by one mode, then
adds modes and channels while watching the correlation, the impropriety and the
effective channel count move. The derivation of the joint law follows, in
small steps, with each step checked against the code. The matching code
walk-through is [cross-band statistics in code](../tutorials/cross_band_in_code).

```{code-cell} ipython3
:tags: [remove-cell]
import matplotlib

matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
```

## The worked instance: a small chromatic path

The path is a clear circular pupil, one Fraunhofer stage, and a band-limited
Fourier control basis with equal rms per mode. The band holds eight channels
from 480 to 650 nm. To get a genuinely chromatic element, even-numbered modes
respond through the plain OPD-to-phase law $i\,2\pi/\lambda$ and odd-numbered
modes through the derivative of a quarter-wave coating's reflectance phase with
respect to layer thickness (`physicaloptix.coatings.thickness_kernel`), scaled
to a comparable magnitude. A single shared dispersion curve can never
decorrelate two channels, so two different curves mixed across the modes are
the minimum chromatic ingredient.

```{code-cell} ipython3
import eyepiece as ep
import hwostyle
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from hwoutils.epoch import Epoch
from optixstuff import SimplePupil
from optixstuff.grids import PixelGrid
from optixstuff.spectral import Band, Quadrature

from physicaloptix import (
    Field,
    Fraunhofer,
    OpticalPath,
    PlaneKind,
    Stage,
    broadcast_to_spectrum,
    fourier_dm_basis,
    linearize,
    stats,
)
from physicaloptix.coatings import thickness_kernel

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")
MEASURED = hwostyle.roles.measured
GREY = ep.style.neutral(0.5)

primary = SimplePupil(circumscribed_diameter_m=1.0, collecting_area_m2=np.pi / 4)
NPUP, NFOC, PSCALE = 48, 96, 0.25
band = Band(480.0, 650.0)
WLS = jnp.linspace(band.low_nm, band.high_nm, 8)
spectrum = Quadrature((band,), WLS[None], jnp.full((1, 8), band.width_nm / 8))

pupil = PixelGrid.pupil(NPUP)
focal = PixelGrid.focal(NFOC, PSCALE, primary.frame(float(WLS[0])))
xs_p = np.asarray(pupil.coordinates().x[0])
xg, yg = np.meshgrid(xs_p, xs_p)
flat = Field(
    data=jnp.asarray(((xg**2 + yg**2) <= 0.25).astype(complex)),
    grid=pupil,
    plane=PlaneKind.PUPIL,
)
path = OpticalPath(stages=(Stage("sci", Fraunhofer(grid_in=pupil, grid_out=focal)),))
basis = fourier_dm_basis(pupil, n_actuators=8, k_min=2.0, k_max=4.0, rms_nm=1.0)
M = basis.n_modes

coat = thickness_kernel(
    WLS, [2.35, 1.45] * 4, [550.0 / (4 * 2.35), 550.0 / (4 * 1.45)] * 4, 0,
    output="r", n_substrate=1.50,
)
opd_law = 1j * 2.0 * jnp.pi / WLS
coat = coat * float(jnp.abs(opd_law).mean() / jnp.abs(coat).mean())
dispersion = jnp.stack([opd_law if k % 2 == 0 else coat for k in range(M)])

lin = linearize(
    path, broadcast_to_spectrum(flat, spectrum), basis,
    wavelengths_nm=WLS, dispersion=dispersion,
)
proc = lin.to_speckle_process(
    decorr_hours=2.0, total_rms=5.0, coherent=False, epoch=Epoch()
)
mask = np.asarray(
    stats.dark_zone_mask(focal, inner_working_angle_lod=2.0, outer_working_angle_lod=4.0)
)
ys, xs = np.nonzero(mask)
py, px = int(ys[len(ys) // 2]), int(xs[len(ys) // 2])  # one dark-zone pixel
print(f"{M} modes, {WLS.shape[0]} channels, dark-zone pixel {(py, px)}")
```

`per_pixel` returns the per-pixel amplitudes the theory uses: the nominal
field `e_nom` of shape `(channel, y, x)` and the sensitivities `G` of shape
`(channel, mode, y, x)`. Every number below is a few lines of NumPy on the
entries of `G` at the dark-zone pixel.

```{code-cell} ipython3
e_pix, G_pix = proc.response.per_pixel()
G = np.asarray(G_pix)[:, :, py, px]  # (channel, mode) at the pixel
rms = np.asarray(proc.per_mode_rms)  # equal for every mode here
print(f"G at the pixel has shape {G.shape}; per-mode rms = {rms[0]:.4f} nm")


def kernels(G, rms):
    """Gamma_ij and P_ij of the theory, from the sensitivities at one pixel."""
    gamma = np.einsum("k,ik,jk->ij", rms**2, G, G.conj())
    pseudo = np.einsum("k,ik,jk->ij", rms**2, G, G)
    return gamma, pseudo


def intensity_correlation(G, rms):
    """Correlation of the zero-offset intensities between channels."""
    gamma, pseudo = kernels(G, rms)
    cov = np.abs(gamma) ** 2 + np.abs(pseudo) ** 2
    d = np.sqrt(np.diag(cov))
    return cov / np.outer(d, d)
```

## Two channels, one mode

Take mode 0 and the first and last channels. With one real coefficient
$\epsilon$ the field at the pixel is $\delta E_i = \epsilon\,G_i$, so the
intensity is $|\epsilon|^2 |G_i|^2$ in channel $i$. The two intensities differ by
a fixed number, $|G_\mathrm{last}|^2 / |G_0|^2$, whatever $\epsilon$ is: perfectly
correlated. The two kernels, $\Gamma_{ij} = \mathrm{rms}^2 G_i \overline{G_j}$
and $P_{ij} = \mathrm{rms}^2 G_i G_j$, have the same magnitude.

```{code-cell} ipython3
g0, g1 = G[0, 0], G[-1, 0]
gamma01 = rms[0] ** 2 * g0 * np.conj(g1)
pseudo01 = rms[0] ** 2 * g0 * g1
print(f"|G| (channel 0, last): {abs(g0):.3e}, {abs(g1):.3e}")
print(f"|Gamma_01| = {abs(gamma01):.3e},  |P_01| = {abs(pseudo01):.3e}")
print(f"intensity ratio |G_last|^2 / |G_0|^2 = {abs(g1) ** 2 / abs(g0) ** 2:.4f}")

rng = np.random.default_rng(0)
eps = rng.normal(size=(3000, M)) * rms
ratio = (np.abs(eps[:, 0] * g1) ** 2) / (np.abs(eps[:, 0] * g0) ** 2)
print(f"ratio of the two sampled intensities: {ratio.min():.4f} to {ratio.max():.4f}")
```

The scatter below draws 3000 coefficient vectors and plots the intensity at the
last channel against the first. One mode gives a line. Adding the next mode (a
coating-type one) and then all of them turns the line into a cloud, and the
correlation falls with it.

```{code-cell} ipython3
def intensity_pair(G, eps, k):
    dE = eps[:, :k] @ G[:, :k].T  # (draw, channel)
    inten = np.abs(dE) ** 2
    return inten[:, 0] / inten[:, 0].mean(), inten[:, -1] / inten[:, -1].mean()


fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), layout="constrained", sharex=True, sharey=True)
for ax, k in zip(axes, (1, 2, M)):
    a, b = intensity_pair(G, eps, k)
    rho_k = intensity_correlation(G[:, :k], rms[:k])[0, -1]
    ax.plot(a, b, ".", ms=2, alpha=0.4, color=MEASURED)
    ax.set_title(f"{k} mode{'s' if k > 1 else ''}, " + rf"$\rho$ = {rho_k:.4f}", fontsize=9)
axes[0].set_ylabel("last channel / mean")
fig.supxlabel("channel 0 intensity / mean", fontsize=9)
axes[0].set_xlim(0, 6)
axes[0].set_ylim(0, 6)
plt.show()
```

## Two channels, several modes

The correlation of the two intensities is built from the two kernels,
$\mathrm{Cov}[I_i, I_j] = |\Gamma_{ij}|^2 + |P_{ij}|^2$ (derived below). The
`intensity_correlation` helper evaluates it, and the sampled correlation of the
scatter above agrees within the sampling error of 3000 draws.

```{code-cell} ipython3
a, b = intensity_pair(G, eps, M)
print(f"sampled correlation, all {M} modes: {np.corrcoef(a, b)[0, 1]:.4f}")
print(f"from the kernels:                    {intensity_correlation(G, rms)[0, -1]:.4f}")
```

Next, how the pair of numbers moves as modes are added one at a time. The
degree of impropriety $\eta_{ij} = |P_{ij}| / \sqrt{\Gamma_{ii}\Gamma_{jj}}$
starts at its maximum of 1 for a single mode (that is the single-mode case,
$|P| = |\Gamma|$) and falls as the phases of different modes cancel in $P$
while their magnitudes add in $\Gamma$.

```{code-cell} ipython3
ks = np.arange(1, M + 1)
rho_k, eta_k = [], []
for k in ks:
    gamma, pseudo = kernels(G[:, :k], rms[:k])
    rho_k.append(intensity_correlation(G[:, :k], rms[:k])[0, -1])
    eta_k.append(abs(pseudo[0, -1]) / np.sqrt(gamma[0, 0].real * gamma[-1, -1].real))

fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5), layout="constrained")
axes[0].plot(ks, rho_k, "o-", ms=3, color=MEASURED)
axes[0].set_ylabel(r"$\rho$ (channel 0, last)")
axes[1].plot(ks, eta_k, "o-", ms=3, color=GREY)
axes[1].set_ylabel(r"$\eta$ (channel 0, last)")
for ax in axes:
    ax.set_xlabel("number of modes")
plt.show()
print(f"rho: {rho_k[0]:.4f} with one mode, {rho_k[-1]:.4f} with all {M}")
print(f"eta: {eta_k[0]:.4f} with one mode, {eta_k[-1]:.4f} with all {M}")
```

## The correlation matrix across the whole band

With all modes, the same helper gives the full channel-by-channel matrix at the
pixel. It is not a function of $|\lambda_i - \lambda_j|$ alone: the dip is
deepest near the middle of the band, where the coating response and the OPD law
differ most in direction. The matrix from the library agrees with the
hand-built one.

```{code-cell} ipython3
rho_mat = intensity_correlation(G, rms)
rho_lib = np.asarray(proc.cross_band_moments().correlation())[:, :, py, px]
print(f"largest difference from cross_band_moments: {np.abs(rho_mat - rho_lib).max():.1e}")

fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8), layout="constrained")
im = axes[0].imshow(rho_mat, origin="lower", cmap="viridis")
axes[0].set_xlabel("channel j")
axes[0].set_ylabel("channel i")
fig.colorbar(im, ax=axes[0], label=r"$\rho_{ij}$")
for i in (0, 3, 7):
    axes[1].plot(np.asarray(WLS), rho_mat[i], "o-", ms=3, label=f"{float(WLS[i]):.0f} nm channel")
axes[1].set_xlabel("wavelength (nm)")
axes[1].set_ylabel(r"$\rho(\lambda_i, \lambda)$")
fig.legend(*axes[1].get_legend_handles_labels(), loc="outside lower center", ncol=3, fontsize=7)
plt.show()
```

## Where the impropriety lives on the image

Impropriety depends on the pixel as well as the mode count. The three maps
below show $\eta$ between the first and last channel for one mode, for four
modes and for all of them, over the central 5 $\lambda/D$. One mode is fully
improper everywhere, and with all of them $\eta$ is small across the
controlled annulus and largest at the PSF core, where the cosine and sine
components of every frequency add in phase.

```{code-cell} ipython3
Gall = np.asarray(G_pix)  # (channel, mode, y, x)
r2 = (rms**2)[:, None, None]


def eta_map(k):
    gam0 = (r2[:k] * np.abs(Gall[0, :k]) ** 2).sum(0)
    gam1 = (r2[:k] * np.abs(Gall[-1, :k]) ** 2).sum(0)
    p01 = (r2[:k] * Gall[0, :k] * Gall[-1, :k]).sum(0)
    return np.abs(p01) / np.sqrt(gam0 * gam1)


half = NFOC * PSCALE / 2
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), layout="constrained")
for ax, k in zip(axes, (1, 4, M)):
    im = ax.imshow(eta_map(k), origin="lower", extent=[-half, half, -half, half], cmap="magma", vmin=0, vmax=1)
    ax.set_xlim(-5, 5)
    ax.set_ylim(-5, 5)
    ax.set_title(f"{k} mode{'s' if k > 1 else ''}", fontsize=9)
    ax.set_xlabel(r"$x$ ($\lambda/D$)")
axes[0].set_ylabel(r"$y$ ($\lambda/D$)")
fig.colorbar(im, ax=axes, shrink=0.8, label=r"$\eta$")
plt.show()
print(f"median eta in the dark zone, all modes: {np.median(eta_map(M)[mask]):.4f}")
```

The rest of the page derives these results.

## The linear model and the two kernels

Throughout, $x = (r, \lambda)$ denotes a pixel-wavelength pair, $\delta(x)$ the
flux-fraction delta {meth}`~physicaloptix.AnalyticSpeckleField.realize` returns,
and $\epsilon \in \mathbb{R}^m$ the real mode-coefficient vector with
$\mathrm{rms}_k = \sqrt{\mathrm{Var}(\epsilon_k)}$. The field is the linear model

$$
\delta E(x) = \sum_k \epsilon_k\,G_k(x),
$$

with $G_k(x)$ the (generally complex) sensitivity of pixel $r$ at wavelength
$\lambda$ to mode $k$, computed once by {func}`~physicaloptix.linearize` and
stacked across channels, then multiplied by the square root of the pixel area to
convert density amplitudes to per-pixel amplitudes. $G$, $A$, $\Gamma$ and $P$
use that per-pixel convention, and $N_i$ is the input energy of channel $i$.
Because {meth}`~physicaloptix.SpeckleProcess.draw` synthesizes one $\epsilon(t)$
with no wavelength axis and only
{meth}`~physicaloptix.ChromaticAnalyticSpeckleField.realize` interpolates the
per-channel $(E_{\mathrm{nom}}, G)$ afterward, the shared-$\epsilon$ structure is
how the generator is built, and it holds for any chromatic process constructed
this way.

### Why one kernel is not enough

A complex number built from real Gaussian coefficients does not behave like the
textbook circular speckle field, and the reason is visible already for two
real numbers. If $X$ and $Y$ are jointly Gaussian and zero-mean, Isserlis'
theorem (the Gaussian moment factorization) gives

$$
\mathrm{Cov}(X^2, Y^2) = 2\,\mathrm{Cov}(X, Y)^2,
$$

so one real number, $\mathrm{Cov}(X, Y)$, fixes how the two squares covary. A
complex number $z = X + iY$ carries two real degrees of freedom, and its
intensity $|z|^2 = X^2 + Y^2$ needs two complex numbers to describe how it
correlates with another intensity: the ordinary covariance
$\Gamma = \mathbb{E}[z_1\,\overline{z_2}]$ and the pseudo-covariance
$P = \mathbb{E}[z_1 z_2]$. Schreier and Scharf (2010) develop this second-order
theory and call $P$ the complementary covariance; a variable with $P \neq 0$ is
improper, or noncircular, and $|P|/\Gamma$ is what they name the degree of
impropriety. Optics already had its own name for the pair: the standard
correlation function is the phase-insensitive correlation, and the
complementary correlation function is the phase-sensitive one. $\Gamma$ and $P$
are exactly that pair, carried across wavelength as well as position.

### The two kernels across channels

For a chromatic residual, the two kernels at a pair of channels $i, j$ are

$$
\Gamma_{ij}(r) = \sum_k \mathrm{rms}_k^2\,G_k(i, r)\,\overline{G_k(j, r)},
\qquad
P_{ij}(r) = \sum_k \mathrm{rms}_k^2\,G_k(i, r)\,G_k(j, r).
$$

{meth}`~physicaloptix.SpeckleProcess.cross_band_moments` builds both from `G` in
one pass and reuses them for the mean, the covariance and every derived view
below. These are the two sums the `kernels` helper above evaluated at one
pixel. $\Gamma_{ij}$ reduces to the familiar single-band $\Gamma$ on the
diagonal; $P_{ij}$ is the object a chromatic process introduces, because two
channels driven by the same real vector share exactly the correlation structure
that makes $P$ nonzero.

With one real mode, $|P_{ij}| = |\Gamma_{ij}|$ at every pixel and every band
pair, which is the first panel of the scatter figure: one real degree of freedom
driving both channels makes the field as improper as it can be, saturating the
Cauchy-Schwarz bound in {meth}`~physicaloptix.CrossBandMoments.impropriety`.
Adding independent modes tames this: the phases of $G_k(i)\,G_k(j)$ point in
different directions and partially cancel in the sum that builds $P_{ij}$, while
$|G_k(i)\,G_k(j)|$ always adds in the sum that builds $\Gamma_{ij}$. A
many-mode residual is therefore closer to circular than a narrow one, which is
the falling curve of the impropriety figure.

## The joint intensity law

With $A_i = E_{\mathrm{nom}}(i)$ the deterministic nominal field in channel $i$,
the exact joint covariance of the deltas
{meth}`~physicaloptix.AnalyticSpeckleField.realize` returns is

$$
N_i N_j\,\mathrm{Cov}[\delta_i, \delta_j] = |\Gamma_{ij}|^2 + |P_{ij}|^2
+ 2\,\mathrm{Re}\!\left[\overline{A_i} A_j\,\Gamma_{ij}
+ \overline{A_i}\,\overline{A_j}\,P_{ij}\right],
$$

with the heterodyne bracket present only for a `coherent` process and
$N_i\,\mathbb{E}[\delta_i] = \Gamma_{ii}$. The first two terms are the
zero-offset (speckle-only) part. They are exact and noncentral, not an
approximation: the complex Gaussian moment theorem applied to the
linear-plus-quadratic form in $\epsilon$ gives $|\Gamma_{ij}|^2 + |P_{ij}|^2$ for
the quadratic-quadratic term, and the cross term between the linear and
quadratic parts vanishes because $\epsilon$ has zero third moments. In the
classical circular zero-offset case this reduces to Goodman's $|\Gamma|^2$; the
noncentral heterodyne bracket, and the instantiation of both on the
shared-$\epsilon$ modal kernels across wavelength, is what this library adds.

The cell below builds the coherent process on the same path and evaluates the
law by hand at the dark-zone pixel. The library stores
$\mathrm{Cov}[\delta_i, \delta_j]$ already divided by $N_i N_j$.

```{code-cell} ipython3
proc_c = lin.to_speckle_process(
    decorr_hours=2.0, total_rms=5.0, coherent=True, epoch=Epoch()
)
e_c, G_c = proc_c.response.per_pixel()
A = np.asarray(e_c)[:, py, px]
Gc = np.asarray(G_c)[:, :, py, px]
N = np.asarray(proc_c.response.input_energy)
gam, pse = kernels(Gc, rms)
AA = np.outer(A.conj(), A)
by_hand = (
    np.abs(gam) ** 2 + np.abs(pse) ** 2
    + 2 * np.real(AA * gam + np.outer(A.conj(), A.conj()) * pse)
) / np.outer(N, N)
library = np.asarray(proc_c.cross_band_moments().cov_map)[:, :, py, px]
print(f"largest relative difference, law vs cross_band_moments: {np.abs(by_hand / library - 1).max():.1e}")
print(f"heterodyne share of Cov[0, last]: {1 - (np.abs(gam[0, -1]) ** 2 + np.abs(pse[0, -1]) ** 2) / (by_hand[0, -1] * N[0] * N[-1]):.3f}")
```

### The single-band limit

The formula is a generalization rather than a new law, because its band-diagonal
reproduces {meth}`~physicaloptix.SpeckleProcess.moments` exactly. Setting
$i = j$ makes $A_i = A_j = A$, and writing $A = \sqrt{I_C}\,e^{i\phi_C}$ collapses
the heterodyne bracket to

$$
2\,\mathrm{Re}\!\left[|A|^2\,\Gamma + \overline{A}^2 P\right]
= 2\,I_C\,\Gamma + 2\,I_C\,\mathrm{Re}\!\left[P\,e^{-2i\phi_C}\right]
= 4\,I_C\,\mathrm{Var}(X),
$$

using the pinning-quadrature variance
$\mathrm{Var}(X) = \tfrac{1}{2}\left(\Gamma + \mathrm{Re}[P\,e^{-2i\phi_C}]\right)$
that `moments()` names. That is the heterodyne term the monochromatic law uses,
recovered as a special case rather than assumed, and it is why
`cross_band_moments` is tested against `moments()` at machine precision on the
diagonal.

### Time enters through the modal variance

Replacing $\mathrm{rms}_k^2$ with $\mathrm{rms}_k^2\,\rho_k(\tau)$ in both kernels
(with $\rho_k$ the per-mode
{meth}`~physicaloptix.SpeckleProcess.autocorrelation`) turns the same expression
into the exact two-time covariance $\mathrm{Cov}[\delta_i(t), \delta_j(t + \tau)]$.
The modal covariance $\mathrm{rms}_k^2\,\rho_k(\tau)$ is the only place either
the wavelength or the time offset enters, so the argument does not care whether
the two evaluation points differ in wavelength, in time, or both. The `tau_s`
keyword of `cross_band_moments` is this substitution, with `tau_s=0.0` giving
$\rho_k(0) = 1$.

## The band-pair correlation

{meth}`~physicaloptix.CrossBandMoments.correlation` normalizes the covariance
into $\rho_{ij}(r) = \mathrm{Cov}[\delta_i, \delta_j] / \sqrt{\mathrm{Cov}[\delta_i,\delta_i]\,\mathrm{Cov}[\delta_j,\delta_j]}$,
the quantity spectral differential imaging and spectral deconvolution depend on,
computed from the optical model rather than fitted. The correlation matrix
figure above is one pixel of it.

It is generically **non-stationary**: a function of $\lambda$ and $\lambda'$
separately, not of their separation $\lambda - \lambda'$, because
$\rho_{ij}$ is the normalized Gram kernel of the curve
$\lambda \mapsto C_a^{1/2}\,g(r, \lambda)$ through mode space, and that curve has
no reason to trace a constant-speed path. A stationary kernel (the fitted
squared-exponential correlation length used elsewhere in the literature) would
require it to. Where an element's dispersion swings quickly, such as a dichroic
transition band, the curve's local speed spikes and $\rho_{ij}$ can fall sharply
between two adjacent channels while staying high on either side: a
decorrelation line that no single correlation length can represent.

## Effective number of independent channels

{meth}`~physicaloptix.CrossBandMoments.n_eff` reports the participation ratio of
the band-band intensity covariance $\Sigma$ at each pixel,

$$
N_{\mathrm{eff}}(r) = \frac{(\mathrm{tr}\,\Sigma)^2}{\mathrm{tr}(\Sigma^2)},
$$

the functional form Goodman (2015, section 7.7, eq. 7.7-19) derives for the
effective number of independent speckle realizations of unequal mean intensity.
There the sum runs over independent exposures; here it runs over the eigenvalues
of one band-band covariance matrix, so $N_{\mathrm{eff}}$ counts how many
independent spectral looks one snapshot provides. It equals 1 when every channel
is perfectly correlated and grows toward the channel count as the channels
decorrelate. At the pixel above it takes a few lines:

```{code-cell} ipython3
sigma = np.abs(kernels(G, rms)[0]) ** 2 + np.abs(kernels(G, rms)[1]) ** 2
n_eff_hand = np.trace(sigma) ** 2 / np.trace(sigma @ sigma)
n_eff_lib = float(np.asarray(proc.cross_band_moments().n_eff())[py, px])
print(f"N_eff by hand: {n_eff_hand:.4f}, from cross_band_moments: {n_eff_lib:.4f}")
print(f"channels: {sigma.shape[0]}, ceiling m(m+3)/2 for m = {M} modes: {M * (M + 3) // 2}")

n_eff_k = []
for k in range(1, M + 1):
    gk, pk = kernels(G[:, :k], rms[:k])
    s = np.abs(gk) ** 2 + np.abs(pk) ** 2
    n_eff_k.append(np.trace(s) ** 2 / np.trace(s @ s))
fig, ax = plt.subplots(figsize=(3.6, 2.4), layout="constrained")
ax.semilogy(np.arange(2, M + 1), np.array(n_eff_k[1:]) - 1.0, "o-", ms=3, color=MEASURED)
ax.set_xlabel("number of modes")
ax.set_ylabel(r"$N_\mathrm{eff} - 1$")
plt.show()
```

With one mode every channel is a rescaled copy of the same intensity, so
$N_\mathrm{eff} = 1$. More modes lift it, irregularly and slowly here because the two dispersion
curves differ only mildly across the band. It cannot grow without bound. The
spectrum at fixed $r$ is a vector of quadratic-plus-linear forms in the same
$m$-dimensional Gaussian $\epsilon$, so the band-band covariance has rank at most
$m(m+1)/2$ from the quadratic (speckle) part, plus $m$ more directions when a
nonzero nominal field adds the heterodyne term, for a hard ceiling of

$$
N_{\mathrm{eff}} \le \frac{m(m+3)}{2}.
$$

The ceiling is set by how many independent random numbers drive every channel,
not by how finely the band is sampled. A spectrograph with more channels than
$m(m+3)/2$ cannot be resolving more independent chromatic degrees of freedom
than that: the extra channels are redundant with the ones already measured. This
is the cross-band analog of the low-rank residual-field structure Pogorelyuk,
Kasdin, and Rowley (2019) exploit for state estimation, here applied to the
wavelength axis.

## Cross-band impropriety

The single-band case, $\eta(r) = |P(r)| / \Gamma(r)$ at one wavelength, is
{meth}`~physicaloptix.SpeckleMoments.impropriety`; the band-pair version is

$$
\eta_{ij}(r) = \frac{|P_{ij}(r)|}{\sqrt{\Gamma_{ii}(r)\,\Gamma_{jj}(r)}},
$$

bounded by $\eta_{ij} \le 1$ from the Cauchy-Schwarz inequality, with equality
forced whenever the modal covariance has rank 1: the single-mode limit of the
first figure. The more useful bound is the other direction. For a statistically
homogeneous, translation-invariant residual, decomposing each spatial frequency
into its cosine and sine quadrature responses shows that the same-frequency
contribution to $P_{ij}$ carries a prefactor proportional to the difference
between the two quadratures' variances, and vanishes when that difference is
zero. This holds at every pair of wavelengths, because the quadrature balance is
a property of $\epsilon$'s statistics alone and does not depend on the
per-band response $G_k(i, r)$. A homogeneous drift therefore cannot manufacture
cross-band impropriety even though the channels share one random vector. A
nonzero $\eta_{ij}$ diagnoses the opposite case, a residual whose cosine and
sine quadratures at some spatial frequency differ in variance, and it flags that
the effect would already be visible monochromatically.

### Reading the number: it depends on the basis

A large $\eta$ is a joint statement about the optics and the mode basis. A basis
carrying one quadrature per spatial frequency drives $\eta$ toward 1 by
construction, because the cancellation has nothing to cancel against. The
impropriety maps above show this at the PSF core: the exact core is where every
frequency's cosine and sine responses interfere constructively, so the
homogeneity argument does not apply there and $\eta$ is large even for a paired
basis. Read any measured $\eta$ together with how its basis was built.

{func}`~physicaloptix.quadrature_audit` settles the question rather than leaving
it to judgement. It builds each mode's missing quadrature with a half-plane
Hilbert operator, propagates the doubled basis through the same chain, and
compares the two impropriety statistics; the counterfactual is the
homogeneous-drift hypothesis, equal variance in both quadratures of every
spatial frequency. A ratio near 1 means the basis had nothing to add and $\eta$
is physical; a ratio far below 1 means the reported $\eta$ was a property of the
parameterization, and completing the basis would collapse it. The useful output
is which side of the threshold the ratio lands on, not its magnitude: the audit
predicts what a rebuilt basis would measure without performing the rebuild.
{func}`~physicaloptix.quadrature_audit_from_jacobians` is the same check for
builders that propagate mode by mode, since a production mode stack does not fit
in memory twice.

## The full spatio-spectral covariance

The views above summarize the coincident-pixel diagonal of a larger object.
{meth}`~physicaloptix.SpeckleProcess.joint_covariance` returns the complete
$\mathrm{Cov}[\delta(\mathrm{band}\ i, \mathrm{pixel}\ p),\,
\delta(\mathrm{band}\ j, \mathrm{pixel}\ q)]$ over a selected set of pixels,
shape $(w, p, w, p)$, needed for any statistic that mixes channels and pixels at
once, such as a band-weighted aperture sum or a matched filter built across
wavelength. Its memory cost scales as $(w p)^2$, so the pixel selection is capped
at $w p \le 4096$; the per-pixel maps are this object's coincident-pixel
diagonal and are the right tool whenever the cross-pixel terms are not needed.

## The achromatic limit, and an artifact in the standard shortcut

An achromatic optical path in native $\lambda/D$ coordinates is the sanity anchor
for all of the above. On such a path the OPD response scales as
$G(\lambda) = c_\lambda\,G(\lambda_0)$ with $c_\lambda = \lambda_0/\lambda$, so
both kernels inherit the same factor at each channel,
$\Gamma_{ij} = c_i c_j\,\Gamma_{00}$ and $P_{ij} = c_i c_j\,P_{00}$, with
$\Gamma_{00}$, $P_{00}$ the reference-band values. Write
$K_2 = |\Gamma_{00}|^2 + |P_{00}|^2$ for the speckle-only weight at the reference
band and, for a `coherent` process with a **frozen** nominal field
$A_i \equiv A_0$ (as in a single-plane response),
$K_1 = 2\,\mathrm{Re}\!\left[|A_0|^2\,\Gamma_{00} + \overline{A_0}^2\,P_{00}\right]$
for the heterodyne weight. The joint law then gives, up to a
wavelength-independent normalization that cancels in a ratio,

$$
\mathrm{Cov}[\delta_i, \delta_j] \propto c_i^2 c_j^2\,K_2 + c_i c_j\,K_1,
$$

because the frozen $A_0$ contributes no factor of $c$ to the heterodyne term
while the speckle-only term picks up one factor from each of the two kernels it
squares. Dividing by the standard deviations gives the correlation in closed form,

$$
\rho_{ij} = \frac{c_i c_j\,K_2 + K_1}{\sqrt{\left(c_i^2 K_2 + K_1\right)\left(c_j^2 K_2 + K_1\right)}}.
$$

Setting $K_1 = 0$ (the incoherent case) gives exactly 1 for any pair of
channels, in any basis, improper or not. With $K_1 > 0$, writing
$u = c_i^2 K_2$ and $v = c_j^2 K_2$ turns $\rho_{ij} \le 1$ into
$2\sqrt{uv} \le u + v$, the arithmetic-geometric mean inequality, with equality
only at $c_i = c_j$. **The frozen nominal field therefore strictly decorrelates
bands under coherent statistics whenever the pinned heterodyne variance is
nonzero and the two channels differ**: an artifact of the approximation, not a
physical effect.

### How large the artifact is

The cell evaluates the closed form for a 10 percent wavelength mismatch
($c_i = 1$, $c_j = 0.9$) at three heterodyne-to-speckle weight ratios, then
draws the shortfall $1 - \rho$ against the mismatch.

```{code-cell} ipython3
def rho_frozen(ci, cj, k1_over_k2):
    return (ci * cj + k1_over_k2) / np.sqrt((ci**2 + k1_over_k2) * (cj**2 + k1_over_k2))


for ratio in (0.1, 1.0, 10.0):
    print(f"K1/K2 = {ratio:>4}: rho(1, 0.9) = {rho_frozen(1.0, 0.9, ratio):.4f}")

cj = np.linspace(0.5, 1.0, 200)
fig, ax = plt.subplots(figsize=(3.8, 2.5), layout="constrained")
for ratio, shade in ((0.1, 0.8), (1.0, 0.5), (10.0, 0.2)):
    ax.plot(1 - cj, 1 - rho_frozen(1.0, cj, ratio), color=ep.style.neutral(shade), label=rf"$K_1/K_2$ = {ratio:g}")
ax.set_yscale("log")
ax.set_xlabel(r"wavelength mismatch $1 - c_j$")
ax.set_ylabel(r"$1 - \rho$")
ax.legend(fontsize=8)
plt.show()
```

For $K_1 = K_2$ and a 10 percent mismatch the formula gives
$\rho = 1.9/\sqrt{2 \times 1.81} \approx 0.9986$ (the middle line in the printout), a
small but nonzero and entirely spurious decorrelation between two channels of
an ideal achromatic instrument. Supplying propagated chromatic nominal fields
gives $A_i = c_i A_0$ along with $G$, which makes the heterodyne term pick up the
same $c_i c_j$ factor as the speckle-only term (both become proportional to
$c_i^2 c_j^2$) and restores $\rho_{ij} = 1$ exactly. A spectral correlation
length measured from a frozen, wavelength-scaled simulation with a static
nominal field is therefore partly measuring this artifact rather than the
instrument's own chromaticity. Propagated chromatic processes keep their
per-channel nodal fields instead of the shared scaling approximation. The
[code tutorial](../tutorials/cross_band_in_code) checks this closed form against
the coded correlation.

## Two-time statistics and ensemble conventions

`tau_s` damps both kernels by the synthesis autocorrelation $\rho_k(\tau)$,
giving the exact lagged covariance derived above; the mean is time-independent
because it depends only on $\Gamma_{ii}$. The formulas describe the exact-Gaussian
ensemble produced by `draw(renormalize=False)`. Passing `renormalized=True` adds
the closed-form correction for the per-draw-rms-exact ensemble from
`draw(renormalize=True)` (the default draw statistics), mirroring
`moments(renormalized=True)`; this correction is derived for equal time only, and
`cross_band_moments` raises if it is requested together with a nonzero `tau_s`.
The per-pixel maps scale as $w^2 y x$ in memory and `joint_covariance` as
$(w p)^2$, so a wide-band process on a fine grid should go through a mask-reduced
or per-pair workflow rather than materializing the full maps.

## What you can do now, and the next page

You can read a chromatic speckle process's cross-band correlation, effective
channel count and impropriety from the two kernels $\Gamma$ and $P$, evaluate
them by hand at a pixel and match the library to rounding, and tell a frozen-field
artifact from real chromaticity. The next page,
[related work](related-work), places these statistics against the speckle
literature they extend.

## References

- Goodman, Joseph W. (2015), *Statistical Optics*, 2nd ed., John Wiley & Sons,
  Hoboken, New Jersey.
- Schreier, Peter J. and Scharf, Louis L. (2010), *Statistical Signal
  Processing of Complex-Valued Data: The Theory of Improper and Noncircular
  Signals*, Cambridge University Press.
- Racine, René, Walker, Gordon A. H., Nadeau, Daniel, Doyon, René and Marois,
  Christian (1999), "Speckle noise and the detection of faint companions",
  Publications of the Astronomical Society of the Pacific 111, 587.
- Pogorelyuk, Leonid, Kasdin, N. Jeremy and Rowley, Clarence W. (2019),
  "Reduced order estimation of the speckle electric field history for
  space-based coronagraphs", The Astrophysical Journal 881, 126.
