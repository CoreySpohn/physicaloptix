---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Draw a field along its path

A propagation map shows a field along its direction of travel: the
transverse cut of the field at each distance $z$, stacked into one picture
with $z$ running to the right, as on an optical bench, and the transverse
coordinate $x$ running up. `physicaloptix.viz.plot_propagation` draws one
from an array indexed `[z, x]`, which is what a loop that propagates a 1D
field to each distance in turn produces.

Each cell is drawn at its true edges, computed from the pixel-center
coordinates, so a logarithmic or otherwise nonuniform $z$ needs no
resampling, and nothing is interpolated. Bench elements are drawn on top in
data coordinates: an opaque screen with openings, a phase screen drawn as its
phase, and a dashed marked plane.

The three maps below are computed on the page with NumPy. Each propagates a
1D scalar field by the angular spectrum: the field is Fourier transformed,
multiplied by the exact transfer function
$\exp\!\left(i 2\pi z \sqrt{1/\lambda^2 - f^2}\right)$, and transformed
back. Lengths are in wavelengths ($\lambda = 1$).

```{code-cell} python
:tags: [remove-cell]

import matplotlib

matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
```

```{code-cell} python
import eyepiece as ep
import hwostyle
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import HTML

from physicaloptix.viz import plot_propagation

hwostyle.use("light")
# Docs-build only, to keep the page images small.
plt.rcParams["savefig.dpi"] = 120


def angular_spectrum(field, dx, z, pad=1):
    """Propagate a 1D field by z (wavelengths) on a window pad times wider."""
    n = field.size
    total = pad * n
    start = (total - n) // 2
    padded = np.zeros(total, dtype=complex)
    padded[start : start + n] = field
    f = np.fft.fftfreq(total, d=dx)
    kz = np.sqrt((1.0 - f**2).astype(complex))  # decays past f = 1 / lambda
    out = np.fft.ifft(np.fft.fft(padded) * np.exp(2j * np.pi * z * kz))
    return out[start : start + n]
```

## A slit from near to far

A plane wave through a slit of width $b$ casts a sharp shadow just behind it
and spreads into the far-field $\mathrm{sinc}^2$ pattern far away. The
distance that separates the two regimes is set by the Fresnel number
$N_F = (b/2)^2 / (\lambda z)$, so the natural axis is $N_F$ on a log scale.
The rows below are taken at Fresnel numbers from 20 down to 0.1. Because
$N_F$ falls with distance, the decreasing `z` passed in draws with its axis
inverted: the slit is off to the left and the far field is on the right.

```{code-cell} python
b, dx = 16.0, 0.125
n_window = 4096  # the window holds the far-field spread at N_F = 0.1
x_full = (np.arange(n_window) - n_window / 2 + 0.5) * dx
slit = (np.abs(x_full) <= b / 2).astype(complex)
keep = np.abs(x_full) <= 3.0 * b

nf = np.geomspace(20.0, 0.1, 64)
rows = [angular_spectrum(slit, dx, (b / 2) ** 2 / value)[keep] for value in nf]
slit_map = np.abs(np.array(rows)) ** 2  # indexed [z, x]

fig, ax = plt.subplots(figsize=(7.0, 3.6), layout="constrained")
res = plot_propagation(
    slit_map,
    x_full[keep] / b,
    nf,
    ax=ax,
    kind="intensity",
    z_scale="log",
    z_label=r"Fresnel number $N_F = (b/2)^2/(\lambda z)$, farther to the right",
    x_label="$x / b$",
    elements=[("plane", 1.0, "$N_F = 1$")],
    cbar_label="intensity / incident",
)
plt.show()
```

The near field keeps the slit's edges, with Fresnel ripples inside the lit
region. Around $N_F = 1$ the ripples merge, and well past it the pattern
only widens: the far field is the same shape at every distance, scaled.

Three rows of the map make that concrete. The far-field row has a first dark null where the angular
spectrum of the slit first vanishes, at $x = \lambda z / b$, which in these units is $x/b = 1/(4 N_F)$. The
cell reads the null off the computed row, as the lowest point between 1.5 and 3 $b$, and prints the estimate
beside it.

```{code-cell} python
xs = x_full[keep] / b
picks = [int(np.argmin(np.abs(nf - target))) for target in (20.0, 1.0, 0.1)]
far = slit_map[-1]
window = np.nonzero((xs > 1.5) & (xs < 3.0))[0]
null = window[int(np.argmin(far[window]))]
print(f"first null of the far-field row: x/b = {xs[null]:.2f}, from 1/(4 N_F) = {1 / (4 * nf[-1]):.2f}")

fig, ax = plt.subplots(figsize=(5.2, 2.6), layout="constrained")
for i, shade in zip(picks, (0.8, 0.5, 0.15)):
    ax.plot(xs, slit_map[i], color=ep.style.neutral(shade), label=rf"$N_F$ = {nf[i]:.2g}")
ax.set_xlabel("$x / b$")
ax.set_ylabel("intensity / incident")
ax.legend(fontsize=8)
plt.show()
```

## A lens focusing a plane wave

A lens is a phase screen: it delays the field at each height by the optical
path that makes every point of the lens one path length from the focus. The
`"phase"` element draws it that way, a thin strip colored by the wrapped
phase, beside an opaque screen that limits the beam to the lens width, and a
`"plane"` element marks the focal plane. The map is the instantaneous field
$\mathrm{Re}\,E$, whose colormap is centered on the background: zero is the
background color, positive values run to the starlight color, and negative
values run to a muted complement of it at the same lightness, so the unlit
regions take the background color and the two signs read as equally strong.

```{code-cell} python
width, focal = 20.0, 40.0
pitch = 0.1
x = (np.arange(300) - 149.5) * pitch
z = np.arange(-8.0, 62.0, pitch) + pitch / 2


def lens_phase(u):
    return -2.0 * np.pi * (np.sqrt(u**2 + focal**2) - focal)


behind = np.where(np.abs(x) <= width / 2, np.exp(1j * lens_phase(x)), 0.0)
lens_map = np.array(
    [
        np.full(x.size, np.exp(2j * np.pi * zj)) if zj < 0 else
        angular_spectrum(behind, pitch, zj, pad=8)
        for zj in z
    ]
)

fig, ax = plt.subplots(figsize=(7.0, 3.0), layout="constrained")
lens = plot_propagation(
    lens_map,
    x,
    z,
    ax=ax,
    kind="real",
    vlim=2.0,
    elements=[
        ("screen", 0.0, [(-width / 2, width / 2)]),
        ("phase", 0.0, -width / 2, width / 2, lens_phase),
        ("plane", focal, "focal plane"),
    ],
    cbar_label="field / incident",
)
ax.set_aspect("equal")
```

The map's `update` redraws it from a new field on the same grid, keeping the
color range of the first frame, so an animation over one period does not
rescale. Advancing the time by $t$ periods multiplies the field by
$e^{-i 2\pi t}$:

```{code-cell} python
frames = np.arange(8) / 8.0


def draw(_fig, t):
    lens.update(lens_map * np.exp(-2j * np.pi * t))


anim = ep.animate(fig, draw, frames, fps=8)
HTML(anim.jshtml(dpi=72))
```

## A Talbot carpet

A periodic field images itself as it propagates. For a grating of period
$p$, the paraxial Talbot length is $z_T = 2p^2/\lambda$: the field repeats at
$z_T$, repeats shifted by half a period at $z_T/2$, and at $z_T/4$ a pure
phase ripple has turned into the strongest intensity ripple. The field below
starts as a plane wave that meets the phase ripple
$\exp\left(i\phi_0 \cos(2\pi x/p)\right)$ with $\phi_0 = 0.5$ rad at
$z = 0$, two periods across a periodic window, so no padding is needed. The
map is far coarser in $z$ than a wavelength, so the field is drawn with its
carrier $e^{i 2\pi z}$ removed: the slowly varying envelope, whose phase is
the ripple's. The intensity map is the carpet; the phase map below it shows
the phase ripple coming back at the half and full planes, where the
intensity is flat again.

```{code-cell} python
p, phi0 = 16.0, 0.5
z_talbot = 2.0 * p**2
pitch = p / 128
x = (np.arange(256) + 0.5) * pitch - p
z = np.linspace(-0.04, 1.05, 300) * z_talbot


def ripple(u):
    return phi0 * np.cos(2.0 * np.pi * u / p)


start = np.exp(1j * ripple(x))
carpet = np.array(
    [
        np.ones(x.size) if zj < 0 else
        angular_spectrum(start, pitch, zj) * np.exp(-2j * np.pi * zj)
        for zj in z
    ]
)
planes = [
    ("plane", z_talbot / 4, "$z_T/4$"),
    ("plane", z_talbot / 2, "$z_T/2$"),
    ("plane", z_talbot, "$z_T$"),
]

fig, (top, bottom) = plt.subplots(
    2, 1, figsize=(7.0, 4.6), sharex=True, layout="constrained"
)
_ = plot_propagation(
    carpet,
    x,
    z,
    ax=top,
    kind="intensity",
    z_label="",
    elements=[("phase", 0.0, -p, p, ripple), *planes],
    cbar_label="intensity",
)
_ = plot_propagation(
    carpet,
    x,
    z,
    ax=bottom,
    kind="phase",
    elements=planes,
)
plt.show()
```

Rows of the carpet at the quarter, half and full planes show the ripple directly. For a small phase ripple
$\phi_0$ the quarter-plane intensity ripple is $1 + 2\phi_0\cos(2\pi x/p)$, a peak-to-peak swing of $4\phi_0$,
which the cell compares with the computed row. The computed swing is somewhat smaller because 0.5 rad is not a
small ripple. The rows at $z = 0$, $z_T/2$ and $z_T$ are flat lines at an intensity of one, because the field
there is again a pure phase ripple, which carries no intensity ripple.

```{code-cell} python
fig, ax = plt.subplots(figsize=(5.2, 2.9), layout="constrained")
for frac, shade in ((0.0, 0.3), (0.25, 0.95), (0.5, 0.5), (1.0, 0.7)):
    j = int(np.argmin(np.abs(z - frac * z_talbot)))
    row = np.abs(carpet[j]) ** 2
    ax.plot(x / p, row, color=ep.style.neutral(shade), label=rf"$z = {frac:g}\,z_T$")
    if frac == 0.25:
        print(f"quarter-plane peak-to-peak: {row.max() - row.min():.2f}, from 4 phi_0 = {4 * phi0:.2f}")
ax.set_xlabel("$x / p$")
ax.set_ylabel("intensity")
fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=4, fontsize=8)
plt.show()
```

The exact transfer function differs slightly from the paraxial one for the
diffracted orders, so the revival at $z_T$ is close to, not exactly, the
starting field; the difference shrinks as $p/\lambda$ grows.

## Inspect a live pupil before a stop

For a scalar `LiveOptics`, give the same output grid as for the image.
It fixes the rotation of a point offset in arcsec. A tap on a stage
would include its action. Here the field stops just short of it.

```python
def incoming(live, grid, name, offset_arcsec, wavelength_nm):
    field = live.field_before(name, offset_arcsec, wavelength_nm, grid=grid)
    whole = live.path.parity()
    prefix = live.path.parity(before=name)
    signs = tuple(a * b for a, b in zip(whole, prefix, strict=True))
    return field, signs
```

The signs (x, y) take an entrance mode from its stored orientation to
this plane. Reverse columns for a negative x and rows for a negative y.
Before an image exists, its blue-edge cutoff in cycles per arcsec is
`1 / live.lod_arcsec(live.band.low_nm)`. Otherwise use `image.cutoff`.

To keep one output per input mode, even a mode that becomes zero, subtract
the best plane before propagation. Here the weights are uniform. The
coordinates in meters run along columns and rows respectively.

```python
import numpy as np
from physicaloptix.elements import remove_piston_tilt

y, x = np.indices((5, 6)) * 0.02
maps = np.stack([1 + x - y, x * y])
free = remove_piston_tilt(maps, np.ones_like(x), np.stack([x, y]))
```

## What you can do now, and the next page

You can turn a loop that propagates a 1D field to a list of distances into a propagation map, and mark screens,
openings and planes on it. The physics behind the first map, and the same change from shadow to far field drawn
three other ways, is in [Near field and far field](../explanation/near_and_far_field). The next page, [Draw a ray train](draw_a_ray_train), follows rays through an optical train instead of a wave.
