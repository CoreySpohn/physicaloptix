---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Draw a boiling dark hole from one preparation

A boiling dark hole is shown in several forms: a paper still, a strip of
selected epochs, a movie, and a clip in a talk. Each form needs the same
science: the star of the optic at every epoch, the frames referenced to the
telescope peak, one display scale for the whole sequence, and the dark-zone trace.
`physicaloptix.viz.prepare_speckles` does that work once and returns an [eyepiece](https://eyepiece.readthedocs.io/en/latest/explanation/prepared-views.html)
prepared `Sequence`. Every output below reads that one sequence, so none of
them asks the optic again, and they cannot disagree about the data.

Drawing is left to eyepiece's renderer, `eyepiece.mpl`, for figures and
movies. The `viz` extra (`pip install 'physicaloptix[viz]'`) installs eyepiece
with its Matplotlib renderer. The records, scales, and sample-and-hold time rules
are described in eyepiece's
[prepared views guide](https://eyepiece.readthedocs.io/en/latest/explanation/prepared-views.html).

```{code-cell} python
:tags: [remove-cell]

import matplotlib

matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
```

```{code-cell} python
import hwostyle
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import HTML
from optixstuff.delivered_star import star_of
from optixstuff.grids import Frame, PixelGrid
from optixstuff.spectral import Band

import eyepiece.mpl as mpl
from eyepiece.prepared import find_element
from eyepiece.style import snapshot_profile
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
)
from physicaloptix.live import LiveOptics
from physicaloptix.viz import boiling_strip, prepare_speckles

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")
# Docs-build only, to keep the page images small. A figure script keeps the
# style's print resolution and omits this line.
plt.rcParams["savefig.dpi"] = 120

# One profile for every output on this page, taken once from the active
# style and sized from its rc settings.
PROFILE = snapshot_profile(
    text_size_pt=plt.rcParams["font.size"],
    stroke_width_pt=plt.rcParams["lines.linewidth"],
)
```

## A star and its history

`prepare_speckles` takes two things, and no camera is needed. **An optic** shows the
star for a wavefront. **A history** says which wavefront there was at each time, as a
table of named modes. Any optic will do whose modes have the names of the history: the
star of a linearized path, as here, a star that somebody else delivered, or a live
optic, which propagates the whole wavefront.

The path is a vortex coronagraph with a figure error on its pupil, 0.1 nm rms, which
leaks some light that stays. The modes are waves across the pupil with 3 to 7 cycles.
They wander by 0.15 nm in all, and forget where they were within an hour and a half.

```{code-cell} python
NM, D = 550.0, 6.0  # wavelength in nm, diameter in m
frame = Frame(NM, D, "circumscribed")
pupil, focal = PixelGrid.pupil(48), PixelGrid.focal(80, 0.4, frame)
x, y = map(np.asarray, pupil.coordinates())
r = np.hypot(x, y)

rng = np.random.default_rng(0)
figure = sum(
    np.cos(2 * np.pi * (a * x + b * y) + c) / np.hypot(a, b)
    for a, b, c in rng.uniform((-11, -11, 0), (11, 11, 6.3), (200, 3))
)
figure *= 0.1 / figure[r < 0.5].std()
disk = jax.nn.sigmoid(200 * (0.48 - r)) * (r < 0.5)
entrance = Field(disk * np.exp(2j * np.pi * figure / NM), pupil, PlaneKind.PUPIL)
stop = jax.nn.sigmoid(200 * (0.42 - r)) * (r < 0.5)
stages = (
    Stage("vortex", MultiScaleVortex.build(6, 48, q=16, window_size=8)),
    Stage("stop", SampledOptic(stop, pupil, PlaneKind.PUPIL)),
)
path = OpticalPath((*stages, Stage("focus", Fraunhofer(pupil, focal))))
modes = fourier_dm_basis(pupil, n_actuators=14, k_min=3.0, k_max=7.0, rms_nm=1.0)

process = linearize(path, entrance, modes, wavelength_nm=NM).to_speckle_process(
    decorr_hours=1.5, total_rms=0.15
)
```

`star_of` makes the optic. It wants a second one for planets, dust and sky, which here is
the same path, live. `reach_nm` says how far a mode may move before the line is no longer
to be trusted, and an image beyond it is marked and not drawn. `process.draw` gives the
history at the times that we ask for: thirty exposures a few minutes apart, with one
forty-minute pause in the middle.

```{code-cell} python
live = LiveOptics(entrance, OpticalPath(stages), Band(NM, NM), D)
star = star_of(process.response, live, reach_nm=0.5)

rng = np.random.default_rng(0)
gaps_s = rng.uniform(150.0, 330.0, 29)
gaps_s[17] = 2400.0  # a pause between exposures
times_s = np.concatenate([[0.0], np.cumsum(gaps_s)])
history = process.draw(jax.random.PRNGKey(0), times_s)
print(f"{len(history.names)} modes at {len(history.times_s)} times: {history.nm.shape}")
print(f"largest coefficient: {np.abs(history.nm).max():.3f} nm")
```

The view needs its pixels, in $\lambda/D$. They stay a few samples inside of the grid of
the linearized path, because a pixel that needs a sample from beyond its edge is unknown.
For contrast it also needs the peak of the star without the mask, as a share of the
star's light in one pixel of the same grid.

```{code-cell} python
view = PixelGrid.focal(72, 0.4, frame)
sky = view.to_arcsec(NM)
bare = live.without_mask().columns(jnp.zeros(2), 0.0, jnp.array([NM]), sky)
PEAK = float(bare.data.max() * sky.pixel_area)
print(f"brightest pixel without the mask: {PEAK:.3f} of the light")
```

## Preparing the sequence

`prepare_speckles` asks the star for all thirty instants in one program, and divides by
`peak`, so the frames are contrast. `trace=(3.0, 7.0)`
computes the mean over that annulus in $\lambda/D$ for every frame, from the
valid finite pixels only.

```{code-cell} python
sequence = prepare_speckles(
    star,
    history=history,
    times_s=times_s,
    grid=view,
    wavelength_nm=NM,
    peak=PEAK,
    trace=(3.0, 7.0),
    clock_fmt="t = {value:.2f} {unit}",
)
image = find_element(sequence.template, "image")
print(f"{len(sequence.times)} epochs, times in {sequence.time_unit!r}")
print(f"{image.scale.kind} scale from {image.scale.vmin:.2g} to {image.scale.vmax:.2g}")
```

The prepared frames are a total intensity, so the scale is logarithmic. Its
bounds span the 1st to the 99.9th percentile of every positive, finite, valid
sample in the whole sequence, which keeps a few near-zero pixels from taking
the color range. Every frame, strip panel, and movie frame uses this one
scale: renormalizing each epoch would make a quietly boiling dark hole and
one degrading by an order of magnitude look the same. Pass `bounds=` to pin
the window instead, for example to compare two runs.

Times are held in the largest unit that keeps the numbers readable, here
hours. The template carries stable element IDs: an `"image"` panel with a
`"clock"` label and an `"annulus"` region, over a `"trace"` panel holding the
full `"series"` path and the one-point `"active"` datum.

## A still

`sequence.frame(i)` is the complete state at one epoch. Rendering it with
`eyepiece.mpl.render` gives a figure on the full-sequence scale. The epoch
below is the first one after the pause; the straight segment in the trace is
the pause itself, a stretch with no samples in it, which the markers on the sampled epochs make plain.

```{code-cell} python
fig, axes = plt.subplots(
    2, 1, figsize=(4.0, 5.2), height_ratios=[3.0, 1.0], layout="constrained"
)
still = mpl.render(sequence.frame(18), axes=axes, profile=PROFILE)
# Speckle texture is busy, so give the clock a solid box, and mark each sampled epoch on the trace.
still.parts["clock"].set_bbox({"fc": "white", "ec": "none", "pad": 1.5})
still.parts["series"].set(marker="o", markersize=2.5)
```

The returned `MplResult` maps each element ID to its artist, so a single
part is adjusted through its handle. For example,
`still.parts["annulus"].set_visible(False)` hides the annulus outline.

## A strip of epochs

A comparison between chosen epochs belongs in a strip. `boiling_strip`
accepts the prepared sequence directly and draws the selected epochs' image
panels side by side, each labelled once, by its clock, with its acquisition
time. Every panel
shares one extent and one scale, so one colorbar and one y label serve them
all.

```{code-cell} python
strip = boiling_strip(sequence, indices=[0, 10, 18, 29], profile=PROFILE)
for key, part in strip.parts.items():
    if key.endswith("/clock"):
        part.set_bbox({"fc": "white", "ec": "none", "pad": 1.5})
```

Given raw input rather than a sequence, `boiling_strip` prepares it itself.
Preparing once and passing the sequence is what lets one preparation serve
a strip, a movie, and a talk.

## A movie

`eyepiece.mpl.animate` plays the sequence in physical time. The call below
asks for three seconds at ten frames per second: thirty output frames spaced
evenly from the first epoch to the last, each showing the most recent epoch
acquired at or before its time. Across the pause the display holds the last
exposure before it, rather than inventing states that were never observed.
The image, the trace datum, and the clock always name the same epoch.

```{code-cell} python
fig, axes = plt.subplots(
    2, 1, figsize=(3.6, 4.6), height_ratios=[3.0, 1.0], layout="constrained"
)
movie = mpl.animate(sequence, run_time=3.0, fps=10, axes=axes, profile=PROFILE)
movie.result.parts["clock"].set_bbox({"fc": "white", "ec": "none", "pad": 1.5})
movie.result.parts["series"].set(marker="o", markersize=2.5)
html = movie.jshtml(dpi=100)
plt.close(fig)
print("output frames:", movie.n_frames)
HTML(html)
```

The still, the strip and the movie did not ask the star again. `animate_speckles`
wraps preparation and this call in one step, for a movie that needs no other
output.

## A signed delta

The quantity decides the scale, not the sign of the data. With
`quantity="delta"` the frames are the change over the star without a history, a
signed change in contrast, and the preparation gives them a symmetric scale about zero with
the diverging residual colormap. Positive and negative excursions of equal
size then read as equally strong.

By default a delta's window spans the largest valid magnitude in the whole
sequence. Here the brightest few drifting speckles set that bound and leave
most of the field near zero, so the figure pins a narrower window with
`bounds=`.
A delta's bounds must be symmetric, and values beyond them are clipped to
the ends of the colormap, not masked.

```{code-cell} python
LIMIT = 1e-7
delta = prepare_speckles(
    star,
    history=history,
    times_s=times_s,
    grid=view,
    wavelength_nm=NM,
    peak=PEAK,
    quantity="delta",
    bounds=(-LIMIT, LIMIT),
    clock_fmt="t = {value:.2f} {unit}",
)
frame = delta.frame(18)
print(frame.quantity, frame.scale.kind, (frame.scale.vmin, frame.scale.vmax))

fig, ax = plt.subplots(figsize=(3.8, 3.1), layout="constrained")
drift = mpl.render(frame, ax=ax, profile=PROFILE)
```

The clock stays readable over the near-white zero of the diverging map
because a label drawn over an image carries a halo in the background color.

A precomputed `(n_t, y, x)` cube enters through the same function. The
preparation cannot know what such a cube holds, so the caller declares it:
`sample_kind="instantaneous"` (exposure-integrated frames are refused) and
`quantity="total"` or `"delta"`. A cube is borrowed as given, without a copy
or a dtype change, and a `numpy.ma.MaskedArray` has its mask captured as
validity, so masked pixels stay invalid in every output.

Below, the contrast frames prepared earlier stand in for a cube loaded from
disk, with the occulted core inside $2\,\lambda/D$ masked.

```{code-cell} python
frames = np.stack(
    [find_element(sequence.frame(i), "image").data for i in range(len(times_s))]
)
radius = np.hypot(*map(np.asarray, view.coordinates()))
core = radius < 2.0
cube = np.ma.masked_array(frames, mask=np.broadcast_to(core, frames.shape))
bare = prepare_speckles(
    cube, times_s=times_s, sample_kind="instantaneous", quantity="total"
)
first = bare.frame(0)
print(f"valid pixels in frame 0: {first.valid.mean():.3f}")
try:
    prepare_speckles(cube, times_s=times_s, quantity="total")
except ValueError as err:
    print("refused:", err)
```

## Watching the boil decorrelate

The signed frames also say how fast the speckles change. The left three panels are the drift alone at the
first epoch, at epoch 10 and at the last, on the same symmetric scale. The curve is the correlation, over the
3 to 7 $\lambda/D$ annulus, between the first frame and each later one, against the time since the first.
The dashed line is the correlation that the drift states for its modes. The light forgets faster: its part
that is quadratic in the modes follows the square of that line, and the part that is mixed with the still
light follows the line itself. The mean over many histories lies between the two, and one history, as here,
wanders by about 0.1 around that mean.

```{code-cell} python
drift_frames = np.stack(
    [find_element(delta.frame(i), "image").data for i in range(len(times_s))]
)
annulus = (radius > 3.0) & (radius < 7.0)
lag_h = (times_s - times_s[0]) / 3600.0
corr = [np.corrcoef(drift_frames[0][annulus], f[annulus])[0, 1] for f in drift_frames]
stated = process.drift.correlation(times_s)[0]
print(f"with the first frame: {corr[10]:.2f} at {lag_h[10]:.2f} h, {corr[-1]:.2f} at {lag_h[-1]:.2f} h")
print(f"stated for the modes: {stated[10]:.2f} and {stated[-1]:.2f}")

x0, x1, y0, y1 = view.extent()
fig = plt.figure(figsize=(7.6, 2.6), layout="constrained")
grid = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.6])
for k, i in enumerate((0, 10, len(times_s) - 1)):
    ax = fig.add_subplot(grid[k])
    ax.imshow(
        drift_frames[i], origin="lower", cmap="RdBu_r", vmin=-LIMIT, vmax=LIMIT,
        extent=[x0, x1, y0, y1],
    )
    ax.set_xlim(-9, 9)
    ax.set_ylim(-9, 9)
    ax.set_title(f"t = {lag_h[i]:.1f} h", fontsize=9)
    ax.set_xlabel(r"x ($\lambda/D$)")
    if k == 0:
        ax.set_ylabel(r"y ($\lambda/D$)")
ax = fig.add_subplot(grid[3])
pause = int(np.argmax(np.diff(lag_h))) + 1  # break the line across the pause, which has no samples
ax.plot(np.insert(lag_h, pause, np.nan), np.insert(corr, pause, np.nan), "o-", ms=3, color=hwostyle.roles.measured)
ax.plot(lag_h, stated, "--", color=hwostyle.roles.model)
ax.axhline(0.0, color="k", lw=0.6)
ax.set_xlabel("time since first frame (h)")
ax.set_ylabel("correlation")
plt.show()
```

## What you can do now, and the next page

You can take the star of a linearized path and a history of its modes, and draw them as a still, a strip of
epochs, a movie or a signed delta, with one scale and one set of data behind all of them. You can also read how
fast the speckles decorrelate from the same frames. The linearized path is explained in
[the speckle layer in code](../tutorials/speckle_layer_in_code); the drift statistics behind it are in
[speckles from first principles](../tutorials/speckles_from_first_principles). The next page, [Draw a field along its path](draw_a_field_along_its_path), draws the stages of an optical train instead of the epochs of a sequence.
