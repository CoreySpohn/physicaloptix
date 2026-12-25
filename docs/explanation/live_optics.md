# Live optics

`physicaloptix.live.LiveOptics` propagates light through a pupil relay each time an image is asked
for. This page gives the errors of its approximations and the times of its sums, each with the case
in which it was measured. The cases are synthetic, so check a design of your own. All times are for
one CPU thread of a shared computer and moved by up to 70 percent with its load. No GPU was measured.

## The size of a star

A star is the average of seven points. The rule is exact through degree five, and captures 8/9 of
a leak of sixth order. The error is in contrast, the largest at 2 to 5 $\lambda/D$ at 500 nm on a
6 m pupil.

| Diameter | Vortex charge | Mean contrast | Largest error |
|---:|---:|---:|---:|
| 1 mas | 4 | 3.6e-10 | 5e-14 |
| 1 mas | 6 | 7.6e-12 | 5e-14 |
| 2 mas | 6 | 1.1e-11 | 3e-12 |

### A star that is small enough to be a point

Seven points are seven propagations. A star that the coronagraph cannot tell from a point needs one, and the
optic says up to which diameter that is so:

```python
import dataclasses

optic = dataclasses.replace(optic, point_star_arcsec=1e-3)
```

The number is fixed, so the cost of an image is known before anything is compiled. The star keeps its real
diameter in the scene. The optic compares the two at each image. A larger star is an error that says how to
draw its disk, and so is a derivative in the diameter: one point does not change with it, and a fit that frees
the diameter would learn nothing about it without a word. The default is None, the disk of every star.

What one point leaves out is $d^2/32$ times the Laplacian of the image in the place of the star, for a
diameter $d$. It depends on the mask far more than on the star. This is the largest change of a pixel from 2 to
10 $\lambda/D$, in contrast, at 500 nm on a 6 m pupil whose wavefront errors of 12 to 13 pm rms leave a hole of 1e-10:

| Diameter | Charge four | Charge four, star 0.3 mas off | Charge six | Charge six, star 0.3 mas off |
|---:|---:|---:|---:|---:|
| 0.1 mas | 1.6e-13 | 3.6e-11 | 7e-15 | 2.4e-14 |
| 0.5 mas | 1.0e-10 | 1.0e-9 | 1.7e-13 | 7e-13 |
| 1 mas | 1.6e-9 | 5e-9 | 7e-13 | 5e-12 |

So behind a vortex of charge four a star of 0.5 mas is no point: its mean light in the hole is 6 percent more
than that of a point, and 43 percent more if it stands 0.3 mas off. A star of 1 mas doubles it.

An image took 2.0 s with seven points and 0.32 s with one, and an image with its derivative 6.5 and 0.93 s, for
256 samples and five wavelengths.

## The number of pupil samples

**With few samples across the pupil the starlight behind a vortex is that of the samples and not of the
design.** A drawing turns the edges of the pupil into a staircase, in gray where an edge crosses a cell,
and that scatters light into a deep null. Nothing in the image tells it from real starlight: every
status is 0. An exposure time or a noise floor then measures the grid.

A clear round pupil and a vortex null a point on the axis completely, so all of its light is false. This
is its rms contrast from 2 to 10 $\lambda/D$, over the peak of the star without the mask, with a stop of
nine tenths of the pupil and cells that hold their open area:

| Pupil samples | Charge four | Charge six |
|---:|---:|---:|
| 32 | 1.5e-7 | 2.4e-7 |
| 64 | 5e-9 | 9e-9 |
| 128 | 1.3e-10 | 1.9e-10 |
| 256 | 8e-12 | 9e-12 |

A planet like Earth has 1e-10 to 3e-10 of the light of its star. So 64 samples bury it, 128 make a second
one, and 256 are enough. Another pupil or stop moves these numbers by a factor of three. Ask for your own
design. {meth}`~physicaloptix.live.LiveOptics.grid_contrast` draws the star with your optic and with a
finer drawing of the same design, and gives the rms difference as a contrast:

```python
import jax

jax.config.update("jax_enable_x64", True)

from optixstuff.spectral import Band
from physicaloptix.design import (
    Prescription,
    SamplingPlan,
    VortexMask,
    circular_outline,
)
from physicaloptix.live import LiveOptics


def optic_with(n_samples, charge=6):
    """The same coronagraph on any number of samples."""
    stages = (("mask", VortexMask(charge)), ("stop", circular_outline(2.6)))
    design = Prescription(circular_outline(2.9), stages, 500.0, 6.0)
    drawn = design.draw(SamplingPlan(n_samples))
    return LiveOptics(drawn.entrance, drawn.path, Band(495.0, 505.0), 6.0)


coarse, finer = optic_with(64), optic_with(128)
assert 3e-9 < coarse.grid_contrast(finer) < 1e-8  # not for an Earth twin
```

The difference is what the coarser of the two leaks, to a few percent. Where the wavefront has a real error,
that light is in both drawings and drops out, but not its product with the false wave. An error of 5 nm rms gave
2e-5 of real starlight, and 64 samples changed it by 1e-7 rms, half a percent, against 1.4e-9 for the same
design without an error.

### A mask that fits the grid

This is the leakage of the same kind of design at eight places from 3 to 7.6 $\lambda/D$, in an arbitrary
unit. The second mask has a gray apodizer that was changed by at most 0.05, so that the field at those places
vanishes at 32 samples.

| Pupil samples | Uniform mask | Mask fitted at 32 samples |
|---:|---:|---:|
| 32 | 9.7e-8 | 1.3e-34 |
| 64 | 2.1e-9 | 1.1e-7 |
| 128 | 3.1e-11 | 9.8e-8 |

**An optimizer that works on one drawing finds such masks.** The score improves, its derivative is right and no
sample is marked. A fit that frees a stop or a wavefront against a deep null can do the same. So score every
result on finer drawings, together with the design from which it started:

```python
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
from optixstuff.grids import Frame, PixelGrid
from optixstuff.spectral import Band
from physicaloptix.design import (
    Prescription,
    SamplingPlan,
    VortexMask,
    circular_outline,
    score_at_samplings,
)
from physicaloptix.live import LiveOptics

stages = (("mask", VortexMask(4)), ("stop", circular_outline(2.4)))
design = Prescription(circular_outline(2.9), stages, 500.0, 6.0)
lod = Frame(500.0, 6.0, "circumscribed").lod_to_arcsec(500.0)
grid = PixelGrid.regular((41, 41), 0.25 * lod, "arcsec")


def leakage(drawn):
    """Brightest starlight from 3 to 5 lambda/D, for a star of 1 mas."""
    optic = LiveOptics(drawn.entrance, drawn.path, Band(495.0, 505.0), 6.0)
    star = optic.columns(jnp.zeros(2), 1e-3, jnp.array([500.0]), grid).data[0]
    r = jnp.hypot(*grid.coordinates()) / lod
    return jnp.max(jnp.where((r > 3) & (r < 5), star, 0.0)) * lod**2


scores = score_at_samplings(design, [SamplingPlan(n) for n in (32, 49, 73)], leakage)
assert scores[2] < scores[1] < scores[0]
```

For a design with a `DiscOcculter`, build the optic from `drawn.over_band()`. The drawing itself has the
occulter at one wavelength, and `over_band` keeps the size of its pixels on the sky at all of them.

## The size of a wavefront mode

{func}`~physicaloptix.zernike_basis`, {func}`~physicaloptix.fourier_dm_basis` and
{func}`~physicaloptix.segment_ptt_basis` make the maps of `LiveOptics.modes`. **A coefficient of 1 is
1 nm rms over the full disk or the full segment, without the obstructions of the pupil.** The factor
is a closed form, so a coefficient means the same wavefront on every grid, and one that was fitted on
one drawing holds on another.

The light ends at the edge of the pupil, and a mode does not. A Zernike polynomial goes on to the last
cell that the disk can light. From there on the mode holds the value that it has there, so nothing grows
in the dark corners of the grid. Take the rms of a map under the light. A pupil that is wider than the
`diameter` of the modes gets the value of the rim in its outer part.

This is the error of the wave that a mode adds to the image, over that wave, at 200 places from 2 to
12 $\lambda/D$, against closed Fourier transforms.

| Pupil samples | Noll modes 4 to 37 | Piston and tilts of one segment of 19 |
|---:|---:|---:|
| 64 | 0.7 to 2.5 percent | 0.8 to 1.3 percent |
| 128 | 0.16 to 0.62 | 0.2 to 0.4 |
| 256 | 0.04 to 0.15 | 0.05 to 0.08 |
| 512 | 0.01 to 0.04 | 0.02 to 0.03 |

If a mode stopped at the rim, the cells there would have a step, another one on every grid, and a
solver would use it. Noll modes 4 to 45 dig a dark hole at 16 places behind a vortex of charge four on
a drawing with 128 samples, from a contrast of 4e-6 to below 1e-12. On drawings with 97, 193 and 256
samples 1.5e-10 to 3.3e-10 is left. With modes that stop at the rim it is 4e-9 to 7e-8.

### Modes of segments

The entrance and the modes have to come from one outline, `SegmentedPupil.outline`. In a cell that two
segments share, each mode counts with the share of its segment in what is open there, and only the exact
share of light in that cell makes the product right. So `segment_ptt_basis` takes the entrance and refuses
one with light where the segments leave no opening for it, which is another pupil, or this one drawn by
counting points. With cells in or out the wave of a mode errs by 1.5 to 4.6 percent at 128 samples.

Less light is allowed, because struts take some. A gray mask that rises toward the rim looks like another
pupil. Make the modes from the entrance without the mask, and put the mask on afterwards.

This is right to first order in the path. The next order is half the product of the two shares times the
square of the phase step between the segments. In an evenly shared cell it is 5 percent of the field for a
step of 100 nm at 1000 nm, because one path cannot dim a cell in which two waves cancel. Where a strut covers
a part of a shared cell, the shares are those without the strut.

```python
from optixstuff import SegmentedPupil
from physicaloptix import segment_ptt_basis
from physicaloptix.design import Prescription, SamplingPlan

pupil = SegmentedPupil(n_rings=2, segment_point_to_point_m=1.5, segment_gap_m=0.01)
design = Prescription(pupil.outline, (), 500.0, pupil.circumscribed_diameter_m)
entrance = design.draw(SamplingPlan(128)).entrance
modes = segment_ptt_basis(pupil, entrance)
assert modes.n_modes == 3 * pupil.n_segments
```

### Edges that a fit can move

A mirror and a stop can be given as outlines. {class}`~physicaloptix.PlacedStop` draws one on the pupil
grid from the exact share of each sample that is open, so a gap that is a quarter of a sample wide
takes a quarter of its light. As the `entrance` of `LiveOptics` it is the mirror under even light, and as
a stage of the path it is a stop:

```python
from dataclasses import replace

from optixstuff import Placement
from optixstuff.grids import PixelGrid
from physicaloptix import PlacedStop

mirror = PlacedStop(
    pupil.outline,
    Placement(frame="pupil"),
    PixelGrid.pupil(128),
    {"gap": 0.0},
    pupil_diameter_m=pupil.circumscribed_diameter_m,
)
darker = replace(mirror, edge_offset_m={"gap": -1e-3})
assert darker.transmission().sum() < mirror.transmission().sum()
```

The free values are `edge_offset_m`, in meters and positive away from the light, and the shift, clock,
size and shear of `placement`. An image has slopes in all of them.

The samples of a `PlacedStop` are not the bare shares: 1/24 of their second difference is taken off, so that
the image of few samples is right to fourth order (see [what a raster value holds](raster_values.md)).
For a mirror of 18 segments and a stop with 14 holes behind a round mask, at 4.4 um and with 4e5 electrons
in the brightest pixel, a fit to exact images from 256 samples across 6.6 m is off by 0.04 mm in the edge
of the stop and by 0.005 mm in the gaps, where the noise allows 0.05 mm and 0.01 mm. With the bare shares it
is off by 0.31 mm and 0.03 mm.

An entrance is brought to unit power. A mirror that is a `PlacedStop` counts each sample that an edge cuts
for its open share, so in phase at the middle of an image the light is that of the open area, to rounding.
The samples of a `Field` are amplitudes and count for their squares: a mirror drawn that way with gray
samples has too little power, and its images are too bright, by 1 percent for gaps of 7 mm in samples of
26 mm. `LiveOptics.open_share` is the area that goes with either count.

### Modes of the amplitude

`LiveOptics.amplitude_modes` takes maps without unit on the entrance pupil, with names, in a
{class}`~physicaloptix.ModeBasis` of kind `"amplitude"`. The field is that of the entrance at unit power,
times one plus their sum: a coefficient of 0.01 of a map that is 1 everywhere brightens the image by
2 percent. Give maps as the detector sees the pupil, like those of `modes`. A wavefront is in nm and does
not reach them. A fit names their coefficients, `optic.amplitude_modes.coeffs`, and the width of their
prior is one number for each mode.

Modes of single segments are named modes like any other: append their maps to the `B` of `modes`, or of
`amplitude_modes`, with a name for each. `segment_ptt_basis` draws them for an entrance that comes from
a segmented outline, and a pupil that is a raster needs its maps from whoever made the raster.

### Size of the image

A camera can magnify the image by more than diffraction does, differently from one wavelength to the next.
`LiveOptics.size` holds that growth as coefficients about `size_reference_nm`: at the wavelength `nm` the
image is magnified about the optical axis by `1 + size[0] + size[1] * (nm - size_reference_nm) / 1000 + ...`.
The light stays the same, so a factor of 1.01 lowers the surface brightness by 2 percent, an even sky
included. A source at an angle appears at that angle times the factor. The checks of sampling and reach
use lambda/D without it. A magnification is close to degenerate with the width of the pupil and with a
constant growth of the mask, so give it a prior.

### Coefficients stored with earlier versions

Before version 5 a mode was divided by the rms of its own samples inside the rim. **Multiply a stored
coefficient by the factor of its mode and of its grid** to get the same wavefront inside the rim. The first
three columns are for a disk as wide as the grid, which is the default. The others are for a disk through the
outermost centers of the cells, `diameter=(n - 1) / n`, which is that of STPSF.

| Noll mode | 64 samples | 128 | 256 | 64, STPSF | 128, STPSF | 256, STPSF |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0.9966 | 0.9982 | 1.0001 | 1.0068 | 1.0019 | 1.0006 |
| 5 | 0.9979 | 0.9982 | 1.0006 | 1.0027 | 1.0001 | 0.9996 |
| 6 | 0.9953 | 0.9981 | 0.9996 | 1.0111 | 1.0036 | 1.0016 |
| 7 | 0.9950 | 0.9973 | 1.0001 | 1.0102 | 1.0028 | 1.0009 |
| 8 | 0.9950 | 0.9973 | 1.0001 | 1.0102 | 1.0028 | 1.0009 |
| 9 | 0.9949 | 0.9972 | 1.0001 | 1.0103 | 1.0028 | 1.0009 |
| 10 | 0.9949 | 0.9972 | 1.0001 | 1.0103 | 1.0028 | 1.0009 |
| 11 | 0.9933 | 0.9964 | 1.0002 | 1.0134 | 1.0037 | 1.0012 |
| 12 | 0.9915 | 0.9964 | 0.9994 | 1.0202 | 1.0066 | 1.0029 |
| 13 | 0.9951 | 0.9964 | 1.0009 | 1.0070 | 1.0009 | 0.9995 |
| 14 | 0.9879 | 0.9959 | 0.9997 | 1.0197 | 1.0091 | 1.0022 |
| 15 | 0.9988 | 0.9968 | 1.0006 | 1.0080 | 0.9985 | 1.0001 |
| 16 | 0.9918 | 0.9956 | 1.0002 | 1.0166 | 1.0046 | 1.0015 |
| 17 | 0.9918 | 0.9956 | 1.0002 | 1.0166 | 1.0046 | 1.0015 |
| 18 | 0.9917 | 0.9955 | 1.0002 | 1.0168 | 1.0046 | 1.0015 |
| 19 | 0.9917 | 0.9955 | 1.0002 | 1.0168 | 1.0046 | 1.0015 |
| 20 | 0.9916 | 0.9954 | 1.0002 | 1.0173 | 1.0047 | 1.0015 |
| 21 | 0.9916 | 0.9954 | 1.0002 | 1.0173 | 1.0047 | 1.0015 |
| 22 | 0.9903 | 0.9948 | 1.0002 | 1.0194 | 1.0055 | 1.0017 |
| 23 | 0.9919 | 0.9947 | 1.0013 | 1.0117 | 1.0017 | 0.9994 |
| 24 | 0.9886 | 0.9949 | 0.9992 | 1.0278 | 1.0093 | 1.0041 |
| 25 | 0.9969 | 0.9952 | 1.0009 | 1.0127 | 0.9984 | 1.0003 |
| 26 | 0.9835 | 0.9942 | 0.9996 | 1.0277 | 1.0129 | 1.0032 |
| 27 | 0.9833 | 0.9946 | 1.0003 | 1.0009 | 1.0041 | 1.0002 |
| 28 | 0.9968 | 0.9945 | 1.0002 | 1.0421 | 1.0072 | 1.0033 |
| 29 | 0.9890 | 0.9941 | 1.0003 | 1.0221 | 1.0063 | 1.0020 |
| 30 | 0.9890 | 0.9941 | 1.0003 | 1.0221 | 1.0063 | 1.0020 |
| 31 | 0.9888 | 0.9940 | 1.0003 | 1.0225 | 1.0064 | 1.0020 |
| 32 | 0.9888 | 0.9940 | 1.0003 | 1.0225 | 1.0064 | 1.0020 |
| 33 | 0.9886 | 0.9939 | 1.0003 | 1.0233 | 1.0065 | 1.0020 |
| 34 | 0.9886 | 0.9939 | 1.0003 | 1.0233 | 1.0065 | 1.0020 |
| 35 | 0.9884 | 0.9937 | 1.0003 | 1.0244 | 1.0066 | 1.0021 |
| 36 | 0.9884 | 0.9937 | 1.0003 | 1.0244 | 1.0066 | 1.0021 |
| 37 | 0.9878 | 0.9935 | 1.0003 | 1.0244 | 1.0071 | 1.0023 |

This is the factor for other grids and disks:

```python
import numpy as np
from optixstuff.grids import PixelGrid
from physicaloptix import zernike_basis


def new_over_old(n_samples, last_mode, diameter=1.0):
    """What to multiply stored coefficients of Noll modes 1 to last_mode by."""
    grid = PixelGrid.pupil(n_samples)
    inside = np.hypot(*np.meshgrid(*grid.regular_axes())) <= diameter / 2
    modes = np.asarray(zernike_basis(grid, last_mode, diameter=diameter).B)
    return 1 / np.sqrt(np.mean(modes[:, inside] ** 2, axis=1))


factors = new_over_old(128, 37)
np.testing.assert_allclose(factors[[3, 36]], [0.9982, 0.9935], atol=5e-5)
```

- **Fourier modes** of up to 10 cycles across the pupil changed by at most 0.17, 0.05 and 0.01 percent at 64, 128
  and 256 samples.
- **Pistons of segments** did not change if cells were in or out, the old default. With 8 by 8 points in each
  cell the factor is 1.022 to 1.030, 1.012 to 1.015 and 1.006 to 1.007 at 64, 128 and 256 samples on the EAC1
  pupil.
- **Tilts of segments** changed by up to 5, 2.3 and 1.4 percent with cells in or out, and by up to 6.5, 3.7 and
  1.6 percent with 8 by 8 points, another factor for each segment.
- **Coefficients of a tilt-free basis** belong to mixtures of modes. With the two bases `old` and `new`, made
  by `tilt_free_basis` from the old and the new modes, and the factors `f` of those modes, they are
  `new.retained @ (f * (old.retained.T @ c_old))`.
- **A covariance** $\Sigma$ of coefficients becomes $D \Sigma D$, with the factors on the diagonal of $D$.
- **When this holds.** All lit cells lie inside of `diameter`, because the old modes were zero beyond it. The disk
  of STPSF is one sample narrower than its pupil. There the formula for a tilt-free basis errs by up to 30 percent of
  a map at 32 samples and 6 percent at 128. All of it inside the disk is piston and tilt, which belong to the pointing.
- **What has to be done again:** a fit with a prior on the coefficients, unless the prior is carried over in the same
  way, and a hole or a fit that used the step of the old modes in the cells on the rim.

## A drift during the exposure

The spread of a wavefront is averaged with two points per column of its root. The error is that of
the worst pixel, as a share of the starlight in it, for ten modes at 3 to 6 $\lambda/D$. The
occulter is at 2100 nm with a static error of 70 nm.

| Mask | Spread | Error |
|---|---|---:|
| Occulter | 7.5 nm in total | 0.04 percent |
| Occulter | 7.5 nm per mode | 1.2 percent |
| Vortex of charge six, 500 nm | 100 pm per mode | 1.4 percent |

Compare a larger drift with an average over more wavefronts.

The star and the drift are averaged together, because their joint terms matter near a deep null. For
a star of 1 mas behind a vortex of charge six at 500 nm and 6 m, with ten modes of 2 pm each and a
mean contrast of 1e-10, adding the two changes separately errs by 1.8e-14 in contrast. At 20 pm and a
mean contrast of 1e-7 it errs by 1.8e-12.

## Propagation in 32 bits

These errors are for a vortex of charge six at 3 to 8 $\lambda/D$ with 40 modes. The step is that of a
least-squares fit of the modes.

| Mean contrast | Median error of a pixel | Error of the step |
|---:|---:|---:|
| 2.5e-10 | 0.03 percent | 0.45 percent |
| 2.9e-9 | 0.01 percent | 0.12 percent |
| 2.9e-8 | 0.004 percent | 0.05 percent |

In another case with two modes and a mean contrast of 9.5e-11, one pixel in twenty erred by more than
0.53 percent. Use 64 bits for accepted values and their uncertainties.

## Extended light

`apply` takes light on the points of a lattice, `optic.lattice(grid)`, and counts each value as a
point there. A pupil of width $D$ passes nothing finer than one cycle per $\lambda/D$ into the
response to the sky, so points closer than half of the shortest wave hold everything that the telescope
can see. Light from any place between them goes onto them with
`lattice.deposit`, or in cells with `lattice.deposit_cells`, and the image is that of the light at its
own places. The points are $\lambda/4D$ apart at the blue edge, and `lattice.error` is 6e-8 of what a
clear pupil gives at most.

`skyscapes.light.lattice_flux` puts a disk on the lattice from cells of $\lambda/8D$. The errors below
are shares of the peak of the disk's image behind a charge six vortex, against cells of
$0.045\,\lambda/D$ over the same square.

| Disk | Largest error |
|---|---:|
| sharp inner edge at 3 $\lambda/D$, integrated over each cell | 4e-4 |
| belt 1 $\lambda/D$ wide, read once in each cell | 3e-8 |
| belt 0.2 $\lambda/D$ wide | 5e-7 |
| belt 0.1 $\lambda/D$ wide | 4e-6 |

A lattice that was laid for a smaller mirror, or a redder band, cannot hold what a sharper optic sees.
`apply` compares its cutoff with its own and refuses a lower one.

The points also lie around the square that the light comes from, 7 on each side, and all of them
inside `reach_arcsec`. A pupil with few samples therefore has a small square: `lattice.room_arcsec` is
half of its width.

### Light from beyond the points

The square ends 8 $\lambda/D$ past the samples of the image, for every optic
(`Lattice.room_for`). The sky does not end there. The wings of an image fall as the third power of the
distance, so an even sky behind a clear pupil still gets one percent of its light from farther than
20 $\lambda/D$, and behind a mask the share is several times larger where the mask is dark. No square
is wide enough to leave that out.

`apply` gives the light on the points and no more, and marks nothing. `optixstuff.far_sky.FarSky`
stands for the rest: `uniform`, an even sky without an end, less `apply` of an even sky on the same
points is what an even sky beyond them gives, and `FarSky` says how bright the real sky is out there as
each pixel sees it, and how far that can be wrong. `coronagraphoto` adds this light for the disk and
the galaxies of a scene, and marks the pixels for which it is not good enough.

Behind a mask `apply` and `uniform` both run backward from each sample, and the pass is the same for
all light of the sky. `apply_together` takes any number of maps and even skies and makes that pass
once. A wavefront at the entrance only multiplies its result by a phase. So `jax.vmap` over wavefronts
makes the pass once as well, and then reads the points for each of them.

### The choice between the sums

All ways to form the sum give the same image. For a stop alone, 122 by 122 samples and 73 by 73 points
of light took 5.4 s with one propagation per point and 6 to 12 ms with one product.

Behind a mask there are two ways, and the optic compares their counts. One takes a propagation for each
point of light. The other takes one backward propagation for each sample of the image. Two short Fourier
transforms of its result give how much light the sample takes from every direction, at steps of half
$\lambda/D$, and those steps hold all of it. The sum over these directions is the read. A drift of $R$
columns needs $1 + 2R$ reads and no further propagation.

A read takes the same time for any number of points: 64 samples and four columns of drift took 0.81 s
with 115 by 115 points and 0.78 s with 271 by 271. These are times for one sample, on two threads of a
server.

| Pupil samples | Propagation, occulter | Propagation, vortex | Read |
|---:|---:|---:|---:|
| 128 | 4.2 ms | 3.2 ms | 0.9 ms |
| 256 | 27 ms | 10 ms | 3.9 ms |

The optic takes a read as 0.3 of a propagation.

### An even sky

An even sky behind a mask took 16 to 23 s for 122 by 122 samples. It holds light from outside the lattice that
the mask scatters into the image. Without that light an even sky loses, on the axis behind a vortex
of charge six, 40 percent with 24 pupil samples and 19 percent with 48. Behind an occulter it loses 4
and 1.6 percent.

### Fewer wavelengths

Behind a mask the way to a faster image is a coarse wavelength rule. These are the largest errors
over the maximum of the image, against 68 wavelengths and for a spectrum with a line.

| Wavelengths | Disk, occulter | Sky, occulter | Disk, vortex | Sky, vortex |
|---:|---:|---:|---:|---:|
| 1 | 1.3e-5 | 4.3e-5 | 1.5e-4 | 2.5e-4 |
| 2 | 6.6e-7 | 9.8e-7 | 1.1e-6 | 1.1e-6 |
| 3 | 1.7e-7 | 2.3e-7 | 2.8e-8 | 2.3e-8 |

## A package for yield codes

`yippy.write_optics` writes the yield input package of a `LiveOptics`, as of any
optic. This library does not import it.

## Memory of a gradient

For two relays with a stop, 256 pupil samples and 68 wavelengths, the gradient of
`OpticalPath.focal_field` was estimated to need 1.06 to 1.09 GB for its intermediate values. With a
checkpoint at each wavelength it needs 0.06 GB. `LiveOptics` has that checkpoint.
