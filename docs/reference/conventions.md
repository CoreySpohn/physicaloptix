---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Conventions

This page is the reference for the choices every grid, field, and propagator in
physicaloptix shares. The tutorials introduce each one on a worked case first; this page states
them in full so that a result can be checked against them. Terms are defined in the
[glossary](glossary). The sections are, in order: coordinates and units, the half-pixel grid, what a raster value holds, signs and phases,
orientation and parity, transform normalization and sampling gates, wavelength binding, plane tags, validation at
construction, intensity and contrast, wavefront error, the speckle process, precision, the image boundaries of
coronagraph products, and the PROPER-style operations.

```{code-cell} python
:tags: [remove-cell]

import matplotlib

matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
```

```{code-cell} python
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
from optixstuff import SimplePupil
from optixstuff.grids import PixelGrid

from physicaloptix import Field, Fraunhofer, OpticalPath, PlaneKind, Stage
```

## Coordinates and units

Each plane has its own natural unit, and a {class}`~optixstuff.grids.PixelGrid` carries
its coordinates in that unit; never in meters or pixels.

- A **pupil** grid, `PixelGrid.pupil(npix)`, spans one aperture diameter: its
  coordinates run over roughly $[-0.5, 0.5]$ in units of the pupil diameter, so
  a clear circular aperture is the disk $x^2 + y^2 \le 0.25$.
- A **focal** grid, `PixelGrid.focal(npix, pixel_scale_lod, frame)`, is sampled in
  {term}`lambda/D`: its `pixel_scale` is the {term}`lambda/D` per pixel, and its
  coordinates are angular separations in {term}`lambda/D`.
- **Wavelengths** are in nanometers everywhere they appear
  (`wavelength_nm`, `Quadrature.nodes_nm`).

Because focal coordinates are in {term}`lambda/D`, a monochromatic result is
achromatic by construction: the same map applies at any wavelength once the
angular unit is fixed. Turning it into a physical angle or a detector position
is a wavelength-aware conversion the consumer does.

## The half-pixel-offset grid

A centered grid is symmetric about the optical axis. For the **even** `npix` used
throughout, there is no sample at the origin:

$$ x_i = \left(i - \tfrac{\mathrm{npix}}{2} + \tfrac{1}{2}\right)\,\mathrm{d}x,
\qquad i = 0, \dots, \mathrm{npix}-1. $$

The center falls between the four central pixels, at index
$(\mathrm{npix}-1)/2$. For a grid whose optical axis is displaced,
`PixelGrid.radius()` measures from the axis recorded in the grid, so a
{func}`~physicaloptix.stats.dark_zone_mask` annulus lines up with the displaced
PSF center. The missing sample at $r = 0$ is deliberate: it steps around the
$\mathrm{atan2}$ singularity at the core of a {term}`vortex coronagraph` mask,
where the gradient would otherwise be undefined. Odd `npix` is legal but places
a sample exactly at $r = 0$, forfeiting that protection; use even grids in
any chain containing an azimuthal-phase mask.

A grid of 8 pupil pixels and one of 8 focal pixels at 0.5 $\lambda/D$ each show the layout, with the
center between the four middle pixels:

```{code-cell} python
primary = SimplePupil(circumscribed_diameter_m=1.0, collecting_area_m2=np.pi / 4)
pupil8 = PixelGrid.pupil(8)
focal8 = PixelGrid.focal(8, 0.5, primary.frame(550.0))
print("pupil coordinates :", np.round(np.asarray(pupil8.coordinates().x[0]), 4).tolist())
print("focal coordinates :", np.round(np.asarray(focal8.coordinates().x[0]), 4).tolist())
```

The same samples as a picture, with the optical axis marked: it sits in the gap
between the four middle samples, never on one.

```{code-cell} python
import hwostyle
import matplotlib.pyplot as plt

hwostyle.use("light")
fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.8), layout="constrained")
for ax, grid, unit in ((axes[0], pupil8, "pupil diameters"), (axes[1], focal8, r"$\lambda/D$")):
    xs = np.asarray(grid.coordinates().x[0])
    gx, gy = np.meshgrid(xs, xs)
    ax.plot(gx.ravel(), gy.ravel(), "s", ms=5, color=hwostyle.roles.measured)
    ax.plot(0, 0, "+", ms=14, color="k")
    ax.set_aspect("equal")
    ax.set_xlabel(f"x ({unit})")
axes[0].set_ylabel("y")
plt.show()
```

## What a raster value holds

An amplitude raster built from geometry holds **pixel means**: the fraction of each
pixel's area that the aperture or stop leaves open (`outline_coverage` computes it
exactly from the outline, which is `SegmentedPupil.outline` for segments;
`SegmentedPupil.sample` estimates it by counting a lattice of points in each pixel).
Phases, mode bases and source tilts hold the value of the function at the **pixel
center**. The modes of a segment also count with its share of what is open in the pixel.
A `SampledOptic` holds the array it was given, and a delivered design is
that array: no drawing rule applies on top of it.

A raster of pixel means propagates to the true far field times
$\operatorname{sinc}(u/n)\,\operatorname{sinc}(v/n)$, for `n` pixels across the
pupil diameter and $(u, v)$ in $\lambda/D$, plus aliases every $n$ $\lambda/D$.
One such factor is harmless. A cancellation between optics drawn in different ways
is not, and a hard stop that multiplies an already structured field carries a
first-order error on the pixels its edge crosses.
[What a raster value means](../explanation/raster_values) derives and measures
both statements.

## Signs and phases

One phase convention runs through every element and propagator, and every
formula imported from a textbook must be checked against it before use.

- **Accumulated path is positive phase.** An optical path difference of $h$
  nanometers multiplies the field by $\exp(+i\,2\pi h/\lambda)$
  ({class}`~physicaloptix.PhaseScreen`), and the exact angular-spectrum kernel
  advances a propagating wave with positive phase,
  $\exp\!\big(+i\,2\pi(z/\lambda)\sqrt{1-\lambda^2\nu^2}\big)$
  ({class}`~physicaloptix.Fresnel`). This is the $e^{+ikz}$ spatial
  convention, equivalently an implied $e^{-i\omega t}$ time dependence.
- **The forward Fourier kernel is $e^{-2i\pi u x}$** (pupil to focal;
  `cmft_fwd`), and the adjoint uses $e^{+2i\pi x u}$. Together with the sign
  above this fixes which way a tilt moves the PSF; the tilt column of `G` is
  pinned against the Fourier shift theorem in the [validation](../explanation/validation)
  suite.
- **The paraxial Fresnel transfer is $\exp(-i\pi\alpha\nu^2)$** with
  $\alpha = \lambda z/D^2$, the transverse correction that accompanies the
  $+ikz$ carrier, and beyond the evanescent cutoff the wave decays, never
  grows. Pinned by the Talbot phase-to-amplitude conversion law in the
  [validation](../explanation/validation) suite.
- **Imported formulas are unverified until sign-checked.** Much of the optics
  literature, notably the thin-film and coating lineage after Macleod, and
  any $e^{+i\omega t}$ engineering text, uses the complex conjugate of this
  convention, and transcribing such a formula verbatim silently flips every
  phase it produces. The operational check: an index-matched slab of index
  $n$ and thickness $d$ is pure propagation and must multiply the field by
  $\exp(+i\,2\pi n d/\lambda)$; if a transcription yields the minus sign,
  conjugate it. When adding any element that imprints phase, pin its sign
  with an anchor test of this kind rather than trusting the source. The
  Macleod thin-film characteristic matrix is the complex conjugate of this
  convention, which is why {mod}`physicaloptix.coatings` negates its `1j`
  factors when it builds `multilayer_response`'s per-layer matrix.
- **A lossless beamsplitter reflects in quadrature.** `BeamSplitter.energy`
  uses the symmetric convention $t = \sqrt{1-R}$, $r = i\sqrt{R}$: the two
  ports differ by 90 degrees, so any future recombination is phased
  consistently. A binary-mask split (`from_mask`) is the amplitude complement
  ($t = m$, $r = 1 - m$) and is valid only for binary masks.

## Orientation and parity

The physics code shares one orientation system; state it before comparing
with any external code or transcribing any formula.

- **Sky-upright, everywhere.** A pupil tilt of $+p$ cycles per diameter moves
  the focal peak to $+p$ {term}`lambda/D`, and the return to a pupil plane is
  the adjoint transform, never a second forward transform: so no plane in a
  chain is ever parity-flipped. The Lyot pupil is upright relative to the
  entrance pupil (the physical two-transform relay inverts it); formulas
  imported from treatments that carry the physical inversion must be
  re-expressed in upright coordinates.
- **The one explicit exception: `CoordinateInversion`.** The transforms never
  flip parity, but a path may contain an explicit reflection stage.
  `physicaloptix.elements.CoordinateInversion` reverses the field
  along one axis about the optical axis (lossless on the symmetric grid), and
  the NIRCam builder in the instrumentarium package places it after the entrance pupil
  and the telescope OPD, to reproduce the coordinate inversion in y that the reference code
  (STPSF) puts after the telescope. Planes downstream of it (the mask plane,
  the Lyot stop, the exit-pupil wavefront error, the detector) are in the
  entrance frame with y reversed, and their arrays must be given in that
  frame. The inversion is a named stage, visible in taps; nothing else in
  the library reflects a plane.
- **Rows are y, ascending upward.** `data` is `(y, x)` with both axes sampled
  on the same ascending coordinates, so row 0 sits at $y = -\mathrm{extent}$.
  Display with `origin="lower"`; matplotlib's default renders every image
  vertically flipped.
- **Azimuth is counterclockwise from $+x$** ($\theta = \mathrm{atan2}(y, x)$)
  for vortex masks and Zernike modes alike, and a positive vortex charge
  applies $e^{+i\ell\theta}$. The on-axis null is blind to the sign of
  $\ell$; the handedness matters whenever it couples to anything external.
- **Off-axis offsets run along $+x$**, and exporting a coronagraph with a 1D
  offset list asserts azimuthal symmetry: table readers rotate those PSFs
  to arbitrary position angles. A design without that symmetry must export
  2D offsets. The optical axis of an emitted map sits at pixel coordinate
  $(\mathrm{npix}-1)/2$ (0-based), which `emit_yip` records as
  XCENTER/YCENTER.

## Transform normalization and sampling gates

The MFT pair approximates the continuous Fourier transform: `cmft_fwd`
carries the input cell area $\mathrm{d}x^2$ and `cmft_bwd` the output's
$\mathrm{d}u^2$, so the pair is adjoint under the grids' weighted inner
products, **not unitary**. Round trip and Parseval hold only on complete
conjugate grids; on a zoomed focal grid the backward-forward composition is
a band-limited projection. The unaberrated focal peak amplitude therefore
equals the pupil integral, $\pi/4$ for a unit-amplitude clear circle,
not 1. Grids are square, with one uniform ascending coordinate vector
serving both axes; the transforms infer the integration weight from the
first coordinate difference.

Sampling gates run once, at construction, against declared wavelengths, and
are never re-evaluated against a propagated field's spectrum. A chromatic
chain must declare its band edges: the red edge to
{class}`~physicaloptix.Fresnel` (`high_nm`; the chirp worsens with
$\lambda$) and the blue edge to a fixed-grid `Fraunhofer`
(`low_nm`; the scaled kernel is densest there). Omitting them
gates only the design wavelength.

A clear circular aperture of unit diameter shows the normalization. Its focal peak amplitude is the pupil
integral, $\pi/4$, and not 1:

```{code-cell} python
pupil = PixelGrid.pupil(128)
x = np.asarray(pupil.coordinates().x[0])
xg, yg = np.meshgrid(x, x)
aperture = Field(
    data=jnp.asarray((np.hypot(xg, yg) <= 0.5).astype(complex)), grid=pupil, plane=PlaneKind.PUPIL
)
focal = PixelGrid.focal(64, 0.1, primary.frame(550.0))
path = OpticalPath(stages=(Stage("sci", Fraunhofer(grid_in=pupil, grid_out=focal)),))
peak = float(jnp.max(jnp.abs(path.propagate(aperture)[0].data)))
print(f"focal peak amplitude = {peak:.4f}, pi/4 = {np.pi / 4:.4f}")
```

## Wavelength binding and chromatic layout

Wavefront error is stored achromatically, an OPD map in nanometers, and
the wavelength binds late: the phasor $\exp(+i\,2\pi\,\mathrm{OPD}/\lambda)$
is formed where the optic is applied, once per wavelength. This OPD phasor
is the special case of a more general per-mode complex dispersion kernel
$D_k(\lambda)$ (log-amplitude and phase, applied as
$\exp(\sum_k c_k D_k(\lambda) B_k)$) that a
{class}`~physicaloptix.DispersiveScreen` supplies for non-OPD chromatic
responses such as coatings. A chromatic
{class}`~physicaloptix.Field` carries `data` of shape `(nlam, y, x)` with a
one-row `optixstuff.spectral.Quadrature`; elements and propagators act on the
wavelength axis slice by slice (nothing couples wavelength channels), and the
quadrature weights enter only at incoherent summation (`Field.intensity`).
Speckle sensitivity stacks keep the mode axis third from the end, `G` is
`(m, y, x)` monochromatic or `(w, m, y, x)` chromatic, so a mode count is
always `G.shape[-3]`, never `G.shape[0]`.

`Quadrature.build((Band(low_nm, high_nm),), path, order=4)` splits the
Gauss-Legendre rule at the breaks declared by the optical path. Wavelengths
are in `nodes_nm[0]`. Dimensional weights in `weights()[0]` sum to the band
width. Dividing the integrated intensity by the weight sum gives the same
weighted average as normalizing the weights to one. `Field.intensity`
uses `Quadrature.mean` for this average.
For a custom sampling rule, supply the band, a row of nodes, and a row of
weights in nm summing to the width. A single wavelength uses
`Quadrature.monochromatic(wavelength_nm)` and the unit-weight integral. When a
`Fraunhofer` projects a chromatic field onto a fixed reference-wavelength
grid, each slice's amplitude carries the factor
$\lambda_{\mathrm{ref}}/\lambda$: fixed-grid intensity is a surface
brightness, not a per-pixel photon count. The matching `backward` divides
each slice by the same factor, so it is the adjoint of `forward` under the
fixed grids' weighted inner products at every wavelength (not only the
reference) and, at a wavelength whose native spacing makes the fixed focal
grid a complete conjugate grid, the exact inverse propagation. Both `emit_yip` and `PathCoronagraph` use this native
sky-angle grid for all wavelengths. Their native source and stellar images
are point densities. Requesting a grid from the live or table-backed model
integrates the density over each pixel, including at native pitch. A live
model's `calibration` holds its aperture curves and uniform-sky products at
build time. Call `recalibrated()` on an edited train to refresh that snapshot.

A monochromatic field carries no wavelength of its own: the *element's*
`wavelength_nm` performs the OPD-to-phase conversion, and nothing can
cross-check it against the wavelength the caller has in mind. A chromatic
field's spectrum overrides the element's stored wavelength entirely.

## Plane tags

A {class}`~physicaloptix.Field` carries a {class}`~physicaloptix.PlaneKind` tag
(`PUPIL`, `FOCAL`, `INTERMEDIATE`, or `DETECTOR`). Propagators and elements
declare which plane they consume and which they produce, and the check runs when
the {class}`~physicaloptix.OpticalPath` is built. A mis-wired train, a
focal-plane mask handed a pupil field, fails at construction with a clear
message rather than returning a quietly wrong number at run time.

## Validation runs at construction, not at mutation

Every gate in the library, plane chaining, shape and kind checks, the
beamsplitter energy check, the propagator sampling gates, runs in
`__check_init__` when an object is built. `eqx.tree_at` bypasses them all by
design; that is what makes per-step coefficient swaps free inside `jit`. The
contract: swap only leaf values of unchanged shape and meaning, in
practice, `ModeBasis.coeffs`, and reconstruct through the constructor for
anything else, because a `tree_at` swap of a mode stack, a grid, or a basis
kind is applied unvalidated. Optical layouts are also pytrees, and pytrees
are trees, not DAGs: an optic shared by two arms must appear exactly once,
in the trunk of an `OpticalSystem`; flattened per-channel views duplicate
the trunk and silently decouple under `jit`.

## Fields, intensity, and contrast

A `Field`'s `data` is the complex wavefront: its amplitude is the field
magnitude and its argument is the phase. Intensity is `field.intensity().data`
($|\,\text{data}\,|^2$), and energy is the intensity integrated with the grid's
cell-area weight $\mathrm{d}x^2$.

Deep results are quoted as {term}`contrast`, but three normalizations
coexist in the stack and must not be mixed:

- **Per-pixel flux fraction** (the convention at the boundary between libraries: the
  `AbstractImagingCoronagraph` maps {class}`~physicaloptix.PathCoronagraph` serves,
  the YIP packages table readers consume, and what every `AbstractSpeckleField.realize` returns): the fraction of
  pre-coronagraph stellar flux landing in each pixel,
  $I\,\mathrm{d}u^2/E_{\mathrm{in}}$. An image-simulation consumer
  multiplies these maps by the star's total photon rate. The speckle classes
  derive this normalization at construction from the stored primitives
  (`input_energy`, `grid`), which `linearize` records from the
  field it is handed.
- **Peak-referenced contrast** (a derived *view*): intensity divided by the
  unaberrated *telescope* PSF peak (the aperture with no coronagraph), so a
  raw stellar peak is $1$ and an Earth twin sits near $10^{-10}$. Obtain it
  from a flux-fraction field via
  {meth}`~physicaloptix.AnalyticSpeckleField.peak_contrast` with
  {func}`~physicaloptix.telescope_peak`; compute the peak **on the same
  focal grid as the data being normalized** (the half-pixel grid has no
  sample at the exact center, so the sampled maximum is
  sampling-dependent, which is why the peak is never stored). The two
  conventions differ by the peak-pixel fraction (tens of times at typical
  sampling).
- **Intensity density** (`emit_yip` map values before the cell-area factor):
  intensity per $(\lambda_0/D)^2$ for unit pre-coronagraph energy, the
  design-survey pipeline's internal convention: larger than the per-pixel
  fractions shipped survey packages carry by the inverse pixel cell area.
  Check which convention a package uses before serving it to a table reader.

Detectors consume named rates. Construct `optixstuff.Detector`, `GaussianDetector` or
`IdealDetector`, form photon `Rates` on a dimensional `Quadrature`, call
`detector.electrons(rates)` once, and then `detector.draw(key,
rates, FramePlan(frame_time_s, n_frames))`. For a draw that is
differentiable in the rates use `optixstuff.GaussianDetector`: it samples the
same Gaussian that its `log_prob` scores, with the analog detector's moments.
It is approximate at low counts.
A peak-normalized sensor map must first be multiplied by its explicitly
stated stellar peak photon rate at the caller.

When a normalization crosses a library seam, pass the primitive references
(input energy, pixel scale), never a pre-derived scalar: derived ratios such
as the peak-pixel fraction are sampling-dependent, and a bare number carries
no record of which convention it encodes. `FocalResponse` carries
`input_energy` and grid/frame provenance with the amplitude densities.
The npz/YIP exports record those same references alongside their maps.

A wrong *call* fails loudly; a wrong *value* does not. Passing a peak
intensity where a total energy belongs is type-correct, so the process builds
and runs while every contrast it reports is wrong by the peak-pixel fraction
(tens of times). {meth}`~physicaloptix.SpeckleProcess.photometry` is the
one-line check for this: it prints the energy and grid,
and warns on two conditions; a nominal field carrying more energy than
`input_energy` claims entered (impossible, so `input_energy` is not an
energy), and a `input_energy / (telescope_peak * grid.pixel_area)` of exactly 1 (which means
`input_energy` was back-computed from a peak rather than measured, so
`realize` would hand a flux-fraction consumer peak-referenced contrast).
Call it once when wiring a process up; it is a host-side diagnostic and is
not jit-compatible.

## Wavefront error

Wavefront error is an {term}`optical path difference` in **nanometers**, the
same length unit as the wavelength. A {class}`~physicaloptix.ModeBasis` is an
unnormalized container; the normalization contract belongs to the mode
constructors in `physicaloptix.elements.modes`, and it is **per mode**: a unit
coefficient is `rms_nm` of RMS wavefront error over the full disk for Zernike and
Fourier modes, and `ptt_nm` over the full *segment* for the piston/tip/tilt basis,
without the obstructions of the pupil. The factors are closed forms, so a coefficient
means the same on every grid. The over-aperture RMS of a segment mode is smaller by
the square root of the segment-to-aperture area ratio. Zernike coefficients add in
quadrature over the full disk. Waves of a mirror do so only nearly, because waves with
different whole numbers of cycles are orthogonal on a square and not on a disk. A mode
does not end at the rim, where the pupil ends the light. [Live optics](../explanation/live_optics) has the errors, and the factors for
coefficients stored with earlier versions.

An OPD of $h$ nanometers is a phase of $2\pi h/\lambda$.
An explicit basis passed to `linearize` perturbs the input field.
The analytic method assumes every stage is linear in the field.
For modes on an optic, pass `perturbation_stage` to `linearize` or
`shared_stage` to `linearize_shared`. Both use `command_response`
to differentiate the element's applied optical response around its
current command. The response exposes a directional derivative and
chunked Jacobian materialization.

## The speckle process

A `Linearization` holds its `FocalResponse` under `response`. Nominal
amplitudes have shape `(L, Y, X)` and derivatives have shape `(L, M, Y, X)`.
A single wavelength keeps its length-one axis. Both `wavelengths_nm` and
`input_energy` have length L. Rebuild serialized linearizations made before
this layout change. Use `response.increment(eps)` for a density increment or
`response.field(eps)` for the predicted field with a status per plane.

A speckle realization is a **flux-fraction delta**: the wavefront-error
excess over the deterministic floor $|E_{\mathrm{nom}}|^2$, expressed as
per-pixel flux fractions ($\Delta I\,\mathrm{d}u^2/E_{\mathrm{in}}$); the
consumer's stellar-intensity map already carries the floor, so adding it
here would double count. `SpeckleProcess` and `LinearSpeckleField` both
store a density-amplitude `optixstuff.FocalResponse`. Use
`response.per_pixel()` to get the nominal and sensitivity amplitudes
on the pixel grid. The shared intensity law divides their intensity
difference by `response.input_energy`. A process with `coherent=False`
constructs a pure halo with zero nominal amplitude. Use `coherent=True`
to retain the pinning cross term.
`peak_contrast` accepts the telescope peak density and converts it to
peak-pixel energy using the field's grid.

`realize` returns an `optixstuff.SpeckleRealization`: the image and an int32
status word per wavelength and time. The response's `remainder` record and
`tolerance` set the word; a response with no record, built by hand or by a
linearization asked for none, is unbounded and reports `NO_LINEAR_BOUND`
everywhere, and a nonfinite input or pixel reports `NONFINITE`. A consumer
merges the word into the status of the rates it builds; `peak_contrast`
returns NaN wherever the word is nonzero unless asked for the word.

A known monochromatic law applies at the grid reference. An unknown
generator or an off-reference propagation produces a one-node table. OPD sensitivities
scale by reference wavelength divided by wavelength, and fractional-amplitude
sensitivities are achromatic. Propagated chromatic
processes draw `ChromaticAnalyticSpeckleField`, retaining every stored
complex `e_nom` and `G` node and input energy. Queries interpolate amplitudes
linearly with clamped endpoints, then delegate to the shared law. At stored
nodes the propagated values are exact; between nodes this is an
linear prediction without node certification. `broadened(quadrature=..., elapsed_s=...)` returns
the realization of the normalized node sum at fixed native lambda/D coordinates.
For detector photometry, resample each node at its wavelength before
spectral weighting. `coefficients(elapsed_s=...)` returns the coefficients; complex increments can be formed by contracting these with the Jacobian from
`response.per_pixel()` and applying the wavelength factor. Raw moment kernels are named
`gamma_pixel_map`, `p_pixel_map`, and `var_x_pixel_map` in energy/pixel units.

The time axis is a frozen spectral synthesis: a draw fixes amplitudes and
phases, after which `realize` is deterministic and differentiable in time;
realizations vary by key, never by repeated calls at the same time. The
temporal PSD is the knee form $(1 + (f/f_{\mathrm{knee}})^2)^{s/2}$, and a
decorrelation time $\tau$ maps to $f_{\mathrm{knee}} = 1/(2\pi\tau)$ (the
Ornstein-Uhlenbeck identification, exact for $s = -2$). A field runs on
its own clock: its methods take `elapsed_s`, seconds since the clock origin,
and synthesis never reads `epoch_d`. `epoch` is the day zero the clock is counted from and `epoch_d` places the origin
on it in days; `epoch_d` defaults to 0.0 and `epoch` is required (pass the scene epoch); `field.elapsed_s(time_d)`
converts scene days, subtracting the static binary64 epoch, and refuses a
float32 time at a nonzero epoch.

Two draw statistics exist, and the defaults straddle them:
`draw(renormalize=True)` (the default) honors the wavefront-error budget
exactly per draw and is mildly sub-Gaussian, while `moments()` defaults to
describing the exact-Gaussian ensemble (`renormalize=False` draws); so
with both defaults a Monte-Carlo ensemble undershoots the predicted variance
by the closed-form kurtosis correction. Match the flags when comparing
drawn ensembles against closed-form moments.

## Precision

Deep contrast lives below the float32 floor, so any run that reaches for
$10^{-10}$ contrast, a coronagraph null, the coherent speckle cross term,
needs float64:

```python
import jax

jax.config.update("jax_enable_x64", True)
```

The forward propagation is float32-safe; the deep-null and pinning quantities
are not. Every tutorial that quotes a deep number sets this flag in its first
cell.

## Shared image boundaries

`Field.energy()` integrates power per plane. Pass that result to
`field.normalized(reference_energy)` for a response whose source supplies
the spectrum. Pass the band-mean entrance power to keep the field's color.
`PolychromaticPath` takes a `SpectralRow` from `quadrature.row(band_index)`.
It uses the relative weights and applies source color once. A lenslet scene
also averages with relative weights. Supply its row in place of the wavelength
sequence for nonuniform sampling.

`Field.intensity()` returns an `Image` with `measure=Measure.density("grid")` and
`quantity="field_power"`; use `.data` for array arithmetic. Its numerical
values and density convention are unchanged. `Field` subclasses `GridArray`.

`PathCoronagraph` PSFs and stellar maps on a requested grid, and `PolychromaticPath.image`
are `Image` objects with `measure=Measure.integral()` and
`quantity="stellar_flux_fraction"`. Their values are fractions of the
unocculted source flux in each pixel. With `grid=None`, the live coronagraph
returns its propagated point densities per grid unit squared. The stellar and off-axis images from
`emit_yip` return point densities per grid unit squared. Their FITS values
are centre samples multiplied by the cell area. Sky transmission maps
use `measure=Measure.intensive()`, `quantity="transmission"`, and no area factor.
Use `detector.collect(image, grid)` for pixel integration. For displaced
footprints, `footprint_overlap(source, grid, shift_xy_px=(dx, dy))` moves
content toward increasing columns and rows for positive displacements.
Pass the overlap to `integrate_footprints`. The compatibility function
`integrate_detector_pixels` accepts shifts in the older row-first order.
`plot_field` accepts these Images directly.

Construct `PathCoronagraph.from_path` with `pupil`,
`reference_wavelength_nm`, and `max_separation_lod`, the largest separation at which
the records are sampled. The adapter exposes
its native `grid` and prepares `curves(Circular(0.7))` and
`curves(HalfMaximum(0.5))`; request additional aperture rules with `rules=`.
Choose a native `pixel_scale_lod` no larger than
$\lambda_{\min}/(2 L \lambda_{\mathrm{ref}})$, where $L$ is the full pupil
grid width in diameters and $\lambda_{\min}$ is the shortest active wavelength.
Reduce any coarser build pitch and pass the detector pitch on the caller grid.
The current complex field is `coro.core_path.propagate(coro.input_field)[0]`, and the measured photometry and sky
response are in `coro.calibration`.

### Live and measured readers

A `PathCoronagraph` serves the star, a single off-axis source and a set of sources by following its path every
time (live), and the aperture records and uniform-sky products from a snapshot taken when it was built
(measured). An edit changes the live products at once; the measured ones keep describing the original path until
`recalibrated()` is called. `coro.frozen_reads(reader)` lists the parts of the model a cached reader was
measured through, `coro.calibration_stamps()` the build facts of the measurement, and `coro.stale_calibration()`
names the facts that differ from the model as it is now. The how-to
[Edit an element of a coronagraph and recalibrate it](../how-to/edit_and_recalibrate) runs through it.

All coronagraph image methods take a target `PixelGrid`. Scalar performance
methods take `time_d`; speckle methods take `elapsed_s`, seconds on the field's
own clock, and visualization `times_s` are passed to them unchanged.

## Planning a path for a fit

`model.plan(PlanDomain(free=(...)))` rewrites a path for the values it holds
at planning time: it prunes the rows of a focal-plane mask that never vary along x, and
bounds the box of a sampled stop. The rewrites are valid only while the planned arrays stay
inside that support, so each planned stage carries a run-time guard that returns NaN (or
raises, by the Equinox error mode) when an array has left it.

A stage that a fit varies must be declared in `free`, a tuple of stage names: the planner
leaves those stages unrewritten and assumes nothing about them in the support walk. An
undeclared stage that is edited after planning trips its guard, and differentiating through
a frozen stage raises with the name to declare. Unknown names raise `ValueError`.
`propagate` runs the guards on the leaves it is given, so an edit through `stage(name)` or
`eqx.tree_at` is checked also on a path that was prepared before.

Replanning derives support from the current leaves. A newly free stage
loses its row plan and support box. To move a sampled stop, apply
`hwoutils.transforms.shift_image` before constructing the optic. To fit a
smooth edge use `GeometricStop.rendered`.

Planning inside `jit` sees no concrete values for a mask or stop, so it sets no row plan,
box or window (the path runs the unplanned sums), while the fixed kernels of an achromatic
transform are still cached, because they depend on static grids. Plan outside `jit`.

## PROPER-style operations

`physicaloptix.proper` holds the operations of the PROPER propagation
library's conventions, with integer-centered samples at `n // 2`. `ops` has the
centered transforms `shift_center`, `fft_forward`, `fft_backward` and
`mft2`; the resampling tools `resample_map`,
`szoom_weights` and `proper_trim`; and the helpers `ellipse_mask` and
`noll_z6`. `beam` has the Gaussian pilot beam `PilotBeam`, the planners
`plan_propagate` and `plan_lens`, and the executors `apply_op` and `run_ops`
over an operation list `Op`. The planners resolve the schedule in NumPy when a
model is built; the executors run it in JAX. The NIRCam and Roman models
that use them are in the instrumentarium package.
