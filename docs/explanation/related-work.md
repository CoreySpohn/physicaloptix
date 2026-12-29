# Related work and prior art

## Propagation and sampling

The pupil and focal grids have independent sampling. The vortex mask uses
nested grids to resolve its central phase singularity. The
[validation page](validation) gives the on-axis null for a segmented pupil.
`Fraunhofer` and `Fresnel` check sampling at construction. An undersampled
kernel gives a warning by default and an error with `on_undersampled="raise"`.

Like [dLux](https://github.com/LouisDesdoigts/dLux), physicaloptix represents
an optical system as an Equinox module. The forward model works with
`jax.jit`, `jax.vmap` and `jax.grad`.

## How it compares

| Library | Backend and autodiff | Primary domain | Data model | Coronagraph focus |
|---|---|---|---|---|
| **physicaloptix** | JAX + Equinox, differentiable | HWO coronagraph propagation | plane-tagged `Field` on a static `PixelGrid` | multi-scale vortex and on-demand propagation with `LiveOptics` |
| [dLux](https://github.com/LouisDesdoigts/dLux) | JAX + Equinox, differentiable | general differentiable optical modeling, phase retrieval | `Wavefront` through composed `Optics` layers | by composition |
| [chromatix](https://github.com/chromatix-team/chromatix) | JAX + Equinox, differentiable | computational and microscopy wave optics | typed `Field` with explicit wavelength and polarization axes | not coronagraph specific |
| [hcipy](https://docs.hcipy.org) | NumPy (newer parts JAX tested) | high-contrast imaging and adaptive optics | `Field` = data + `Grid` | strong: Lyot, vortex, adaptive optics |
| [poppy](https://poppy-optics.readthedocs.io) | NumPy with optional acceleration | astronomical PSF, Fraunhofer and Fresnel | `Wavefront` with a `PlaneType` tag | Lyot style via semi-analytic MFT |
| [prysm](https://prysm.readthedocs.io) | NumPy, with an interchangeable backend (CuPy for GPU, PyTorch for autodiff) | physical and first-order optics, interferometer data | arrays on coordinate grids | segmented apertures, deformable mirrors |

## Ideas we build on

Almost every abstraction in physicaloptix has a clear ancestor. Naming them is
both an acknowledgment and a map for anyone who wants to go deeper.

- **Plane-tagged fields on an explicit grid.** The separation of field values
  from their sampling comes from hcipy, whose `Field` is data plus a `Grid`.
  The plane tag that a propagator validates comes from poppy, whose
  `PlaneType` is set when a wavefront is created and checked inside each optic.
  physicaloptix combines the two: a static `PixelGrid` plus a `PlaneKind` tag that
  is checked when a path is built.
- **A matrix Fourier transform with free output sampling.** The semi-analytic
  MFT of Soummer et al. (2007) decouples the focal sampling from the pupil
  array size and is the backbone of Lyot-style coronagraph propagation. It is
  implemented in poppy (`matrix_dft`) and in hcipy. physicaloptix carries the
  continuous-Fourier weights exactly, so band sums and Babinet subtraction
  cancel to the deep floor.
- **The mode-basis primitive.** hcipy models a deformable mirror and modal
  wavefront error as a fixed basis cube times a coefficient vector.
  physicaloptix uses one `ModeBasis` for Zernike modes, band-limited Fourier
  and deformable-mirror modes, and segment piston-tip-tilt alike.
- **The multi-scale vortex.** The multi-resolution propagation that keeps a
  vortex focal-plane mask sampled through its central phase singularity is the
  algorithm hcipy pioneered, tiling focal grids of increasing resolution around
  the singularity.
- **Sampled optics.** `SampledOptic` multiplies a field by a transmission
  array on the same grid. For a whole instrument, `LiveOptics` propagates
  on demand and yippy interpolates sampled PSF tables.
- **Segmented apertures.** Per-segment local coordinate frames and the reuse of
  the few unique segment grids come from prysm's composite hexagonal aperture.
- **The differentiable-program paradigm.** The idea that a telescope forward
  model is a PyTree whose every physical parameter is a differentiable leaf is
  the shared foundation of dLux and chromatix.

## References

- Soummer, Pueyo, Sivaramakrishnan and Vanderbei (2007), "Fast computation of
  Lyot-style coronagraph propagation", Optics Express 15, 15935.
- Por, Haffert, Radhakrishnan, Doelman, Van Kooten and Bos (2018), "High
  Contrast Imaging for Python (HCIPy): an open-source adaptive optics and
  coronagraph simulator", Proc. SPIE 10703.
- Perrin, Soummer, Elliott, Lallo and Sivaramakrishnan (2012), "Simulating
  point spread functions for the James Webb Space Telescope with WebbPSF",
  Proc. SPIE 8442 (the poppy propagation engine).
- dLux: <https://github.com/LouisDesdoigts/dLux>
- chromatix: <https://github.com/chromatix-team/chromatix>
- prysm: <https://prysm.readthedocs.io>
- hcipy: <https://docs.hcipy.org>
