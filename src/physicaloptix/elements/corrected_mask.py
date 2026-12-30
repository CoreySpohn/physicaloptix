"""Chromatic amplitude corrections on an angular mask."""

import inspect
import math

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import arcsec2rad, nm2m
from hwoutils.interpolation import interp_linear
from hwoutils.leaves import (
    HostGrid,
    as_complex_leaf,
    as_float_leaf,
    is_concrete,
    optional,
)
from hwoutils.precision import like
from jaxtyping import Array


def _disc_rule():
    """Integrate over a unit disc by columns, with the chord length in the weight."""
    # Gaussian quadrature for sqrt(1-x**2) across columns and for 1 along
    # each chord. Odd y moments vanish, leaving polynomials in x through degree 31.
    angle = np.pi * np.arange(1, 17) / 17
    y, w = np.polynomial.legendre.leggauss(16)
    return (
        np.repeat(np.cos(angle), 16),
        np.outer(np.sin(angle), y).ravel(),
        np.outer(np.pi / 17 * np.sin(angle) ** 2, w).ravel(),
    )


_DISC = _disc_rule()


def _project(x, y, weights, cutoff, nodes, scale, *, lattice):
    """Integrate the rectangular passband analytically for each point source."""
    outer = x.ndim == y.ndim == 2 and x.shape[0] == y.shape[1] == 1
    if outer:
        x, y = x[0], y[:, 0]
    right, up = (
        2 * f * jnp.sinc(2 * f * (axis[..., None] - centers))
        for axis, centers, f in zip((x, y), nodes, cutoff, strict=True)
    )
    rows = up @ weights if lattice else up * weights
    return scale * (rows @ right.T if outer else jnp.sum(rows * right, axis=-1))


class CorrectedMask(eqx.Module):
    """Correct the complex amplitude of an angular profile before propagation.

    The base amplitude t becomes t + mix t (1-t) + leak (1-t). Multiply this
    by one plus the projected relative error, then subtract each projected
    opaque disc. The rectangular passband extends to pupil width / wavelength
    on each axis. The relative map also stops at its Nyquist frequency.

    Attributes:
        base: Profile accepted by AngularMask, with or without a wavelength.
        knots_nm: K increasing positive wavelengths in nm, K >= 2.
        mix: Complex dimensionless coefficients (K,), linear between knots
            and constant beyond them.
        leak: Complex amplitude (K,) at zero transmission, interpolated as mix.
        relative: Complex fractional errors (ny, nx) on a centered lattice.
            Each node represents a point weighted by the area of its cell.
        pitch_arcsec: Spacing of the relative map along both axes in arcsec.
        half_width_arcsec: Optional half-width of the square outside which
            the projected relative error is set to zero, in arcsec.
        spots_arcsec: Opaque discs (N, 3), each (x, y, radius) in arcsec.
            The phase from the middle to the edge, at the corner of the
            passband, may be at most 8 radians at every wavelength used. On a
            square pupil that is a radius of 0.9 lambda/D.
            A radius outside this range at the first knot is refused. A
            traced radius or a shorter wavelength outside it gives NaN.
        pupil_xy_m: Widths (x, y) in meters defining the rectangular passband.
            Required for a relative map or spots.
    """

    base: object
    knots_nm: HostGrid = eqx.field(static=True, converter=HostGrid)
    mix: Array = eqx.field(converter=as_complex_leaf)
    leak: Array = eqx.field(converter=as_complex_leaf)
    relative: Array | None = eqx.field(
        kw_only=True, default=None, converter=optional(as_complex_leaf)
    )
    pitch_arcsec: float | None = eqx.field(kw_only=True, static=True, default=None)
    half_width_arcsec: float | None = eqx.field(kw_only=True, static=True, default=None)
    spots_arcsec: Array | None = eqx.field(
        kw_only=True, default=None, converter=optional(as_float_leaf)
    )
    pupil_xy_m: tuple[float, float] | None = eqx.field(
        kw_only=True, static=True, default=None, converter=optional(tuple)
    )

    def __check_init__(self):
        """Require a consistent spectral table and resolved corrections."""
        if not callable(getattr(self.base, "transmission", None)):
            raise TypeError("base must supply transmission")
        knots = self.knots_nm.values
        if knots.size < 2 or knots[0] <= 0 or np.any(np.diff(knots) <= 0):
            raise ValueError(
                "knots_nm needs at least two increasing positive wavelengths"
            )
        if self.mix.shape != knots.shape or self.leak.shape != knots.shape:
            raise ValueError("mix and leak need one coefficient per knot")
        for data in (self.mix, self.leak, self.relative, self.spots_arcsec):
            if data is not None and is_concrete(data) and not np.isfinite(data).all():
                raise ValueError("mask corrections must be finite")
        if self.relative is not None:
            if self.relative.ndim != 2 or not self.relative.size:
                raise ValueError("relative must be a nonempty 2D array")
            if self.pitch_arcsec is None or not 0 < self.pitch_arcsec < np.inf:
                raise ValueError("relative needs a positive finite pitch_arcsec")
            if (
                self.half_width_arcsec is not None
                and not 0 < self.half_width_arcsec < np.inf
            ):
                raise ValueError("half_width_arcsec must be positive and finite")
        elif self.pitch_arcsec is not None or self.half_width_arcsec is not None:
            raise ValueError("map dimensions require a relative map")
        if self.relative is None and self.spots_arcsec is None:
            if self.pupil_xy_m is not None:
                raise ValueError("pupil_xy_m requires a relative map or spots")
        else:
            if (
                self.pupil_xy_m is None
                or len(self.pupil_xy_m) != 2
                or not all(0 < d < np.inf for d in self.pupil_xy_m)
            ):
                raise ValueError(
                    "projection requires two positive finite widths in pupil_xy_m"
                )
        if self.spots_arcsec is not None:
            if self.spots_arcsec.ndim != 2 or self.spots_arcsec.shape[1] != 3:
                raise ValueError("spots_arcsec must have shape (N, 3)")
            if is_concrete(self.spots_arcsec):
                radius = np.asarray(self.spots_arcsec)[:, 2]
                if np.any(radius <= 0) or np.any(radius > self._radius_limit(knots[0])):
                    raise ValueError(
                        "spot radius must be positive and span at most 8 radians"
                    )

    def _radius_limit(self, wavelength_nm):
        # Of cos(phase t) on -1 < t < 1 the 16 nodes along an axis miss less than 2e-16
        # of the length up to a phase of 8, by the remainder of Gauss's rule.
        return wavelength_nm * (
            8 * nm2m / (2 * math.pi * math.hypot(*self.pupil_xy_m) * arcsec2rad)
        )

    def spectral_breaks_nm(self):
        """Return base breaks, correction knots and Nyquist crossings in nm."""
        breaks = getattr(self.base, "spectral_breaks_nm", lambda: ())()
        if self.relative is not None:
            crossings = np.asarray(self.pupil_xy_m) * (
                2 * self.pitch_arcsec * arcsec2rad / nm2m
            )
            breaks = np.union1d(breaks, crossings)
        return np.union1d(breaks, self.knots_nm.values)

    def transmission(self, x_arcsec, y_arcsec, wavelength_nm):
        """Return complex amplitude at broadcast positions in arcsec and scalar nm."""
        x, y, nm = (like(a, self.mix) for a in (x_arcsec, y_arcsec, wavelength_nm))
        if nm.ndim or (is_concrete(nm) and not 0 < float(nm) < np.inf):
            raise ValueError("wavelength_nm must be a positive finite scalar")
        profile = self.base.transmission
        chromatic = "wavelength_nm" in inspect.signature(profile).parameters
        t = profile(x, y, wavelength_nm=nm) if chromatic else profile(x, y)
        mix, leak = interp_linear(
            nm, self.knots_nm, jnp.stack((self.mix, self.leak)), axis=1, tail="clamp"
        )
        out = t + mix * t * (1 - t) + leak * (1 - t)
        if self.pupil_xy_m is None:
            return out
        cutoff = like(self.pupil_xy_m, nm) * (arcsec2rad / nm2m) / nm
        if self.relative is not None:
            pitch = self.pitch_arcsec
            nodes = tuple(
                like((np.arange(n) - (n - 1) / 2) * pitch, nm)
                for n in self.relative.shape[::-1]
            )
            error = _project(
                x,
                y,
                self.relative,
                jnp.minimum(cutoff, 0.5 / pitch),
                nodes,
                pitch**2,
                lattice=True,
            )
            if self.half_width_arcsec is not None:
                inside = jnp.maximum(jnp.abs(x), jnp.abs(y)) <= self.half_width_arcsec
                error = jnp.where(inside, error, 0)
            out = out * (1 + error)
        if self.spots_arcsec is not None:
            dx, dy, weights = (like(a, nm) for a in _DISC)
            for cx, cy, radius in self.spots_arcsec:
                nodes = cx + radius * dx, cy + radius * dy
                spot = _project(x, y, weights, cutoff, nodes, radius**2, lattice=False)
                out = out - jnp.where(
                    (radius > 0) & (radius <= self._radius_limit(nm)),
                    spot,
                    like(jnp.nan, nm),
                )
        return out
