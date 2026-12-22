"""Images of extended light through a live pupil relay.

Run backward from one sample of the image, a relay gives one row: how much each point
of the entrance pupil adds to the field there. A source at angle s adds
``abs(sum_p row[p] * exp(2 pi i p.s))**2`` to the sample, so a row holds the response of
the sample to the whole sky. Over an even sky the waves average out, and what is left
is ``sum_p abs(row[p])**2``.

A drift of the wavefront multiplies the row by phases and takes no further propagation.

A relay that only multiplies and reflects the pupil has the same row at every sample,
apart from a tilt. A disk is then a product in the plane of pupil separations.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.conversions import arcsec_to_rad, lambda_d_to_arcsec
from optixstuff.grids import PixelGrid

from physicaloptix._sky import unit_energy
from physicaloptix.core import Field, PlaneKind
from physicaloptix.elements import CoordinateInversion
from physicaloptix.phasors import opd_phasor, tilt_phasor
from physicaloptix.transforms import AffineFraunhofer


def bound_stages(path):
    """The stages of a path as they act at one traced wavelength, without values."""
    return eqx.filter_eval_shape(path.at_wavelength, jnp.ones(())).stages


def is_pointwise(op):
    """Whether a bound stage multiplies the pupil sample by sample."""
    return getattr(op, "pointwise", False)


def is_shift_invariant(path):
    """Whether a path only multiplies and reflects the pupil."""
    return all(
        is_pointwise(stage.op) or isinstance(stage.op, CoordinateInversion)
        for stage in bound_stages(path)
    )


def reflect(path, data):
    """Exchange maps between the entrance and the handedness of the detector."""
    for stage in path.stages:
        if isinstance(stage.op, CoordinateInversion):
            data = jnp.flip(data, axis=-1 if stage.op.axis == "x" else -2)
    return data


def _power(field):
    return field.real**2 + field.imag**2


def extended_data(optic, light, nodes, grid, modes, spread, shift, cells):
    """Sum an even sky or a map of light over the nodes, one node at a time.

    Args:
        optic: The ``LiveOptics``.
        light: Light per steradian, shape (Q,), or in each cell, shape (Q, y, x).
        nodes: Wavelengths in nm, shape (Q,).
        grid: Points on which to sample the image.
        modes: Entrance modes with the mean coefficients, or None.
        spread: Root of the covariance of the coefficients, or None.
        shift: Displacement of the detector, or None.
        cells: The cells of the light, or None for an even sky.

    Returns:
        The density per square arcsec, and whether a column of the light has a sample
        that the average over the spread makes negative. That is one answer per sample,
        or one for all of them if the relay is shift invariant.
    """
    entrance = unit_energy(optic.entrance)
    pupil = entrance.grid
    invariant = is_shift_invariant(optic.path)
    # The weight of the center turns negative above three columns.
    signed = spread is not None and spread.shape[1] > 3
    drift = None
    if spread is not None and spread.shape[1]:
        drift = math.sqrt(3) * jnp.tensordot(spread.T, modes.B, axes=1)

    def average(square, field, nm):
        """Average a square of the field over the drift, as columns does images."""
        center = square(field)
        if drift is None:
            return center

        @jax.checkpoint
        def add(total, opd_nm):
            screen = opd_phasor(opd_nm, nm)
            pair = square(field * screen) + square(field * screen.conj())
            return total + (pair - 2 * center) / 6, None

        return jax.lax.scan(add, center, drift)[0]

    def fourier(data, plane, points, nm, displacement=(0.0, 0.0)):
        focus = AffineFraunhofer(plane, points, optic.diameter_m, displacement)
        return focus.evaluate(Field(data, plane, PlaneKind.PUPIL), nm).data

    def invariant_disk(exit_field, nm, values):
        # Twice the width keeps positive and negative separations apart.
        n = pupil.shape[0]
        wide = (2 * n, 2 * n)
        point = average(lambda f: _power(jnp.fft.fft2(f, s=wide)), exit_field, nm)
        overlap = jnp.fft.fftshift(jnp.fft.ifft2(point))[1:, 1:]
        apart = PixelGrid.regular(overlap.shape, pupil.step, "pupil_diameter")
        to_cells = jax.linear_transpose(
            lambda data: fourier(data, apart, cells, nm), overlap
        )
        (sky,) = to_cells(values.astype(overlap.dtype))
        moved = (0.0, 0.0) if shift is None else shift
        image = fourier(overlap * sky.conj(), apart, grid, nm, moved)
        return image.real, signed & jnp.any(point < 0)

    def at_node(path, nm, values):
        def relay(data):
            field = Field(data, pupil, PlaneKind.PUPIL)
            at = jnp.zeros(2)
            out, science, checked = optic._exit_field(
                path, field, at, nm, grid, modes, shift
            )
            return out.data, (science, checked)

        exit_field, pull, (science, nm) = jax.vjp(relay, entrance.data, has_aux=True)
        even = arcsec_to_rad(1.0) ** 2 * pupil.pixel_area
        if invariant:
            if cells is None:
                passed = values * even * jnp.sum(_power(exit_field))
                return jnp.broadcast_to(passed, grid.shape), False
            return invariant_disk(exit_field.astype(entrance.data.dtype), nm, values)

        xy = pupil.coordinates()
        lod = lambda_d_to_arcsec(1.0, nm, optic.diameter_m)
        points = jnp.stack(grid.coordinates(), axis=-1).reshape(-1, 2)
        points = science.to_clocked(points if shift is None else points - shift)

        def sample(point):
            wave = tilt_phasor(xy, -point / lod).astype(exit_field.dtype)
            row = reflect(path, pull(wave)[0] * entrance.data)
            if cells is None:
                return values * even * jnp.sum(_power(row)), False
            # The conjugate turns the forward transform into the one of a source.
            response = average(
                lambda f: _power(fourier(f, pupil, cells, nm)), row.conj(), nm
            )
            return jnp.sum(response * values), signed & jnp.any(response < 0)

        batch = optic.batch_size if optic.batch_size > 1 else None
        data, bad = jax.lax.map(jax.checkpoint(sample), points, batch_size=batch)
        return data.reshape(grid.shape), bad.reshape(grid.shape)

    def add_node(total, item):
        data, unknown = total
        for path in optic._paths:
            part, bad = at_node(path, *item)
            data = data + part / len(optic._paths)
            unknown = unknown | bad
        return (data, unknown), None

    dark = jnp.zeros(grid.shape), jnp.zeros(grid.shape, bool)
    return jax.lax.scan(jax.checkpoint(add_node), dark, (nodes, light))[0]
