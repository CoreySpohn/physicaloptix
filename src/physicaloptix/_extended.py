"""Images of extended light through a live pupil relay.

Run backward from one sample of the image, a relay gives one row: how much each point
of the entrance pupil adds to the field there. A source at angle s adds
``abs(sum_p row[p] * exp(2 pi i p.s))**2`` to the sample, so a row holds the response of
the sample to the whole sky. Over an even sky the waves average out, and what is left
is ``sum_p abs(row[p])**2``. A sample that the edge of a stop cuts passes its open share
of that light, so what the squares lack is added.

A drift of the wavefront multiplies the row by phases and takes no further propagation.

A relay that only multiplies and reflects the pupil has the same row at every sample,
apart from a tilt. A disk is then a product in the plane of pupil separations.
"""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.conversions import arcsec_to_rad, lambda_d_to_arcsec
from hwoutils.leaves import as_float_leaf
from hwoutils.precision import float_dtype, require_float64
from optixstuff.grids import PixelGrid
from optixstuff.light import PIXEL_UNKNOWN, Image

from physicaloptix.core import Field, PlaneKind
from physicaloptix.elements import CoordinateInversion, PlacedStop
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


def power(field):
    """The squared modulus, in the working precision also for a narrower field."""
    real, imag = field.real.astype(float_dtype()), field.imag.astype(float_dtype())
    return real**2 + imag**2


def light_of(one, other):
    """The light of two fields of one phase, in the precision of :func:`power`."""
    wide = float_dtype()
    real, imag = one.real.astype(wide), one.imag.astype(wide)
    return real * other.real + imag * other.imag


def weighted_sum(image, points, weights, batch=1):
    """Sum the images of points with their weights, and hold only a batch of them.

    Args:
        image: Function from one point to an image.
        points: Points along the leading axis.
        weights: Weight of each point, of any sign.
        batch: Number of images to form at a time.
    """

    def block(total, part):
        images = jax.vmap(jax.checkpoint(image))(part[0])
        return total + jnp.tensordot(part[1], images, axes=1), None

    count = len(weights)
    full = count - count % batch
    parts = points, jnp.asarray(weights)
    blocks = [leaf[:full].reshape(-1, batch, *leaf.shape[1:]) for leaf in parts]
    dark = jnp.zeros(jax.eval_shape(image, points[0]).shape)
    total, _ = jax.lax.scan(block, dark, blocks)
    return block(total, [leaf[full:] for leaf in parts])[0] if full < count else total


@eqx.filter_jit
def extended_image(optic, light, nodes_nm, grid, wavefront, pose, points, invariant):
    """Image a map of light or an even sky, one node at a time.

    Args:
        optic: The ``LiveOptics``.
        light: Light on each point, shape (Q, y, x), or per steradian, shape (Q,).
        nodes_nm: Wavelengths in nm, shape (Q,).
        grid: Points on which to sample the image.
        wavefront: Wavefront to add, or None. An even sky sees only what lies behind
            the entrance.
        pose: Displacement of the detector, or None.
        points: The points of the light, on the clocked axes, or None for an even sky.
        invariant: Whether the common path is shift invariant.

    Returns:
        The density per square arcsec. A sample is unknown where the average over the
        spread makes the image of a point of light, or of an even sky, negative. If
        the relay is shift invariant, one such value of the image of a point marks
        every sample.
    """
    light, nodes = as_float_leaf(light), as_float_leaf(nodes_nm)
    require_float64("extended light", optic, light, nodes, wavefront, pose)
    shape = nodes.shape if points is None else (*nodes.shape, *points.shape)
    if nodes.ndim != 1 or not nodes.size or light.shape != shape:
        raise ValueError(f"light must have shape {shape}, got {light.shape}")
    shift = None if pose is None else pose.shift_arcsec
    optic, steps, weights = optic._drift(wavefront)
    modes = optic.modes
    # An even sky sees no modes of the entrance. Behind them its spread moves the path.
    inside = points is None and optic._varies_inside(wavefront)
    if points is None:
        modes = None
    # Under light on points only entrance modes have a spread, and they come first.
    drift = None
    if steps is not None and points is not None:
        drift = jnp.tensordot(steps[:, : modes.n_modes], modes.B, axes=1)
    entrance, whole = optic._incident()
    pupil = entrance.grid
    # The waves of an even sky average out, and a sample counts with its open share.
    falls = light_of(whole.data, entrance.data)
    # The way without its masks, along which the stops cut the light of an even sky.
    clear = optic.without_mask()._paths if points is None else ()
    sources, lost = np.zeros((1, 2)), np.zeros((0, 2))
    if points is not None:
        frame = AffineFraunhofer(pupil, points, optic.diameter_m, clock=optic.clock_rad)
        ny, nx = points.shape
        columns_rows = np.meshgrid(
            np.arange(nx) - points.center_x, np.arange(ny) - points.center_y
        )
        xy = np.stack(columns_rows, axis=-1) @ np.asarray(points.basis).T
        placed = np.hypot(xy[..., 0], xy[..., 1]) <= optic.reach_arcsec
        light, lost = light * placed, xy[~placed]
        if placed.any():
            # The farthest points along the clocked axes decide about copies.
            seen = np.stack(frame._clocked_xy(xy[placed]), axis=-1)
            sources = np.stack([seen.min(axis=0), seen.max(axis=0)])

    def average(square, field, nm):
        """Average a square of the field over the drift."""
        if drift is None:
            return square(field)
        return weighted_sum(
            lambda opd_nm: square(field * opd_phasor(opd_nm, nm)), drift, weights
        )

    def fourier(data, plane, at, nm, displacement=(0.0, 0.0)):
        focus = AffineFraunhofer(
            plane, at, optic.diameter_m, displacement, clock=optic.clock_rad
        )
        return focus.evaluate(Field(data, plane, PlaneKind.PUPIL), nm).data

    def invariant_disk(exit_field, nm, values):
        # Twice the width keeps positive and negative separations apart.
        n = pupil.shape[0]
        wide = (2 * n, 2 * n)
        point = average(lambda f: power(jnp.fft.fft2(f, s=wide)), exit_field, nm)
        overlap = jnp.fft.fftshift(jnp.fft.ifft2(point))[1:, 1:]
        apart = PixelGrid.regular(overlap.shape, pupil.step, "pupil_diameter")
        to_points = jax.linear_transpose(
            lambda data: fourier(data, apart, points, nm), overlap
        )
        (sky,) = to_points(values.astype(overlap.dtype))
        moved = (0.0, 0.0) if shift is None else shift
        # The light stays on its points; the detector sees their image magnified.
        grown = optic._magnification(nm)
        image = fourier(overlap * sky.conj(), apart, grid, nm * grown, moved).real
        image = image / grown
        # The point is known at steps of half lambda/D, and may dip between them.
        dips = weights[0] < 0 and jnp.all(values >= 0) & (image < 0)
        return image, jnp.any(point < 0) | dips

    def beside_the_edges(path, nm):
        """Return the light that the samples cut by a stop pass beyond their squares.

        A sample passes its open share of the light, and its field that times the field
        in front. So the squares of the fields lack a part. It spreads over the image.
        """
        open_ways = [s for s in path.stages if not isinstance(s.op, PlacedStop)]
        if len(open_ways) == len(path.stages):
            return 0.0

        def behind(stages, data):
            bound = replace(path, stages=tuple(stages)).prepare().at_wavelength(nm)
            return bound.propagate(Field(data, pupil, PlaneKind.PUPIL))[0].data

        passed = behind(path.stages, entrance.data)
        front = behind(open_ways, whole.data) - behind(path.stages, whole.data)
        return jnp.sum(light_of(front, passed))

    def at_node(path, nm, values):
        def relay(data):
            field = Field(data, pupil, PlaneKind.PUPIL)
            at = jnp.zeros(2)
            out, science, checked = optic._exit_field(
                path, field, at, nm, grid, modes, shift
            )
            return out.data, (science, checked)

        exit_field, pull, (science, nm) = jax.vjp(relay, entrance.data, has_aux=True)
        grown = optic._magnification(nm)
        even = arcsec_to_rad(1.0) ** 2 * pupil.pixel_area / grown**2
        if invariant:
            if points is None:
                other, _ = relay(whole.data)
                passed = jnp.sum(light_of(other, exit_field))
                return jnp.broadcast_to(values * even * passed, grid.shape), False
            return invariant_disk(exit_field.astype(entrance.data.dtype), nm, values)

        xy = pupil.coordinates()
        lod = lambda_d_to_arcsec(1.0, nm * grown, optic.diameter_m)
        samples = jnp.stack(grid.coordinates(), axis=-1).reshape(-1, 2)
        samples = science.to_clocked(samples if shift is None else samples - shift)
        flip_x, flip_y = path._parity

        def sample(point):
            wave = tilt_phasor(xy, -point / lod).astype(exit_field.dtype)
            (back,) = pull(wave)
            if points is None:
                return values * even * jnp.sum(power(back) * falls), False
            row = (back * entrance.data)[::flip_y, ::flip_x]
            # The conjugate turns the forward transform into the one of a source.
            response = average(
                lambda f: power(fourier(f, pupil, points, nm)), row.conj(), nm
            )
            return jnp.sum(response * values) / grown**2, jnp.any(response < 0)

        batch = optic.batch_size if optic.batch_size > 1 else None
        data, bad = jax.lax.map(jax.checkpoint(sample), samples, batch_size=batch)
        return data.reshape(grid.shape), bad.reshape(grid.shape)

    def add_node(total, item):
        data, unknown = total
        for i, path in enumerate(optic._paths):
            if inside:

                def sky(step, i=i):
                    return at_node(optic._move(step)._paths[i], *item)[0]

                part = weighted_sum(sky, steps, weights)
                bad = part < 0
            else:
                part, bad = at_node(path, *item)
            if points is None:
                nm, values = item
                even = arcsec_to_rad(1.0) ** 2 * pupil.pixel_area
                missed = values * even * beside_the_edges(clear[i], nm)
                part = part + missed / optic._magnification(nm) ** 2
            data = data + optic._share * part
            unknown = unknown | bad
        return (data, unknown), None

    dark = jnp.zeros(grid.shape), jnp.zeros(grid.shape, bool)
    (data, unknown), _ = jax.lax.scan(jax.checkpoint(add_node), dark, (nodes, light))
    outside = optic._unknown(grid, shift, nodes, sources).any(axis=0)
    status = jnp.where(unknown | outside, PIXEL_UNKNOWN, 0)
    if len(lost):

        def mark(words, at):
            return words | optic.mark_source(False, at, None, grid, pose), None

        status, _ = jax.lax.scan(mark, status, jnp.asarray(lost))
    return Image(data, status, grid, (), "density", optic._cutoff)
