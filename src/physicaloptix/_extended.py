"""Images of extended light through a live pupil relay.

Run backward from one sample of the image, a relay gives one row: how much each point
of the entrance pupil adds to the field there. A source at angle s adds
``abs(sum_p row[p] * exp(2 pi i p.s))**2`` to the sample, so a row holds the response of
the sample to the whole sky. Over an even sky the waves average out, and what is left
is ``sum_p abs(row[p])**2``. A sample that the edge of a stop cuts passes its open share
of that light, so what the squares lack is added.

A wavefront at the entrance multiplies the row by phases, so its drift, or many of them
under ``jax.vmap``, take no further propagation.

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
    if count == 1:
        # The caller keeps nothing of one image, and to compute it twice more is all
        # that another checkpoint would do.
        return weights[0] * image(points[0])
    full = count - count % batch
    parts = points, jnp.asarray(weights)
    blocks = [leaf[:full].reshape(-1, batch, *leaf.shape[1:]) for leaf in parts]
    dark = jnp.zeros(jax.eval_shape(image, points[0]).shape)
    total, _ = jax.lax.scan(block, dark, blocks)
    return block(total, [leaf[full:] for leaf in parts])[0] if full < count else total


@eqx.filter_jit
def extended_images(
    optic, light, even, nodes_nm, grid, wavefront, pose, points, invariant
):
    """Image a map of light and an even sky, one node at a time.

    Both take the same propagations, so together they cost as much as the map alone.

    Args:
        optic: The ``LiveOptics``.
        light: Light on each point, shape (Q, y, x), or None.
        even: Light per steradian of an even sky, shape (Q,), or None.
        nodes_nm: Wavelengths in nm, shape (Q,).
        grid: Points on which to sample the image.
        wavefront: Wavefront to add, or None. An even sky sees only what lies behind
            the entrance.
        pose: Displacement of the detector, or None.
        points: The points of the map, on the clocked axes, or None without one.
        invariant: Whether the common path is shift invariant.

    Returns:
        The image of the map and that of the even sky, as densities per square arcsec,
        or None for the one without light. A sample is unknown where the average over
        the spread makes the image of a point of light, or of an even sky, negative. If
        the relay is shift invariant, one such value of the image of a point marks
        every sample.
    """
    nodes, given = as_float_leaf(nodes_nm), (light, even)
    shape = nodes.shape if points is None else (*nodes.shape, *points.shape)
    light = jnp.zeros(shape) if light is None else as_float_leaf(light)
    even = jnp.zeros(nodes.shape) if even is None else as_float_leaf(even)
    require_float64("extended light", optic, light, even, nodes, wavefront, pose)
    if nodes.ndim != 1 or not nodes.size or light.shape != shape:
        raise ValueError(f"light must have shape {shape}, got {light.shape}")
    if even.shape != nodes.shape:
        raise ValueError(f"an even sky needs shape {nodes.shape}, got {even.shape}")
    shift = None if pose is None else pose.shift_arcsec
    optic, steps, weights = optic._drift(wavefront)
    # An even sky sees no modes of the entrance. Behind them its spread moves the path.
    inside = points is None and optic._varies_inside(wavefront)
    # Modes of the entrance are phases on a row, so all wavefronts share a propagation.
    # Under light on points only they have a spread, and they come first.
    modes, drift = optic.modes, None
    if modes is not None and points is not None:
        drift = modes.opd()[None]
        if steps is not None:
            drift = drift + jnp.tensordot(steps[:, : modes.n_modes], modes.B, axes=1)
    entrance, whole = optic._incident()
    pupil = entrance.grid
    # The waves of an even sky average out, and a sample counts with its open share.
    falls = light_of(whole.data, entrance.data)
    # The way without its masks, along which the stops cut the light of an even sky.
    clear = () if given[1] is None else optic.without_mask()._paths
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
        """Average a square of the field over the wavefronts at the entrance."""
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

    # Twice the width keeps positive and negative separations of the pupil apart, and
    # samples the light of a field at steps of half lambda/D, which hold all of it.
    n = pupil.shape[0]
    apart = PixelGrid.regular((2 * n - 1,) * 2, pupil.step, "pupil_diameter")

    def directions(field, nm):
        """Return the light of a field in each direction, at steps of half lambda/D."""

        def square(field):
            along = jnp.fft.fft(field, n=2 * n)
            return power(jnp.fft.fft(along, n=2 * n, axis=0))

        return average(square, field, nm)

    def on_separations(values, nm):
        """Return what the light on the points weighs each separation with."""
        layout = 0j * jnp.zeros(apart.shape)
        to_points = jax.linear_transpose(
            lambda data: fourier(data, apart, points, nm), layout
        )
        return to_points(values.astype(layout.dtype))[0].conj()

    def invariant_disk(exit_field, nm, values):
        point = directions(exit_field, nm)
        overlap = jnp.fft.fftshift(jnp.fft.ifft2(point))[1:, 1:]
        moved = (0.0, 0.0) if shift is None else shift
        # The light stays on its points; the detector sees their image magnified.
        grown = optic._magnification(nm)
        image = overlap * on_separations(values, nm)
        image = fourier(image, apart, grid, nm * grown, moved).real / grown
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

    def at_node(path, nm, values, even):
        """Return the image of the map, its marks, and the image of the sky."""

        def relay(data):
            field = Field(data, pupil, PlaneKind.PUPIL)
            at = jnp.zeros(2)
            out, science, checked = optic._exit_field(
                path, field, at, nm, grid, None, shift
            )
            return out.data, (science, checked)

        exit_field, pull, (science, nm) = jax.vjp(relay, entrance.data, has_aux=True)
        grown = optic._magnification(nm)
        even = even * arcsec_to_rad(1.0) ** 2 * pupil.pixel_area / grown**2
        if invariant:
            other, _ = relay(whole.data)
            sky = even * jnp.sum(light_of(other, exit_field))
            sky = jnp.broadcast_to(sky, grid.shape)
            if points is None:
                return 0.0, False, sky
            exit_field = exit_field.astype(entrance.data.dtype)
            return *invariant_disk(exit_field, nm, values), sky

        xy = pupil.coordinates()
        lod = lambda_d_to_arcsec(1.0, nm * grown, optic.diameter_m)
        samples = jnp.stack(grid.coordinates(), axis=-1).reshape(-1, 2)
        samples = science.to_clocked(samples if shift is None else samples - shift)
        flip_x, flip_y = path.parity()
        if points is not None:
            # The light on the points, as the directions of a row weigh it.
            held = jnp.pad(on_separations(values, nm), ((1, 0), (1, 0)))
            held = jnp.fft.ifft2(jnp.fft.ifftshift(held)).real
            scale = lambda_d_to_arcsec(1.0, nm, optic.diameter_m)
            held = held * pupil.pixel_area / (scale * grown**2)
            ways = -jnp.fft.fftfreq(2 * n, pupil.step)[:, None] * scale
            near = (sources[0] <= ways) & (ways <= sources[1])

        def sample(point):
            wave = tilt_phasor(xy, -point / lod).astype(exit_field.dtype)
            (back,) = pull(wave)
            sky = even * jnp.sum(power(back) * falls)
            if points is None:
                return 0.0, False, sky
            row = (back * entrance.data)[::flip_y, ::flip_x]
            response = directions(row, nm)
            disk, unknown = jnp.sum(response * held), False
            if weights[0] < 0:
                unknown = jnp.any((response < 0) & near[:, 1:] & near[:, 0])
                unknown = unknown | (jnp.all(values >= 0) & (disk < 0))
            return disk, unknown, sky

        batch = optic.batch_size if optic.batch_size > 1 else None
        parts = jax.lax.map(jax.checkpoint(sample), samples, batch_size=batch)
        return tuple(part.reshape(grid.shape) for part in parts)

    def add_node(total, item):
        (disk, unknown), (sky, dips) = total
        for i, path in enumerate(optic._paths):
            if inside:

                def moved(step, i=i):
                    return at_node(optic._move(step)._paths[i], *item)[2]

                here, bad, even = 0.0, False, weighted_sum(moved, steps, weights)
                dips = dips | (even < 0)
            else:
                here, bad, even = at_node(path, *item)
            if given[1] is not None:
                nm, _, per_sr = item
                unit = arcsec_to_rad(1.0) ** 2 * pupil.pixel_area
                missed = per_sr * unit * beside_the_edges(clear[i], nm)
                even = even + missed / optic._magnification(nm) ** 2
            disk, unknown = disk + optic._share * here, unknown | bad
            sky = sky + optic._share * even
        return ((disk, unknown), (sky, dips)), None

    dark = jnp.zeros(grid.shape), jnp.zeros(grid.shape, bool)
    items = nodes, light, even
    images, _ = jax.lax.scan(jax.checkpoint(add_node), (dark, dark), items)

    def finish(data, unknown, sources, lost):
        outside = optic._unknown(grid, shift, nodes, sources).any(axis=0)
        status = jnp.where(unknown | outside, PIXEL_UNKNOWN, 0)
        if len(lost):

            def mark(words, at):
                return words | optic.mark_source(False, at, None, grid, pose), None

            status, _ = jax.lax.scan(mark, status, jnp.asarray(lost))
        return Image(data, status, grid, (), "density", optic._cutoff)

    ends = (sources, lost), (np.zeros((1, 2)), ())
    return tuple(
        None if one is None else finish(*image, *end)
        for one, image, end in zip(given, images, ends, strict=True)
    )
