"""One path, many wavelength nodes: the polychromatic fold.

``PolychromaticPath`` holds a single ``OpticalPath`` whose wavelength-bound
stages are late-bound (``AbstractChromaticOp``, ``ChromaticTable``) and loops
over wavelength nodes, binding the path at each node and summing the
weighted energy images. Because every node reads the same path object, a
parameter shared across wavelengths (an OPD offset, a stop shift) is one
leaf: its gradient is the sum over nodes by construction, not by bookkeeping.

The fold is outer over nodes and inner over sources, one unit of work per
(node, source). The nodes are the steps of a ``lax.scan`` whose body switches
on the node index, so the live set of the forward and the backward pass is one
node's, however many nodes the band has.
"""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf
from hwoutils.precision import like
from optixstuff.grids import Image, Measure, require_band_limit
from optixstuff.spectral import Band, SpectralRow, same_wavelength

from physicaloptix._sky import optical_cutoff_cycles_per_sample
from physicaloptix.core import Field
from physicaloptix.elements.focal_mask import FocalPlaneMask
from physicaloptix.path import OpticalPath, illuminated_energy
from physicaloptix.sources import PointSource
from physicaloptix.transforms import (
    Fraunhofer,
    Fresnel,
    FullBandFraunhofer,
    WindowedFraunhofer,
)
from physicaloptix.transforms.affine import AffineFraunhofer

_ORTHONORMAL_ATOL = 1e-12  # tol: algorithm, host float64 orthonormality test


def _matrix2(values):
    return tuple(tuple(float(v) for v in row) for row in values)


def _built_wavelength_nm(op):
    """The wavelength in nanometers a bound stage is built for, or ``None``.

    A transform onto a lambda/D grid is built for the wavelength of the grid's frame,
    and a sampled focal mask for that of its transform. A grid without a frame gives
    NaN, which matches no node.
    """
    if isinstance(op, FocalPlaneMask):
        op = op.transform
    if isinstance(op, Fresnel):
        return op.wavelength_nm
    if not isinstance(op, (Fraunhofer, FullBandFraunhofer, WindowedFraunhofer)):
        return None
    if getattr(op, "reference_wavelength_nm", None) is not None:
        return op.reference_wavelength_nm
    frame = op.grid_out.frame or op.grid_in.frame
    return np.nan if frame is None else frame.reference_wavelength_nm


def _node_image(
    path,
    entrance,
    source,
    scale,
    wavelength_nm,
    pupil_diameter_m,
    save=(),
):
    """Energy image of one source at one node, times ``scale``.

    The source position is already the tilt on the entrance grid.
    """
    field = source.entrance_field(entrance, wavelength_nm, pupil_diameter_m)
    out, _ = path.at_wavelength(wavelength_nm).propagate(field, save=save)
    cutoff = optical_cutoff_cycles_per_sample(out.grid, wavelength_nm, pupil_diameter_m)
    intensity = out.intensity(cutoff)
    return replace(
        intensity,
        data=scale * intensity.data,
        quantity="stellar_flux_fraction",
        reconstruction="band_limited",
    ).integrated()


class PolychromaticPath(eqx.Module):
    """A late-bound path folded over wavelength nodes and point sources.

    Attributes:
        path: The ``OpticalPath``; its late-bound stages are bound per node.
        entrance: The untilted, normalized entrance ``Field`` (mono), the
            argument ``PointSource.entrance_field`` tilts.
        row: Integration nodes and weights. The path averages with the row's
            relative weights before applying source color.
        pupil_diameter_m: Pupil diameter in meters, the lambda/D scale of the
            source positions.
        entrance_from_detector: Static orthonormal 2 by 2 map from detector-frame
            offsets to entrance-frame offsets, ``s_entrance = E s_detector``: the
            reflection of the relay between the entrance and the detector
            (``diag(1, -1)`` for one y reflection), identity for none. It is the
            single place the relay reflection is declared and applied: source
            positions are detector-frame offsets and the path carries them through
            ``E`` (and the clock of a final ``AffineFraunhofer``) itself (see
            ``node_fractions``). Its orthonormality is checked here and nowhere
            else.
        checkpoint: Rematerialize each node in the backward pass (one
            ``jax.checkpoint`` boundary per scan step) instead of storing its
            intermediates.
        save_names: With ``checkpoint``, names of path stages whose output fields the
            backward pass keeps instead of recomputing (``jax.checkpoint_policies.
            save_only_these_names``); empty recomputes everything. Saving the
            ``"focal_mask"`` output (the field entering the Lyot stop) and the
            ``"science_focal"`` output skips the mask-plane transforms in the
            recomputation, at one saved field per name, node and source (memory then
            grows with the node count). Every name must be a stage of ``path``, and
            setting names with ``checkpoint=False`` raises.
    """

    path: OpticalPath
    entrance: Field
    row: SpectralRow = eqx.field(static=True)
    pupil_diameter_m: float = eqx.field(static=True)
    entrance_from_detector: tuple = eqx.field(
        static=True, default=((1.0, 0.0), (0.0, 1.0)), converter=_matrix2
    )
    checkpoint: bool = eqx.field(static=True, default=True)
    save_names: tuple[str, ...] = eqx.field(static=True, default=(), converter=tuple)

    def __init__(
        self,
        path,
        entrance,
        row,
        pupil_diameter_m,
        *legacy_diameter,
        entrance_from_detector=((1.0, 0.0), (0.0, 1.0)),
        checkpoint=True,
        save_names=(),
    ):
        """Build a fold over a SpectralRow.

        Args:
            path: Optics to bind at every row node.
            entrance: Monochromatic field before the source tilt.
            row: SpectralRow supplying the node wavelengths and quadrature.
            pupil_diameter_m: Pupil diameter for the angular scale in meters.
            *legacy_diameter: Final positional diameter when passing the old
                node and weight tuples in place of a row.
            entrance_from_detector: Orthonormal map into the pupil frame.
            checkpoint: Rematerialize node intermediates during the backward pass.
            save_names: Stage outputs to retain while checkpointing.
        """
        if legacy_diameter:
            # The former positional pair of node and weight tuples has no band edges.
            nodes, weights = tuple(row), tuple(pupil_diameter_m)
            (pupil_diameter_m,) = legacy_diameter
            if (
                len(nodes) == len(weights) == 1
                and np.isfinite(weights[0])
                and weights[0] > 0
            ):
                weights = (1.0,)
            row = SpectralRow(Band(min(nodes), max(nodes)), nodes, weights)
        if not isinstance(row, SpectralRow):
            raise TypeError("row must be a SpectralRow")
        self.path = path
        self.entrance = entrance
        self.row = row
        self.pupil_diameter_m = pupil_diameter_m
        self.entrance_from_detector = entrance_from_detector
        self.checkpoint = checkpoint
        self.save_names = save_names

    @property
    def wavelengths_nm(self):
        """Use row.wavelengths_nm for exact dispatch nodes."""
        return self.row.wavelengths_nm

    def __check_init__(self):
        """Validate the relay mapping and bind the path at every node."""
        matrix = np.asarray(self.entrance_from_detector, dtype=np.float64)
        if matrix.shape != (2, 2) or (
            np.max(np.abs(matrix @ matrix.T - np.eye(2))) > _ORTHONORMAL_ATOL
        ):
            raise ValueError(
                "entrance_from_detector must be an orthonormal 2 by 2 map, got "
                f"{self.entrance_from_detector}"
            )
        if self.entrance.spectrum is not None:
            raise ValueError("the entrance field must be monochromatic")
        if self.save_names:
            if not self.checkpoint:
                raise ValueError(
                    f"save_names {self.save_names} only apply with checkpoint=True; "
                    "without a checkpoint the backward pass keeps every field"
                )
            stage_names = [stage.name for stage in self.path.stages]
            unknown = [n for n in self.save_names if n not in stage_names]
            if unknown:
                raise ValueError(
                    f"unknown save_names {unknown}; stages are {stage_names}"
                )
        for wavelength_nm in self.row.wavelengths_nm:
            for stage in self.path.at_wavelength(wavelength_nm).stages:
                built_nm = _built_wavelength_nm(stage.op)
                if built_nm is None or same_wavelength(built_nm, wavelength_nm):
                    continue
                raise ValueError(
                    f"stage {stage.name!r} uses a {type(stage.op).__name__} fixed at "
                    f"{built_nm:g} nm on the path node at {wavelength_nm:g} nm; "
                    "use a ChromaticTable with one stage per wavelength, each built "
                    "in the frame of its node"
                )

    def plan(self, domain=None):
        """The model with its path planned; see ``OpticalPath.plan``.

        Args:
            domain: A ``PlanDomain``, or ``None`` for the default domain.

        Returns:
            A ``PolychromaticPath`` whose path is the planned path.
        """
        return replace(self, path=self.path.plan(domain))

    def _evaluator(self):
        """The final ``AffineFraunhofer`` stage, or ``None``."""
        op = self.path.stages[-1].op
        return op if isinstance(op, AffineFraunhofer) else None

    def _entrance_offsets(self, offsets):
        """Detector-frame offsets as the tilt on the entrance grid.

        The sky of the detector is the frame of the output grid's axes; the pupil
        field of a final ``AffineFraunhofer`` is sampled on its clocked frame, so a
        source at detector offset ``s_d`` needs the tilt ``Q^T s_d`` there, with the
        same ``Q^T`` the evaluator applies to the registration (``to_clocked``). The
        relay reflection ``E`` sits between the entrance and the evaluator, so the
        tilt on the entrance grid is ``E Q^T s_d``. Without a clock, or without a final
        ``AffineFraunhofer``, it is ``E s_d``.

        Args:
            offsets: Array ``(..., 2)`` of detector-frame ``(x, y)`` offsets in
                arcsec.

        Returns:
            Array of the same shape.
        """
        op = self._evaluator()
        offsets = jnp.asarray(offsets)
        matrix = like(np.asarray(self.entrance_from_detector), offsets)
        if op is not None:
            offsets = op.to_clocked(offsets)
        return offsets @ matrix.T

    def node_fractions(self, sources, registration_arcsec=None, *, chunk=64):
        """Unweighted monochromatic pixel fractions of each source at each node.

        Every (source, node) is propagated alone: no node weight, no spectral
        weight and no source flux enter, so each image is the energy that
        reaches the pixels over the power of the illuminated entrance pupil
        (``illuminated_energy``: the entrance field after its ``"entrance_pupil"``
        stage), independent of the amplitude scale of that field. The numerator is
        taken where the path ends, after its last lossy element, so downstream losses
        stay in the fraction. A caller that builds the photometry applies its own
        weights to these fractions.

        Frame law. Source positions and ``registration_arcsec`` are detector-frame
        offsets in arcsec. The path owns the relay reflection ``entrance_from_detector``
        and applies it once to the source positions. When the path ends in an
        ``AffineFraunhofer`` with a clock ``Q``, both go through that operator's one
        definition ``to_clocked`` (``Q^T``), the sources on the entrance grid through
        the relay reflection, the registration inside the evaluator, so a clocked grid
        places a source and the registration consistently.

        Args:
            sources: A ``PointSource`` or a sequence of them; only the positions
                are read.
            registration_arcsec: Detector-frame ``(x, y)`` displacement of the
                image in arcsec, positive toward higher pixel indices, replacing the
                final ``AffineFraunhofer``'s stored displacement; ``None`` keeps it.
                Traced or concrete.
            chunk: Sources propagated at once; the sources are mapped, not unrolled,
                in blocks of this size (memory scales with it).

        Returns:
            A cell-integrated Image of shape ``(source, node, y, x)`` on the
            common arcsecond grid, in source and node order, band limited, its
            ``cutoff_cycles_per_sample`` the per-axis maximum of the optical cutoffs
            over the nodes (the shortest wavelength dominates).

        Raises:
            ValueError: No sources, the angular grids differ between nodes, a
                registration is given but the path does not end in an
                ``AffineFraunhofer``, or one that does has an optical cutoff not
                strictly below Nyquist (the node images would alias on the grid).
        """
        if isinstance(sources, PointSource):
            sources = (sources,)
        if len(sources) == 0:
            raise ValueError("need at least one source")
        evaluator = self._evaluator()
        path = self.path
        if registration_arcsec is not None:
            if evaluator is None:
                raise ValueError(
                    "a registration needs a path that ends in an AffineFraunhofer"
                )
            path = eqx.tree_at(
                lambda p: p.stages[-1].op.displacement_arcsec,
                path,
                as_float_leaf(registration_arcsec),
            )
        positions = self._entrance_offsets(
            jnp.stack([jnp.asarray(source.position_arcsec) for source in sources])
        )
        path = path.prepare()
        inverse_power = 1.0 / illuminated_energy(path, self.entrance)
        n_sources = positions.shape[0]
        batch = chunk if n_sources > chunk else None
        first_grid = None
        nodes = []
        for wavelength_nm in self.row.wavelengths_nm:

            def one(position, wavelength_nm=wavelength_nm):
                return _node_image(
                    path,
                    self.entrance,
                    PointSource(position),
                    inverse_power,
                    wavelength_nm,
                    self.pupil_diameter_m,
                )

            grid = eqx.filter_eval_shape(one, positions[0]).grid
            if grid.unit != "arcsec":
                grid = grid.to_arcsec(grid.frame.reference_wavelength_nm)
            if first_grid is None:
                first_grid = grid
            elif not replace(grid, frame=first_grid.frame).same_registration(
                first_grid
            ):
                raise ValueError(
                    f"Angular grids differ between {self.row.wavelengths_nm[0]} nm "
                    f"and {wavelength_nm} nm; the node images cannot be stacked"
                )
            nodes.append(
                jax.lax.map(
                    lambda position: one(position).data, positions, batch_size=batch
                )
            )
        image = Image(
            jnp.stack(nodes, axis=1),
            first_grid,
            ("source", "node"),
            Measure.integral(),
            "stellar_flux_fraction",
            reconstruction="band_limited",
            cutoff_cycles_per_sample=self._band_limit(first_grid),
        )
        if self._evaluator() is not None:
            require_band_limit(image)
        return image

    def _band_limit(self, grid):
        """Per-axis maximum optical cutoff over the nodes.

        A path ending in an ``AffineFraunhofer`` must be strictly sub-Nyquist (seam);
        any other path declares the cutoff and leaves the sampling to its reader.
        """
        cutoff = np.max(
            [
                optical_cutoff_cycles_per_sample(
                    grid, wavelength_nm, self.pupil_diameter_m
                )
                for wavelength_nm in self.row.wavelengths_nm
            ],
            axis=0,
        )
        return tuple(float(c) for c in cutoff)

    def image(self, sources):
        """The weighted energy image of the sources over all nodes.

        Each (node, source) is propagated through the path bound at the node
        wavelength; the energy images ``flux * w_k * s_k * I`` are summed in
        node-major order, with ``w`` the unit-sum node weights and ``s`` the
        source's ``spectral_weights`` (one when ``None``).

        Args:
            sources: A ``PointSource`` or a sequence of them.

        Returns:
            A cell-integrated stellar_flux_fraction Image on an arcsecond grid,
            with values equal to fractions of the unocculted source flux. The
            shortest node supplies the common grid's wavelength frame.

        Raises:
            ValueError: No sources, a source's ``spectral_weights`` does not
                have one entry per node, or the angular grids differ in shape,
                orientation, pixel basis or center. The relative tolerance for
                the basis and center is 1e-9.
        """
        if isinstance(sources, PointSource):
            sources = (sources,)
        if len(sources) == 0:
            raise ValueError("need at least one source")
        n_nodes = len(self.row.wavelengths_nm)
        for source in sources:
            if (
                source.spectral_weights is not None
                and source.spectral_weights.shape[0] != n_nodes
            ):
                raise ValueError(
                    f"spectral_weights has {source.spectral_weights.shape[0]} "
                    f"entries for {n_nodes} nodes"
                )
        sources = tuple(
            replace(
                source, position_arcsec=self._entrance_offsets(source.position_arcsec)
            )
            for source in sources
        )
        # Check the plan once outside the node and source fold.
        path = self.path.prepare()
        weights = self.row.relative_weights
        shortest_nm = min(self.row.wavelengths_nm)

        def scale_of(k, source):
            scale = weights[k] * like(source.flux, self.entrance.data)
            if source.spectral_weights is not None:
                scale = scale * like(source.spectral_weights[k], self.entrance.data)
            return scale

        def node_units(k, path, entrance, sources):
            return [
                _node_image(
                    path,
                    entrance,
                    source,
                    scale_of(k, source),
                    self.row.wavelengths_nm[k],
                    self.pupil_diameter_m,
                    self.save_names,
                )
                for source in sources
            ]

        # Shapes and grids come from an abstract evaluation, so the grid checks stay on
        # the host and the data loop below can be a scan.
        first_grid = None
        total_shape = None
        for k, wavelength_nm in enumerate(self.row.wavelengths_nm):
            for image in eqx.filter_eval_shape(
                node_units, k, path, self.entrance, tuple(sources)
            ):
                grid = image.grid
                if grid.unit != "arcsec":
                    grid = grid.to_arcsec(grid.frame.reference_wavelength_nm)
                if first_grid is None:
                    first_grid = grid
                    total_shape = image.data
                elif not replace(grid, frame=first_grid.frame).same_registration(
                    first_grid
                ):
                    raise ValueError(
                        f"Angular grids differ between {self.row.wavelengths_nm[0]} nm "
                        f"and {wavelength_nm} nm; the node images cannot be summed"
                    )
                if wavelength_nm == shortest_nm:
                    common_grid = grid

        def accumulate(k):
            # The branch of node k: its images added in source order to the sum.
            def branch(total, path, entrance, sources):
                for image in node_units(k, path, entrance, sources):
                    total = total + image.data
                return total

            return branch

        def step(total, k):
            total = jax.lax.switch(
                k,
                [accumulate(j) for j in range(n_nodes)],
                total,
                path,
                self.entrance,
                tuple(sources),
            )
            return total, None

        if self.checkpoint:
            # Recompute each node in the backward pass instead of saving its
            # residuals: without this the scan stacks one full-size residual per
            # node, so backward memory grows with the node count.
            policy = (
                jax.checkpoint_policies.save_only_these_names(*self.save_names)
                if self.save_names
                else jax.checkpoint_policies.nothing_saveable
            )
            step = jax.checkpoint(step, policy=policy)

        # One node at a time: the nodes are the steps of a scan, so the live set of the
        # forward and of the backward pass is one node's, not every node's.
        total, _ = jax.lax.scan(
            step,
            jnp.zeros(total_shape.shape, total_shape.dtype),
            jnp.arange(n_nodes),
        )
        image = Image(
            total,
            common_grid,
            (),
            Measure.integral(),
            "stellar_flux_fraction",
            reconstruction="band_limited",
            cutoff_cycles_per_sample=self._band_limit(common_grid),
        )
        if self._evaluator() is not None:
            require_band_limit(image)
        return image
