"""Complex field products of a frozen prescription.

For each named perturbation plane the product holds the nominal complex image
field and its derivative with respect to each mode coefficient at that plane.
The derivative is the existing analytic linearization applied to the part of
the path downstream of the plane, around the on-axis field propagated to it.

Conventions. Fields are density amplitudes: ``|E|^2`` is intensity per unit
image-grid area, and ``|E|^2 / telescope_peak`` is intensity normalized by
the on-axis peak of the entrance aperture alone. An optical path difference
``opd`` multiplies a pupil field by ``exp(+2 pi i opd / wavelength)``, and the
image field is the forward transform with kernel ``exp(-2 pi i u x)``. An
``"opd"`` basis gives derivatives per unit of the basis length unit, which
must be nanometers; an ``"amplitude"`` basis gives derivatives per unit
fractional amplitude ``E (1 + B . c)``.
"""

import dataclasses

import equinox as eqx
from hwoutils.precision import require_float64
from jaxtyping import Array
from optixstuff.grids import PixelGrid

from physicaloptix.design.prescription import SamplingPlan
from physicaloptix.design.pupil import entrance_peak, image_samples
from physicaloptix.elements import ModeBasis
from physicaloptix.linearize import linearize
from physicaloptix.path import OpticalPath

ENTRANCE_PLANE = "entrance"


@dataclasses.dataclass(frozen=True, eq=False)
class Perturbation:
    """A mode basis at one pupil plane of a prescription.

    Attributes:
        name: Name of the perturbation in the product.
        plane: ``"entrance"`` or the name of a stage; the modes act on the
            field entering that stage, which must be a pupil plane.
        basis: Mode basis sampled on the plan's pupil raster.
    """

    name: str
    plane: str
    basis: ModeBasis


class FieldProducts(eqx.Module):
    """Nominal field and derivatives at one sampling plan.

    Attributes:
        nominal: Complex on-axis image field, shape (y, x).
        derivatives: Perturbation name to ``d(field)/d(coefficient)``, shape (m, y, x).
        derivative_units: Perturbation name to the unit of its denominator.
        image_grid: Grid of the image field.
        telescope_peak: On-axis peak intensity of the entrance aperture alone.
        wavelength_nm: Wavelength of the fields.
        prescription_stamp: Identity of the design.
        plan: The sampling plan.
        phase_convention: The sign conventions of the fields.
    """

    nominal: Array
    derivatives: dict
    derivative_units: dict = eqx.field(static=True)
    image_grid: PixelGrid
    telescope_peak: float = eqx.field(static=True)
    wavelength_nm: float = eqx.field(static=True)
    prescription_stamp: str = eqx.field(static=True)
    plan: SamplingPlan = eqx.field(static=True)
    phase_convention: str = eqx.field(
        static=True,
        default="opd phasor exp(+2 pi i opd / wavelength); "
        "image transform kernel exp(-2 pi i u x)",
    )


def field_products(prescription, plan, perturbations, *, image_grid):
    """Nominal image field and its derivatives per perturbation plane.

    Args:
        prescription: The design.
        plan: The sampling plan.
        perturbations: The perturbations to differentiate.
        image_grid: Centered square of sky coordinates in the design's lambda/D.

    Returns:
        The field products.

    Raises:
        hwoutils.PrecisionError: Not running in float64.
        KeyError: A perturbation names a plane the prescription does not have.
        ValueError: The image grid is incompatible with the design.
    """
    require_float64("design field products")
    drawn = prescription.draw(plan)
    require_float64("design field products", drawn.entrance.data)
    frame = prescription.frame()
    grid = drawn.entrance.grid
    stages = drawn.path.stages
    names = [name for name, _ in prescription.stages]
    derivatives, units, nominal = {}, {}, None
    for perturbation in perturbations:
        if perturbation.plane == ENTRANCE_PLANE:
            index = 0
        elif perturbation.plane in names:
            index = names.index(perturbation.plane)
        else:
            raise KeyError(f"no pupil plane named {perturbation.plane!r}")
        require_float64("field product basis", perturbation.basis.B)
        field, _ = OpticalPath(stages[:index]).propagate(drawn.entrance)
        lin = linearize(
            OpticalPath(stages[index:]),
            field,
            perturbation.basis,
            wavelength_nm=prescription.wavelength_nm,
        )
        nominal = lin.response.e_nom[0]
        derivatives[perturbation.name] = image_samples(
            lin.response.G[0], grid, image_grid, frame
        )
        units[perturbation.name] = (
            "per nm of optical path difference"
            if perturbation.basis.kind == "opd"
            else "per unit fractional amplitude"
        )
    if nominal is None:
        nominal = drawn.path.propagate(drawn.entrance)[0].data
    return FieldProducts(
        nominal=image_samples(nominal, grid, image_grid, frame),
        derivatives=derivatives,
        derivative_units=units,
        image_grid=image_grid,
        telescope_peak=entrance_peak(drawn),
        wavelength_nm=prescription.wavelength_nm,
        prescription_stamp=prescription.stamp(),
        plan=plan,
    )
