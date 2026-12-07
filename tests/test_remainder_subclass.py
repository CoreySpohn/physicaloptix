"""Subclasses of optixstuff records extend them by keyword."""

import jax
import jax.numpy as jnp
import pytest
from conftest import EPOCH, TEST_FRAME
from optixstuff import FocalResponse as BaseFocalResponse
from optixstuff import Image, LinearRemainder, LinearSpeckleField
from optixstuff.grids import PixelGrid
from optixstuff.spectral import Band, Quadrature
from optixstuff.testing import check_record_subclass

from physicaloptix._remainder import _AffineCommandRemainder, _CommandRemainder
from physicaloptix.core import Field, PlaneKind
from physicaloptix.elements import ModeBasis
from physicaloptix.linearize import linearize
from physicaloptix.path import OpticalPath
from physicaloptix.speckle import (
    AnalyticSpeckleField,
    ChromaticAnalyticSpeckleField,
    FocalResponse,
    SpeckleImage,
)


@pytest.fixture(scope="module")
def records():
    """One instance of each physicaloptix subclass of an optixstuff record."""
    grid = PixelGrid.focal(2, 1.0, TEST_FRAME)
    nodes = jnp.array([500.0, 600.0])
    rule = Quadrature((Band(500, 600),), nodes[None], jnp.ones((1, 2)))
    field = Field(jnp.ones((2, *grid.shape)), grid, PlaneKind.FOCAL, rule)
    basis = ModeBasis(jnp.ones((1, *grid.shape)), jnp.zeros(1), "amplitude")
    model = linearize(OpticalPath(()), field, basis, wavelengths_nm=nodes)
    options = dict(per_mode_rms=0.01, knee_hz=1, n_freq=2, epoch=EPOCH)
    process = model.to_speckle_process(**options)
    chromatic = process.draw(jax.random.key(0))
    mono = chromatic.at_wavelength(nodes[0])
    record = model.remainder
    base = {
        name: getattr(record, name) for name in LinearRemainder.__dataclass_fields__
    }
    return {
        _CommandRemainder: _CommandRemainder(**base),
        _AffineCommandRemainder: _AffineCommandRemainder(**base, linear_path=True),
        FocalResponse: chromatic.response,
        AnalyticSpeckleField: mono,
        ChromaticAnalyticSpeckleField: chromatic,
        SpeckleImage: mono.realize(wavelength_nm=nodes[0]),
    }


@pytest.mark.parametrize(
    ("cls", "base"),
    [
        (_CommandRemainder, LinearRemainder),
        (_AffineCommandRemainder, LinearRemainder),
        (FocalResponse, BaseFocalResponse),
        (AnalyticSpeckleField, LinearSpeckleField),
        (ChromaticAnalyticSpeckleField, LinearSpeckleField),
        (SpeckleImage, Image),
    ],
)
def test_record_subclasses_add_fields_by_keyword(records, cls, base):
    """Fails if a subclass adds or redeclares a positional field.

    A field later added to the optixstuff base would then reorder or break the
    subclass constructor, as a defaulted base field once broke the affine
    remainder at import. ``Field`` is not checked: its plane and spectrum are
    positional constructor arguments throughout the library.
    """
    record = records[cls]
    assert type(record) is cls
    check_record_subclass(record, base)
