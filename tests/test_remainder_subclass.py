"""Remainder subclasses stay importable when the base record gains defaulted fields."""

import dataclasses

from optixstuff import LinearRemainder

from physicaloptix._remainder import _AffineCommandRemainder, _CommandRemainder


def test_command_remainders_extend_the_record_by_keyword():
    """Fails if a subclass adds a positional field after the base's defaults.

    Importing the module already raises TypeError in that case; the test also
    requires the added field to be keyword-only and the inherited status leaf to
    keep its int32 default.
    """
    fields = {f.name: f for f in dataclasses.fields(_AffineCommandRemainder)}
    assert fields["linear_path"].kw_only
    base = {f.name for f in dataclasses.fields(LinearRemainder)}
    assert base <= set(fields)
    assert issubclass(_AffineCommandRemainder, _CommandRemainder)
    assert LinearRemainder.__dataclass_fields__["probe_status"].default == 0
