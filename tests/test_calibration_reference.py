"""Stored calibration stamps and arrays of the coronagraph adapters.

Each case stores the full build stamps of a calibrated adapter (labels and typed
values, digests included), its owner-qualified reads and every leaf of its
calibration snapshot. Stamps are compared exactly, because a changed digest
invalidates every cached calibration, and the calibration arrays are compared
against the stored values of the running precision lane.

Cases: the vortex, bare-stop, square-stop, one-wavelength square-stop and
three-node band paths of ``test_path_coronagraph`` and the band relay of
``test_relay_coronagraph``.

Regenerate one lane's values by running this file under that lane with
``PHYSICALOPTIX_REGEN_GOLDEN=1``.
"""

from pathlib import Path

import jax
import numpy as np
import pytest
from hwoutils.testing import PeakUlps, stored_reference

# The cases are the fixtures of the two adapter test files.
from test_path_coronagraph import (  # noqa: F401
    band_telescope,
    bare_telescope,
    mono_square,
    square_telescope,
    vortex_coronagraph,
)
from test_relay_coronagraph import relay, telescope  # noqa: F401

STORED = Path(__file__).parent / "data" / "calibration_reference.npz"

# Roundings allowed per float leaf, at the leaf's peak magnitude. Basis: the stored
# values are CPU output on one Mac, and a rerun there reproduces every leaf
# bitwise (worst difference 0 in both lanes). Another XLA build vectorizes the FFTs
# and reductions differently, so 64 roundings is the allowance for that, the same as
# the other stored pins in this stack; it is not a measured Linux maximum.
_BOUND = PeakUlps(64)

CASES = (
    "vortex_coronagraph",
    "bare_telescope",
    "square_telescope",
    "mono_square",
    "band_telescope",
    "relay",
)


def _case_values(name, model):
    """Stamps, reads and calibration leaves of one adapter, keyed by case."""
    calibration = model.calibration
    stamps = calibration.built_at
    values = {
        f"{name}/stamp_labels": np.array([label for label, _ in stamps]),
        f"{name}/stamp_values": np.array([value for _, value in stamps]),
        f"{name}/reads": np.array(calibration.reads),
    }
    leaves, _ = jax.tree_util.tree_flatten_with_path(calibration)
    for path, leaf in leaves:
        values[f"{name}/calibration{jax.tree_util.keystr(path)}"] = np.asarray(leaf)
    return values


@pytest.mark.medium(reason="calibrate six adapters")
def test_calibration_stamps_and_arrays_match_the_stored_values(request, precision):
    """Fails if a stamp, a digest or a calibration array of any case changes.

    Truth: the stored values of this lane, made from the adapters before their
    calibration options moved onto one settings object. Labels, digests and reads
    are compared exactly; floating leaves within 64 roundings at their peak.
    """
    values = {}
    for name in CASES:
        values.update(_case_values(name, request.getfixturevalue(name)))
    stored_reference(STORED, precision, values, _BOUND, "PHYSICALOPTIX_REGEN_GOLDEN")
