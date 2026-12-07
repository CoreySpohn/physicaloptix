"""Stored calibration stamps and arrays of the coronagraph adapters.

Each case stores the build stamps of a calibrated adapter (every label, and the
typed values of the stamps built from host data), its owner-qualified reads and
every leaf of its calibration snapshot. Labels and host-data stamps are compared
exactly, and the calibration arrays are compared against the stored values of the
running precision lane. The digests of computed arrays (the path, the input field
and the spectrum nodes) and the producer version are not stored: their bytes
differ between platforms and builds, so their stability is tested within one
platform, where ``test_calibration_stamp_binds_exactly_what_changed`` shows that
each setting moves exactly its own label and a build is fresh against itself.

Cases: the vortex, bare-stop, square-stop, one-wavelength square-stop and
three-node band paths of ``test_path_coronagraph`` and the band relay of
``test_relay_coronagraph``.

The stored ``stamp_values`` were regenerated when absent facts (the build
wavelength of a band-built model, an undeclared pupil identifier) changed from
``unknown`` to ``absent``; they hold only stamp text, and every numeric key is
bitwise the earlier value. The path-structure entry of each stamped path was
regenerated when ``SampledOptic`` gained its four plan fields (``guard``, ``box``,
``shift_bound_px`` and ``shift_applied``): every stamped path holds a sampled optic,
and leaving those four fields out of the encoding reproduces the earlier hashes.

Regenerate one lane's values by running this file under that lane with
``PHYSICALOPTIX_REGEN_GOLDEN=1``.
"""

from pathlib import Path

import jax
import numpy as np
import pytest
from hwoutils.testing import PeakRtol, PeakUlps, stored_reference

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

# Stamps whose values are not stored: digests of computed arrays and the build version.
_UNSTORED_STAMPS = frozenset(
    {"core_path", "input_field", "spectrum", "producer_version"}
)

# Roundings allowed per float leaf, at the leaf's peak magnitude. Basis: the stored
# values are CPU output on one Mac, and a rerun there reproduces every leaf
# bitwise (worst difference 0 in both lanes). Another XLA build vectorizes the FFTs
# and reductions differently. On the Linux runner the largest difference among the
# leaves with no fit or leakage name (key ``uniform_sky._fit[0]`` of the vortex
# case) was 19.9 roundings in float64 and 16.3 in float32, 0.311 and 0.255 of the
# earlier 64, so the allowance is 80, four times the larger maximum. The throughput
# and core-area fits and their derived leaves left the earlier allowance by at most
# 1.84 bounds (float64), so those take 480 roundings, above four times that maximum.
_BOUND = PeakUlps(80)
_FIT_BOUND = PeakUlps(480)

# Relative allowance, at the leaf's peak, for the leakage and raw-contrast fits. Basis:
# the fits of the sky records amplify the platform differences of the sky. On the
# Linux runner the largest difference was 580 bounds of 64 roundings in float64
# (8.2e-12 of the peak) and 1.23 bounds in float32 (9.4e-6 of the peak); each lane
# takes four times its maximum.
_RTOL_FLOAT64 = 3.3e-11  # tol: algorithm, fit roundoff on another platform
_RTOL_FLOAT32 = 3.8e-5  # tol: algorithm, fit roundoff on another platform
_LEAKAGE_RTOL = {"float64": _RTOL_FLOAT64, "float32": _RTOL_FLOAT32}


def _bounds(lane):
    """The bound of each stored key in one precision lane."""
    rtol = PeakRtol(_LEAKAGE_RTOL[np.dtype(lane).name])

    def bound(key):
        if "leakage" in key or "raw_contrast" in key:
            return rtol
        if "throughput" in key or "core_area" in key:
            return _FIT_BOUND
        return _BOUND

    return bound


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
        f"{name}/stamp_values": np.array(
            [value for label, value in stamps if label not in _UNSTORED_STAMPS]
        ),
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
    calibration options moved onto one settings object. Labels, host-data stamps
    and reads are compared exactly. Floating leaves are compared within 80 roundings
    at their peak, 480 for the throughput and core-area fits, and a relative
    allowance at the peak for the leakage and raw-contrast fits; the basis of each
    is stated beside its constant.
    """
    values = {}
    for name in CASES:
        values.update(_case_values(name, request.getfixturevalue(name)))
    stored_reference(
        STORED, precision, values, _bounds(precision), "PHYSICALOPTIX_REGEN_GOLDEN"
    )
