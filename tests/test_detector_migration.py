"""The detector head migration leaves no old detector API in the source tree."""

import re
from pathlib import Path

import physicaloptix

SRC = Path(physicaloptix.__file__).parent
FORBIDDEN = {
    "photon_counting": re.compile(r"\bphoton_counting\b"),
    "ReparameterizedDetector": re.compile(r"\bReparameterizedDetector\b"),
    "log_prob identity": re.compile(r"\blog_prob\b[^\n]*\b(is|is not)\b"),
}


def test_no_old_detector_api_in_source():
    """Fails if src reads photon_counting, names ReparameterizedDetector or
    compares log_prob by identity.

    Scans every Python file under the package and requires at least one, so an
    empty scan cannot pass.
    """
    files = sorted(SRC.rglob("*.py"))
    assert len(files) > 0
    hits = [
        f"{path.relative_to(SRC)}: {name}"
        for path in files
        for name, pattern in FORBIDDEN.items()
        if pattern.search(path.read_text())
    ]
    assert hits == []
