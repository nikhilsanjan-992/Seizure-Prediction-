"""Shared test setup.

Synthetic arrays are used only to test code logic. Anything about model
performance or dataset contents uses the real CHB06 recordings and is skipped
when they are not present.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
for path in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

CHB06 = ROOT / "Data" / "Raw" / "chb06"


@pytest.fixture(scope="session")
def chb06_files():
    files = [CHB06 / f"chb06_{n}.edf" for n in ("01", "02", "04")]
    if not all(f.is_file() for f in files):
        pytest.skip("CHB06 recordings are not available")
    return files
