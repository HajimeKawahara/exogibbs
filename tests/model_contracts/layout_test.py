"""Use native MCEG checks for provider record directories and source snapshots."""

from pathlib import Path

import pytest

layout = pytest.importorskip("mceg.layout")
ROOT = Path(__file__).resolve().parents[2]


def test_record_directories_contain_no_python():
    paths = [ROOT / "mceg", *(ROOT / "tests/data").rglob("mceg")]
    reports = layout.check_layout(paths)
    assert reports
    assert all(check["status"] == "PASS" for report in reports for check in report["checks"]), reports
