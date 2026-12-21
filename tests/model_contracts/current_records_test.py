"""Use native MCEG checks for the explicitly selected current record files."""

from pathlib import Path

import pytest

pytest.importorskip("mceg")

from mceg.check import check_contract


ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "mceg/verification/current-records.yaml"


@pytest.mark.parametrize("evidence_id,count", [
    ("co_downloads", 2),
    ("h2s_downloads", 2),
    ("n3_downloads", 2),
    ("nh3_downloads", 4),
    ("oh_downloads", 8),
    ("po2_downloads", 4),
    ("sio_downloads", 3),
    ("vo_downloads", 4),
    ("so2_downloads", 2),
    ("hnco_receipt_link", 1),
    ("nco_receipt_link", 1),
    ("record_ledgers", 87),
    ("saved_artifacts", 79),
    ("revalidation_links", 1),
])
def test_saved_files_use_native_integrity(evidence_id, count):
    report = check_contract(CONTRACT, {}, evidence_id=evidence_id, root=ROOT)
    assert {c["name"]: c["status"] for c in report["checks"]} == {
        "structure": "PASS", "source_audit": "PASS", "artifact_hashes": "PASS"}
    pins = report["integrity"]["artifact_hashes"]
    assert len(pins) == count
    assert all(pin["status"] == "PASS" for pin in pins)
    assert report["integrity"]["selected_files"] == []
