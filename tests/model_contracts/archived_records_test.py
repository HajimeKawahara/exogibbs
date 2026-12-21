"""Select native integrity checks and account for migrated provider assertions."""

import json
from pathlib import Path

import pytest

pytest.importorskip("mceg")

from mceg import load_contract
from mceg.check import check_contract

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "mceg/verification/archived-records.yaml"
LOCATIONS = ROOT / "mceg/verification/artifact-locations.json"


@pytest.mark.parametrize("evidence_id,count", [
    ("relocated_sources", 21), ("candidate_receipts", 2), ("hno_revalidation", 2),
])
def test_current_archive_selections_use_native_integrity(evidence_id, count):
    report = check_contract(CONTRACT, {}, evidence_id=evidence_id, root=ROOT,
                            artifact_locations=LOCATIONS)
    assert {c["name"]: c["status"] for c in report["checks"]} == {
        "structure": "PASS", "source_audit": "PASS", "artifact_hashes": "PASS"}
    assert len(report["integrity"]["artifact_hashes"]) == count
    assert report["integrity"]["selected_files"] == []


def test_hno_native_selection_covers_every_historical_assertion():
    contract = load_contract(CONTRACT)
    evidence = {e.id: e for e in contract.evidence}
    data = ROOT / "tests/data/validation/hno_source_review"
    receipt = json.loads((data / "20261106/receipt.json").read_text())
    revalidation = json.loads((data / "ci-revalidation-20261106/revalidation.json").read_text())
    expected = {(source, digest) for field in ("selected_input_sha256", "output_sha256")
                for source, digest in receipt[field].items()}
    expected.add((revalidation["current_test_source"], revalidation["current_test_sha256"]))
    assert {(a.source, a.sha256) for a in evidence["hno_execution"].artifacts} == expected
    assert len(expected) == 49
    assert [link.evidence for link in evidence["hno_execution"].provenance.derived_from] == ["hno_revalidation"]
    original = next(a for a in evidence["hno_revalidation"].artifacts if a.source.endswith("/receipt.json"))
    assert original.sha256 == revalidation["original_receipt_sha256"]
