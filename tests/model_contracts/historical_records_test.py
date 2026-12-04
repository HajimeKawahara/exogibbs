"""Account for every retired legacy selector using native record identities."""

import json
from pathlib import Path

import pytest

pytest.importorskip("mceg")

from mceg import load_contract
from mceg.check import check_contract
from mceg.integrity import check_file, load_artifact_locations


ROOT = Path(__file__).resolve().parents[2]
CONTRACT = ROOT / "mceg/verification/historical-records.yaml"
LOCATIONS = ROOT / "mceg/verification/historical-locations.json"
FAMILIES = {
    "test_frozen_execution_receipts_match_inputs_and_outputs": (
        "c2", "c2o", "c4n2", "cis_h2n2", "cnc", "cnn", "hco", "hnco",
        "ncn", "nco", "nh2", "p4s3", "vn"),
    "test_construction_inputs_and_outputs_remain_pinned": ("c2n2", "c3o2", "o3"),
    "test_continuous_receipt_input_and_output_hashes": ("k2", "kcn", "na2", "nacn"),
    "test_pinned_inputs_resolve_history_and_outputs_are_direct": (
        "cis_h2n2", "cis_hno2", "hnco", "hno3", "n2h4", "n2o4", "n2o5", "n2o",
        "nco", "nh2", "no2", "no3", "no", "o3", "trans_hno2"),
    "test_original_execution_receipts_are_not_later_test_receipts": (
        "cis_hno2", "hno", "n2h4", "n2o4", "n2o5", "n2o", "no2", "no3", "no"),
}


def test_native_selection_covers_every_retired_file_assertion():
    evidence = {e.id: e for e in load_contract(CONTRACT).evidence}
    expected, ledgers, retired = set(), set(), set()
    for function, species in FAMILIES.items():
        source_review = function == "test_pinned_inputs_resolve_history_and_outputs_are_direct"
        kind = "source_review" if source_review else "candidate"
        field = "selected_input_sha256" if source_review else "selected_file_sha256"
        for slug in species:
            test_source = f"tests/model_evidence/{slug}_{kind}_test.py"
            retired.add(f"{test_source}::{function}")
            directories = [f"tests/data/validation/{slug}_{kind}/20261106"]
            if function == "test_original_execution_receipts_are_not_later_test_receipts":
                directories.append(f"tests/data/validation/{slug}_equilibrium_impact/20261106")
            for directory in directories:
                receipt_path = f"{directory}/receipt.json"
                receipt = json.loads((ROOT / receipt_path).read_text())
                ledgers.add(receipt_path)
                expected.update(receipt[field].items())
                # Source-review outputs were repository-relative; candidate
                # and impact outputs were relative to their receipt directory.
                base = Path() if source_review else Path(directory)
                expected.update(((base / source).as_posix(), digest)
                                for source, digest in receipt["output_sha256"].items())
                if source_review and slug in ("hnco", "nco"):
                    path = f"tests/data/validation/{slug}_source_review/ci-revalidation-20261106/revalidation.json"
                    amendment = json.loads((ROOT / path).read_text())
                    ledgers.add(path)
                    expected.add((test_source, amendment["current_test_sha256"]))
                    expected.add((receipt_path, amendment["original_receipt_sha256"]))
    assert len(retired) == 44 and len(expected) == 621 and len(ledgers) == 55
    assert {(a.source, a.sha256) for a in evidence["execution_pins"].artifacts} == expected
    assert {a.source for a in evidence["execution_ledgers"].artifacts} == ledgers
    assert [link.evidence for link in evidence["execution_pins"].provenance.derived_from] == ["execution_ledgers"]
    remaining = (ROOT / "tools/mceg/historical_checks.txt").read_text().splitlines()
    assert len(remaining) == len(set(remaining)) == 204
    assert retired.isdisjoint(remaining)


def test_original_execution_ledgers_are_unchanged():
    report = check_contract(CONTRACT, {}, evidence_id="execution_ledgers", root=ROOT)
    assert {c["name"]: c["status"] for c in report["checks"]} == {
        "structure": "PASS", "source_audit": "PASS", "artifact_hashes": "PASS"}
    assert len(report["integrity"]["artifact_hashes"]) == 55


def test_explicit_locations_identify_retained_source_versions():
    locations = load_artifact_locations(LOCATIONS)
    assert len(locations.paths) == 3
    for (source, digest), stored_path in locations.paths.items():
        result = check_file(ROOT, source, digest, stored_path=stored_path)
        assert result["status"] == "PASS", result
