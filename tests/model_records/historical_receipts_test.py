"""Preserve provider expectations from retired candidate/impact receipt tests."""

import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("slug", [
    "cis_hno2", "hno", "n2h4", "n2o4", "n2o5", "n2o", "no2", "no3", "no",
])
def test_original_receipts_describe_execution_before_later_tests(slug):
    test_source = f"tests/model_evidence/{slug}_candidate_test.py"
    for kind in ("candidate", "equilibrium_impact"):
        path = ROOT / f"tests/data/validation/{slug}_{kind}/20261106/receipt.json"
        receipt = json.loads(path.read_text())
        assert receipt["result"] == "passed" and receipt["dtype"] == "float64"
        assert test_source not in receipt["selected_file_sha256"]
