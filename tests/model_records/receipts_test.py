"""Provider-specific receipt fields; byte integrity belongs to the MCEG suite."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_archived_candidate_execution_fields():
    data = ROOT / "tests/data/validation"
    s8 = json.loads((data / "s8_candidate/20261105/receipt.json").read_text())
    assert s8["result"] == "passed" and s8["dtype"] == "float64"
    assert s8["command"][-2:] == ["mceg/reviews/s8_candidate.py", "--build"]
    c2n2 = json.loads((data / "c2n2_candidate/20261106/receipt.json").read_text())
    assert c2n2["result"] == "passed" and c2n2["backend"] == "cpu"
