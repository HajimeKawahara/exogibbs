"""Replay six simultaneous substitutions without FastChem or network access."""

import json
from pathlib import Path
import re
import sys

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "mceg/reviews"))
from curated_adoption_history import historical_source
from curated_gas_v3_adoption import BASELINE, DATA, selected_specs
from gas_source_comparison import file_hash
from pending_candidate import formation_h
from pending_equilibrium_impact import constraints, log_fractions


def test_curation_release_delta_and_contract_bind_the_same_evidence():
    release = json.loads((ROOT / "mceg/releases/gas_curation/0.2.0.json").read_text())
    old = release["inherited_release"]
    assert old["path"] == "mceg/releases/gas_curation/0.1.0.json"
    assert file_hash(ROOT / old["path"]) == old["sha256"]
    assert release["release_id"] == "gas-curation-v0.2.0"
    data = release["dataset"]
    assert data["id"] == "curated-gas-v3" and data["base_dataset"] == "curated-gas-v2"
    assert file_hash(ROOT / data["data_file"]) == data["data_sha256"]
    assert release["decisions"] == json.loads((DATA / "selection.json").read_text())["selection"]
    for path, digest in data["implementation_file_sha256"].items():
        assert file_hash(ROOT / path) == digest
    for artifact in release["evidence"].values():
        name, digest = artifact["path"], artifact["sha256"]
        path = (historical_source(ROOT, name, digest)
                if name == "documents/mceg/curated_gas_v3_adoption.rst" else ROOT / name)
        assert file_hash(path) == digest, name
    contract = (ROOT / release["contract"]).read_text()
    artifacts = re.findall(r"  - source: ([^\n]+)\n    sha256: ([0-9a-f]{64})", contract)
    assert len(artifacts) == 26
    for name, digest in artifacts:
        # Preserve the documented workflow used by the archived execution.
        path = (historical_source(ROOT, name, digest)
                if name == "documents/mceg/curated_gas_v3_adoption.rst" else ROOT / name)
        assert file_hash(path) == digest, name
    assessments = contract.split("\nassessments:\n", 1)[1].split("\nfollow_ups:\n", 1)[0]
    assert re.findall(r"  status: (\w+)", assessments) == ["supported", "supported", "unknown"]


def test_recorded_execution_and_individual_selections():
    receipt = json.loads((DATA / "receipt.json").read_text())
    assert (receipt["result"], receipt["backend"], receipt["dtype"]) == ("passed", "cpu", "float64")
    assert receipt["pyfastchem"] == "3.1.3"
    for path, digest in receipt["selected_file_sha256"].items():
        assert file_hash(historical_source(ROOT, path, digest)) == digest, path
    for path, digest in receipt["output_sha256"].items():
        assert file_hash(DATA / path) == digest, path
    selection = json.loads((DATA / "selection.json").read_text())["selection"]
    assert len(selection) == 7
    assert {r["species"] for r in selection if r["decision"] == "retain"} == {"C2N2"}
    assert {r["species"] for r in selection if r["decision"] == "adopt_provisionally"} == {"N2O3"}
    for row in selection:
        for key in ("candidate", "review"):
            assert file_hash(ROOT / row[key]) == row[key+"_sha256"]
    summary = json.loads((DATA / "summary.json").read_text())
    assert [summary[k] for k in ("new_production_solves", "reused_baseline_cases",
                                "tighter_reference_solves", "joint_path_solves")] == [150, 150, 6, 10]
    for name, count in (("diagnostics.json", 150), ("controls.json", 16)):
        rows = json.loads((DATA / name).read_text())
        assert len(rows) == count and all(row["converged"] for row in rows)
    assert len(summary["independent_solver"]) == 2
    assert max(r["max_abs_delta_log10_x"] for r in summary["independent_solver"]) < 1e-4


@pytest.mark.parametrize("network,count", [("ions", 537), ("neutral", 421)])
def test_saved_combined_functions_closure_and_independent_controls(network, count):
    specs, _ = selected_specs()
    summary = json.loads((DATA / "summary.json").read_text())["networks"][network == "neutral"]
    with np.load(DATA / f"{network}.npz") as data, np.load(BASELINE / f"{network}.npz") as base:
        assert data["ln_n"].shape == (75, count) and data["converged"].all()
        for key in ("species", "elements", "formula_matrix", "budget", "temperature_K", "pressure_bar", "C_over_O"):
            np.testing.assert_array_equal(data[key], base[key])
        species, elements = data["species"].tolist(), data["elements"].tolist()
        matrix, budget, t, p = (data[k] for k in ("formula_matrix", "budget", "temperature_K", "pressure_bar"))
        targets = [species.index(s) for s in specs]
        expected = base["h"].copy()
        for species_id, spec in specs.items():
            expected[:, species.index(species_id)] = [formation_h(float(temp), spec) for temp in t]
        np.testing.assert_allclose(data["h"], expected, atol=2e-12, rtol=0)
        np.testing.assert_array_equal(np.delete(data["h"]-base["h"], targets, axis=-1), 0)
        checks = constraints(matrix, elements, species, budget,
                             np.stack((base["ln_n"], data["ln_n"])), np.stack((base["h"], data["h"])),
                             p, ["C", "H", "N", "O", "S"])
        for key, value in checks.items():
            assert float(value.max()) == pytest.approx(summary["closure"][key], abs=1e-12, rel=1e-8)
        selected, tight = data["tight_case_indices"], data["tight_reference_ln_n"]
        delta = log_fractions(tight)-log_fractions(data["ln_n"][selected])
        assert abs(delta).max() < 1e-4 and abs(delta[:, targets]).max() < 1e-8
        i = int(data["path_case_index"])
        direction = data["h"][i]-base["h"][i]
        ph = base["h"][i]+data["lambda_values"][:, None]*direction
        constraints(matrix, elements, species, np.broadcast_to(budget[i], (5, len(elements))),
                    data["lambda_ln_n"], ph, np.repeat(p[i], 5), ["C", "H", "N", "O", "S"])
        assert np.diff(np.exp(data["lambda_ln_n"]) @ direction).max() < 1e-10
        dense = summary["dense_identity"]
        assert (dense["temperature_count"], dense["offgrid_count"]) == (2752, 251)
        assert np.all(np.array(dense["GHSCp_max_abs_errors"]) < [2e-8, 2e-8, 2e-10, 2e-10])
