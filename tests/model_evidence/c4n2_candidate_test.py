"""Replay C4N2 source-energy candidates and finite fixed-network evidence."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/curation"))
from gas_source_comparison import candidate_data
import pending_molecule_inputs as source
import pending_equilibrium_impact as impact

SLUG = "c4n2"
DATA = ROOT / f"tests/data/validation/{SLUG}_candidate/20261106"
IMPACT = ROOT / f"tests/data/validation/{SLUG}_equilibrium_impact/20261106"


def test_source_ledger_and_physical_anchor():
    model = json.loads((DATA / "candidate.json").read_text())
    assert candidate_data(model) == candidate_data(source.build(SLUG))
    record = model["source_records"][SLUG]
    assert record["delta_GH_J_mol"] == pytest.approx(
        -4358.964999999851, abs=1e-8, rel=0
    )
    assert model["production_change"] == "none"
    if SLUG == "p4s3":
        assert record["janaf_D0_J_mol"] is None and record["selected_D0_J_mol"] is None
    if SLUG == "cis_h2n2":
        assert not record["nasa_same_identity"]
        with pytest.raises(ValueError):
            source.nasa_spec(record)


def test_fixed_network_archives_controls_and_counts():
    summary = impact.replay(DATA / "candidate.json", IMPACT)
    assert summary["new_endpoint_solves"] == 300
    for network in ("ions", "neutral"):
        with np.load(IMPACT / f"{network}.npz") as a:
            species = list(a["species"])
            elements = list(a["elements"])
            n = np.exp(a["ln_n"])
            x = n / n.sum(-1, keepdims=True)
            row = next(r for r in summary["networks"] if r["network"] == network)
            for vi, response in enumerate(row["responses"], 1):
                for target, metrics in response["targets"].items():
                    j = species.index(target)
                    ratio = x[vi, :, j] / x[0, :, j]
                    assert ratio.min() == pytest.approx(
                        metrics["x_ratio_min"], rel=2e-12, abs=1e-14
                    )
                    assert ratio.max() == pytest.approx(
                        metrics["x_ratio_max"], rel=2e-12, abs=1e-14
                    )
                    for element, values in metrics[
                        "maximum_element_share_before_after"
                    ].items():
                        k = elements.index(element)
                        share = n * a["formula_matrix"][k] / a["budget"][:, k, None]
                        np.testing.assert_allclose(
                            [share[0, :, j].max(), share[vi, :, j].max()],
                            values,
                            rtol=2e-12,
                            atol=1e-25,
                        )
