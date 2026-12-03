"""Build the six individually selected ATcT follow-ups without refitting."""

from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SELECTION = "tests/data/validation/curated_gas_v3_adoption/20261203/selection.json"
BASE = "src/exogibbs/data/curated/gas_v2.json"
BASE_SHA256 = "8096a1dc9c0f6e15e222b7c6c9dc6d5693a1a6904913affb463a144034616261"
OUTPUT = ROOT / "src/exogibbs/data/curated/gas_v3.json"


def build() -> dict:
    """Preserve candidate bytes, balanced energies and each adoption decision."""
    assert sha256((ROOT / BASE).read_bytes()).hexdigest() == BASE_SHA256
    selection = json.loads((ROOT / SELECTION).read_text())
    shifts, reactions, decisions, retained, references = {}, {}, {}, {}, {}
    pins = {BASE: BASE_SHA256, SELECTION: sha256((ROOT / SELECTION).read_bytes()).hexdigest()}
    for row in selection["selection"]:
        for key in ("candidate", "review"):
            path = row[key]
            assert sha256((ROOT / path).read_bytes()).hexdigest() == row[key + "_sha256"], path
            pins[path] = row[key + "_sha256"]
        species = row["species"]
        if row["decision"] == "retain":
            retained[species] = row
            continue
        candidate = json.loads((ROOT / row["candidate"]).read_text())
        assert candidate["species"] == species
        references[species] = {"path": row["candidate"], "sha256": row["candidate_sha256"],
                               "variant": row["variant"]}
        if row["variant"] == "energy_only":
            shifts[species] = -candidate["delta_D0_J_mol"]
        else:
            assert species == "N2O3" and row["variant"] == "nasa_atct"
            reactions[species] = candidate["nasa_formation_coefficients"]
        decisions[species] = {
            "name": row["name"], "status": "prefer_conditionally",
            "thermal_source": "nasa9" if species == "N2O3" else "retained",
            "energy_source": "ATcT 1.228 balanced D0",
            "selected_source": "NASA thermal reaction + ATcT 1.228" if species == "N2O3"
                               else "Retained thermal function + ATcT 1.228 energy correction",
            "reason": row["reason"], "review_bounds_K": [1500, 4000],
            "follow_up": "Full reaction covariance and hot thermal/atmospheric accuracy remain unquantified.",
        }
    assert len(shifts) == 5 and set(reactions) == {"N2O3"} and set(retained) == {"C2N2"}
    return {
        "id": "curated-gas-v3", "base_dataset": "curated-gas-v2", "base_data_sha256": BASE_SHA256,
        "curation_version": "0.2.0", "temperature_range_K": [1500, 4000],
        "standard_pressure_Pa": 100000, "gas_constant_J_mol_K": 8.31446261815324,
        "energy_shifts_J_mol": shifts, "nasa9_reactions": reactions,
        "decisions": decisions, "retained_decisions": retained, "candidate_references": references,
        "source_sha256": pins,
        "sources": {"ATcT": "https://atct.anl.gov/Thermochemical%20Data/version%201.228/index.php",
                    "adoption": "documents/mceg/curated_gas_v3_adoption.rst"},
        "interpretation": "Five balanced energy corrections and one provisional NASA/ATcT N2O3 replacement on curated-gas-v2. C2N2 is retained after individual review. Numerical verification and scoped source support do not establish complete physical accuracy.",
    }


if __name__ == "__main__":
    payload = json.dumps(build(), indent=2) + "\n"
    OUTPUT.write_text(payload)
    print(sha256(payload.encode()).hexdigest())
