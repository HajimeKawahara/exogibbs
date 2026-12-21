"""Reproduce compact curated-gas-v2 inputs from pinned, selected candidate records."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "src/exogibbs/data/curated/gas_v2.json"
BASE = "src/exogibbs/data/curated/ch2_v1.json"
BASE_SHA256 = "a2d353156b957c38b6f3ff44af1bf735d60e58cf1089f99b7b9358e01ad81536"
LOGK = "src/exogibbs/data/FastChem4/logK/logK.dat"
LOGK_SHA256 = "eda9b9d7e62ccf7398036ee84349bd0a721b779acdc9d191cbf9fe1dd01f619c"
R = 8.31446261815324
_SELECTION = json.loads(Path(__file__).with_name("gas_v2_selection.json").read_text())
SELECTIONS = _SELECTION["SELECTIONS"]
ANCHORS = _SELECTION["ANCHORS"]
DECISIONS = _SELECTION["DECISIONS"]


def _checked(path: str, expected: str) -> bytes:
    raw = (ROOT / path).read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError("Curated v2 requires pinned candidate/base bytes: " + path)
    return raw


def build_data() -> dict:
    """Select reviewed variants once, retaining the literal base and O2 proxy residual."""
    base = json.loads(_checked(BASE, BASE_SHA256))
    if base["id"] != "curated-ch2-v1":
        raise ValueError("Unexpected curated v2 base")
    lines = _checked(LOGK, LOGK_SHA256).decode().splitlines()
    shifts, coefficients, references = {}, {}, {}
    source_hashes = {BASE: BASE_SHA256, LOGK: LOGK_SHA256}
    thermal = proxy = None
    for path, expected, selected in SELECTIONS:
        candidate = json.loads(_checked(path, expected))
        if (candidate["baseline_dataset"] != base["id"]
                or candidate["temperature_range_K"] != [1500, 4000]):
            raise ValueError("Candidate base or domain differs: " + path)
        variant = next(v for v in candidate["variants"] if v["name"] == selected)
        source_hashes[path] = expected
        for species, spec in variant["replacements"].items():
            if species == "O2":
                parameters = spec["parameters"]
                spec = parameters["retained"]
                thermal = {key: value for key, value in parameters["evaluated"].items()
                           if key not in ("fit_temperature_K", "fit_weights")}
                proxy = parameters["nasa_molecular_thermal_coefficients"]
            if spec["kind"] != "retained_energy":
                raise ValueError("Only selected retained-energy variants are adopted")
            shift = spec["delta_GH_J_mol"]
            literal = spec["coefficients"]
            line = next(i for i, value in enumerate(lines) if value.startswith(species + " "))
            if list(map(float, lines[line + 1].split())) != literal:
                raise ValueError("Candidate no longer retains the literal fit: " + species)
            if species in shifts and (shifts[species] != shift or coefficients[species] != literal):
                raise ValueError("Inconsistent overlapping joint selections: " + species)
            shifts[species], coefficients[species] = shift, literal
            references.setdefault(species, []).append({"path": path, "sha256": expected, "variant": selected})
    if len(shifts) != 28 or set(shifts) != set(ANCHORS) or set(shifts) != set(DECISIONS):
        raise ValueError("Curated v2 requires the exact 28 reviewed species")
    for species, shift in shifts.items():
        anchor = ANCHORS[species]
        if species == "P4S3":
            physical_shift = anchor["selected_Hf298_J_mol"] - anchor["base_Hf298_J_mol"]
        elif species == "N2O5":
            physical_shift = anchor["balanced_H298"]["delta_formation_GH_J_mol"]
        else:
            physical_shift = anchor["base_D0_J_mol"] - anchor["selected_D0_J_mol"]
        if abs(physical_shift - shift) > 1e-8:
            raise ValueError("Energy sign or anchor differs: " + species)
    if thermal is None or proxy is None or shifts["O2"] != -107:
        raise ValueError("The evaluated O2 thermal correction and single energy shift are required")
    names = sorted(shifts)
    return {
        "id": "curated-gas-v2", "base_dataset": base["id"], "base_data_sha256": BASE_SHA256,
        "temperature_range_K": [1500, 4000], "standard_pressure_Pa": 100000,
        "gas_constant_J_mol_K": R,
        "energy_shifts_J_mol": {name: shifts[name] for name in names},
        "decisions": {name: DECISIONS[name] for name in names},
        "energy_anchors": {name: ANCHORS[name] for name in names},
        "candidate_references": {name: references[name] for name in names},
        "thermal": {"species": "O2", **thermal},
        "nasa_molecular_thermal_coefficients": proxy,
        "thermal_scope": "Only O2 changes thermal shape: evaluated natural-isotope G-H0 minus the frozen NASA molecular thermal proxy. Preserve all inherited fit residuals and atomic thermals. No extra spin, symmetry, mass, isotope or ZPE correction.",
        "energy_scope": "Add each selected reaction G/H offset once, including O2=-107 J/mol. N2O5 uses balanced298.15K atomization enthalpies; P4S3 uses the preferred298.15K reaction cycle. Neither is relabeled as D0. Coupled HNCO/NCO,NO2/N2O4 and cis/trans-HNO2 selections are deduplicated.",
        "sources": {
            "adoption": "documents/mceg/curated_gas_v2_adoption.rst",
            "contract": "mceg/contracts/curated_gas_v2_adoption.yaml",
            "O2_evaluation": "https://doi.org/10.1063/5.0273661",
            "candidate_records": [path for path, _, _ in SELECTIONS],
        },
        "source_sha256": source_hashes,
        "interpretation": "Adopt27 reviewed candidate selections affecting28 unique molecular species on curated-ch2-v1, with one evaluated O2 thermal correction. All other thermal shapes, source-fit residuals, atomic potentials and network definitions are retained. Candidate sensitivities not selected here remain review controls. Scoped numerical support does not establish complete physical or atmospheric accuracy.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.write_text(json.dumps(build_data(), indent=2, allow_nan=False) + "\n")
