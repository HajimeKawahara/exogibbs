"""Verify the combined six-species adoption on the frozen curated-v2 grids."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import importlib.metadata
import json
from pathlib import Path
import sys
import tempfile

import jax
import numpy as np

from gas_source_comparison import ROOT, file_hash
from curated_energy_adoption import archive
from curated_gas_v2_adoption import dense_identity, response_summary
from curated_h2o_adoption import solve_cases
from pending_candidate import candidate_setup
from pending_equilibrium_impact import constraints, log_fractions
from compare_gas_thermochemistry import fastchem_node_text


DATA = ROOT / "tests/data/validation/curated_gas_v3_adoption/20261203"
BASELINE = ROOT / "tests/data/validation/curated_gas_v2_adoption/20261106"


def selected_specs() -> tuple:
    """Reconstruct absolute candidate functions independently of packaged v3."""
    selection = json.loads((DATA / "selection.json").read_text())
    specs, paths = {}, {DATA / "selection.json"}
    for row in selection["selection"]:
        path = ROOT / row["candidate"]
        assert file_hash(path) == row["candidate_sha256"], path
        paths.add(path)
        if row["decision"] == "retain":
            continue
        c = json.loads(path.read_text())
        if row["variant"] == "nasa_atct":
            spec = {"kind": "nasa9", "coefficients": c["nasa_formation_coefficients"]}
        elif "original_reaction_coefficients" in c:
            coefficients = c["original_reaction_coefficients"].copy()
            coefficients[7] -= c["delta_D0_over_R_K"]
            spec = {"kind": "nasa9", "coefficients": coefficients}
        else:
            coefficients = c.get("original_logK_coefficients", c.get("current_fastchem_coefficients"))
            spec = {"kind": "retained_energy", "coefficients": coefficients,
                    "delta_GH_J_mol": -c["delta_D0_J_mol"]}
        specs[row["species"]] = spec
    assert len(specs) == 6 and "C2N2" not in specs
    return specs, paths


def independent_check(model, budget, temperature, pressure, amounts) -> dict:
    """Compare identical thermochemistry with the installed FastChem binding."""
    import pyfastchem

    with tempfile.TemporaryDirectory(prefix="curated_v3_parity_") as directory:
        root = Path(directory)
        abundance, constants = root / "abundances.dat", root / "logK.dat"
        hydrogen = budget[model.elements.index("H")]
        abundance.write_text("# Fixed solar or carbon-adjusted budget\ne- 0.0\n" + "\n".join(
            f"{name} {12+np.log10(value/hydrogen):.17g}"
            for name, value in zip(model.elements, budget) if name != "e-") + "\n")
        h = np.asarray(model.hvector_func(temperature))
        constants.write_text(fastchem_node_text(model, h, temperature))
        fc = pyfastchem.FastChem(str(abundance), str(constants), 0)
        fc.setParameter("accuracyChem", 1e-10)
        fc.setParameter("accuracyElementConservation", 1e-10)
        inputs, outputs = pyfastchem.FastChemInput(), pyfastchem.FastChemOutput()
        inputs.temperature, inputs.pressure = [temperature], [pressure]
        assert fc.calcDensities(inputs, outputs) == pyfastchem.FASTCHEM_SUCCESS
        assert np.all(outputs.element_conserved)
        indices = [fc.getGasSpeciesIndex("e-" if s == "e1-" else s[:-1]
                   if s.endswith("1") and s[:-1] in model.elements else s) for s in model.species]
        density = np.asarray(outputs.number_densities)[0]
        assert len(density) == len(indices) == len(set(indices)) and max(indices) < len(density)
        aligned = density[indices]
        assert np.all(aligned > 0)
        ln_n = np.log(aligned / float(outputs.total_element_density[0]))
        error = float(np.max(abs(log_fractions(ln_n)-log_fractions(amounts)))/np.log(10))
        assert error < 1e-4, error
        return {"temperature_K": temperature, "pressure_bar": pressure,
                "max_abs_delta_log10_x": error,
                "CS2_VMR": float(aligned[model.species.index("C1S2")]/aligned.sum()),
                "logk_sha256": file_hash(constants), "abundance_sha256": file_hash(abundance)}


def run(output: Path) -> None:
    """Run 150 endpoints, six tighter references and ten interpolation controls."""
    import pyfastchem
    from exogibbs.presets import curated, curated_v2, curated_v3

    jax.config.update("jax_enable_x64", True)
    assert curated.chemsetup is curated_v3.chemsetup
    specs, paths = selected_specs()
    models = [(curated.chemsetup(ions=ions), curated_v2.chemsetup(ions=ions)) for ions in (True, False)]
    dense = [dense_identity(actual, base, specs) for actual, base in models]
    paths.update((Path(__file__), ROOT / "tools/curation/build_gas_v3_adoption.py", BASELINE / "receipt.json"))
    paths.update(BASELINE / f"{name}.npz" for name in ("ions", "neutral"))
    paths.update(Path(m.__file__).resolve() for m in tuple(sys.modules.values())
                 if getattr(m, "__file__", None) and Path(m.__file__).resolve().is_relative_to(ROOT)
                 and Path(m.__file__).suffix == ".py" and Path(m.__file__).name != "exogibbs_version.py")
    paths.update((ROOT / "src/exogibbs/data/curated").glob("*.json"))
    paths.update(ROOT / "src/exogibbs/data" / p for p in
                 ("FastChem4/logK/logK.dat", "FastChem4/element_abundances/asplund_2021.dat"))
    pins = {str(p.relative_to(ROOT)): file_hash(p) for p in sorted(paths)}
    output.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    summaries, diagnostics, controls, parity = [], [], [], []
    for ni, (actual, base) in enumerate(models):
        network = "ions" if ni == 0 else "neutral"
        saved = archive(BASELINE, network)
        assert actual.species == base.species and actual.elements == base.elements
        for key, value in (("species", actual.species), ("elements", actual.elements),
                           ("formula_matrix", actual.formula_matrix)):
            np.testing.assert_array_equal(saved[key], value)
        t, p, budget = (saved[k] for k in ("temperature_K", "pressure_bar", "budget"))
        np.testing.assert_allclose(base.hvector_func(t), saved["h"], atol=1e-12, rtol=0)
        h, amounts = np.asarray(actual.hvector_func(t)), np.empty_like(saved["ln_n"])
        for ratio in np.unique(saved["C_over_O"]):
            ii = np.flatnonzero(saved["C_over_O"] == ratio)
            values, rows = solve_cases(actual, budget[ii[0]], t[ii], p[ii], 5e-14)
            amounts[ii] = values
            diagnostics.extend({"network": network, "case_index": int(i), **r} for i, r in zip(ii, rows))
            print(f"{network} C/O={ratio}: 25 production endpoints passed", flush=True)
        species, elements, matrix = list(actual.species), list(actual.elements), saved["formula_matrix"]
        pair_n, pair_h = np.stack((saved["ln_n"], amounts)), np.stack((saved["h"], h))
        checks = constraints(matrix, elements, species, budget, pair_n, pair_h, p, ["C", "H", "N", "O", "S"])
        response, _ = response_summary(species, elements, matrix, budget, t, p, saved["C_over_O"], pair_n, specs)
        selected = np.array([3, 68, 74])
        reference = candidate_setup(base, specs, name="gas-v3-independent-reference")
        tight = []
        for i in selected:
            values, rows = solve_cases(reference, budget[i], t[i:i+1], p[i:i+1], 2e-14)
            tight.append(values[0])
            controls.extend({"network": network, "kind": "tighter_reference", "case_index": int(i), **r} for r in rows)
        tight = np.asarray(tight)
        targets = [species.index(s) for s in specs]
        delta = log_fractions(tight)-log_fractions(amounts[selected])
        assert abs(delta).max() < 1e-4 and abs(delta[:, targets]).max() < 1e-8
        lambdas, path_n = np.linspace(0, 1, 5), []
        for fraction in lambdas:
            model = candidate_setup(base, specs, float(fraction), "gas-v3-joint-path")
            values, rows = solve_cases(model, budget[68], t[68:69], p[68:69], 2e-14)
            path_n.append(values[0])
            controls.extend({"network": network, "kind": "joint_path", "lambda": float(fraction), **r} for r in rows)
        path_n = np.asarray(path_n)
        direction = h[68]-saved["h"][68]
        assert np.max(np.diff(np.exp(path_n) @ direction)) < 1e-10
        if ni == 0:
            for i in (3, 68):
                parity.append({"case_index": i, **independent_check(actual, budget[i], float(t[i]), float(p[i]), amounts[i])})
        summaries.append({"network": network, "cases": 75, "species": len(species), "dense_identity": dense[ni],
                          "closure": {k:float(v.max()) for k,v in checks.items()},
                          "tight_max_abs_delta_ln_x": float(abs(delta).max()),
                          "tight_targets_max_abs_delta_ln_x": float(abs(delta[:, targets]).max()),
                          "combined_response": response})
        np.savez_compressed(output / f"{network}.npz", ln_n=amounts, h=h, species=species, elements=elements,
                            formula_matrix=matrix, budget=budget, temperature_K=t, pressure_bar=p,
                            C_over_O=saved["C_over_O"], converged=np.ones(75, dtype=bool),
                            tight_case_indices=selected, tight_reference_ln_n=tight,
                            path_case_index=68, lambda_values=lambdas, lambda_ln_n=path_n)
    summary = {"dataset": "curated-gas-v3", "base_dataset": "curated-gas-v2", "targets": sorted(specs),
               "review_count": 7, "new_production_solves": 150, "reused_baseline_cases": 150,
               "tighter_reference_solves": 6, "joint_path_solves": 10,
               "networks": summaries, "independent_solver": parity,
               "scope": "Combined gas-only adoption on two fixed networks; source preference and numerical closure do not quantify full physical accuracy."}
    for filename, value in (("summary.json", summary), ("diagnostics.json", diagnostics), ("controls.json", controls)):
        (output / filename).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    assert all(file_hash(ROOT / p) == digest for p, digest in pins.items())
    receipt = {"started_utc": started, "completed_utc": datetime.now(timezone.utc).isoformat(),
               "command": [sys.executable, *sys.argv], "result": "passed", "backend": jax.default_backend(),
               "dtype": "float64", "jax": jax.__version__, "numpy": np.__version__,
               "pyfastchem": importlib.metadata.version("pyfastchem"),
               "pyfastchem_binary_sha256": sha256(Path(pyfastchem.__file__).read_bytes()).hexdigest(),
               "selected_file_sha256": pins,
               "output_sha256": {p.name:file_hash(p) for p in sorted(output.iterdir())}}
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("Combined adoption verification passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    run(parser.parse_args().output_dir)
