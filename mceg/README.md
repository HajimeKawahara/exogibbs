# Experimental MCEG contracts

This directory contains records and documentation only. Scientific Python and
its operational inputs live in [`tools/curation/`](../tools/curation/README.md);
optional authored record tooling lives in `tools/mceg/`. Historical receipts
retain their original paths and hashes; the curation guide explains their
separate verification at the recorded Git revision.

The [condensate equilibrium contract](contracts/condensate_equilibrium.yaml)
uses schema 0.6. The [trial](trials/c3471bd92e4749f1b6aef5624de9d973/start.json)
pins 31 inputs and records the command that generated the
[receipt](../tests/data/validation/condensate_equilibrium/receipt.json) for 335 regressions,
including 28 FastChem4 cold starts. The charge correction applies to
monovalent ions with neutral condensates. Physical accuracy remains open.

Use MCEG at `fdaba97a38b9acc2834b5ee67b8cb4a6ef622802` from the repository
root to check the [product](products/condensate_equilibrium.json) and the
equation bindings against the recorded implementation. Changes to the pinned
inputs will appear as mismatches.

```bash
python -m mceg audit mceg/products/condensate_equilibrium.json --root .
python -m mceg check mceg/contracts/condensate_equilibrium.yaml --assessment cold_starts --root .
```

The [Planetlib adoption](planetlib/README.md) provides pinned shared Sun-Yao,
NASA9 and binary ideal-mixing definitions with local implementation mappings.
Its generated native contract and optional checks preserve the provider histories
below and do not change numerical runtime dependencies.

[MCEG](https://github.com/HajimeKawahara/mceg) records model assumptions,
applicability, claims and scoped evidence. This checkout pilots its frozen
`schema_version: "0.1"` with the
[H2 solubility law](contracts/h2_solubility.yaml). MCEG is not an ExoGibbs
runtime or test dependency; numerical implementations remain owned by ExoGibbs.

Scientific records are maintained only in this repository's `mceg/` directory;
they are not copied into the installed package. Read the contracts and Decisions
directly with optional MCEG, following the
[inspection guide](../documents/mceg/optional_inspection.rst). These historical
records do not validate a user's calculation conditions.

Curated source choices are maintained as native schema `"0.4"` Decision records
in `mceg/decisions`, using the support added in
[MCEG #24](https://github.com/HajimeKawahara/mceg/pull/24). They retain the archived
choices, reasons and limitations, with fingerprints of their recorded basis.
The `decision`/`decisions` fields in pinned numerical JSON and the
`species_provenance` setup metadata remain frozen compatibility snapshots;
they are not the place to author subsequent decision revisions. Existing
contracts remain unchanged. No numerical data, assessment outcomes or runtime
dependencies change in this migration.

[Gas curation 0.2.0](../documents/mceg/curated_gas_v3_adoption.rst) adopts five
ATcT energy corrections and the provisional NASA/ATcT N2O3 function; C2N2 is
retained after review. Its [manifest](releases/gas_curation/0.2.0.json) records
the seven decisions as a delta on the immutable 0.1.0 inventory. The
[contract](contracts/curated_gas_v3_adoption.yaml) binds the new combined
execution; its source choices are transcribed in
[Decision records](decisions/gas_v3.yaml). Physical accuracy remains unknown;
no MCEG runtime dependency is added.

The historical [Gas curation v0.1](../documents/mceg/gas_curation_release_0_1.rst), canonically
`0.1.0`, records the scientific snapshot at
`f580e66157edbe6f604e2748d8e1a25d46d08b86`. Its
[manifest](releases/gas_curation/0.1.0.json) and
[aggregate contract](contracts/gas_curation_release_0_1.yaml) supplement the
existing `exogibbs.curated_gas.v2` record. Dataset `curated-gas-v2`, factory
`curated_v2`, numerical thermochemistry and the software version are unchanged;
no Git tag or new runtime API is introduced. Record-only changes use a new
patch release such as `0.1.1`; numerical, adoption or domain changes require
the next minor release, `0.2.0`. Earlier release records remain immutable.

Saved evidence lives in [the offline validation fixtures](../tests/data/validation/README.rst).
Historical records retain their original `results/` paths and hashes; the
fixture guide explains how to resolve those paths after the relocation.

The [2026-10-20 model inventory](model_inventory.md) adds v0.2 contracts for the
solubility/magma survey, with separate numerical and physical Assessments and
fresh receipts. The new records use the companion MCEG volatile-quantity
extension. Existing H2 and source-study histories retain their original scope.

The [2026-10-21 source review](../documents/mceg/volatile_sources.rst) adds
inspected passages, formula comparisons and remaining access gaps for those
six contracts. Use `physical_source_review_20261021` for the updated assessment;
the older assessment IDs retain their historical scope.

The [atomic-ion reference contract](contracts/atomic_ion_reference.yaml) records
the separate gas-only audit of 49 FastChem4 atomic ions. Its
[report](../documents/atomic_ion_audit.rst),
[numerical receipt](../tests/data/validation/atomic_ion_audit/receipt.json) and
[test receipt](../tests/data/validation/atomic_ion_audit/tests.json) describe the pinned sources,
47 numerical references and two anions without a stable bound-state reference.
The audit uses the standard library; the existing MCEG v0.1 schema needs no
extension. The sections below describe the original H2 pilot workflow.

The [atomic-ion adoption contract](contracts/atomic_ion_adoption.yaml) records
the subsequent [49-species source choices](../documents/atomic_ion_adoption.rst):
43 NASA9 thermal models with spectroscopic threshold updates, four partition
models, and two exclusions. The [new receipt](../tests/data/validation/atomic_ion_adoption/receipt.json)
and [test record](../tests/data/validation/atomic_ion_adoption/tests.json) keep this study
separate from the original audit. The CDS original has now been compared with
the local partition copy. The choices are not a production preset; continuous
partition representations and application-specific validation remain necessary.

The [major-molecule adoption contract](contracts/major_molecule_adoption.yaml)
records [35 neutral-molecule source decisions](../documents/major_molecule_adoption.rst)
following approval of the atomic policy. It distinguishes energy anchors from
thermal functions and retains unresolved source choices explicitly. The
[adoption table](../tests/data/validation/major_molecule_adoption/adoption_table.csv),
[numerical receipt](../tests/data/validation/major_molecule_adoption/receipt.json) and
[test record](../tests/data/validation/major_molecule_adoption/tests.json) are offline study
artifacts. Neither this study nor its contract installs a runtime preset.

The [gas-composition impact contract](contracts/gas_thermochemistry_impact.yaml)
records the subsequent [fixed-network comparison](../documents/gas_thermochemistry_impact.rst)
of the approved atomic and molecular choices. Its
[receipt](../tests/data/validation/gas_thermochemistry_impact/receipt.json) distinguishes
numerical verification, optional independent FastChem execution, and the limited
physical evidence. All five models share the same 537 species and elemental
budget. The [standalone FastChem run](../tests/data/validation/gas_thermochemistry_impact/fastchem_parity.csv)
now verifies all 100 cases using the
[pinned v4.0.3 build](../tests/data/validation/gas_thermochemistry_impact/fastchem_build.json).
This is implementation evidence; the complete hybrid's physical accuracy
remains unestablished.

The [curated gas contract](contracts/curated_gas.yaml) records the subsequent
[continuous runtime preset](../documents/presets/curated.rst),
`curated-gas-v1`, on 1500--4000 K. Its
[validation receipt](../tests/data/validation/curated_gas_validation/receipt.json) covers
the 537-species ion-inclusive and 421-species neutral networks, continuous
source representations and independent equilibrium comparisons. Runtime
code consumes pinned numerical JSON only; MCEG remains an optional development
tool. Earlier source-study contracts and their archived results are historical
evidence and are not rewritten by this implementation.

The [C2H correction contract](contracts/curated_c2h.yaml) records the adopted
[historical C2H preset](../documents/presets/curated_c2h.rst), `curated-c2h-v1`:
NASA thermal functions and balanced ATcT 1.172 atomization energy. Its
[75-pair comparison](../tests/data/validation/c2h_equilibrium_impact/20261102/README.rst)
changes C2H alone while re-equilibrating the same 537 species at each fixed
budget. Source adoption is conditional; numerical verification does not
establish whole-mixture physical accuracy. The contract scopes this study to
the C2H dataset; the historical HCN study remains separate.

The [preliminary FastChem comparison contract](contracts/new_fastchem_logk.yaml)
adds a v0.2 record for [issue #297](https://github.com/HajimeKawahara/exogibbs/issues/297).
It records the fixed-network column comparison and
[five molecular attributions](../tests/data/validation/new_fastchem_logk_20261024/attribution.json),
including the HCN energy difference and the coupled SiS response.
[The guide](../documents/mceg/new_fastchem_logk.rst) separates supported numerical
claims from unknown physical accuracy and unknown metallicity-retrieval effects.
An authored cross-retrieval follow-up specifies the missing observation/model
settings and required posterior comparisons; no retrieval has been executed.

The curated receipt has a separate offline consistency check:

```bash
PYTHONPATH=src python -m pytest -q tests/unittests/examples/curated_receipt_test.py
```

It checks the complete recorded input/output hash lists, the 70 completed
FastChem comparisons, and the contract's implementation hash. The FastChem
binary and MCEG are unnecessary for this check. A changed input requires review
and a new numerical receipt; updating hashes alone does not establish a new
passing run. Earlier test receipts remain historical execution records.
These checks establish recorded-file consistency, not physical accuracy or
coverage of new compositions and conditions.

## Ownership and references

The [2026-10-19 Hirschmann literature review](reviews/h2_literature_update/README.md)
records inspection of the original published regression and material-specific
run bounds. Its [offline replay result](../tests/data/validation/mceg/h2_literature_update.json)
preserves earlier evidence and unknown physical support. The archived baseline
and authored review live here; MCEG provides optional generic tooling only.
Replay requires MCEG `0.2.0rc2` or later and does not require the private PDF,
ExoEOS, or an installed ExoGibbs package. This review retains its historical
implementation identity and does not replace the current numerical receipt.

ExoGibbs owns the solubility contract and ExoEOS owns the pure-H2 EOS contract.
The fixed 1700 K, 7500 bar connection, manual applicability assessments and
combined execution record remain a consumer example in MCEG. Neither provider's
contract alone establishes the physical accuracy of the combined calculation.

Local `sources` paths are relative to the **ExoGibbs repository root**, not this
directory, the YAML's directory or the caller's working directory. Current code
references are local. Historical tests and the original MCEG audit retain
immutable commit URLs. The partial primary-source inspection and differing
source-specific temperature intervals are preserved without new scientific claims.

The implementation revision is
`c2d3e8b0490d4ae502720940ea220a21a3146a56`. Sun--Yao water adds public exports and changes the
export-list test; the H2 scalar, metadata, fugacity conversion and adapter
remain byte-identical to the previous H2 receipt. The eight scoped tests were
freshly rerun with ExoEOS `9dc71506264b220fbd496259060cb67a95c1d11c`. No H2 scientific declaration,
applicability assessment or consumer case input changed.

[The current receipt](../tests/data/validation/mceg/h2_tests_c2d3e8b.json) and
[JUnit report](../tests/data/validation/mceg/h2_tests_c2d3e8b.xml) preserve eight passing tests,
the actual environment/imports and selected source hashes checked against Git
objects. The [previous receipt](../tests/data/validation/mceg/h2_tests_748f9da.json) and older
records retain their original scope. This refresh validates the unchanged H2
connection; it supplies no empirical evidence for the new Sun--Yao water law.
The implementation revision is distinct from the commit publishing the contract.

## Validation and review

Use an independent MCEG environment for optional structural validation:

```bash
PYTHONPATH=/path/to/mceg/src python -m mceg \
  /path/to/exogibbs/mceg/contracts/h2_solubility.yaml
```

Structure does not establish reference availability, source inspection,
numerical correctness or scientific applicability. The offline model-evidence suite
checks the recorded local file hashes and the contract/guide references without
importing MCEG. The reference check targets this pilot's fixed text layout;
it does not parse or validate general YAML:

```bash
PYTHONPATH=src python -m pytest -q tests/model_evidence
```

These checks cover review scripts and archived evidence, including studies that
do not change `src/exogibbs/`. They run separately from `tests/unittests` in CI;
package API and runtime-independence checks remain in the unit suite. Tests that
import external MCEG remain optional under `tests/model_contracts/`. Historical
receipts retain the test paths and hashes used when they were recorded.

The receipt records the exact numerical test selection. Its optional ExoEOS
connection check needs the audited ExoEOS checkout on PYTHONPATH. No ExoEOS or
MCEG dependency is introduced by the metadata check itself.

A commit adding only contracts can change HEAD without changing the audited
files. Compare their hashes; do not require a contract to contain its own future
commit hash. Selected-file changes require manual review of affected claims,
source comparisons and scientific scope. The check is conservative and covers
only the recorded files; it does not infer scientific impact or complete
transitive dependencies. Rerun affected tests and create a new receipt, keeping
historical results attached to their original revisions. An unexecuted current
test is `not_run`, not a new pass or an observed failure.

## Updating the evidence

1. Compare the selected files with the previous audited revision and review
   affected claims. A change elsewhere in the adapter still changes its whole-file
   hash; numerical reruns and scientific review have separate scopes.
2. Run the receipt's numerical test selectors with explicit provider checkouts.
   Save a new JSON receipt and JUnit report, including the actual revisions,
   dependency versions, import locations and selected-file hashes. Verify the
   hashes against the recorded Git objects and retain previous artifacts.
3. Update the contract's implementation revision, `provider_test_run` sources
   and scope, this guide, and `RECEIPT` in the metadata test together. Updating
   only the test's receipt leaves consumers reading historical evidence.
4. Run the metadata tests, independent MCEG structural validation and the
   consumer replay below. Changed scientific declarations or case inputs require
   a new manual assessment before reusing the consumer's classifications.

```bash
PYTHONPATH=/path/to/mceg/src JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 \
python /path/to/mceg/examples/provider_h2/run.py \
  --exoeos /path/to/exoeos --exogibbs /path/to/exogibbs \
  --output /tmp/provider-h2-result.json
```

This workflow can reveal stale evidence and reproduce scoped numerical checks.
It does not establish physical accuracy, complete dependency coverage, or an
automatic interpretation of applicability. The model's physical-validation
claim remains `unknown`.

The JSON receipt is a pilot artifact, not a v0.1 schema extension. These files
are checkout metadata; wheel-level discovery and automated scientific
applicability decisions remain outside this pilot.

## Inventory coverage

The [machine-readable inventory](models.yaml) maps code and model choices to
contracts, including known uncontracted families. `mceg coverage .` checks these
links and reports new/changed or unreviewed source files without importing this
package. The current partial inventory intentionally returns exit code 1.
See the [inventory notes](model_inventory.md#machine-readable-inventory-and-coverage)
for baseline counts, mutation checks and the limits of implicit-model detection.

## Models and evidence HTML

Run `python -m mceg docs --config mceg/docs.yaml` to generate RST only, or
`./update_doc.sh --with-mceg` from the repository root to regenerate and build HTML.
See [the documentation build guide](../documents/mceg/build.rst) for installation,
input selection and output locations. Generated files are ignored by Git.

The C2H correction was adopted as an earlier `curated` default. Its scientific reason is the
superseded JANAF energy estimate and the thermal discrepancy that persists after
energy alignment. `curated_v1` preserves the original implementation exactly.
That historical stage keeps the reviewed `curated-c2h-v1` data identity and passed
[150 new cold solves](../tests/data/validation/curated_default_adoption/20261102/summary.json),
75 per network. `default_adoption_review` supports that historical numerical claim;
complete thermal support and whole-mixture physical accuracy remain unknown.
Original study scripts are archived before their imports were made explicit;
the pinned historical checkout resolves their recorded paths. Original receipts,
data hashes and numerical outputs are unchanged, and old HCN results remain
attached to the original model only.
