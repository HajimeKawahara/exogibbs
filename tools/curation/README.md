# Scientific curation tools

These provider-owned scripts generate numerical data, compare independent
references, and replay scientific results. Their Python implementations and
required JSON/Fortran inputs live here because these operations must work
without MCEG or the repository's `mceg/` record directory.

For example, from the repository root:

```bash
PYTHONPATH=src python tools/curation/build_gas_v2_adoption.py
PYTHONPATH=src python tools/curation/build_gas_v3_adoption.py
PYTHONPATH=src python -m pytest tests/unittests tests/model_evidence
./update_doc.sh
```

`gas_v2_selection.json` contains the operational selections needed to reproduce
the frozen gas-v2 dataset. The optional MCEG Decisions describe their scientific
basis; numerical generation does not load those records. The JSON also retains
the frozen explanatory fields needed to reproduce the numerical dataset bytes;
author new review decisions in MCEG, rather than editing those historical fields.
Independent source
evaluators remain separate from the runtime implementation.

## Historical evidence

Published receipts and numerical artifacts keep their original paths, hashes,
commands and judgments. A recorded `mceg/reviews/` command describes its original
execution; the corresponding current command uses `tools/curation/`.
Historical Python snapshots are under `tests/data/validation/*/source/tools/`.
The complete original layout, including old test selectors, is retrievable at
Git revision `cc6b8e654a0246b1b41e125e60d29e1cae8c74ae`.

Scientific tests compare current numerical behavior. Source-identity and record
link checks run separately with `bash tools/mceg/check_historical_records.sh`.
That command checks retained artifacts and records using the exact original
tests and sources in a temporary checkout. It does not certify current Python
code or turn a historical result into a new scientific assessment.

Optional current record checks live in `tests/model_records/` and
`tests/model_contracts/`. Native MCEG loads, checks and renders records without
importing ExoGibbs. `tools/mceg/h2_literature_update/` is an optional authored
review example using MCEG's native APIs; it is not needed for scientific work.
Use `./update_doc.sh --with-mceg` to include generated record pages.
