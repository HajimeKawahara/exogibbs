# Repository Guidelines

## Project Structure & Module Organization
- Source lives under `src/exogibbs/` in focused modules: `io/`, `thermo/`, `equilibrium/`, `optimize/`, `api/`, `presets/`, `utils/`.
- Shared datasets: `src/exogibbs/data/` (must also be listed in `MANIFEST.in`).
- Tests mirror the package tree in `tests/unittests/` (e.g., `tests/unittests/equilibrium/gibbs_test.py`).
- Scientific review-script checks live in `tests/model_evidence/`, outside the package unit suite. Optional record checks live in `tests/model_records/`; tests importing external MCEG live in `tests/model_contracts/`.
- Shared offline validation fixtures: `tests/data/validation/`.
- Workflow demos: `examples/`; long‑form docs (Sphinx‑ready): `documents/`.
- Ignore transient build outputs; write generated runs to the ignored `results/` directory.

## Build, Test, and Development Commands
- Install (editable, with local extras): `python -m pip install -e .`
- Run tests: `pytest tests/unittests` or a subpackage (e.g., `pytest tests/unittests/thermo`).
- Run offline model-evidence checks separately: `pytest tests/model_evidence` (no MCEG installation or record directories required).
- Optional record checks: `pytest tests/model_records tests/model_contracts`; historical source pins: `bash tools/mceg/check_historical_records.sh` (requires the pinned Git revision).
- Build distributions: `python -m pip install build && python -m build` (creates sdist + wheel in `dist/`).
- Update documentation artifacts after doc changes: `./update_doc.sh`; add `--with-mceg` only for generated model-record pages.

## Coding Style & Naming Conventions
- Python 3.9+; 4‑space indentation; add type annotations on public APIs.
- Imports ordered: stdlib → third‑party → local.
- Naming: `snake_case` for modules/functions/variables; `CapWords` for classes; `UPPER_SNAKE_CASE` for constants.
- Prefer small, composable helpers; remove unused code. Keep comments purposeful and explain non‑obvious choices.

## Testing Guidelines
- Framework: PyTest; tests are deterministic and offline.
- Name tests `*_test.py` and colocate under `tests/unittests/` mirroring the module path.
- Each feature or bug fix requires a targeted regression test.
- Run the full suite before sending PRs: `pytest tests/unittests`.

## Commit & Pull Request Guidelines
- Commit subjects are imperative and scoped (e.g., `thermo: fix electron parsing`); reference issues with `#123`.
- PRs include motivation, a summary of key changes, linked issues, and the latest `pytest` output.
- Update docs, examples, and packaged data when behavior changes; note any skipped tests/fixtures and follow‑ups.

## Security & Configuration Tips
- Work offline; CI has no network egress.
- Avoid privileged commands and system‑wide installs. Vendor external resources and pin dependencies for determinism.
- Never commit secrets.

## Agent‑Specific Instructions
- This file applies repo‑wide. For any files you touch, follow structure, style, and testing rules above.
- Prefer minimal, focused changes; do not modify unrelated code.
