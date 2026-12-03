Curated gas v3 adoption evidence
================================

``selection.json`` records seven individual decisions; six are implemented.
``receipt.json`` pins the actual public-factory execution, 150 new endpoints,
six tighter references, ten path controls and two same-data PyFastChem 3.1.3
comparisons. The v2 baselines are reused only after identity checks.
``ions.npz`` and ``neutral.npz`` retain primitive arrays; ``summary.json``
records coupled responses and diagnostics. The report is
``documents/mceg/curated_gas_v3_adoption.rst``.

``source/`` preserves historical bytes needed by earlier execution receipts
when current default bindings or tests change. These snapshots resolve them via
``curated_adoption_history.historical_source``; they are not the executed v3
implementation. Original candidate, adoption and release receipts are unchanged.

The original adoption report is also retained under ``source/documents/``
before replacing its package-catalog command with repository inspection.
The release and contract continue to verify those original report bytes.
