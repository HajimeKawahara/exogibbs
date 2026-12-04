Scientific tooling and record verification
==========================================

Current record-check migration
------------------------------

The follow-up to PR #432 separates saved-record checks from 83 functions in
80 scientific test files. The 29 record-only functions are removed from the
scientific suite; the other 54 retain their numerical comparisons, convergence
criteria, tolerances, and input-tampering checks.

``mceg/verification/current-records.yaml`` declares 200 native file checks:
31 archived downloads, three original-receipt links, 87 source/receipt ledgers,
and 79 saved numerical artifacts. Artifact digests are copied from the original
ledgers. Newly pinned ledger bytes identify the immutable ExoGibbs revision
``6f3c2b2475c2d977fca062ecee6c49d93618905b``. The source ledgers explicitly
exclude 54 unarchived or unnamed entries; those entries are not reported as
verified. Historical Python pins remain with the historical-record job.

``tests/model_contracts/current_records_test.py`` selects these Evidence
records and requires every requested native integrity check to pass. The
checks need neither a numerical provider import nor a new MCEG receipt format.
``tests/model_records/receipts_test.py`` separately parameterizes the original
ExoGibbs expectations for result, command, backend, dtype, diagnostic scope,
binary-digest presence, and selected-input membership. A saved successful result
or a recorded binary digest does not imply fresh numerical verification.

Mandatory producer input guards and execution-receipt generation remain
available without MCEG. In particular, the SO2 extractor-tampering tests, S2O
input-drift test, and OHNO relative-input CLI test retain their original checks.

Historical record-check migration
---------------------------------

``mceg/verification/historical-records.yaml`` replaces 44 legacy selectors:
13 frozen candidate receipts, four continuous candidate receipts, 15 source
reviews, three construction receipts, and nine paired candidate/impact receipt
tests. The native Evidence closure checks 621 distinct original file pins and
55 immutable receipt/revalidation ledgers. Three explicit source-plus-digest
locations cover the earlier history-resolver snapshot and the original HNCO/NCO
test snapshots. No source search occurs during native verification.

``tests/model_contracts/historical_records_test.py`` reconstructs the exact
pin set from the original receipts, preserving repository-relative versus
receipt-relative output paths and both HNCO/NCO test revisions. It also checks
that all 44 covered selectors have been retired. The three construction
result/backend expectations remain in the parameterized receipt suite; the
nine paired-receipt expectations retain both result/dtype and exclusion of the
later test source in ``tests/model_records/historical_receipts_test.py``.

The optional H2 literature tool now delegates its known baseline/PDF digest
checks to ``mceg.integrity.check_file``. Its fresh report identifies its current
generator. Two separate native historical pins retain the original report and
generator, while the replay still compares every other report field and
preserves the original scientific judgments and history.

The historical job explicitly reconstructs Git revision ``cc6b8e65``, overlays
the retained data, and runs 51 existing HNO checks, 676 migrated execution
checks, and two literature-generator checks. The remaining 204 legacy selectors
(217 parametrized cases) continue to run their original assertions. Full
retirement of that job requires a separate review of their mixed scientific
and record checks. All verification is offline; original records and archived
source snapshots are unchanged.

Earlier design and implementation
---------------------------------

This records the audit following ExoGibbs PR #431 and the resulting
implementation. Inventory numbers and limitations in the audit sections refer
to the revisions below; the implemented scope is listed at the end.
The inspected revisions are ExoGibbs
``1c2ce015`` and MCEG ``d9ed9d7d2f5641707c2dcbcd51404744536f166f``.
The proposed interfaces were unavailable at that audit revision. The optional
CI reader now uses the immutable MCEG commit pinned in ``.github/workflows/main.yml``.

The ownership decision is:

* ExoGibbs owns numerical generation, scientific input validation, reference
  calculations, tolerances, and comparisons with its implementation.
* MCEG owns generic record loading, reference validation, record fingerprints,
  provenance traversal, and explicitly requested file-integrity checks.
* ExoGibbs supplies the records and selects what to inspect. An optional test
  may call MCEG and assert a project-specific expectation; it should not
  implement another record parser, digest algorithm, or history resolver.

This follows MCEG's `separability requirements
<https://github.com/HajimeKawahara/mceg/blob/d9ed9d7d2f5641707c2dcbcd51404744536f166f/docs/en/design_questions.md#separability-of-providers-and-records>`_
and `directory policy
<https://github.com/HajimeKawahara/mceg/blob/d9ed9d7d2f5641707c2dcbcd51404744536f166f/docs/en/initialization.md#record-directory-layout>`_.
Putting code outside ``mceg/`` establishes neither its necessity nor its
independence from the records.

Audit scope and duplication
---------------------------

The inventory parsed all Python files in the following directories with the
standard-library AST parser. Line counts include comments and blank lines.

.. list-table:: Audited Python inventory
   :header-rows: 1
   :widths: 55 15 30

   * - Directory
     - Files
     - Lines
   * - ``tools/curation``
     - 220
     - 35,511
   * - ``tools/mceg``
     - 1
     - 120
   * - ``tests/model_evidence``
     - 221
     - 23,367
   * - ``tests/model_records``
     - 2
     - 59
   * - ``tests/model_contracts``
     - 4
     - 308

The scan compared the bodies of 2,396 top-level functions, excluding leading
docstrings and AST location attributes. It retained names and literal values
inside each body, but did not compare signatures, decorators, or the values
of module globals. There are 204 repeated-body groups across these directories;
98 groups occur within ``tools/curation`` and 109 within
``tests/model_evidence``. These last two counts overlap with cross-directory
groups and must not be added to obtain the total. Of those groups, 80 and 91,
respectively, contain functions at least five source lines long.

These are consolidation candidates, not a count of safely removable functions.
For example, identical ``return study.review()`` fixtures refer to different
modules. Numerical tolerances and independent reference calculations need
semantic review even when their syntax matches.

.. list-table:: Reviewed duplication examples
   :header-rows: 1
   :widths: 40 15 45

   * - Example
     - Copies
     - Proposed treatment
   * - ``footprint()`` in ``cis_hno2_source_review.py`` and its family
     - 16
     - Share the numerical inventory calculation within ExoGibbs; keep each
       composition, baseline, and scientific scope explicit.
   * - ``review()`` in C2H4, C2N2, C2O, C3O2, and HCO source reviews
     - 5
     - The same 77-line body can use a shared reference evaluator with explicit
       input directory and baseline arguments.
   * - ``test_dense_single_potential_and_independent_source_calorics``
     - 13
     - Parameterize the existing 44-line test over the same molecule cases;
       preserve every assertion, temperature, and tolerance.
   * - ``test_fixed_network_endpoints_controls_and_independent_solver``
     - 9
     - Parameterize the repeated scientific test; retain molecule-specific
       controls and any additional tests alongside it.
   * - ``digest()`` / ``file_hash()`` with the same read-bytes body
     - 19
     - Use one provider helper where scientific inputs require hashing.
       Optional record checks instead call MCEG's integrity implementation.

The 13 caloric-test cases are C2, C2O, C4N2, cis-H2N2, CNC, CNN, HCO, HNCO,
NCN, NCO, NH2, P4S3, and VN. They already use ``pending_candidate.py`` and
``pending_molecule_inputs.py``. Consolidation should extend these existing
families before introducing another framework or registry.

Independent NASA/JANAF/state-sum references must remain independent of the
runtime implementation they test. Sharing one reference implementation among
related species is compatible with that requirement; calling the production
formula to compute its own expected result is not. The HNO replay's explicit
roundoff tolerance is an example of a case-specific condition that a common
test must preserve.

The 21 archived Python files moved by #431 remain byte-identical to their
pre-move versions. They are historical evidence and are excluded from code
deduplication. In particular, an archived copy of a deleted history resolver
does not authorize restoring that resolver as a live dependency.

Where record checks remain mixed with science
---------------------------------------------

A string-based inventory found receipt/hash-map references in 70 functions
across 66 scientific-tool files and 79 functions across 77 evidence-test files.
This is a search inventory, not a classification of every function as generic:
many create receipts for real calculations or verify numerical inputs.

The following cases establish the boundary:

.. list-table:: Responsibility and migration
   :header-rows: 1
   :widths: 42 58

   * - Existing code
     - Decision
   * - ``gas_source_comparison.verify_data_inputs`` and
       ``nh3_source_review.verify_inputs``
     - Keep scientific-input checks available without MCEG. The current
       ``.py`` exclusion is a legacy projection; future generators should
       declare their numerical inputs explicitly instead of inferring roles
       from filename suffixes.
   * - ``gas_source_comparison.check_equal`` and the NPZ checks in
       ``pending_equilibrium_impact.replay``
     - Keep in ExoGibbs. Numerical equality, element/charge conservation,
       mass action, convergence and Gibbs ordering are scientific criteria.
   * - Receipt ``result``, backend, command and digest assertions in
       ``s8_candidate_test.py``, ``c2n2_candidate_test.py`` and related tests
     - Move record-only assertions to the optional record suite. Remove
       repetitions only after a native file pin protects the same receipt
       bytes and the original field expectation has been accounted for.
   * - ``hno_source_review_test.test_pinned_inputs_resolve_history_and_outputs_are_direct``
     - This is a receipt-to-revalidation hash link, not a numerical test.
       Express the link as evidence data and use MCEG's file checker.
   * - ``tests/model_records/source_decisions_test.py``
     - Use ``load_contract`` instead of raw JSON parsing and hand-written
       schema checks. Keep the ExoGibbs-specific dataset-to-Decision mapping,
       the 17 datasets, 131 choices, and preservation expectations.
   * - ``tests/model_contracts/source_decisions_test.py``
     - Keep native Decision checks. The extra loop recomputing
       ``decision_basis_digest`` repeats ``decision_basis_checks``. Retain
       one integration mutation test rather than copying MCEG's unit tests.
   * - ``tools/mceg/h2_literature_update/update.py``
     - Keep as an optional authored review: its literature findings and
       history-preserving update are provider-specific. It already uses
       native loading, assessment, provenance, and serialization functions.

Receipt production remains with the process that performs the calculation.
It can record commands, versions, inputs and outputs using the standard
library, without importing MCEG. Optional record authoring can subsequently
reference that output. A saved ``result: passed`` is not a fresh verification.

``candidate_data`` currently strips historical Python pins before comparing
scientific values, while preserving numerical values and data pins. Treat it
as compatibility code for frozen datasets, with its existing mutation tests.
Do not generalize it into a record normalizer or rewrite published JSON merely
to simplify these comparisons.

Reuse already available in MCEG
-------------------------------

.. list-table:: Existing capabilities at the inspected revision
   :header-rows: 1
   :widths: 35 65

   * - Operation
     - Existing implementation and limit
   * - Load and validate records
     - ``mceg.load_contract`` validates schema and references;
       ``mceg.validator.read_document`` rejects duplicate mapping keys.
   * - Validate Decision basis
     - ``mceg.decisions.decision_basis_checks`` checks record fingerprints.
       It does not read the referenced artifact bytes.
   * - Check a supplied file pin
     - ``mceg.integrity.check_file`` performs bounded, offline path and SHA-256
       checks and returns PASS, FAIL, or UNKNOWN. Reuse this implementation.
   * - Check one Assessment's files
     - ``file_integrity`` checks its Subject and an explicitly supplied
       Evidence set. ``mceg check --assessment ID --root DIR`` also computes
       the selected Evidence closure. ``--root`` currently requires an
       Assessment; it cannot be combined with a Decision-only selection.
   * - Layout, equations and provenance
     - Use native layout, equation/binding, symbolic and provenance checks.
       ``planetlib_test.py`` and ``layout_test.py`` already follow this pattern.

Default ``mceg check .`` discovery finds 190 contracts here, excluding the
17 Decision files and ``mceg/planetlib/contract.yaml``. Record selection must
therefore be explicit. A zero exit code also permits UNKNOWN results; it is
not evidence that every requested integrity check passed.

Optional CI must check collection counts and the named, required structure,
layout, basis, and file-integrity results. Scientific support may remain
UNKNOWN, and historical Conditions can deliberately describe an out-of-range
case. Those results need their authored expectations, not a blanket assertion
that every reported check is PASS. Missing mandatory pins are not successful
verification.

Historical storage needs an explicit design
-------------------------------------------

The native reader loaded the 208 contracts in ``mceg/contracts``,
``mceg/decisions`` and ``mceg/planetlib/contract.yaml`` without ExoGibbs
installed, and all 131 Decision basis checks passed with Pydantic 2.7.3.
Checking their 2,760 unique
``(source, sha256)`` file pins against the current checkout produced 2,349 PASS
and 411 FAIL results: 243 missing paths and 168 byte mismatches. Of the failed
pins, 396 concern Python files. The others include relocated inputs, changed
documentation/configuration, and the undistributed NASA9 ``thermo.json``.
This experiment tests the current checkout as the storage root; it does not
establish corruption of the historical records.

The current shell replay reconstructs an older layout at ``cc6b8e65`` and runs
249 historical selectors, representing 262 parametrized cases. Of those
selectors, 181 still have a same-named test in the current tree. Some original
tests combine scientific assertions with metadata checks. Replacing the
historical job consequently requires an assertion-level coverage map, not
just replacing a test count or assuming every selector is a hash check.

MCEG should support explicit artifact locations while preserving logical
source identities. The smallest proposed extension is an optional location
map used by its existing integrity checker:

* Key a location by both recorded ``source`` and expected ``sha256``. Two
  historical versions can share a source path.
* Resolve to one declared ``stored_path`` beneath the supplied storage root.
  Report the recorded source, chosen storage path, expected digest, actual
  digest and result separately.
* Preserve existing checks for path escape, missing files and hash mismatch.
  URI references without local bytes retain UNKNOWN status.
* Leave the original Contract, Decision and receipt bytes unchanged. Location
  information belongs in a separate versioned document, outside the hashed
  record closure.
* Let the caller explicitly materialize a Git revision when needed. MCEG
  verifies the supplied files; it does not choose a historical revision or
  search for whichever file happens to match.

For example, the proposed location data would bind the recorded
``tests/data/validation/curated_cos_adoption/20261105/source/mceg/reviews/cos_candidate.py``
and its ``eb22e975...`` hash to
``tests/data/validation/curated_cos_adoption/20261105/source/tools/curation/cos_candidate.py``.
That snapshot does not match the distinct ``b61c9447...`` pin for
``mceg/reviews/cos_candidate.py``. A matching basename is insufficient.
The map cannot be keyed by path alone, and it must reject conflicting entries
for the same path/hash pair. Its own revision must be included in the check
report. This is a location declaration, not a new scientific assessment.

Expose file verification as a documented MCEG API and extend scoped CLI
verification to explicit Evidence or Decision selections. Reuse the current
path/hash implementation and closure traversal. Assessment creation must not
be required solely to verify saved bytes.

The proposed interfaces are:

.. code-block:: text

   mceg check CONTRACT --evidence ID --root ARCHIVE --artifact-locations MAP --json
   mceg check CONTRACT --decision ID --root ARCHIVE --artifact-locations MAP --json

``--evidence`` would select the transitive Evidence closure and its artifacts.
An Assessment selection retains its existing Subject-plus-Evidence behavior.
A Decision selection would check its record basis first, then the Subject
files and Evidence artifacts in that same recorded closure. The selections
remain mutually exclusive. A record-fingerprint PASS and a file-integrity
FAIL must remain separate results.

The proposed location document has ``format: mceg-artifact-locations-v1`` and
a ``locations`` list of entries with exactly ``source``, ``sha256`` and
``stored_path`` fields. Missing mappings use the original path relative to
the supplied root; there is no implicit prefix replacement or search. Duplicate
keys and conflicting path/hash entries are rejected. A caller explicitly
providing local bytes for a URI can request byte verification through a
mapping; an unmapped URI stays UNKNOWN. The report includes the map's file
hash, so a location decision is reproducible without modifying the old record.

The existing ``mceg.integrity.check_file`` becomes a documented API with an
optional keyword-only ``stored_path`` argument. Its result retains ``source``
as the logical identifier and adds the actual storage location.
``file_integrity`` and the CLI resolve the location map and delegate to this
single checker. Optional legacy adapters can use the same primitive directly;
they do not need a second parser or hashing backend. These are proposed
upstream changes, not commands supported by the currently pinned reader.

Legacy receipt formats stay outside the MCEG core. There are 250 receipt-named
JSON files with hash dictionaries, using 11 combinations of field names.
Inputs commonly use repository-relative paths while outputs use paths relative
to the receipt directory. A migration adapter must preserve those explicit
bases and copy recorded hashes, not infer them or recompute expected hashes
from the current checkout. It should translate these existing fields into
native file-pin calls or reviewed evidence records. MCEG need not learn
ExoGibbs-specific keys, solver success criteria, or a general receipt language.

The undistributed NASA9 source remains unavailable in ordinary CI. Keep that
limitation visible and select complete, available evidence scopes for mandatory
checks. Do not turn a missing-file result into PASS or use a location map to
silently substitute another source.

Fingerprint compatibility belongs in MCEG
-----------------------------------------

The audit reproduced the earlier CI issue with the same MCEG source: Pydantic
2.7.3 serializes ``Context.settings.production_adoption`` as ``1.0`` in the
Decision snapshot, while 2.14.1 emits ``true``. Four stored basis fingerprints
in the CO2 and TiO Decisions then mismatch. This is a record-serialization
compatibility issue, not a scientific change.
The loaded Python value is ``True`` in both versions; the difference occurs
in JSON-mode serialization.

MCEG should define and test a versioned canonical fingerprint format rather
than delegating the wire representation to unrestricted ``model_dump``
behavior. The design must specify field projection/defaults for each schema,
ordering, strings, numbers, booleans and non-finite-value rejection. Historical
unversioned pins need an explicitly specified legacy interpretation; a newer
format must be identified outside the hashed historical closure. Compatibility
must not mean accepting arbitrary alternate hashes.

For new records, specify a named digest format on each basis pin in a future
schema revision. For existing unversioned records, permit an explicit legacy
profile supplied to the checker and recorded in its report. The profile that
reproduces this archive's Pydantic 2.7.3 representation must define the old
``Context.settings`` union behavior without coercing all booleans globally.
Do not infer the profile by trying several serializers until one matches.
Unknown historical serializer semantics remain an explicit compatibility gap.

Cross-version golden tests must preserve the existing recorded hashes and
reject a changed premise. Include boolean/int/float distinctions, defaults,
Unicode and dependency-closure ordering. The ExoGibbs Pydantic constraint can be removed only after the pinned MCEG
reader passes those tests. ExoGibbs
should not add a custom canonicalizer or refresh the stored hashes.

Implementation order and acceptance
------------------------------------

1. **Use existing record APIs.** Consolidate the two source-choice suites into
   one optional suite using native loading, basis and file checks. Retain
   dataset mapping and history-preservation assertions. Split record-only
   receipt assertions from numerical assertions; explicitly account for each
   removed assertion and its replacement evidence pin.
2. **Consolidate one scientific family.** Parameterize the 13 repeated caloric
   tests first. Then consolidate the five identical source-review bodies.
   Preserve every molecule, independent reference, tolerance and perturbation
   rejection test. Compare regenerated outputs before expanding to other
   families. These changes do not depend on new MCEG features.
3. **Implement the two MCEG changes upstream.** Specify stable fingerprints and
   explicit artifact locations/scoped file verification, with synthetic
   fixtures and cross-version tests. Promote the existing integrity primitive
   rather than creating another hashing backend. No solver execution or
   ExoGibbs receipt schema belongs in these changes.
4. **Retire historical replay incrementally.** Demonstrate equivalent native
   coverage for a small archive before removing its old selectors. Preserve
   source snapshots and immutable receipts. Retire the shell reconstruction
   only after every required historical assertion has a documented owner and
   replacement; its current 262 passing cases are the migration baseline.

Acceptance requires provider-only execution, data regeneration, scientific
tests and ordinary documentation with record directories removed; native
record inspection without the provider installed; rejection of deliberately
changed scientific values and file bytes; unchanged historical fingerprints;
and exact accounting of checked, missing and unverified inputs. Parameterized
test consolidation must preserve coverage rather than merely reduce counts.

The audit artifacts under the ignored
``results/mceg_record_design_audit/`` directory contain the function inventory,
duplicate groups and native-check experiments. AST equality is a structural
screening method; the numerical validity of every reference formula was not
reassessed in this design task. The runtime package and frozen scientific
artifacts are unchanged by the implementation below.


Implemented scope
-----------------

The optional reader is pinned to MCEG
``13c8e6159cd9bc3a78eb4b454fad54ee2cc3f539``
(`upstream PR #37 <https://github.com/HajimeKawahara/mceg/pull/37>`_).
It now provides ``--evidence`` / ``--decision`` file scopes,
``--artifact-locations``, and explicit ``--digest-profile`` selection. ExoGibbs
uses ``pydantic-2.7.3`` for its unversioned Decision fingerprints, including
generated documentation. The Pydantic constraint is removed; upstream golden
tests cover both Pydantic 2.7.3 and 2.14.1. Unknown compatibility formats are
rejected, and recorded hashes are never refreshed during verification.

The five source-review modules delegate their common NASA/JANAF/state-sum
calculation to ``tools/curation/neutral_source_review.py`` with explicit data,
reference-baseline and grid paths. Their named curated-TiO2 runtime comparison
is retained. The 13 caloric cases now share one parametrized test in
``tests/model_evidence/pending_candidate_test.py``. All original temperature
points, independent expectations, tolerances and perturbation checks remain.
Other duplication families are follow-up work, not part of this change.

The two source-choice suites are consolidated in
``tests/model_contracts/source_decisions_test.py``. Native loading, basis and
artifact checks replace raw contract parsing and custom hashing. Project
mapping assertions still cover 17 datasets and 131 choices; transcribed
Claims, Subjects and unknown scientific support retain their original meaning.

``mceg/verification/archived-records.yaml`` selects the first migration cohort.
``artifact-locations.json`` beside it records 21 relocated snapshots and two
HNO compatibility locations. These are data, not a search procedure. The
current-checkout tests require exactly 21, 2 and 2 checked artifacts for
``relocated_sources``, ``candidate_receipts`` and ``hno_revalidation``.

.. list-table:: Assertion ownership and replacement
   :header-rows: 1
   :widths: 38 62

   * - Removed assertion
     - Retained coverage
   * - S8 receipt result, dtype and command tail
     - ``tests/model_records/receipts_test.py`` retains the exact field values;
       ``candidate_receipts`` pins the unchanged receipt bytes.
   * - C2N2 receipt result and CPU backend
     - The same provider receipt test retains both expectations; the native
       selection pins the original receipt.
   * - Current HNO receipt-to-revalidation SHA link
     - ``test_hno_native_selection_covers_every_historical_assertion`` compares
       the native receipt pin with ``original_receipt_sha256``; the
       ``hno_revalidation`` selection verifies both original files.
   * - Historical HNO selected-input hash loop
     - ``hno_execution`` transcribes every ``selected_input_sha256`` pair.
       The original test pin resolves to the existing pre-amendment snapshot;
       the old adoption helper resolves to its explicitly retained bytes.
   * - Historical HNO output hash loop
     - Every ``output_sha256`` pair is included in the same native selection.
   * - Historical HNO current-test and original-receipt hashes
     - The revalidated test digest is a separate pin with the same logical
       source, checked against the explicitly reconstructed revision.
       The linked ``hno_revalidation`` Evidence pins the original receipt.

The HNO coverage test compares the complete native set with all receipt input
and output pins plus ``current_test_sha256``: 49 pins. Its provenance dependency
adds the receipt and revalidation file, giving 51 file checks. The historical
shell job requires all 51 and each named structure/source/integrity check to
pass. It removes exactly one historical selector: 248 selectors / 261 test
cases remain, alongside the new native HNO check. No source snapshot is deleted.

The historical root still reconstructs ``cc6b8e65`` for the other checks and
HNO's execution identities. MCEG receives that explicit root through its
record-checking API; it does not reconstruct Git history. The current checkout
has its own mandatory layout test. This avoids treating an intentionally old
source layout as the current provider layout. Replacing the remaining historical
checks requires the same assertion-level accounting.
