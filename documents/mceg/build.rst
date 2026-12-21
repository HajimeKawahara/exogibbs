Build models and evidence
=========================

``./update_doc.sh`` builds the ordinary documentation without MCEG or its record
directories. Add ``--with-mceg`` to include generated record pages. The steps
below describe that optional build.

MCEG generates reStructuredText and CSS from the configuration in
``mceg/docs.yaml``. This repository owns the Sphinx build, theme and HTML output.
The generated pages need only Sphinx's standard Graphviz extension; they do not
import MCEG, MyST or scientific providers. The existing API documentation may
still import this package.

Install Graphviz (the ``dot`` executable), this package's documentation extras,
and a checkout of MCEG containing the ``docs`` command and schema 0.4 Decision
support (`PR #24 <https://github.com/HajimeKawahara/mceg/pull/24>`_). CI pins
commit ``d9ed9d7d2f5641707c2dcbcd51404744536f166f``. With sibling checkouts
and Python 3.10 or newer:

.. code-block:: bash

   python -m pip install -c tools/mceg/constraints.txt -e '.[docs]' -e '../mceg'
   ./update_doc.sh --with-mceg

The optional record checks and documentation build use
``tools/mceg/constraints.txt`` to preserve the Pydantic serializer used by the
archived Decision fingerprints. With Pydantic 2.7.3, boolean Context settings
such as ``production_adoption: true`` serialize as ``1.0`` in those fingerprints;
newer versions preserve ``true`` and therefore produce different hashes for the
same records. Keep this constraint when running ``tests/model_contracts``.

With ``--with-mceg``, the update script first generates RST, then builds the existing HTML docs.
To regenerate sources alone, without Sphinx or numerical execution:

.. code-block:: bash

   python -m mceg docs --config mceg/docs.yaml

Open ``documents/_build/html/mceg/index.html``. Generated sources and CSS live
in ``documents/mceg/_generated/`` and are ignored by Git. The generator's manifest
tracks its files, preserves neighboring authored files, and removes obsolete
owned pages. Edit the configuration or original records instead of generated RST.

Inputs and interpretation
-------------------------

Paths in ``mceg/docs.yaml`` resolve relative to that configuration file.
``contracts`` selects provider roots and explicit contract patterns; ``cases``
selects authored calculation connections. ``source_root`` and ``output`` identify
the Sphinx tree and its dedicated generated directory. The catalog includes all
``mceg/contracts/*.yaml`` and ``mceg/decisions/*.yaml`` records in this repository.
Archived reviews and unregistered models are separate; the catalog is not a
complete model inventory.

Each model has a short overview and separate Applicability, Assessments,
Evidence, Decisions, References and Implementation & records pages. Evidence,
Assessment and Decision records have individual pages. Technical metadata can
be expanded; unknown support and source-review gaps remain visible. No current
assessment is selected from a historical list.

Local source downloads contain build-checkout files. Recorded implementation
revisions and artifact hashes are displayed without rechecking those bytes.
External citations are links, not newly inspected papers. Generation never
imports scientific implementations, executes solvers or changes assessments.

The H2 case additionally reads ExoEOS's ``zhang_duan_h2.yaml`` from a sibling
``../exoeos`` checkout. Both selected contracts have SHA-256 pins; a changed pin
stops generation. The case retains unknown combined physical support and does
not inherit judgments from an older contract snapshot. To build only the local
catalog, use a configuration with ``cases: []`` and remove the case toctree entry.

Gallery execution is independent of MCEG generation. For a documentation build
without running numerical gallery examples:

.. code-block:: bash

   ./update_doc.sh -D plot_gallery=0

Refresh the package graph snapshot
----------------------------------

The :doc:`package_graph` embeds ``documents/_static/package-graph.html``,
a self-contained MCEG Viewer export. Sphinx copies this checked-in snapshot
with the other static assets, so ordinary documentation builds need neither
Node.js nor a running viewer. Rebuild the snapshot when the bundled catalog
or its contracts change; the offline evidence tests check their hashes.

The snapshot uses the ExoGibbs v0.8.0 wheel. Standalone HTML export requires
MCEG Viewer with **Save as HTML**, introduced in MCEG revision
``e997ace64439a3e111136a84bff520150cf9b371``.
To refresh it, use an environment containing the intended ExoGibbs release
and MCEG with its ``graph`` command, then export the complete package catalog::

   mkdir -p results
   python -m mceg graph --package exogibbs > results/package-graph.json

From the selected MCEG checkout, build and open its viewer::

   cd viewer
   npm ci
   npm run build
   npm run preview

Open ``package-graph.json`` in the viewer, select English, and choose
**Save as HTML**. Replace ``documents/_static/package-graph.html`` with the
downloaded file. Keep the Viewer license in
``documents/_static/package-graph-LICENSE.txt`` and retain the export's
embedded notices when updating the viewer.
The graph includes every record in the loaded export, regardless of the
current search or filters. It does not embed linked papers.

Run the offline snapshot checks and rebuild the manual::

   pytest tests/model_evidence/package_graph_test.py
   ./update_doc.sh -D plot_gallery=0 -W --keep-going
