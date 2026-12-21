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

Install Graphviz (the ``dot`` executable) and use Python 3.11 with the
same MCEG revision and Pydantic version as the documentation job in CI.

.. code-block:: bash

   python -m pip install -e '.[docs]' 'pydantic==2.14.1' \
       'mceg @ git+https://github.com/HajimeKawahara/mceg.git@fdaba97a38b9acc2834b5ee67b8cb4a6ef622802'
   ./update_doc.sh --with-mceg

The ``digest_profile`` in ``mceg/docs.yaml`` preserves the serializer used
for historical Decision fingerprints.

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

Archived package graph
-----------------------

The :doc:`package_graph` embeds the self-contained MCEG Viewer export from
v0.8.0. Sphinx copies the HTML and its license with the static assets. The
snapshot remains tied to the last release that shipped a package catalog.
The current catalog is generated from the repository records as described
above.
