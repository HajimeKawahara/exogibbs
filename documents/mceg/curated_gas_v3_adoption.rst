Curated gas v3: individual ATcT follow-up decisions
====================================================

``curated.chemsetup`` now selects ``curated_v3.chemsetup`` and dataset
``curated-gas-v3``. Gas curation release **0.2.0** records six adopted functions
and one retained candidate on the immutable ``curated-gas-v2`` base. The
software version and MCEG schema version are separate. Earlier factories,
candidate studies and the :doc:`0.1.0 release <gas_curation_release_0_1>` retain
their original identities and results.

Individual decisions
--------------------

The scope is the seven previously unadopted candidates listed below. Energy
corrections use the balanced molecular-minus-atom ATcT 1.228 anchors already
constructed in the pinned candidate studies. Five updates change reaction G
and H by a constant, preserving S, Cp, thermal functions and fit residuals.
No additional ZPE, isotope, spin or energy correction is applied.

.. list-table:: Adopted changes relative to gas v2
   :header-rows: 1

   * - Species / source review
     - Decision
     - Delta G = Delta H (J/mol)
     - Reason and remaining limitation
   * - :doc:`CS <cs_candidate>`
     - Energy only
     - -379
     - Prefer the updated balanced ATcT anchor; retain NASA thermals. The shift alone is not a significance test.
   * - :doc:`CS2 <cs2_candidate>`
     - Energy only
     - -739
     - Prefer ATcT 1.228; unresolved NASA/TIPS crossover and hot caloric differences do not justify replacing thermals.
   * - :doc:`SO3 <so3_candidate>`
     - Energy only
     - +53
     - Accept the small consistent refresh to an existing ATcT-based model; no urgent error or resolved accuracy improvement is claimed.
   * - :doc:`CH2O <ch2o_candidate>`
     - Energy only
     - +6437
     - Replace the historical JANAF energy anchor; an incomplete high-temperature state sum does not replace the retained fit.
   * - :doc:`H2O2 <h2o2_candidate>`
     - Energy only
     - +388
     - Prefer balanced ATcT energy with the reviewed Dorofeeva thermals; historical fit-anchor reconstruction remains limited.
   * - :doc:`N2O3 <n2o3_candidate>`
     - Provisional NASA/ATcT replacement
     - Temperature dependent
     - Prefer the newer identified evaluation over the 1964 JANAF fit. Original Gurvich thermal inputs and hot accuracy remain unresolved.
   * - :doc:`C2N2 <c2n2_candidate>`
     - Retain current function
     - 0
     - The optional +294 J/mol energy change is small against the quoted molecular marginal width; the NASA thermal discrepancy has no established accuracy ranking.

SO3 refreshes an already ATcT-anchored model, while C2N2 has an explicit
scientifically acceptable retention recommendation. Neither decision treats
uncertainty overlap as proof of equality or a molecular marginal width as a
reaction uncertainty. C2N2's optional candidate remains available for a future
decision.

N2O3 uses its frozen absolute NASA9 formation coefficients, including ATcT
energy exactly once. Its energy-only control is not selected. The energy-aligned
300 K dissociation check in its candidate study agrees with an ATcT network
input; that is a consistency check, not independent hot validation. The current
runtime domain remains **1500--4000 K**, standard pressure **1 bar**, ideal gas
without condensation, rainout, transport or photochemistry.

Combined production verification
--------------------------------

The actual public factory receives 150 fresh cold solves: 75 on each of the
537-species ion-inclusive and 421-species neutral networks. The grid is
1500, 2000, 2500, 3000 and 4000 K; 1e-6, 1e-4, 0.01, 1 and 100 bar;
and C/O=0.5888436553555908 (Asplund 2021), 1 and 1.5. All species, matrices and
element budgets are unchanged. The 150 gas-v2 baselines are reused after
checking their hashes and named-factory potentials; they are not fresh solves.

All endpoints pass the existing convergence gates. Maximum relative residuals
are 1.35e-6 over all trace-element inventories, 2.96e-12 over C/H/N/O/S, and
4.29e-14 for charge. The maximum mass-action residual is 1.60e-12 in natural
log units. Six tighter independently assembled candidate controls and ten
joint interpolation controls pass; the largest tighter mole-fraction log
difference is 1.17e-12. Independently assembled functions match over 2752
temperatures, including 251 off-grid points, with G/H errors below 1.17e-9
J/mol and S/Cp errors below 1.22e-12 J/(mol K).

Two selected ion-inclusive conditions are also solved independently by
**PyFastChem 3.1.3 with identical supplied thermochemistry**. The maximum
all-species difference is 7.48e-9 dex. This checks the solver and conventions;
it is not a comparison to native FastChem 3.1.3 thermodynamic data or evidence
that either thermodynamic model is physically exact.

.. list-table:: Solved VMR at solar abundance, 1500 K, 1 bar (ions included)
   :header-rows: 1

   * - Species
     - Gas v2
     - Gas v3 (all six adopted together)
   * - CS
     - 1.94814e-11
     - 2.00825e-11
   * - CS2
     - 4.22369e-13
     - 4.48153e-13
   * - SO3
     - 3.38780e-26
     - 3.37343e-26
   * - CH2O
     - 3.48590e-10
     - 2.08048e-10
   * - H2O2
     - 4.04579e-20
     - 3.92186e-20
   * - N2O3
     - 2.86728e-45
     - 6.18878e-45

These are re-equilibrated mole fractions, not isolated formation-K ratios.
Across the ion-inclusive grid, CS2 ratios span 1.00180--1.06105 and CH2O
0.596827--0.824036. SO3 spans 0.975907--1.02459 despite its own formation-K
decrease, because all six updates alter the shared atomic abundances.
N2O3 spans 2.15842--2.96648 but remains a trace species (maximum VMR 3.08e-26).
Numerical agreement and source preference do not establish complete physical
uncertainty or atmospheric accuracy; MCEG keeps that assessment ``unknown``.

Records and reproduction
------------------------

The `release manifest <https://github.com/HajimeKawahara/exogibbs/blob/cc6b8e654a0246b1b41e125e60d29e1cae8c74ae/mceg/releases/gas_curation/0.2.0.json>`_
inherits the pinned 0.1.0 inventory and records these seven decisions as an
explicit delta. It does not overwrite the 108-molecule historical review.
The `MCEG contract <https://github.com/HajimeKawahara/exogibbs/blob/cc6b8e654a0246b1b41e125e60d29e1cae8c74ae/mceg/contracts/curated_gas_v3_adoption.yaml>`_
binds scoped scientific selection and combined execution to this dataset.
The :download:`receipt <../../tests/data/validation/curated_gas_v3_adoption/20261203/receipt.json>`
pins executed inputs and outputs; the
:download:`summary <../../tests/data/validation/curated_gas_v3_adoption/20261203/summary.json>`
records all six responses and each element's allocation changes. Older default
bindings resolve through archived source bytes. CS2's historical source-review
script now explicitly selects its original ``curated_oh`` stage.

Run offline tests without FastChem or MCEG::

   PYTHONPATH=src JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 pytest -q \
       tests/unittests/presets/curated_v3_test.py \
       tests/model_evidence/curated_gas_v3_adoption_test.py

Rebuild data or rerun the production check (the latter requires PyFastChem)::

   python mceg/reviews/build_gas_v3_adoption.py
   PYTHONPATH=src JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 \
       python mceg/reviews/curated_gas_v3_adoption.py \
       --output-dir results/curated_gas_v3_new_run

Inspect the repository records with optional MCEG::

   mceg explain mceg/contracts/curated_gas_v3_adoption.yaml
   mceg explain mceg/decisions/gas_v3.yaml
