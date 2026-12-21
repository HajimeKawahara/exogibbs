.. exojax documentation master file, created by
   sphinx-quickstart on Mon Jan 11 14:38:51 2021.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

ExoGibbs
==================================

Version |release|

See the :doc:`release notes <release_notes>` for the new gas data, a guide
to reproducing earlier calculations and profile timings. The
:doc:`model inspection guide <mceg/optional_inspection>` explains where
to find current evidence and :doc:`the v0.8.0 viewer <mceg/package_graph>`.

|:frog:| `DeepWiki for ExoGibbs <https://deepwiki.com/HajimeKawahara/exogibbs>`_


`ExoGibbs <https://github.com/HajimeKawahara/exogibbs>`_ provides an auto-differentiable thermochemical equilibrium solver
based on the Gibbs free energy minimization method, powered by `JAX <https://github.com/google/jax>`_.


Contents
==================================

.. toctree::
   :maxdepth: 1
   :caption: RELEASES:

   release_notes

.. toctree::
   :maxdepth: 1
   :caption: EQUILIBRIUM:

   equilibrium_solvers.rst
   condensate_profile.rst
   condensate_audit.rst
   multiphase.rst
   plagioclase_exsolution
   equilibrium_sensitivity

.. toctree::
   :maxdepth: 1
   :caption: THERMODYNAMICS AND PRESETS:

   presets/curated.rst
   presets/curated_c2h.rst
   presets/curated_tio.rst
   presets/curated_co2.rst
   presets/curated_h2o.rst
   presets/curated_oh.rst
   presets/curated_kh.rst
   presets/curated_ho2.rst
   presets/curated_cos.rst
   presets/ykb4.rst
   presets/fastchem.rst
   presets/fastchem4.rst
   standard_thermodynamics.rst

.. toctree::
   :maxdepth: 1
   :caption: APPLICATIONS AND MODEL EVIDENCE:

   solubility.rst
   magma_gas_interface.rst
   mceg/index

.. toctree::
   :maxdepth: 1
   :caption: EXAMPLES:

   visscher_2006_na2s_morley_2012_kcl
   visscher_2010_forsterite_enstatite_competition
   ito_2025_rainout_comparison
   fe_fes_rainout_demo
   comparison_example_lineage
   rocky_raccoon_trace_mg

.. toctree::
   :maxdepth: 1
   :caption: OPTIONAL EXAMPLES:

   examples/index

.. toctree::
   :maxdepth: 1
   :caption: VJP RETRIEVALS:

   ipynb/exojax_nuts_gas_no_grid
   ipynb/exojax_nuts_gas_grid
   ipynb/exojax_nuts_condensate_fixed_support
   ipynb/exojax_nuts_condensate_grid

.. toctree::
   :maxdepth: 1
   :caption: API:

   api.rst

.. toctree::
   :maxdepth: 1
   :caption: VALIDATION:

   v0_4_fastchem4_validation_demo
   fastchem4_production_comparison
   ni_co_ionization_audit
   atomic_ion_audit
   atomic_ion_adoption
   major_molecule_adoption
   gas_thermochemistry_impact

License & Attribution
---------------------

Copyright 2025-, Contributors

- `Hajime Kawahara <http://secondearths.sakura.ne.jp/en/index.html>`_ (@HajimeKawahara, maintainer)
- `Yui Kawashima <https://sites.google.com/view/yuikawashima/home>`_ (@ykawashima, the reference code author we inherit, the presets ykb4 originally comes from this code.)

ExoGibbs is free software made available under the GPLv3 License.
