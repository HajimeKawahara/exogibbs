"""Check balanced energies, retained thermals and the independent N2O3 candidate."""

import json
from pathlib import Path
import runpy

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exogibbs.presets import curated, curated_v2, curated_v3


ROOT = Path(__file__).resolve().parents[3]
R = 8.31446261815324
SHIFTS = {"C1S1": -379., "C1S2": -739., "O3S1": 53., "C1H2O1": 6437., "H2O2": 388.}


@pytest.fixture(scope="module", autouse=True)
def float64():
    previous = jax.config.x64_enabled
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", previous)


@pytest.mark.parametrize("ions", [True, False])
def test_only_selected_functions_change_and_c2n2_is_retained(ions):
    actual, base = curated_v3.chemsetup(ions=ions), curated_v2.chemsetup(ions=ions)
    assert curated.chemsetup is curated_v3.chemsetup
    assert actual.metadata["dataset"] == "curated-gas-v3"
    assert actual.metadata["curation_version"] == "0.2.0"
    assert actual.species == base.species and actual.elements == base.elements
    np.testing.assert_array_equal(actual.formula_matrix, base.formula_matrix)
    np.testing.assert_array_equal(actual.element_vector_reference, base.element_vector_reference)
    temperatures = jnp.array([1500., 1735.137, 2000., 2517.813, 3000., 3973., 4000.])
    difference = np.asarray(actual.hvector_func(temperatures)-base.hvector_func(temperatures))
    for species, shift in SHIFTS.items():
        np.testing.assert_allclose(difference[:, actual.species.index(species)], shift/(R*temperatures),
                                   rtol=0, atol=1e-13)
    retained = [i for i, s in enumerate(actual.species) if s not in {*SHIFTS, "N2O3"}]
    np.testing.assert_array_equal(difference[:, retained], 0)
    assert actual.metadata["species_provenance"]["C2N2"] == base.metadata["species_provenance"]["C2N2"]


def test_energy_shifts_preserve_entropy_and_heat_capacity():
    actual, base = curated_v3.chemsetup(), curated_v2.chemsetup()
    indices = jnp.array([actual.species.index(s) for s in SHIFTS])

    def delta_g(t):
        return R*t*(actual.hvector_func(t)-base.hvector_func(t))[indices]

    for t in (1500., 1987.25, 3000., 4000.):
        g = delta_g(t)
        dg, d2g = jax.jacfwd(delta_g)(t), jax.jacfwd(jax.jacfwd(delta_g))(t)
        np.testing.assert_allclose(g, list(SHIFTS.values()), rtol=0, atol=2e-8)
        np.testing.assert_allclose(g-t*dg, list(SHIFTS.values()), rtol=0, atol=2e-8)
        np.testing.assert_allclose(-dg, 0, rtol=0, atol=2e-11)
        np.testing.assert_allclose(-t*d2g, 0, rtol=0, atol=2e-10)


def test_n2o3_matches_frozen_absolute_candidate_without_second_energy_shift():
    source = ROOT / "tests/data/validation/n2o3_candidate/20261105/candidate.json"
    a = json.loads(source.read_text())["nasa_formation_coefficients"]
    t = np.array([1500., 1723.137, 2000., 2517.813, 3000., 3973., 4000.])
    # Independent integrated NASA9 H/(RT) and S/R; candidate already contains D0.
    enthalpy = (-a[0]/t**2 + a[1]*np.log(t)/t + a[2] + a[3]*t/2
                + a[4]*t**2/3 + a[5]*t**3/4 + a[6]*t**4/5 + a[7]/t)
    entropy = (-a[0]/(2*t**2)-a[1]/t+a[2]*np.log(t)+a[3]*t
               + a[4]*t**2/2+a[5]*t**3/3+a[6]*t**4/4+a[8])
    model = curated_v3.chemsetup()
    column = model.species.index("N2O3")
    np.testing.assert_allclose(model.hvector_func(t)[:, column], enthalpy-entropy, rtol=0, atol=1e-12)
    g = lambda temperature: R*temperature*model.hvector_func(temperature)[column]
    dg = jax.vmap(jax.grad(g))(jnp.asarray(t))
    d2g = jax.vmap(jax.grad(jax.grad(g)))(jnp.asarray(t))
    cp = a[0]/t**2+a[1]/t+a[2]+a[3]*t+a[4]*t**2+a[5]*t**3+a[6]*t**4
    np.testing.assert_allclose(-dg, R*entropy, rtol=0, atol=2e-10)
    np.testing.assert_allclose(-t*d2g, R*cp, rtol=0, atol=2e-10)


def test_pinned_data_rebuild_and_tampering_rejection(monkeypatch):
    build = runpy.run_path(str(ROOT / "tools/curation/build_gas_v3_adoption.py"))["build"]
    path = ROOT / "src/exogibbs/data/curated/gas_v3.json"
    assert path.read_text() == json.dumps(build(), indent=2)+"\n"
    monkeypatch.setattr(curated_v3, "_DATA_SHA256", "0"*64)
    with pytest.raises(ValueError, match="pinned version"):
        curated_v3.chemsetup()
