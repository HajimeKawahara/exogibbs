"""Cold starts on the packaged FastChem4 gas and condensed-phase tables."""

import numpy as np
import pytest

from exogibbs.api.condensate import solve
from exogibbs.presets.fastchem4_cond import condensate_chemical_setup


@pytest.mark.scientific
@pytest.mark.parametrize("gas_file", ["logK_wo_ions.dat", "logK.dat"])
def test_fastchem4_cold_starts_conserve_inventory(
    gas_file: str, record_testsuite_property
) -> None:
    setup = condensate_chemical_setup(
        gas_path=f"FastChem4/logK/{gas_file}", silent=True
    )
    ag = np.asarray(setup.gas_setup.formula_matrix)
    ac = np.asarray(setup.condensate_setup.formula_matrix)
    b = np.asarray(setup.gas_setup.element_vector_reference)
    signed = np.any(ag < 0, axis=1)
    worst = np.zeros_like(b)
    for temperature in (*range(200, 1100, 100), 1200, 1400, 1600, 1800, 2500):
        result = solve(setup, float(temperature), 0.1, b)
        assert result.converged, (temperature, result.status)
        gas = np.asarray(result.gas_n)
        solids = np.asarray(result.condensate_amounts)
        residual = ag @ gas + ac @ solids - b
        # The neutral table has an isolated electron with zero inventory.
        zero_scale = np.where(signed, np.abs(ag) @ gas, gas.sum())
        scale = np.where(b != 0, np.abs(b), zero_scale)
        assert np.all(scale > 0), temperature
        error = np.abs(residual) / scale
        assert np.max(error) <= 1.0e-8, temperature
        worst = np.maximum(worst, error)
    record_testsuite_property(f"{gas_file}.elements", np.max(worst[b > 0]))
    record_testsuite_property(f"{gas_file}.zero", np.max(worst[b == 0]))
