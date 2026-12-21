"""Reuse gas scans without capturing the caller's inventory."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exogibbs.equilibrium.gas.profile import equilibrium_profile
from exogibbs.equilibrium.gas.types import EquilibriumOptions
from exogibbs.thermo.models import ChemicalSetup


@pytest.mark.parametrize("diagnostics", [False, True])
def test_profile_reuses_trace_with_dynamic_inventory(diagnostics):
    traces = []

    def hvector(temperature):
        traces.append(None)
        return jnp.zeros(2)

    setup = ChemicalSetup(
        formula_matrix=jnp.eye(2), hvector_func=hvector,
        elements=("H", "O"), species=("H", "O"),
    )

    def solve(b, options=None):
        output = equilibrium_profile(
            setup, jnp.array([900., 1100.]), jnp.ones(2), b,
            options=options, return_diagnostics=diagnostics,
        )
        result = output[0] if diagnostics else output
        return result.n

    first = jnp.array([0.4, 0.6])
    second = jnp.array([0.7, 0.3])
    np.testing.assert_allclose(solve(first), [first, first])
    trace_count = len(traces)
    np.testing.assert_allclose(solve(second, EquilibriumOptions()), [second, second])
    assert len(traces) == trace_count > 0
    with jax.checking_leaks():
        np.testing.assert_allclose(jax.jit(solve)(second), [second, second])
