"""Checks of LTE splitting against the extensive ideal-gas Gibbs energy."""

import numpy as np
import pytest

from exogibbs.thermo.ideal_gibbs import R, gibbs_j
from exogibbs.thermo.levels import lte_level_potentials


def test_gibbs_cost_of_redistributing_one_mole():
    t = 2000.0
    levels = lte_level_potentials(1.5, t, [0, t * np.log(3)], [1, 1])
    original = gibbs_j(t, 1e5, [1.0], [1.5])

    def cost(f):
        return (gibbs_j(t, 1e5, f, levels) - original) / (R * t)

    # KL divergence from the equilibrium split (3/4, 1/4).
    np.testing.assert_allclose(cost([0.75, 0.25]), 0.0, atol=1e-14)
    np.testing.assert_allclose(cost([0.5, 0.5]), 0.5 * np.log(4 / 3), rtol=1e-13)


def test_log_weights_keep_a_weak_level_finite():
    weights = np.array([1, 2], dtype=np.int32)
    h = lte_level_potentials([0, 1], [1, 2], [50, 1050], weights)
    np.testing.assert_allclose(h[:, 1], [1000, 501] - np.log(2), rtol=1e-13)
    with pytest.raises(ValueError):
        lte_level_potentials(0, 1, [0, 1], [1])
    assert np.isnan(lte_level_potentials(0, 1, [0, 1], [1, 0])).all()
    assert np.isnan(lte_level_potentials(0, 0, [0, 1], [1, 2])).all()
