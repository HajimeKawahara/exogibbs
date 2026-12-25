"""Check both routes against mass action and its analytic derivative."""

from pathlib import Path
from runpy import run_path

import jax
import numpy as np


def test_lte_with_dimerization():
    script = Path(__file__).resolve().parents[3] / "examples/lte_gibbs_gth.py"
    compare = run_path(str(script))["compare"]
    t = 2000.0
    (total, gibbs, gth), (slope, dgibbs, dgth) = jax.jvp(compare, (t,), (1.0,))

    # At 1 bar, 1 - x = exp(6000/T) x**2 for the atomic mole fraction x.
    x = 2 / (1 + np.sqrt(1 + 4 * np.exp(6000 / t)))
    dx = (6000 / t**2) * x * (1 - x) / (2 - x)
    energy = np.array([0, 1000, 3000])
    weights = [1, 2, 3] * np.exp(-energy / t)
    p = weights / weights.sum()
    dp = p * (energy - p @ energy) / t**2

    np.testing.assert_allclose([total, gibbs.sum(), gth.sum()], x, rtol=1e-12)
    np.testing.assert_allclose(slope, dx, rtol=1e-11)
    for levels, derivative in ((gibbs, dgibbs), (gth, dgth)):
        np.testing.assert_allclose(levels, x * p, rtol=1e-12)
        np.testing.assert_allclose(derivative, dx * p + x * dp, rtol=1e-11)
