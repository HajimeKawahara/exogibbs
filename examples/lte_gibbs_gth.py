r"""Gibbs minimization and rate balance in LTE
============================================

How much atomic A survives dimerization, and how is it distributed over
three levels? Compare two calculations for a synthetic ideal gas at 1 bar.
The first lets all levels compete with A2. The second solves for total A
and distributes it with Grassmann--Taksar--Heyman (GTH) elimination.

In local thermodynamic equilibrium (LTE) both give :math:`x_i=x_A\pi_i`.
Using the normalized Boltzmann fraction :math:`\pi_i` in
:math:`h_i=h_A-\ln\pi_i` preserves the chemical equilibrium with the dimer.
Detailed balance makes the same fractions stationary for the rates.
At 2000 K the three mole fractions sum to 0.199621. Differentiating
the product includes the change in total A as well as its redistribution.

Run ``python examples/lte_gibbs_gth.py`` with ExoGibbs installed.
Adapted from the `ExoDepot LTE check
<https://github.com/HajimeKawahara/exodepot/tree/6cab7b8c1361437a4dda94a7206a5c46e95cc5d1/methods/lte_gibbs_gth>`_.
"""

import jax
import jax.numpy as jnp

from exogibbs.api import ChemicalSetup
from exogibbs.api.gas import EquilibriumOptions, solve
from exogibbs.thermo.levels import lte_level_potentials


def gth_fractions(t: float) -> jax.Array:
    """Solve the three-level stationary equations by eliminating level 2."""
    # Rates i -> j in 1/s. Detailed balance fixes the three upward rates.
    r10, r20, r21 = 1.0, 2.0, 4.0
    r01 = 2 * jnp.exp(-1000 / t)
    r02 = 6 * jnp.exp(-3000 / t)
    r12 = 6 * jnp.exp(-2000 / t)
    # Add paths via 2 to the direct rates, then recover level 2.
    out = r20 + r21
    p1 = (r01 + r02 * r21 / out) / (r10 + r12 * r20 / out)
    p2 = (r02 + p1 * r12) / out
    relative = jnp.array([1.0, p1, p2])
    return relative / relative.sum()


def compare(temperature_k: float) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return the atomic mole fraction and the two level-resolved results."""

    def parent(t):
        return jnp.array([0.0, 3000 / t])  # A2, A

    def resolved(t):
        dimer, atom = parent(t)
        levels = lte_level_potentials(atom, t, [0, 1000, 3000], [1, 2, 3])
        return jnp.concatenate((dimer[None], levels))

    def fractions(columns, potentials):
        gas = ChemicalSetup(jnp.array([columns]), potentials)
        result, info = solve(
            gas,
            T=temperature_k,
            P=1.0,
            b=jnp.ones(1),
            options=EquilibriumOptions(epsilon_crit=1e-13),
            return_diagnostics=True,
        )
        return jnp.where(info["converged"], result.x, jnp.nan)

    # One A atom in each level, two in the dimer.
    atom = fractions([2.0, 1.0], parent)[1]
    gibbs = fractions([2.0, 1.0, 1.0, 1.0], resolved)[1:]
    return atom, gibbs, atom * gth_fractions(temperature_k)


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    values, slopes = jax.jvp(compare, (2000.0,), (1.0,))
    for label, (total, gibbs, gth) in zip(
        ("Mole fraction", "Slope per K"), (values, slopes)
    ):
        print(label, "of A", total)
        print("  Gibbs", gibbs)
        print("  GTH  ", gth)
        if not jnp.allclose(gibbs, gth, rtol=1e-11, atol=0):
            raise RuntimeError(f"{label} disagrees between Gibbs and GTH")
