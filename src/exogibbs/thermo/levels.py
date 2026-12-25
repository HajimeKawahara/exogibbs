"""Internal levels in local thermodynamic equilibrium (LTE)."""

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike


def lte_level_potentials(
    parent_rt: ArrayLike,
    temperature_k: ArrayLike,
    energy_k: ArrayLike,
    weights: ArrayLike,
) -> jax.Array:
    """Resolve one ideal-gas standard potential (mu°/RT) into internal levels.

    Supply matching vectors of E/k_B in K and positive statistical weights.
    The last axis of the result follows the input level order. Repeat the
    parent's element and charge column for each level in the gas setup.

    Subtracting the log of the normalized Boltzmann fractions preserves
    the parent's equilibrium amount. A partial list gets the entire amount.
    Nonpositive temperatures or weights and nonfinite level data give NaN.
    """
    parent, t = jnp.asarray(parent_rt), jnp.asarray(temperature_k)
    energy, g = jnp.asarray(energy_k), jnp.asarray(weights)
    if energy.ndim != 1 or not energy.size or energy.shape != g.shape:
        raise ValueError("Level energies and weights must be matching nonempty vectors")
    # Integer tables must not round log(g) to float32 in a float64 solve.
    dtype = jnp.result_type(parent, t, energy, g, float)
    energy, g = energy.astype(dtype), g.astype(dtype)
    valid = jnp.all(jnp.isfinite(energy) & jnp.isfinite(g) & (g > 0))
    t = jnp.where(valid & jnp.isfinite(t) & (t > 0), t, jnp.nan)
    log_weights = jnp.log(g) - (energy - energy.min()) / t[..., None]
    return parent[..., None] - jax.nn.log_softmax(log_weights, axis=-1)
