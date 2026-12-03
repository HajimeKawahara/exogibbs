"""Individually reviewed ATcT 1.228 follow-ups on curated gas v2."""

from dataclasses import replace
import json

import jax
import jax.numpy as jnp

from exogibbs.presets import curated_v2
from exogibbs.presets.curated_v1 import _checked_bytes
from exogibbs.thermo.models import ChemicalSetup
from exogibbs.thermo.standard import _nasa9


_DATA_PATH = "curated/gas_v3.json"
_DATA_SHA256 = "49feabee23ad0bec7836e6b3c9fcd47dd2d0a4fef0d6b727e5cd98fc48c6cedb"


def chemsetup(*, ions: bool = True) -> ChemicalSetup:
    """Return curated-gas-v3 on 1500--4000 K at one-bar standard pressure.

    CS, CS2, SO3, CH2O and H2O2 retain their thermal functions with balanced
    ATcT energy corrections. N2O3 uses the reviewed NASA/ATcT reaction;
    C2N2 is unchanged. Both networks and their solar inventories are inherited.
    Scalar and array evaluation return NaN outside the domain. Use float64 for
    reviewed precision. Complete physical uncertainty remains unquantified.
    """
    base = curated_v2.chemsetup(ions=ions)
    data = json.loads(_checked_bytes(_DATA_PATH, _DATA_SHA256))
    if (base.metadata["dataset"] != data["base_dataset"]
            or base.metadata["data_sha256"] != data["base_data_sha256"]):
        raise ValueError("Curated v3 requires its pinned curated v2 base")
    shifts = data["energy_shifts_J_mol"]
    indices = jnp.asarray([base.species.index(name) for name in shifts])
    dtype = base.formula_matrix.dtype
    energy = jnp.asarray(list(shifts.values()), dtype=dtype) / data["gas_constant_J_mol_K"]
    nitrogen = base.species.index("N2O3")
    coefficients = jnp.asarray([data["nasa9_reactions"]["N2O3"]], dtype=dtype)
    lower, upper = data["temperature_range_K"]

    def hvector_func(temperature):
        temperature = jnp.asarray(temperature, dtype=jnp.result_type(temperature, energy))
        valid = jnp.isfinite(temperature) & (temperature >= lower) & (temperature <= upper)
        t = jnp.where(valid, temperature, lower)
        correction = jnp.where(valid[..., None], energy / t[..., None], jnp.nan)
        result = base.hvector_func(temperature).at[..., indices].add(correction)
        replacement = jnp.where(valid, _nasa9(t, coefficients)[0][..., 0], jnp.nan)
        return result.at[..., nitrogen].set(replacement)

    metadata = {
        **base.metadata, "dataset": data["id"], "data_file": _DATA_PATH,
        "data_sha256": _DATA_SHA256, "base_dataset": data["base_dataset"],
        "base_data_sha256": data["base_data_sha256"], "curation_version": data["curation_version"],
        "species_provenance": {**base.metadata["species_provenance"], **data["decisions"]},
        "sources": {**base.metadata["sources"], "gas_v3": data["sources"]},
        "source_sha256": {**base.metadata["source_sha256"], **data["source_sha256"]},
        "interpretation": data["interpretation"],
    }
    return replace(base, hvector_func=jax.jit(hvector_func), metadata=metadata)


__all__ = ("chemsetup",)
