"""Replay C3O2 source thermodynamics and the final curated baseline offline."""

import json

from gas_source_comparison import ROOT, BASELINE
from neutral_source_review import R, current_properties, setup
from neutral_source_review import review as review_sources

DATA = ROOT / "tests/data/validation/c3o2_source_review/20261106"
GRID = ROOT / "tests/data/validation/curated_tio2_adoption/20261106/ions.npz"


def review() -> dict:
    return review_sources(DATA, BASELINE, GRID)


if __name__ == "__main__":
    print(json.dumps(review(), indent=2, allow_nan=False))
