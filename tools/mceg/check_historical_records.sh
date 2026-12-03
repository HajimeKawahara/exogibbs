#!/usr/bin/env bash
# Check original execution identities separately from current scientific tests.
set -euo pipefail
shopt -s globstar nullglob

REPOSITORY="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
REVISION=cc6b8e654a0246b1b41e125e60d29e1cae8c74ae
CHECKOUT="$(mktemp -d)"
trap 'rm -rf -- "$CHECKOUT"' EXIT

# Original tests and exact source snapshots are retained by this Git revision.
git -C "$REPOSITORY" archive "$REVISION" | tar -x -C "$CHECKOUT"
# Validate the retained evidence, rather than only the old Git copy of the data.
rm -rf "$CHECKOUT/tests/data" "$CHECKOUT/src/exogibbs/data"
mkdir -p "$CHECKOUT/tests/data" "$CHECKOUT/src/exogibbs/data"
cp -a "$REPOSITORY/tests/data/." "$CHECKOUT/tests/data/"
cp -a "$REPOSITORY/src/exogibbs/data/." "$CHECKOUT/src/exogibbs/data/"
# Map retained source snapshots back to their original recorded locations.
for file in "$REPOSITORY"/tests/data/**/source/tools/{curation,mceg}/*.py; do
    file="${file#"$REPOSITORY/"}"
    original="${file/\/source\/tools\/curation\//\/source\/mceg\/reviews\/}"
    original="${original/\/source\/tools\/mceg\//\/source\/mceg\/}"
    if [[ "$original" != "$file" ]]; then
        mkdir -p "$(dirname -- "$CHECKOUT/$original")"
        cp "$REPOSITORY/$file" "$CHECKOUT/$original"
    fi
done
for directory in contracts decisions releases; do
    rm -rf "$CHECKOUT/mceg/$directory"
    mkdir -p "$CHECKOUT/mceg/$directory"
    cp -a "$REPOSITORY/mceg/$directory/." "$CHECKOUT/mceg/$directory/"
done
cp "$REPOSITORY"/tools/curation/*.json "$CHECKOUT/mceg/reviews/"
for directory in 20261021_volatile_sources new_fastchem_logk_20261024; do
    mkdir -p "$CHECKOUT/tests/data/validation/mceg/$directory"
    cp -a "$REPOSITORY/tests/data/validation/$directory/." \
        "$CHECKOUT/tests/data/validation/mceg/$directory/"
done
mapfile -t CHECKS < "$REPOSITORY/tools/mceg/historical_checks.txt"
cd "$CHECKOUT"
PYTHONPATH="$CHECKOUT/src" python -m pytest -q "${CHECKS[@]}" "$@"
