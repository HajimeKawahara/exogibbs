#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIRECTORY="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIRECTORY}"

export EXOGIBBS_MCEG_DOCS=0
if [[ "${1:-}" == "--with-mceg" ]]; then
  shift
  export EXOGIBBS_MCEG_DOCS=1
  python -m mceg docs --config mceg/docs.yaml
fi
python -m sphinx -M clean documents documents/_build
python -m sphinx \
  -M html \
  documents \
  documents/_build \
  -E \
  -a \
  "$@"
