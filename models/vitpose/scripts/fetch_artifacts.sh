#!/usr/bin/env bash
# Fetch the compiled model that pipeline.py and benchmark.py need into this model directory:
#
#   compiled_artifacts/vitpose_b_c4/   int8 Metis build (4 AI cores): graph/, host_params.npz, meta.json
#
# Needs curl and tar.
# Set AXELERATE_URL to fetch from another location (default: https://media.axelera.ai/artifacts/experimental/axelerate/v2).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
AXELERATE_URL="${AXELERATE_URL:-https://media.axelera.ai/artifacts/experimental/axelerate/v2}"
ART="${HERE}/compiled_artifacts"

command -v curl >/dev/null || { echo "needs curl" >&2; exit 1; }
mkdir -p "${ART}"

# fetch <name>: download <name>.tar.gz and unpack it into compiled_artifacts/<name>/
fetch() {
  echo "== ${1}"
  rm -rf "${ART:?}/${1}"
  curl -fsSL "${URL}/${1}.tar.gz" | tar -xz -C "${ART}"
}
URL="${AXELERATE_URL}/vitpose"

fetch vitpose_b_c4
[ -f "${ART}/vitpose_b_c4/graph/model.json" ] || { echo "missing ${ART}/vitpose_b_c4/graph/model.json" >&2; exit 1; }
echo "done: ${ART}/vitpose_b_c4"
