#!/usr/bin/env bash
# Fetch the compiled model that pipeline.py and benchmark.py need into this model directory:
#
#   compiled_artifacts/superpoint_c1/   SuperPoint encoder and heads, int8 Metis build, one AIPU core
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
URL="${AXELERATE_URL}/superpoint"

fetch superpoint_c1
[ -f "${ART}/superpoint_c1/model.json" ] || { echo "missing ${ART}/superpoint_c1/model.json" >&2; exit 1; }
echo "done: ${ART}/superpoint_c1"
