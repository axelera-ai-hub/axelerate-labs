#!/usr/bin/env bash
# Fetch the compiled model that pipeline.py and benchmark.py need into this model directory:
#
#   compiled_artifacts/mixformerv2_{small,base}_c1/   int8 Metis builds, one AIPU core (Voyager SDK 1.9.0)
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
URL="${AXELERATE_URL}/mixformerv2"

for v in small base; do
  name="mixformerv2_${v}_c1"
  fetch "${name}"
  [ -f "${ART}/${name}/model.json" ] || { echo "missing ${ART}/${name}/model.json" >&2; exit 1; }
done

echo "done: ${ART}"
