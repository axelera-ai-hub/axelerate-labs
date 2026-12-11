#!/usr/bin/env bash
# Fetch the compiled models that pipeline.py and benchmark.py need into this model directory:
#
#   compiled_artifacts/siamrpn_pp_r50_lt_c1/   pysot siamrpn_r50_l234_dwxcorr_lt (default variant)
#   compiled_artifacts/siamrpn_pp_r50_c1/      pysot siamrpn_r50_l234_dwxcorr
#
# Each holds three int8 Metis builds for one AIPU core (template_encoder/, search_encoder/,
# xcorr_head/), head_params.json, LICENSE and SHA256SUMS.
#
#   ./scripts/fetch_artifacts.sh            # both variants
#   ./scripts/fetch_artifacts.sh r50_lt     # one variant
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
URL="${AXELERATE_URL}/siamrpn_pp"

variants=("$@")
[ "${#variants[@]}" -eq 0 ] && variants=(r50_lt r50)

for v in "${variants[@]}"; do
  case "${v}" in
    r50_lt|r50) ;;
    *) echo "unknown variant '${v}' (r50_lt or r50)" >&2; exit 1 ;;
  esac
  name="siamrpn_pp_${v}_c1"
  dest="${ART}/${name}"
  fetch "${name}"
  for f in template_encoder/model.json search_encoder/model.json xcorr_head/model.json head_params.json SHA256SUMS; do
    [ -f "${dest}/${f}" ] || { echo "missing ${dest}/${f}" >&2; exit 1; }
  done
  if command -v sha256sum >/dev/null; then
    ( cd "${dest}" && sha256sum --check --quiet SHA256SUMS ) && echo "checksums OK"
  else
    echo "sha256sum not found: checksums not verified" >&2
  fi
done

echo "done: ${ART}"
