#!/usr/bin/env bash
# Fetch the compiled models that pipeline.py and benchmark.py need into this model directory:
#
#   compiled_artifacts/dinov3_{small,base}_{224,512}_c{N}/   int8 Metis builds: model.json, the kernels and
#                                                           int8 weights it references, consts.npz, meta.json
#
# Eight builds, 413 MB to download (545 MB unpacked): ViT-S/16 and ViT-B/16, input 224 and 512, each as its fastest
# multi-core build (3 cores for small at 224, else 4) and as a 1-core build.
#
# Needs curl and tar.
# Set AXELERATE_URL to fetch from another location (default: https://media.axelera.ai/artifacts/experimental/axelerate/v2).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
AXELERATE_URL="${AXELERATE_URL:-https://media.axelera.ai/artifacts/experimental/axelerate/v2}"
ART="${HERE}/compiled_artifacts"

command -v curl >/dev/null || { echo "needs curl" >&2; exit 1; }
mkdir -p "${ART}"

# fetch <name>: download <name>.tar.gz into a temporary folder, check it, and only then replace
# compiled_artifacts/<name>/, so a failed download leaves the build that was there untouched.
TMP=""
trap '[ -z "${TMP}" ] || rm -rf "${TMP}"' EXIT
fetch() {
  echo "== ${1}"
  TMP="$(mktemp -d "${ART}/.${1}.XXXXXX")"
  if ! curl -fsSL -o "${TMP}/${1}.tar.gz" "${URL}/${1}.tar.gz"; then
    echo "could not download ${URL}/${1}.tar.gz; ${ART}/${1} left as it was" >&2
    exit 1
  fi
  if ! tar -xzf "${TMP}/${1}.tar.gz" -C "${TMP}" 2>/dev/null; then
    echo "could not unpack ${1}.tar.gz; ${ART}/${1} left as it was" >&2
    exit 1
  fi
  for f in model.json meta.json consts.npz; do
    [ -s "${TMP}/${1}/${f}" ] || { echo "${1}.tar.gz has no ${1}/${f}; ${ART}/${1} left as it was" >&2; exit 1; }
  done
  rm -rf "${ART:?}/${1}"
  mv "${TMP}/${1}" "${ART}/${1}"
  rm -rf "${TMP}"
  TMP=""
}
URL="${AXELERATE_URL}/dinov3"

for name in dinov3_small_224_c3 dinov3_small_224_c1 dinov3_small_512_c4 dinov3_small_512_c1 \
            dinov3_base_224_c4 dinov3_base_224_c1 dinov3_base_512_c4 dinov3_base_512_c1; do
  fetch "${name}"
done

echo "done: ${ART}"
