#!/usr/bin/env bash
# Fetch the compiled model that pipeline.py and benchmark.py need into this model folder:
#
#   compiled_artifacts/adnet_r18_metis/
#     m1_backbone.axm     int8 ResNet-18 backbone + FPN laterals, 1-core build (loaded on 2 AIPU cores)
#     m2_heads.axm        int8 start-point heads, 1-core build
#     m3_roi_a100.axm     int8 lane ROI head for 100 anchors (default), 1-core build
#     m3_roi.axm          int8 lane ROI head for 500 anchors (--anchors 500), 1-core build
#     host/h{1,2,3}_a{100,500}.pt   the host steps between them (TorchScript)
#
# Needs curl and tar.
# Set AXELERATE_URL to fetch from another location (default: https://media.axelera.ai/artifacts/experimental/axelerate).
set -euo pipefail

NAME="adnet"
ARTIFACTS=("adnet_r18_metis")
KEY_FILE="m1_backbone.axm"
AXELERATE_URL_DEFAULT="https://media.axelera.ai/artifacts/experimental/axelerate"

for a in "$@"; do
  case "$a" in
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "unknown argument: $a (see --help)" >&2; exit 2 ;;
  esac
done

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
AXELERATE_URL="${AXELERATE_URL:-$AXELERATE_URL_DEFAULT}"
URL="${AXELERATE_URL%/}/${NAME}"
ART="${HERE}/compiled_artifacts"

command -v curl >/dev/null || { echo "needs curl" >&2; exit 1; }
command -v tar >/dev/null || { echo "needs tar" >&2; exit 1; }
mkdir -p "${ART}"

# fetch <name>: download <name>.tar.gz and unpack it into compiled_artifacts/<name>/
fetch() {
  echo "== ${1}"
  rm -rf "${ART:?}/${1}"
  curl -fsSL "${URL}/${1}.tar.gz" | tar -xz -C "${ART}"
  [ -f "${ART}/${1}/${KEY_FILE}" ] || { echo "missing ${ART}/${1}/${KEY_FILE}" >&2; exit 1; }
  if [ -f "${ART}/${1}/meta.json" ]; then
    sdk=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('sdk', ''))" "${ART}/${1}/meta.json" 2>/dev/null || true)
    if [ -n "$sdk" ]; then echo "   built with ${sdk}"; fi
  fi
}
for a in "${ARTIFACTS[@]}"; do fetch "$a"; done
echo "done: ${ART}"
echo "next: python pipeline.py --video <your_clip.mp4>"
