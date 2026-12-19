#!/usr/bin/env bash
# fetch_models.sh - Download Phase 1 ONNX weights into ./models/
#   1) Silero VAD v5 (snakers4/silero-vad, MIT)
#   2) Smart Turn v3 int8 CPU ONNX (pipecat-ai/smart-turn-v3, BSD-2-Clause)
#
# Usage:
#   ./scripts/fetch_models.sh [--silero-only | --smart-turn-only]

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${ROOT_DIR}/models"
mkdir -p "${MODELS_DIR}"

FETCH_SILERO=1
FETCH_SMART_TURN=1

for arg in "$@"; do
  case "$arg" in
    --silero-only)     FETCH_SMART_TURN=0 ;;
    --smart-turn-only) FETCH_SILERO=0 ;;
    *) echo "Unknown option: $arg" >&2; exit 1 ;;
  esac
done

download_file() {
  local url="$1"
  local dst="$2"
  local tmp="${dst}.part"
  echo "[fetch_models] Downloading ${url} -> ${dst}"
  curl -fL --retry 3 --retry-delay 2 -o "${tmp}" "${url}"
  mv "${tmp}" "${dst}"
  shasum -a 256 "${dst}"
}

if [[ "${FETCH_SILERO}" == "1" ]]; then
  SILERO_DST="${MODELS_DIR}/silero_vad.onnx"
  if [[ -f "${SILERO_DST}" ]]; then
    echo "[fetch_models] Already exists: ${SILERO_DST}"
  else
    download_file \
      "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx" \
      "${SILERO_DST}"
  fi
fi

if [[ "${FETCH_SMART_TURN}" == "1" ]]; then
  HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
  # Resolve the newest CPU/int8 ONNX file published in pipecat-ai/smart-turn-v3.
  SMART_TURN_FILE="$(
    python3 - "${HF_ENDPOINT}" <<'PY'
import json, sys, urllib.request

endpoint = sys.argv[1].rstrip("/")
url = f"{endpoint}/api/models/pipecat-ai/smart-turn-v3"
req = urllib.request.Request(url, headers={"User-Agent": "voxflow-fetch-models/1.0"})
with urllib.request.urlopen(req, timeout=20) as resp:
    meta = json.load(resp)

onnx_files = [
    s["rfilename"]
    for s in meta.get("siblings", [])
    if s.get("rfilename", "").endswith(".onnx")
]
# Prefer cpu/int8 quantized v3.2+ checkpoint when available.
onnx_files.sort(reverse=True)
preferred = [f for f in onnx_files if "cpu" in f.lower() or "int8" in f.lower()]
chosen = preferred[0] if preferred else (onnx_files[0] if onnx_files else "")
if not chosen:
    raise SystemExit("No .onnx file found in pipecat-ai/smart-turn-v3")
print(chosen)
PY
  )"
  SMART_TURN_DST="${MODELS_DIR}/$(basename "${SMART_TURN_FILE}")"
  if [[ -f "${SMART_TURN_DST}" ]]; then
    echo "[fetch_models] Already exists: ${SMART_TURN_DST}"
  else
    download_file \
      "${HF_ENDPOINT}/pipecat-ai/smart-turn-v3/resolve/main/${SMART_TURN_FILE}" \
      "${SMART_TURN_DST}"
  fi
fi

echo "[fetch_models] Done. Files in ${MODELS_DIR}:"
ls -lh "${MODELS_DIR}"
