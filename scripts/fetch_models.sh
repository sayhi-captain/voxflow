#!/usr/bin/env bash
# fetch_models.sh - Download VoxFlow ONNX weights into ./models/
#   1) Silero VAD v5 (snakers4/silero-vad, MIT)
#   2) Smart Turn v3 int8 CPU ONNX (pipecat-ai/smart-turn-v3, BSD-2-Clause)
#   3) LiveKit Turn Detector INT8 ONNX (livekit/turn-detector, default v0.4.1-intl)
#
# Usage:
#   ./scripts/fetch_models.sh [options]
#
# Options:
#   --silero-only      Only download Silero VAD v5
#   --smart-turn-only  Only download Smart Turn v3 CPU ONNX
#   --text-eou-intl    Only download LiveKit Turn Detector v0.4.1-intl (14 langs, ~378 MB)
#   --text-eou-en      Only download LiveKit Turn Detector v1.2.2-en (English, ~63 MB)
#   --no-text-eou      Skip LiveKit Turn Detector download
#   --force            Re-download even if target files already exist
#   --threads N        Parallel range threads for large files (default: 16)
#   --retries N        Max retry attempts per file/chunk (default: 5)
#   -h, --help         Show this help message

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${ROOT_DIR}/models"
mkdir -p "${MODELS_DIR}"

HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
FETCH_SILERO=1
FETCH_SMART_TURN=1
TEXT_EOU_REV="v0.4.1-intl"
FORCE=0
DOWNLOAD_THREADS="${FETCH_MODELS_THREADS:-16}"
MAX_RETRIES="${FETCH_MODELS_RETRIES:-5}"

usage() {
  sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --silero-only)     FETCH_SILERO=1; FETCH_SMART_TURN=0; TEXT_EOU_REV="" ;;
    --smart-turn-only) FETCH_SILERO=0; FETCH_SMART_TURN=1; TEXT_EOU_REV="" ;;
    --text-eou-intl)   FETCH_SILERO=0; FETCH_SMART_TURN=0; TEXT_EOU_REV="v0.4.1-intl" ;;
    --text-eou-en)     FETCH_SILERO=0; FETCH_SMART_TURN=0; TEXT_EOU_REV="v1.2.2-en" ;;
    --with-text-eou)   TEXT_EOU_REV="v0.4.1-intl" ;;
    --no-text-eou)     TEXT_EOU_REV="" ;;
    --force)           FORCE=1 ;;
    --threads)
      shift
      DOWNLOAD_THREADS="${1:?--threads requires a number}"
      ;;
    --retries)
      shift
      MAX_RETRIES="${1:?--retries requires a number}"
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[fetch_models][ERROR] Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
  shift
done

sha256_file() {
  local f="$1"
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "${f}"
  elif command -v sha256sum >/dev/null 2>&1; then
    sha256sum "${f}"
  fi
}

# download_curl URL DST
# Single-stream download with resume (-C -) and exponential backoff retries.
download_curl() {
  local url="$1"
  local dst="$2"
  local tmp="${dst}.part"
  local attempt=1
  while (( attempt <= MAX_RETRIES )); do
    echo "[fetch_models] Downloading (attempt ${attempt}/${MAX_RETRIES}): ${url} -> ${dst}"
    if curl -fL --connect-timeout 15 --retry 2 --retry-delay 2 -C - -o "${tmp}" "${url}"; then
      if [[ -s "${tmp}" ]]; then
        mv "${tmp}" "${dst}"
        sha256_file "${dst}"
        return 0
      fi
    fi
    if (( attempt < MAX_RETRIES )); then
      local delay=$(( attempt * 2 ))
      echo "[fetch_models][WARN] Download failed, retrying in ${delay}s ..." >&2
      sleep "${delay}"
    fi
    attempt=$(( attempt + 1 ))
  done
  echo "[fetch_models][ERROR] Failed after ${MAX_RETRIES} attempts: ${url}" >&2
  return 1
}

# download_parallel URL DST
# Uses parallel HTTP Range requests for large files (>= 8 MB) with per-chunk
# retry and exact Content-Length verification; falls back to curl if unsupported.
download_parallel() {
  local url="$1"
  local dst="$2"
  python3 - "${url}" "${dst}" "${DOWNLOAD_THREADS}" "${MAX_RETRIES}" <<'PY'
import os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

url, dst = sys.argv[1], sys.argv[2]
threads = max(1, int(sys.argv[3]))
max_retries = max(1, int(sys.argv[4]))

total = 0
accept_ranges = False
for attempt in range(max_retries):
    try:
        req = urllib.request.Request(
            url, method="HEAD", headers={"User-Agent": "voxflow-fetch-models/1.0"}
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            cl = resp.headers.get("Content-Length")
            total = int(cl) if cl and cl.isdigit() else 0
            ar = (resp.headers.get("Accept-Ranges") or "").lower()
            accept_ranges = ("bytes" in ar) or (total > 0)
        break
    except Exception as e:
        if attempt == max_retries - 1:
            sys.exit(2)  # signal caller to fall back to curl
        time.sleep(2 * (attempt + 1))

# Small files (< 8 MB) or unknown length: let curl handle it.
if total < 8 * 1024 * 1024 or not accept_ranges or threads <= 1:
    sys.exit(2)

print(
    f"[fetch_models] Parallel download ({threads} threads, {total / 1048576:.1f} MB): {url} -> {dst}",
    flush=True,
)
chunk_size = 4 * 1024 * 1024  # 4 MB per chunk
ranges = [(i, min(i + chunk_size - 1, total - 1)) for i in range(0, total, chunk_size)]
part = dst + ".part"
with open(part, "wb") as f:
    f.truncate(total)

done_bytes = 0
t0 = time.perf_counter()

def fetch_range(rng):
    start, end = rng
    expected = end - start + 1
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "voxflow-fetch-models/1.0",
                    "Range": f"bytes={start}-{end}",
                },
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if len(data) == expected:
                return start, data
        except Exception:
            pass
        if attempt < max_retries - 1:
            time.sleep(min(15, 2 * (attempt + 1)))
    raise RuntimeError(f"failed range {start}-{end} after {max_retries} attempts")

try:
    with open(part, "r+b") as f:
        with ThreadPoolExecutor(max_workers=threads) as ex:
            for start, data in ex.map(fetch_range, ranges):
                f.seek(start)
                f.write(data)
                done_bytes += len(data)
                dt = max(time.perf_counter() - t0, 0.1)
                pct = done_bytes * 100.0 / total
                spd = done_bytes / 1024.0 / dt
                print(
                    f"[fetch_models]   {pct:5.1f}% ({done_bytes / 1048576:.1f}/{total / 1048576:.1f} MB) @ {spd:.0f} KB/s",
                    flush=True,
                )
    if os.path.getsize(part) != total:
        raise RuntimeError(f"size mismatch: got {os.path.getsize(part)}, want {total}")
    os.replace(part, dst)
except Exception as e:
    print(f"[fetch_models][WARN] Parallel download error: {e}", file=sys.stderr)
    sys.exit(1)
PY
}

# fetch_file URL DST [optional]
# Skips if DST already exists and is non-empty (unless --force).
fetch_file() {
  local url="$1"
  local dst="$2"
  local optional="${3:-0}"

  if [[ "${FORCE}" != "1" && -s "${dst}" ]]; then
    echo "[fetch_models] Skip (already exists): ${dst}"
    rm -f "${dst}.part"
    return 0
  fi

  local rc=0
  download_parallel "${url}" "${dst}" || rc=$?
  if [[ "${rc}" == "0" ]]; then
    sha256_file "${dst}"
    return 0
  fi
  if [[ "${rc}" == "2" ]]; then
    # Small file or Range unsupported: use curl with retry/resume.
    if download_curl "${url}" "${dst}"; then
      return 0
    fi
  else
    # Parallel attempt failed: clean partial and fall back to curl once.
    rm -f "${dst}.part"
    echo "[fetch_models][WARN] Falling back to curl for ${dst}" >&2
    if download_curl "${url}" "${dst}"; then
      return 0
    fi
  fi

  rm -f "${dst}.part"
  if [[ "${optional}" == "1" ]]; then
    echo "[fetch_models][WARN] Optional file skipped after failure: ${url}" >&2
    return 0
  fi
  return 1
}

if [[ "${FETCH_SILERO}" == "1" ]]; then
  fetch_file \
    "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx" \
    "${MODELS_DIR}/silero_vad.onnx"
fi

if [[ "${FETCH_SMART_TURN}" == "1" ]]; then
  # Fast path: skip HuggingFace metadata lookup if default v3.2 file already exists.
  DEFAULT_ST="${MODELS_DIR}/smart-turn-v3.2-cpu.onnx"
  if [[ "${FORCE}" != "1" && -s "${DEFAULT_ST}" ]]; then
    echo "[fetch_models] Skip (already exists): ${DEFAULT_ST}"
    rm -f "${DEFAULT_ST}.part"
  else
    SMART_TURN_FILE="$(
      python3 - "${HF_ENDPOINT}" "${MAX_RETRIES}" <<'PY'
import json, sys, time, urllib.request

endpoint = sys.argv[1].rstrip("/")
max_retries = max(1, int(sys.argv[2]))
url = f"{endpoint}/api/models/pipecat-ai/smart-turn-v3"
meta = None
for attempt in range(max_retries):
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "voxflow-fetch-models/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            meta = json.load(resp)
        break
    except Exception:
        if attempt == max_retries - 1:
            raise
        time.sleep(2 * (attempt + 1))

onnx_files = [
    s["rfilename"]
    for s in meta.get("siblings", [])
    if s.get("rfilename", "").endswith(".onnx")
]
onnx_files.sort(reverse=True)
preferred = [f for f in onnx_files if "cpu" in f.lower() or "int8" in f.lower()]
chosen = preferred[0] if preferred else (onnx_files[0] if onnx_files else "")
if not chosen:
    raise SystemExit("No .onnx file found in pipecat-ai/smart-turn-v3")
print(chosen)
PY
    )"
    fetch_file \
      "${HF_ENDPOINT}/pipecat-ai/smart-turn-v3/resolve/main/${SMART_TURN_FILE}" \
      "${MODELS_DIR}/$(basename "${SMART_TURN_FILE}")"
  fi
fi

if [[ -n "${TEXT_EOU_REV}" ]]; then
  EOU_DIR="${MODELS_DIR}/turn-detector-${TEXT_EOU_REV}"
  mkdir -p "${EOU_DIR}"
  fetch_file "${HF_ENDPOINT}/livekit/turn-detector/resolve/${TEXT_EOU_REV}/config.json"       "${EOU_DIR}/config.json"
  fetch_file "${HF_ENDPOINT}/livekit/turn-detector/resolve/${TEXT_EOU_REV}/languages.json"    "${EOU_DIR}/languages.json" 1
  fetch_file "${HF_ENDPOINT}/livekit/turn-detector/resolve/${TEXT_EOU_REV}/tokenizer.json"    "${EOU_DIR}/tokenizer.json"
  fetch_file "${HF_ENDPOINT}/livekit/turn-detector/resolve/${TEXT_EOU_REV}/onnx/model_q8.onnx" "${EOU_DIR}/model_q8.onnx"
fi

echo "[fetch_models] Done. Files in ${MODELS_DIR}:"
ls -lh "${MODELS_DIR}"
if [[ -n "${TEXT_EOU_REV}" && -d "${MODELS_DIR}/turn-detector-${TEXT_EOU_REV}" ]]; then
  echo "[fetch_models] Files in ${MODELS_DIR}/turn-detector-${TEXT_EOU_REV}:"
  ls -lh "${MODELS_DIR}/turn-detector-${TEXT_EOU_REV}"
fi
