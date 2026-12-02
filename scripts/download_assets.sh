#!/usr/bin/env bash
# Download model weights and dataset archives from GitHub Release v1.0.0.
# Usage:
#   bash scripts/download_assets.sh --models      # 10-model ensemble weights (~352 MB)
#   bash scripts/download_assets.sh --data        # all dataset archives (CIFs + simulated sample + RRUFF)
#   bash scripts/download_assets.sh --structures  # MP + COD cleaned CIF archives (187,056 CIFs)
#   bash scripts/download_assets.sh --simulated   # 20,000 stratified simulated PXRD patterns
#   bash scripts/download_assets.sh --rruff       # RRUFF experimental benchmark (1,309 spectra)
#   bash scripts/download_assets.sh --all         # download everything (default)
set -euo pipefail

REPO="${ALPHADIFFRACT_REPO:-ShaneLogic/AlphaDiffract-OpenEns10}"
TAG="${ALPHADIFFRACT_TAG:-v1.0.0}"
BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/alphadiffract_dl.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

DO_MODELS=0
DO_STRUCT=0
DO_SIM=0
DO_RRUFF=0

if [ "$#" -eq 0 ]; then
  DO_MODELS=1; DO_STRUCT=1; DO_SIM=1; DO_RRUFF=1
else
  for arg in "$@"; do
    case "$arg" in
      --all)        DO_MODELS=1; DO_STRUCT=1; DO_SIM=1; DO_RRUFF=1 ;;
      --models)     DO_MODELS=1 ;;
      --data)       DO_STRUCT=1; DO_SIM=1; DO_RRUFF=1 ;;
      --structures) DO_STRUCT=1 ;;
      --simulated)  DO_SIM=1 ;;
      --rruff)      DO_RRUFF=1 ;;
      -h|--help)
        sed -n '2,9p' "$0" | sed 's/^# \?//'
        exit 0
        ;;
      *)
        echo "Unknown option: $arg" >&2
        exit 1
        ;;
    esac
  done
fi

download_file() {
  local asset="$1"
  local dest="$2"
  echo "[DOWNLOAD] ${asset} -> ${dest}"
  mkdir -p "$(dirname "$dest")"
  curl -fL --retry 3 --retry-delay 2 -C - -o "$dest" "${BASE_URL}/${asset}"
}

verify_sha256() {
  local asset="$1"
  local filepath="$2"
  local sums_file="${TMP_DIR}/SHA256SUMS.txt"
  if [ ! -f "$sums_file" ]; then
    curl -fsSL -o "$sums_file" "${BASE_URL}/SHA256SUMS.txt" || return 0
  fi
  local expected
  expected="$(awk -v name="$asset" '$2 == name || $2 == "*"name {print $1; exit}' "$sums_file")"
  if [ -z "$expected" ]; then
    return 0
  fi
  local actual
  if command -v sha256sum >/dev/null 2>&1; then
    actual="$(sha256sum "$filepath" | awk '{print $1}')"
  elif command -v shasum >/dev/null 2>&1; then
    actual="$(shasum -a 256 "$filepath" | awk '{print $1}')"
  else
    return 0
  fi
  if [ "$actual" != "$expected" ]; then
    echo "[ERROR] SHA-256 mismatch for ${asset}!" >&2
    echo "  expected: ${expected}" >&2
    echo "  actual:   ${actual}" >&2
    exit 1
  fi
  echo "[OK] SHA-256 verified: ${asset}"
}

if [ "$DO_MODELS" -eq 1 ]; then
  archive="${TMP_DIR}/alphadiffract-openens10-models.tar.gz"
  download_file "alphadiffract-openens10-models.tar.gz" "$archive"
  verify_sha256 "alphadiffract-openens10-models.tar.gz" "$archive"
  echo "[EXTRACT] Extracting 10 ensemble weights into models/ ..."
  tar -xzf "$archive" -C "$ROOT_DIR"
fi

if [ "$DO_STRUCT" -eq 1 ]; then
  download_file "mp_cifs_clean.tar.gz" "data/structures/mp_cifs_clean.tar.gz"
  verify_sha256 "mp_cifs_clean.tar.gz" "data/structures/mp_cifs_clean.tar.gz"
  download_file "cod_cifs_clean.tar.gz" "data/structures/cod_cifs_clean.tar.gz"
  verify_sha256 "cod_cifs_clean.tar.gz" "data/structures/cod_cifs_clean.tar.gz"
fi

if [ "$DO_SIM" -eq 1 ]; then
  archive="${TMP_DIR}/pxrd_simulated_sample_20k.tar.gz"
  download_file "pxrd_simulated_sample_20k.tar.gz" "$archive"
  verify_sha256 "pxrd_simulated_sample_20k.tar.gz" "$archive"
  echo "[EXTRACT] Extracting simulated sample binaries into data/pxrd_simulated/ ..."
  tar -xzf "$archive" -C "$ROOT_DIR"
fi

if [ "$DO_RRUFF" -eq 1 ]; then
  archive="${TMP_DIR}/rruff_experimental_benchmark.tar.gz"
  download_file "rruff_experimental_benchmark.tar.gz" "$archive"
  verify_sha256 "rruff_experimental_benchmark.tar.gz" "$archive"
  echo "[EXTRACT] Extracting RRUFF benchmark files into data/pxrd_experimental_rruff/ ..."
  tar -xzf "$archive" -C "$ROOT_DIR"
fi

echo "[DONE] Requested assets are ready in ${ROOT_DIR}."
