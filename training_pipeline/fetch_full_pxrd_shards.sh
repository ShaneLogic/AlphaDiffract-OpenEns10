#!/usr/bin/env bash
# Helper script to regenerate the full 188 simulated PXRD shards (285.4 GB, 18,705,400 patterns)
# locally from data/structures/{mp,cod}_cifs_clean.tar.gz, OR fetch from a user-configured HDFS archive.
set -euo pipefail

MODE="${1:-regenerate}"
OUT_DIR="${2:-./full_pxrd_shards}"
HDFS_BIN="${HDFS_BIN:-hdfs}"
HDFS_ROOT="${HDFS_ROOT:-}"

if [ "$MODE" = "hdfs" ]; then
  if [ -z "$HDFS_ROOT" ]; then
    echo "Error: set HDFS_ROOT (e.g., export HDFS_ROOT=hdfs://<cluster>/<path>) before running in hdfs mode."
    exit 1
  fi
  echo "[FETCH] Downloading 188 simulated PXRD shards (~285.4 GB, 376 files) -> $OUT_DIR"
  mkdir -p "$OUT_DIR"
  "$HDFS_BIN" dfs -ls "$HDFS_ROOT/sim_shards/" \
    | awk 'NF>=8 && $NF ~ /shard_/ {print $NF}' \
    | xargs -P 8 -n 48 bash -c 'exec "$1" dfs -get "${@:3}" "$2"' _ "$HDFS_BIN" "$OUT_DIR"
  echo "[DONE] Staged $(ls -1 "$OUT_DIR" | wc -l) files in $OUT_DIR"
elif [ "$MODE" = "regenerate" ]; then
  echo "[REGEN] To regenerate all 18,705,400 simulated PXRD patterns from the bundled 187,056 CIFs:"
  echo "  1. Download data assets (bash scripts/download_assets.sh --structures) and extract data/structures/{mp,cod}_cifs_clean.tar.gz"
  echo "  2. Install GSAS-II + pymatgen and run:"
  echo "     python training_pipeline/simulate_to_shards.py \\"
  echo "       --mp-dir ./raw_cif_mp --cod-dir ./raw_cif_cod \\"
  echo "       --instprm data/manifests_and_configs/11_id.prm.instprm \\"
  echo "       --out-dir $OUT_DIR --sims-per-file 100 --workers 32"
else
  echo "Usage: $0 [regenerate|hdfs] [output_dir]"
  exit 1
fi
