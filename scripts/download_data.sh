#!/usr/bin/env bash
# Download the evaluation TSV (VLMEvalKit format) and check its md5.
#   bash scripts/download_data.sh [target_path]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TARGET="${1:-${ANCHORSIM_DATA_TSV:-$REPO_ROOT/data/VStarBench.tsv}}"
URL="https://huggingface.co/datasets/xjtupanda/VStar_Bench/resolve/main/VStarBench.tsv"
MD5="b18854d7075574be06b631cd5f7d2d6a"

if [ ! -f "$TARGET" ]; then
  mkdir -p "$(dirname "$TARGET")"
  wget -O "$TARGET" "$URL"
fi

if command -v md5sum >/dev/null; then
  got="$(md5sum "$TARGET" | cut -d' ' -f1)"
else
  got="$(md5 -q "$TARGET")"
fi
if [ "$got" != "$MD5" ]; then
  echo "md5 mismatch for $TARGET: got $got, expected $MD5" >&2
  exit 1
fi
echo "data ok: $TARGET"
