#!/usr/bin/env bash
# Regenerate every figure in assets/figs/ from outputs/<probe>.jsonl.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export MPLBACKEND=Agg
for f in "$REPO_ROOT"/plotting/plot_*.py; do
  python "$f"
done
