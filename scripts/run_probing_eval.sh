#!/usr/bin/env bash
# End-to-end probing eval on one GPU:
#   data -> Phase 1 capture -> Phase 2 probes -> summary tables -> figures.
#
#   N_SAMPLES=100 bash scripts/run_probing_eval.sh
#
# Paths can be overridden with ANCHORSIM_DATA_TSV, ANCHORSIM_OUTPUT_DIR,
# ANCHORSIM_STORE_DIR and ANCHORSIM_FIG_DIR (see anchorsim/paths.py).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
N_SAMPLES="${N_SAMPLES:-100}"
MODEL_PATH="${MODEL_PATH:-Wakals/CoVT-7B-seg_depth_dino}"
cd "$REPO_ROOT"

bash scripts/download_data.sh

# Phase 1: greedy-decode trajectories, save pad hidden states.
python tools/capture.py --n_samples "$N_SAMPLES" --model_path "$MODEL_PATH"

# Phase 2: teacher-forced answer log-prob under each probe's perturbations.
for probe in anchor_chunk vision_pad text_segment text_content; do
  python tools/score.py --probe "$probe" --model_path "$MODEL_PATH"
done

python tools/summarize.py
bash scripts/make_figures.sh
