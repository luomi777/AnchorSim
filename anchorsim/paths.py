"""Default locations.

All defaults are relative to the repository root. Override them with the
environment variables below or with each tool's command-line flags.
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

DATA_TSV = Path(os.environ.get(
    "ANCHORSIM_DATA_TSV", REPO_ROOT / "data" / "VStarBench.tsv"))
OUTPUT_DIR = Path(os.environ.get(
    "ANCHORSIM_OUTPUT_DIR", REPO_ROOT / "outputs"))
STORE_DIR = Path(os.environ.get(
    "ANCHORSIM_STORE_DIR", OUTPUT_DIR / "capture_store"))
FIG_DIR = Path(os.environ.get(
    "ANCHORSIM_FIG_DIR", REPO_ROOT / "assets" / "figs"))

# One scored jsonl per probe (written by tools/score.py).
PROBE_NAMES = ["anchor_chunk", "vision_pad", "text_segment", "text_content"]
RESULTS = {name: OUTPUT_DIR / f"{name}.jsonl" for name in PROBE_NAMES}
