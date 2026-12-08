"""Scoring loop shared by the probes that pre-parse every trajectory.

Each sample is scored against a donor (the sample 7 positions later among
the valid ones); one jsonl record is written per sample.
"""
import json
import time
import traceback
from pathlib import Path

import torch

from ..perturbations import donor_position
from ..store import load_payload


def load_valid(files, parse):
    """Load every payload and keep those whose layout parses.
    Returns (valid_files, layouts, payloads)."""
    layouts, payloads = {}, {}
    for idx, path in files:
        try:
            payload = load_payload(path)
        except Exception as e:
            print(f"[load-error] {path}: {e}", flush=True)
            continue
        layout = parse(payload)
        if layout is None:
            continue
        payloads[idx] = payload
        layouts[idx] = layout
    valid_files = [(i, p) for (i, p) in files if i in layouts]
    return valid_files, layouts, payloads


def score_loop(valid_files, out, score_fn, keep_traceback=True):
    """score_fn(idx, donor_idx) -> record dict."""
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fout = open(out, "w")
    t0 = time.time()
    for k, (idx, _path) in enumerate(valid_files):
        donor_idx = valid_files[donor_position(k, len(valid_files))][0]
        try:
            r = score_fn(idx, donor_idx)
            r["donor_index"] = donor_idx
        except Exception as e:
            r = {"error": f"{type(e).__name__}:{e}",
                 "traceback": traceback.format_exc()}
            print(f"[error] index {idx}: {r['error']}", flush=True)
        rec = {"index": idx, **r}
        if not keep_traceback:
            rec.pop("traceback", None)
        fout.write(json.dumps(rec) + "\n")
        fout.flush()
        if (k + 1) % 10 == 0 or k + 1 == len(valid_files):
            print(f"[score {k+1}/{len(valid_files)}] {time.time()-t0:.1f}s",
                  flush=True)
        torch.cuda.empty_cache()
    fout.close()
