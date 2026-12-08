"""Shared helpers for the figure scripts: result loading and saving."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from anchorsim.paths import FIG_DIR, RESULTS  # noqa: E402,F401

# Bar-chart palette (vision = blue, text = pink).
VIS_FILL = "#B2DFFB"
TXT_FILL = "#FFB8E0"
VIS_EDGE = "#3B86C0"
TXT_EDGE = "#D45BA0"


def load_results(path):
    """{sample index: record} for every scored record in a jsonl."""
    out = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if "lp_full" in r:
                out[r["index"]] = r
    return out


def gather(src, indices, key):
    """Non-missing values of `key` over `indices`."""
    vals = []
    for i in indices:
        v = src[i].get(key)
        if v is not None and v == v:
            vals.append(v)
    return np.array(vals)


def pairs(src, indices, key):
    """(lp_full, key) pairs over `indices` where `key` is present."""
    vx, vy = [], []
    for i in indices:
        y = src[i].get(key)
        if y is None or y != y:
            continue
        vx.append(src[i]["lp_full"])
        vy.append(y)
    return np.array(vx), np.array(vy)


def mean_sem(a):
    return a.mean(), a.std(ddof=1) / np.sqrt(len(a))


def save(plt, stem):
    """Save the current figure as FIG_DIR/<stem>.png (200 dpi) and .pdf."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_png = FIG_DIR / f"{stem}.png"
    out_pdf = FIG_DIR / f"{stem}.pdf"
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.close()
    print(f"wrote {out_png}\nwrote {out_pdf}")
