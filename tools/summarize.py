"""Print the result tables (markdown) from the scored jsonl files.

    python tools/summarize.py                 # every outputs/<probe>.jsonl present
    python tools/summarize.py --results_dir path/to/outputs

Reported numbers are means over samples of the per-token log-prob of the
model's own answer span; higher (closer to 0) means more confident.
"""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from anchorsim.paths import OUTPUT_DIR, PROBE_NAMES  # noqa: E402

# probe -> [(row label, {column: jsonl key})]
TABLES = {
    "anchor_chunk": [
        ("drop",    {"vision": "vis_ablated",  "text": "txt_drop"}),
        ("cross",   {"vision": "vis_cross",    "text": "txt_cross"}),
        ("shuffle", {"vision": "vis_shuffled", "text": "txt_shuf"}),
    ],
    "vision_pad": [
        ("drop",        {"vision": "lp_ablated"}),
        ("cross",       {"vision": "lp_cross"}),
        ("shuffle",     {"vision": "lp_shuffled"}),
        ("random",      {"vision": "lp_random"}),
        ("self_inject", {"vision": "lp_self_inject"}),
    ],
    "text_segment": [
        ("drop",    {"text": "lp_ablated"}),
        ("cross",   {"text": "lp_cross"}),
        ("shuffle", {"text": "lp_shuffled"}),
    ],
    "text_content": [
        ("drop",    {"text": "lp_content_drop"}),
        ("cross",   {"text": "lp_content_cross"}),
        ("shuffle", {"text": "lp_content_shuf"}),
        ("random",  {"text": "lp_content_rand"}),
    ],
}


def load(path):
    rows = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if "lp_full" in r:
                rows.append(r)
    return rows


def mean_n(rows, key):
    vals = [r[key] for r in rows
            if r.get(key) is not None and not math.isnan(r[key])]
    if not vals:
        return None, 0
    return sum(vals) / len(vals), len(vals)


def accuracy(rows):
    hits = [str(r.get("answer_text") or "")[:1].upper() == str(r.get("gt_answer"))
            for r in rows]
    return sum(hits) / len(hits) if hits else float("nan")


def print_table(name, rows):
    spec = TABLES[name]
    cols = [c for c in ("vision", "text") if any(c in k for _, k in spec)]
    full, _ = mean_n(rows, "lp_full")
    print(f"### {name}  (n={len(rows)}, accuracy={accuracy(rows):.0%}, "
          f"lp_full={full:.3f})\n")
    print("| perturbation | " + " | ".join(cols) + " |")
    print("|---|" + "---|" * len(cols))
    for label, keys in spec:
        cells = []
        for c in cols:
            if c not in keys:
                cells.append("")
                continue
            m, n = mean_n(rows, keys[c])
            cells.append("n/a" if m is None
                         else f"{m:.3f}" + ("" if n == len(rows) else f" (n={n})"))
        print(f"| {label} | " + " | ".join(cells) + " |")
    print()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results_dir", type=str, default=str(OUTPUT_DIR))
    args = parser.parse_args()

    found = False
    for name in PROBE_NAMES:
        path = Path(args.results_dir) / f"{name}.jsonl"
        if not path.exists():
            continue
        found = True
        print_table(name, load(path))
    if not found:
        print(f"no <probe>.jsonl under {args.results_dir}; run tools/score.py first")
        sys.exit(1)


if __name__ == "__main__":
    main()
