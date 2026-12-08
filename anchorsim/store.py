"""Capture store I/O and result summaries.

Phase 1 writes one `sample_{index:06d}.pt` (tensors + layout) and one
`sample_{index:06d}.json` (human-readable trajectory) per sample, plus a
`manifest.jsonl`. Phase 2 probes read the .pt files and write one jsonl
record per sample.
"""
import json
from pathlib import Path

import torch


def list_capture_files(store_dir):
    """Sorted [(index, path)] of every sample_*.pt in the store."""
    files = sorted(Path(store_dir).glob("sample_*.pt"))
    out = []
    for p in files:
        try:
            idx = int(p.stem.split("_")[1])
        except Exception:
            continue
        out.append((idx, p))
    return out


def load_payload(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def load_capture(path, device, dtype):
    """Payload with tensors moved to `device` and batched, and captured pad
    hiddens cast to `dtype`."""
    payload = load_payload(path)
    full_ids = payload["input_ids"].unsqueeze(0).to(device)
    attn = payload["attention_mask"].unsqueeze(0).to(device)
    pv = payload.get("pixel_values")
    if pv is not None:
        pv = pv.to(device)
    thw = payload.get("image_grid_thw")
    if thw is not None:
        thw = thw.to(device)
    captured = [c.to(device).to(dtype) for c in payload["captured"]]
    return {
        "index": payload["index"],
        "input_ids": full_ids,
        "attention_mask": attn,
        "pixel_values": pv,
        "image_grid_thw": thw,
        "blocks": payload["blocks"],
        "span": tuple(payload["span"]),
        "captured": captured,
        "answer_text": payload.get("answer_text"),
        "n_pad_blocks": payload["n_pad_blocks"],
        "pad_block_names": payload.get("pad_block_names"),
        "category": payload.get("category"),
        "gt_answer": payload.get("gt_answer"),
    }


def summarize(path, keys, title, notes=()):
    """Print and return per-condition means over a scored jsonl."""
    bag = {k: [] for k in keys}
    n_total = 0
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if "lp_full" not in r:
                continue
            n_total += 1
            for k in keys:
                v = r.get(k)
                if v is not None and v == v:
                    bag[k].append(v)
    summary = {
        "summary": True,
        "n_samples": n_total,
        "mean": {k: (sum(v) / len(v)) if v else None for k, v in bag.items()},
        "n_per_cond": {k: len(v) for k, v in bag.items()},
    }
    print(f"\n=== summary ({title}) ===")
    print(json.dumps(summary, indent=2))
    if notes:
        print("\nInterpretation:")
        for n in notes:
            print(f"  - {n}")
    return summary
