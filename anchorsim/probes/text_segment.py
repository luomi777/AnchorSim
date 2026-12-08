"""Text probe, whole-segment framing.

The trajectory is split around its pad blocks into n+1 reasoning-text
segments; pad blocks are left untouched. Conditions:

  full      trajectory unchanged
  ablated   drop every text segment
  cross     replace each segment with the donor's analogous segment
  shuffled  permute the sample's own text segments (derangement)

Whole segments include template tokens such as <think> and <answer>, so
these conditions also break the output format; see `text_content` for the
variant that keeps the template fixed.
"""
import random
import sys

from ..intervention import answer_logprob_with_inject, to_dev_tensors
from ..layout import parse_token_layout, rebuild
from ..model import load_model
from ..perturbations import candidate_perms
from ..store import list_capture_files, summarize as _summarize
from .runner import load_valid, score_loop

NAME = "text_segment"
KEYS = ["lp_full", "lp_ablated", "lp_cross", "lp_shuffled"]
TITLE = "TEXT perturbations, whole segments"
NOTES = [
    "lp_full >> lp_ablated/cross/shuffled  ⇒  text scaffold matters",
    "compare to the vision_pad probe       ⇒  modality balance",
]


def score_one(model, payload, layout, donor_layout, device, n_perms, rng):
    n_pads = len(layout["pad_blocks"])
    n_segs = len(layout["text_segs"])
    rec = {
        "n_pad_blocks": n_pads,
        "n_text_segments": n_segs,
        "n_answer_tokens": len(layout["answer_tokens"]),
        "trajectory_len": int(payload["input_ids"].shape[0]),
        "answer_text": payload.get("answer_text"),
        "category": payload.get("category"),
        "gt_answer": payload.get("gt_answer"),
    }

    def lp(segs):
        ids, span = rebuild(layout, segs)
        dev = to_dev_tensors(ids, payload, device)
        return answer_logprob_with_inject(model, dev, span)[0]

    rec["lp_full"] = lp(layout["text_segs"])
    rec["lp_ablated"] = lp([[] for _ in layout["text_segs"]])

    if donor_layout is not None and donor_layout["text_segs"]:
        donor_segs = donor_layout["text_segs"]
        rec["lp_cross"] = lp([donor_segs[i % len(donor_segs)]
                              for i in range(n_segs)])

    if n_segs >= 2:
        perms = candidate_perms(n_segs, n_perms, rng)
        lps = [lp([layout["text_segs"][perm[i]] for i in range(n_segs)])
               for perm in perms]
        if lps:
            rec["lp_shuffled"] = sum(lps) / len(lps)
            rec["n_perms_tried"] = len(lps)

    return rec


def summarize(path):
    return _summarize(path, KEYS, TITLE, NOTES)


def run(store_dir, out, model_path, attn="eager", n_perms=3, shuffle_seed=0):
    files = list_capture_files(store_dir)
    if not files:
        print(f"[fatal] no sample_*.pt under {store_dir}", flush=True)
        sys.exit(1)
    print(f"[info] scoring TEXT perturbations on {len(files)} samples",
          flush=True)

    model, processor, _pad_ids = load_model(model_path, attn=attn)
    device = next(model.parameters()).device
    rng = random.Random(shuffle_seed)

    valid_files, layouts, payloads = load_valid(
        files, lambda p: parse_token_layout(p, processor))
    print(f"[info] {len(valid_files)} samples have valid token layouts",
          flush=True)

    score_loop(valid_files, out, lambda idx, donor_idx: score_one(
        model, payloads[idx], layouts[idx], layouts.get(donor_idx),
        device, n_perms, rng))
    summarize(out)
