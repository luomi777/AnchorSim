"""Vision probe, pad-block framing.

Only the contiguous runs of <|*_pad|> tokens count as the vision channel.
Conditions (mean per-token log-prob of the model's own answer span):

  full         natural forward, no injection
  self_inject  inject the sample's own captured pad hiddens at the pads
               (sanity check for the injection hook: should equal full)
  ablated      delete every pad token from the sequence
  cross        inject a donor sample's captured pad hiddens
  shuffled     permute the sample's own pad hiddens across blocks
  random       gaussian noise matched to the captured mean / std

Injection is a forward pre-hook on decoder layer `inject_layer` (default 0,
i.e. the input side, equivalent to overriding inputs_embeds).
"""
import json
import random
import sys
import time
import traceback
from pathlib import Path

import torch

from ..intervention import answer_logprob_with_inject, fit_length, inject_pairs
from ..layout import adjust_span_after_deletion
from ..model import load_model
from ..perturbations import candidate_perms, donor_position
from ..store import list_capture_files, load_capture, summarize as _summarize

NAME = "vision_pad"
KEYS = ["lp_full", "lp_self_inject", "lp_ablated",
        "lp_cross", "lp_shuffled", "lp_random"]
TITLE = "VISION perturbations, pad blocks"
NOTES = [
    "lp_full ≈ lp_ablated                                 ⇒ pad blocks don't help the answer",
    "lp_self_inject ≈ lp_cross ≈ lp_shuffled ≈ lp_random  ⇒ pad content/order/structure don't matter",
]


def score_one(model, cap, donor_captured, device, dtype, n_perms, rng,
              do_random, inject_layer):
    blocks = cap["blocks"]
    span = cap["span"]
    captured = cap["captured"]
    full_ids = cap["input_ids"]
    attn_mask = cap["attention_mask"]
    n_lat = len(blocks)

    dev = {
        "input_ids": full_ids,
        "attention_mask": attn_mask,
        "pixel_values": cap["pixel_values"],
        "image_grid_thw": cap["image_grid_thw"],
    }

    rec = {
        "n_pad_blocks": n_lat,
        "n_answer_tokens": span[1] - span[0],
        "trajectory_len": int(full_ids.shape[1]),
        "answer_text": cap.get("answer_text"),
        "category": cap.get("category"),
        "gt_answer": cap.get("gt_answer"),
        "pad_block_names": cap.get("pad_block_names"),
    }

    rec["lp_full"], _ = answer_logprob_with_inject(model, dev, span)

    inject = inject_pairs(blocks, captured, device)
    rec["lp_self_inject"], _ = answer_logprob_with_inject(
        model, dev, span, inject_blocks=inject, inject_at_layer=inject_layer,
    )

    # ablated: drop pad tokens from input_ids
    ids_l = full_ids[0].tolist()
    attn_l = attn_mask[0].tolist()
    deleted = []
    for s, e in sorted([(b["start"], b["end"]) for b in blocks], reverse=True):
        del ids_l[s:e + 1]
        del attn_l[s:e + 1]
        deleted.append((s, e))
    abl_ids = torch.tensor([ids_l], dtype=full_ids.dtype, device=device)
    abl_attn = torch.tensor([attn_l], dtype=attn_mask.dtype, device=device)
    abl_span = adjust_span_after_deletion(span, deleted)
    abl_dev = {
        "input_ids": abl_ids,
        "attention_mask": abl_attn,
        "pixel_values": cap["pixel_values"],
        "image_grid_thw": cap["image_grid_thw"],
    }
    rec["lp_ablated"], _ = answer_logprob_with_inject(model, abl_dev, abl_span)

    if donor_captured is not None and len(donor_captured) > 0:
        # Cycle donor blocks to match this sample's block count, and
        # trim/extend each block to match its length.
        donor_seq = []
        for i, b in enumerate(blocks):
            d = donor_captured[i % len(donor_captured)]
            donor_seq.append(fit_length(d, len(b["positions"])).to(dtype))
        inject_cross = inject_pairs(blocks, donor_seq, device)
        rec["lp_cross"], _ = answer_logprob_with_inject(
            model, dev, span, inject_blocks=inject_cross,
            inject_at_layer=inject_layer,
        )

    if n_lat >= 2:
        perms = candidate_perms(n_lat, n_perms, rng)
        lps = []
        for perm in perms:
            shuffled = [fit_length(captured[src_idx],
                                   len(blocks[tgt_b]["positions"]))
                        for tgt_b, src_idx in enumerate(perm)]
            inj = inject_pairs(blocks, shuffled, device)
            lp, _ = answer_logprob_with_inject(
                model, dev, span, inject_blocks=inj,
                inject_at_layer=inject_layer,
            )
            lps.append(lp)
        if lps:
            rec["lp_shuffled"] = sum(lps) / len(lps)
            rec["n_perms_tried"] = len(lps)

    if do_random:
        all_caps = torch.cat(captured, dim=0).float()
        std = all_caps.std().item()
        mean = all_caps.mean().item()
        rand_blocks = []
        for b, feat in zip(blocks, captured):
            r = torch.randn(feat.shape, device=device, dtype=torch.float32)
            r = (r * std + mean).to(dtype)
            rand_blocks.append(r)
        inj = inject_pairs(blocks, rand_blocks, device)
        rec["lp_random"], _ = answer_logprob_with_inject(
            model, dev, span, inject_blocks=inj, inject_at_layer=inject_layer,
        )
    return rec


def summarize(path):
    return _summarize(path, KEYS, TITLE, NOTES)


def run(store_dir, out, model_path, attn="eager", n_perms=3, shuffle_seed=0,
        inject_layer=0, no_random=False):
    files = list_capture_files(store_dir)
    if not files:
        print(f"[fatal] no sample_*.pt under {store_dir}; "
              f"run tools/capture.py first.", flush=True)
        sys.exit(1)
    print(f"[info] scoring {len(files)} captured samples from {store_dir}",
          flush=True)

    model, processor, pad_ids = load_model(model_path, attn=attn)
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    rng = random.Random(shuffle_seed)

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fout = open(out, "w")
    t0 = time.time()
    for k, (idx, path) in enumerate(files):
        try:
            cap = load_capture(path, device, dtype)
        except Exception as e:
            fout.write(json.dumps({"index": idx, "error": f"load:{e}"}) + "\n")
            fout.flush()
            continue

        donor_idx, donor_path = files[donor_position(k, len(files))]
        try:
            donor_cap = load_capture(donor_path, device, dtype)
            donor_captured = donor_cap["captured"]
        except Exception:
            donor_captured = None
            donor_idx = -1

        try:
            r = score_one(model, cap, donor_captured, device, dtype,
                          n_perms, rng, do_random=not no_random,
                          inject_layer=inject_layer)
            r["donor_index"] = donor_idx
        except Exception as e:
            r = {"error": f"{type(e).__name__}:{e}",
                 "traceback": traceback.format_exc()}
            print(f"[error] index {idx}: {r['error']}", flush=True)

        rec = {"index": idx, **r}
        fout.write(json.dumps(rec) + "\n")
        fout.flush()
        if (k + 1) % 10 == 0 or k + 1 == len(files):
            print(f"[score {k+1}/{len(files)}] {time.time()-t0:.1f}s",
                  flush=True)

        del cap
        if donor_captured is not None:
            del donor_cap, donor_captured
        torch.cuda.empty_cache()

    fout.close()
    summarize(out)
