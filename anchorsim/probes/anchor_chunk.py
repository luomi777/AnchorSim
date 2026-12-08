"""Main probe: anchor-chunk framing (framing B).

The vision channel is each whole <|anchor_start|> ... <|anchor_end|> chunk
(brackets and pad tokens). The text channel is everything else between the
assistant header and the answer, with only <think>, </think> and <answer>
kept fixed as structure.

Last-layer hidden states over every chunk are recomputed from the captured
trajectory (one extra forward per sample) and used for the content swaps.

Vision conditions:
  vis_ablated   delete every anchor chunk
  vis_cross     inject the donor's chunk hiddens
  vis_shuffled  permute the sample's own chunk hiddens across chunks
Text conditions:
  txt_drop      keep <think>/</think>/<answer>, drop the other text tokens
  txt_cross     replace text content with the donor's
  txt_shuf      shuffle text content tokens within each segment
`lp_full` (no perturbation) is the shared reference.
"""
import random
import sys
import time

import torch

from ..intervention import (answer_logprob_with_inject, capture_block_hiddens,
                            fit_length, inject_pairs, to_dev_tensors)
from ..layout import (parse_layout_b, populate_vision_block_tokens,
                      rebuild_chunks, rebuild_vision_drop)
from ..model import ANCHOR_END, ANCHOR_START, load_model, single_token_id
from ..perturbations import (TEMPLATE_TOKENS, candidate_perms, content_tokens,
                             perturb_segment, token_id_set)
from ..store import list_capture_files, summarize as _summarize
from .runner import load_valid, score_loop

NAME = "anchor_chunk"
KEYS = ["lp_full", "vis_ablated", "vis_cross", "vis_shuffled",
        "txt_drop", "txt_cross", "txt_shuf"]
TITLE = "ANCHOR CHUNKS as vision channel"
NOTES = []


def _full_inputs(payload, device):
    pv = payload.get("pixel_values")
    thw = payload.get("image_grid_thw")
    return {
        "input_ids": payload["input_ids"].unsqueeze(0).to(device),
        "attention_mask": payload["attention_mask"].unsqueeze(0).to(device),
        "pixel_values": pv.to(device) if pv is not None else None,
        "image_grid_thw": thw.to(device) if thw is not None else None,
    }


def score_one(model, payload, layout, captured, donor_layout, donor_captured,
              device, dtype, n_perms, rng, struct_text_ids):
    dev_full = _full_inputs(payload, device)
    captured = [c.to(dtype).to(device) for c in captured]
    blocks = layout["vision_blocks"]

    n_blocks = len(blocks)
    n_segs = len(layout["text_segs"])
    rec = {
        "n_vision_blocks": n_blocks,
        "n_text_segments": n_segs,
        "n_answer_tokens": len(layout["answer_tokens"]),
        "trajectory_len": int(payload["input_ids"].shape[0]),
        "answer_text": payload.get("answer_text"),
        "category": payload.get("category"),
        "gt_answer": payload.get("gt_answer"),
    }

    span_full = tuple(payload["span"])
    rec["lp_full"], _ = answer_logprob_with_inject(model, dev_full, span_full)

    # ---- vision channel
    abl_ids, abl_span = rebuild_vision_drop(layout)
    abl_t = torch.tensor([abl_ids], dtype=dev_full["input_ids"].dtype,
                         device=device)
    abl_dev = dict(dev_full, input_ids=abl_t,
                   attention_mask=torch.ones_like(abl_t))
    rec["vis_ablated"], _ = answer_logprob_with_inject(model, abl_dev, abl_span)

    if donor_captured is not None and donor_layout is not None:
        donor_seq = [
            fit_length(donor_captured[i % len(donor_captured)],
                       len(b["positions"])).to(dtype).to(device)
            for i, b in enumerate(blocks)
        ]
        rec["vis_cross"], _ = answer_logprob_with_inject(
            model, dev_full, span_full,
            inject_blocks=inject_pairs(blocks, donor_seq, device),
            inject_at_layer=0,
        )

    if n_blocks >= 2:
        lps = []
        for perm in candidate_perms(n_blocks, n_perms, rng):
            shuf = [fit_length(captured[src_idx],
                               len(blocks[tgt_b]["positions"]))
                    for tgt_b, src_idx in enumerate(perm)]
            lp, _ = answer_logprob_with_inject(
                model, dev_full, span_full,
                inject_blocks=inject_pairs(blocks, shuf, device),
                inject_at_layer=0,
            )
            lps.append(lp)
        if lps:
            rec["vis_shuffled"] = sum(lps) / len(lps)

    # ---- text channel (anchor chunks kept in place)
    def lp_text(segs):
        ids, span = rebuild_chunks(layout, segs)
        dev = to_dev_tensors(ids, payload, device)
        return answer_logprob_with_inject(model, dev, span)[0]

    segs = layout["text_segs"]
    rec["txt_drop"] = lp_text(
        [perturb_segment(s, "drop", struct_text_ids) for s in segs])

    if donor_layout is not None and donor_layout["text_segs"]:
        donor_segs = donor_layout["text_segs"]
        rec["txt_cross"] = lp_text([
            perturb_segment(s, "cross", struct_text_ids,
                            donor_content=content_tokens(
                                donor_segs[i % len(donor_segs)],
                                struct_text_ids))
            for i, s in enumerate(segs)])

    lps = [lp_text([perturb_segment(s, "shuffle", struct_text_ids, rng=rng)
                    for s in segs])
           for _ in range(n_perms)]
    if lps:
        rec["txt_shuf"] = sum(lps) / len(lps)

    return rec


def summarize(path):
    return _summarize(path, KEYS, TITLE, NOTES)


def run(store_dir, out, model_path, attn="eager", n_perms=3, shuffle_seed=0):
    files = list_capture_files(store_dir)
    if not files:
        print(f"[fatal] no captures under {store_dir}", flush=True)
        sys.exit(1)

    model, processor, _pad_ids = load_model(model_path, attn=attn)
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    rng = random.Random(shuffle_seed)
    tok = processor.tokenizer

    anchor_start_id = single_token_id(tok, ANCHOR_START)
    anchor_end_id = single_token_id(tok, ANCHOR_END)
    struct_text_ids = token_id_set(tok, TEMPLATE_TOKENS)
    print(f"[info] anchor_start={anchor_start_id} anchor_end={anchor_end_id} "
          f"struct_text={struct_text_ids}", flush=True)

    def parse(payload):
        layout = parse_layout_b(payload, processor, anchor_start_id,
                                anchor_end_id)
        if layout is not None:
            populate_vision_block_tokens(layout, payload["input_ids"].tolist())
        return layout

    valid_files, layouts, payloads = load_valid(files, parse)
    print(f"[info] {len(valid_files)} samples valid with anchor-chunk layout",
          flush=True)

    # Hidden states over the whole chunk (brackets included).
    captured_cache = {}
    t_cap = time.time()
    for k, (idx, _path) in enumerate(valid_files):
        dev_full = _full_inputs(payloads[idx], device)
        captured = capture_block_hiddens(model, dev_full,
                                         layouts[idx]["vision_blocks"])
        captured_cache[idx] = [c.cpu() for c in captured]
        if (k + 1) % 10 == 0 or k + 1 == len(valid_files):
            print(f"[capture {k+1}/{len(valid_files)}] "
                  f"{time.time()-t_cap:.1f}s", flush=True)
        torch.cuda.empty_cache()

    score_loop(valid_files, out, lambda idx, donor_idx: score_one(
        model, payloads[idx], layouts[idx], captured_cache[idx],
        layouts.get(donor_idx), captured_cache.get(donor_idx),
        device, dtype, n_perms, rng, struct_text_ids),
        keep_traceback=False)
    summarize(out)
