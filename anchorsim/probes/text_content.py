"""Text probe, content-token framing.

Like `text_segment`, but the structural tokens
    <think>, </think>, <answer>, <|anchor_start|>, <|anchor_end|>
stay at their original positions (pad blocks are untouched too); only the
content tokens inside each text segment are perturbed. This separates the
effect of breaking the output format from the effect of the words.

  full          trajectory unchanged
  content_drop  keep structural tokens, drop all content tokens
  content_cross replace content with the donor's content (length-aligned)
  content_shuf  shuffle content tokens within each segment
  content_rand  replace content with random vocabulary tokens
"""
import random
import sys

from ..intervention import answer_logprob_with_inject, to_dev_tensors
from ..layout import parse_token_layout, rebuild
from ..model import load_model
from ..perturbations import (TEMPLATE_AND_ANCHOR_TOKENS, content_tokens,
                             perturb_segment, token_id_set)
from ..store import list_capture_files, summarize as _summarize
from .runner import load_valid, score_loop

NAME = "text_content"
KEYS = ["lp_full", "lp_content_drop", "lp_content_cross",
        "lp_content_shuf", "lp_content_rand"]
TITLE = "TEXT-CONTENT perturbations, structural tokens preserved"
NOTES = [
    "all conds ≈ lp_full   ⇒  text content carries no answer-relevant info",
    "content_rand <<       ⇒  model cares about specific words",
]


def score_one(model, payload, layout, donor_layout, device, n_perms, rng,
              struct_ids, vocab_size):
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
    segs = layout["text_segs"]

    def lp(new_segs):
        ids, span = rebuild(layout, new_segs)
        dev = to_dev_tensors(ids, payload, device)
        return answer_logprob_with_inject(model, dev, span)[0]

    rec["lp_full"] = lp(segs)
    rec["lp_content_drop"] = lp(
        [perturb_segment(s, "drop", struct_ids) for s in segs])

    if donor_layout is not None and donor_layout["text_segs"]:
        donor_segs = donor_layout["text_segs"]
        rec["lp_content_cross"] = lp([
            perturb_segment(s, "cross", struct_ids,
                            donor_content=content_tokens(
                                donor_segs[i % len(donor_segs)], struct_ids))
            for i, s in enumerate(segs)])

    lps = [lp([perturb_segment(s, "shuffle", struct_ids, rng=rng)
               for s in segs])
           for _ in range(n_perms)]
    if lps:
        rec["lp_content_shuf"] = sum(lps) / len(lps)
        rec["n_perms_tried"] = len(lps)

    lps = [lp([perturb_segment(s, "random", struct_ids, rng=rng,
                               vocab_size=vocab_size)
               for s in segs])
           for _ in range(n_perms)]
    if lps:
        rec["lp_content_rand"] = sum(lps) / len(lps)

    return rec


def summarize(path):
    return _summarize(path, KEYS, TITLE, NOTES)


def run(store_dir, out, model_path, attn="eager", n_perms=3, shuffle_seed=0):
    files = list_capture_files(store_dir)
    if not files:
        print(f"[fatal] no sample_*.pt under {store_dir}", flush=True)
        sys.exit(1)

    model, processor, _pad_ids = load_model(model_path, attn=attn)
    device = next(model.parameters()).device
    rng = random.Random(shuffle_seed)
    vocab_size = model.config.vocab_size
    struct_ids = token_id_set(processor.tokenizer, TEMPLATE_AND_ANCHOR_TOKENS,
                              strict=False)
    print(f"[info] structural token ids: {sorted(struct_ids)}", flush=True)

    valid_files, layouts, payloads = load_valid(
        files, lambda p: parse_token_layout(p, processor))
    print(f"[info] {len(valid_files)} samples have valid token layouts",
          flush=True)

    score_loop(valid_files, out, lambda idx, donor_idx: score_one(
        model, payloads[idx], layouts[idx], layouts.get(donor_idx),
        device, n_perms, rng, struct_ids, vocab_size))
    summarize(out)
