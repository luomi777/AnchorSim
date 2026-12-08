"""Phase 1: decode each sample's trajectory and save it with the hidden
states at its visual reasoning tokens.

For each sample:
  - greedy-decode the question + image (no logits processor; the model
    emits its own <think> ... </think><answer>X</answer> template)
  - find the pad blocks and the <answer>X</answer> span in the output
  - re-forward over the full trajectory and capture last-layer hidden
    states at every pad position
  - save to <store>/sample_{index:06d}.pt (+ a readable .json)

Phase 2 probes read the store without re-running generation.
"""
import json
import time
import traceback
from pathlib import Path

import torch

from .data import build_inputs, load_mcq_samples
from .intervention import capture_block_hiddens
from .layout import find_answer_span, find_pad_blocks
from .model import load_model


def capture_one(model, processor, row, pad_ids, device, max_new_tokens,
                min_pixels, max_pixels):
    inputs, prompt_text = build_inputs(
        row, processor, device,
        min_pixels=min_pixels, max_pixels=max_pixels,
    )
    pad_id = (processor.tokenizer.pad_token_id
              or processor.tokenizer.eos_token_id)

    out_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=pad_id,
    )
    full_ids = out_ids
    attn_mask = torch.ones_like(full_ids)

    blocks = find_pad_blocks(full_ids[0], pad_ids)
    if not blocks:
        return {"error": "no_pad_blocks_emitted"}

    span, inner = find_answer_span(full_ids[0], processor)
    if span is None:
        return {"error": "no_answer_span", "decoded_tail":
                processor.tokenizer.decode(full_ids[0, -64:].tolist(),
                                           skip_special_tokens=False)}

    pixel_values = inputs.get("pixel_values")
    image_grid_thw = inputs.get("image_grid_thw")
    captured = capture_block_hiddens(model, {
        "input_ids": full_ids,
        "attention_mask": attn_mask,
        "pixel_values": pixel_values,
        "image_grid_thw": image_grid_thw,
    }, blocks)

    decoded = processor.tokenizer.decode(
        full_ids[0].tolist(), skip_special_tokens=False,
    )
    return {
        "input_ids": full_ids[0].detach().cpu(),
        "attention_mask": attn_mask[0].detach().cpu(),
        "pixel_values": pixel_values.detach().cpu() if pixel_values is not None else None,
        "image_grid_thw": image_grid_thw.detach().cpu() if image_grid_thw is not None else None,
        "blocks": blocks,
        "span": (int(span[0]), int(span[1])),
        "captured": captured,
        "answer_text": inner,
        "decoded": decoded,
        "prompt_text": prompt_text,
        "n_pad_blocks": len(blocks),
        "pad_block_names": [b["name"] for b in blocks],
    }


def run_capture(store_dir, data_path, model_path, attn="eager",
                n_samples=150, max_new_tokens=128, shuffle_seed=0,
                category=None, min_pixels=256 * 28 * 28,
                max_pixels=2048 * 28 * 28, overwrite=False):
    store = Path(store_dir)
    store.mkdir(parents=True, exist_ok=True)

    model, processor, pad_ids = load_model(model_path, attn=attn)
    rows = load_mcq_samples(
        data_path, n=n_samples, shuffle_seed=shuffle_seed, category=category,
    )
    print(f"[info] capturing {len(rows)} samples -> {store}", flush=True)
    device = next(model.parameters()).device

    manifest_path = store / "manifest.jsonl"
    fmani = open(manifest_path, "a")
    t0 = time.time()
    for k, row in enumerate(rows):
        idx = int(row["index"])
        out_path = store / f"sample_{idx:06d}.pt"
        if out_path.exists() and not overwrite:
            fmani.write(json.dumps(
                {"order": k, "index": idx, "status": "skip_exists",
                 "path": str(out_path)}
            ) + "\n")
            fmani.flush()
            continue
        try:
            r = capture_one(model, processor, row, pad_ids, device,
                            max_new_tokens, min_pixels, max_pixels)
        except Exception as e:
            r = {"error": f"{type(e).__name__}:{e}"}
            print(f"[error] sample {idx}: {r['error']}", flush=True)
            traceback.print_exc()

        if "error" in r:
            fmani.write(json.dumps(
                {"order": k, "index": idx, "status": "error",
                 "error": r["error"]}
            ) + "\n")
        else:
            payload = {
                "index": idx,
                "order": k,
                "shuffle_seed": shuffle_seed,
                "category": row.get("category"),
                "gt_answer": row.get("answer"),
                **r,
            }
            torch.save(payload, out_path)
            json_path = store / f"sample_{idx:06d}.json"
            with open(json_path, "w") as fj:
                json.dump({
                    "index": idx,
                    "order": k,
                    "shuffle_seed": shuffle_seed,
                    "category": row.get("category"),
                    "gt_answer": row.get("answer"),
                    "answer_text": r["answer_text"],
                    "n_pad_blocks": r["n_pad_blocks"],
                    "pad_block_names": r["pad_block_names"],
                    "trajectory_len": int(r["input_ids"].shape[0]),
                    "span": list(r["span"]),
                    "n_answer_tokens": r["span"][1] - r["span"][0],
                    "decoded": r["decoded"],
                    "prompt_text": r["prompt_text"],
                }, fj, ensure_ascii=False, indent=2)
            fmani.write(json.dumps({
                "order": k, "index": idx, "status": "ok",
                "path": str(out_path),
                "json_path": str(json_path),
                "n_pad_blocks": r["n_pad_blocks"],
                "trajectory_len": int(r["input_ids"].shape[0]),
                "n_answer_tokens": r["span"][1] - r["span"][0],
                "answer_text": r["answer_text"],
                "gt_answer": row.get("answer"),
            }) + "\n")
        fmani.flush()
        torch.cuda.empty_cache()
        if (k + 1) % 5 == 0 or k + 1 == len(rows):
            print(f"[capture {k+1}/{len(rows)}] {time.time()-t0:.1f}s",
                  flush=True)
    fmani.close()
    print(f"[done] manifest: {manifest_path}")
