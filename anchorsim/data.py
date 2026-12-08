"""Multiple-choice benchmark loading (VLMEvalKit TSV format) and model inputs.

Each TSV row has index, question, A-D options, answer, category and a
base64-encoded image column.
"""
import base64
import csv
import io
import random
import sys

import torch
from PIL import Image

from .paths import DATA_TSV


def load_mcq_samples(tsv_path=DATA_TSV, n=None, shuffle_seed=0,
                     category=None):
    """Return up to n rows (dicts) after a seeded shuffle, optionally
    filtered to one category."""
    csv.field_size_limit(sys.maxsize)
    rows = []
    with open(tsv_path) as f:
        reader = csv.DictReader(f, delimiter="\t", quotechar='"')
        for row in reader:
            if category and row.get("category") != category:
                continue
            rows.append(row)
    rng = random.Random(shuffle_seed)
    rng.shuffle(rows)
    if n is not None:
        rows = rows[:n]
    return rows


def decode_image(b64_or_bytes):
    """The image column may be base64 or raw bytes; return a PIL.Image."""
    s = b64_or_bytes
    if isinstance(s, str):
        try:
            data = base64.b64decode(s)
        except Exception:
            data = s.encode("latin1")
    else:
        data = s
    return Image.open(io.BytesIO(data)).convert("RGB")


def build_mcq_prompt(row):
    """Mirror VLMEvalKit's multiple-choice prompt."""
    q = row["question"]
    opts = []
    for k in ["A", "B", "C", "D"]:
        v = row.get(k, "").strip()
        if v:
            opts.append(f"{k}. {v}")
    text = (
        f"Question: {q}\nOptions:\n" + "\n".join(opts) +
        "\nPlease select the correct answer from the options above."
    )
    return text


def build_inputs(row, processor, device, min_pixels=None, max_pixels=None):
    """Build generation inputs (input_ids, pixel_values, ...). Uses
    qwen_vl_utils.process_vision_info so that min_pixels / max_pixels are
    respected (resizes via smart_resize)."""
    from qwen_vl_utils import process_vision_info

    img = decode_image(row["image"])
    text = build_mcq_prompt(row)
    img_item = {"type": "image", "image": img}
    if min_pixels is not None:
        img_item["min_pixels"] = min_pixels
    if max_pixels is not None:
        img_item["max_pixels"] = max_pixels
    conv = [{"role": "user", "content": [img_item, {"type": "text", "text": text}]}]
    rendered = processor.apply_chat_template(
        conv, tokenize=False, add_generation_prompt=True,
    )
    images, videos = process_vision_info(conv)
    inputs = processor(
        text=[rendered], images=images, videos=videos,
        return_tensors="pt", padding=True,
    )
    inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v
              for k, v in inputs.items()}
    return inputs, text
