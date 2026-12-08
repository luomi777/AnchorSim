"""Token-level layout of a decoded trajectory.

A trajectory is split into

    prefix (system/user/assistant header) | text_seg_0 | vision_block_0 |
        text_seg_1 | vision_block_1 | ... | text_seg_n | answer | suffix

Two framings of the vision channel are supported:

  * framing A (`parse_token_layout`): vision blocks are the contiguous runs of
    pad tokens; anchor brackets belong to the text segments.
  * framing B (`parse_layout_b`): vision blocks are the whole
    <|anchor_start|> ... <|anchor_end|> chunks.
"""
import re


ANSWER_RE = re.compile(r"<\s*answer\s*>(.*?)<\s*/\s*answer\s*>",
                       re.IGNORECASE | re.DOTALL)


# ---------------------------------------------------------------- finders

def find_pad_blocks(input_ids_1d, pad_ids):
    """Group pad tokens into blocks: contiguous runs of the same pad token.
    Returns a list of {name, start, end (inclusive), positions}."""
    if not isinstance(input_ids_1d, list):
        ids = input_ids_1d.tolist()
    else:
        ids = input_ids_1d
    id_to_name = {v: k for k, v in pad_ids.items()}
    flat = [(i, id_to_name[t]) for i, t in enumerate(ids) if t in id_to_name]
    blocks = []
    i = 0
    while i < len(flat):
        start_pos, name = flat[i]
        positions = [start_pos]
        j = i + 1
        while j < len(flat) and flat[j][1] == name and flat[j][0] == positions[-1] + 1:
            positions.append(flat[j][0])
            j += 1
        blocks.append({
            "name": name,
            "start": positions[0],
            "end": positions[-1],
            "positions": positions,
        })
        i = j
    return blocks


def find_answer_span(input_ids_1d, processor):
    """Locate the token span of the final '<answer>X</answer>' content.
    Returns ((start, end), inner_text) such that input_ids[start:end] are the
    answer-content tokens, or (None, inner_text) if not found."""
    tok = processor.tokenizer
    if not isinstance(input_ids_1d, list):
        ids_l = input_ids_1d.tolist()
    else:
        ids_l = input_ids_1d
    decoded = tok.decode(ids_l, skip_special_tokens=False)
    m = ANSWER_RE.search(decoded)
    if not m:
        return None, None
    inner = m.group(1).strip()
    if not inner:
        return None, None
    # tokenize the <answer> content alone, then locate it as a subsequence
    candidates = [inner, " " + inner]
    for cand in candidates:
        target = tok(cand, add_special_tokens=False)["input_ids"]
        if not target:
            continue
        n = len(target)
        for start in range(len(ids_l) - n, -1, -1):
            if ids_l[start:start + n] == target:
                return (start, start + n), inner
        # try dropping the first 1-2 BPE tokens (often merged with prev char)
        for skip in (1, 2):
            t = target[skip:]
            if len(t) < 1:
                continue
            for start in range(len(ids_l) - len(t), -1, -1):
                if ids_l[start:start + len(t)] == t:
                    return (start, start + len(t)), inner
    return None, inner


def find_assistant_start(full_ids, processor):
    """Index of the first token after the last '<|im_start|>assistant\\n'."""
    marker_ids = processor.tokenizer.encode(
        "<|im_start|>assistant\n", add_special_tokens=False,
    )
    n = len(marker_ids)
    ids = full_ids if isinstance(full_ids, list) else full_ids.tolist()
    last = -1
    for i in range(len(ids) - n + 1):
        if ids[i:i + n] == marker_ids:
            last = i + n
    return last


def adjust_span_after_deletion(span, deleted_ranges):
    """Shift an answer span left by the length of every (inclusive) range
    deleted before it."""
    s, e = span
    delta = 0
    for ds, de in deleted_ranges:
        if de < s:
            delta += (de - ds + 1)
    return (s - delta, e - delta)


# ------------------------------------------------- framing A: pad blocks

def parse_token_layout(payload, processor):
    """Split a captured trajectory around its pad blocks. Returns None if the
    layout is not prefix | text | pad | ... | text | answer."""
    full_ids = payload["input_ids"].tolist()
    blocks = payload["blocks"]
    span = tuple(payload["span"])
    if not blocks:
        return None
    asst_start = find_assistant_start(full_ids, processor)
    if asst_start < 0 or asst_start > blocks[0]["start"]:
        return None
    if span[0] <= blocks[-1]["end"]:
        return None

    text_segs = [full_ids[asst_start: blocks[0]["start"]]]
    for i in range(1, len(blocks)):
        text_segs.append(full_ids[blocks[i - 1]["end"] + 1: blocks[i]["start"]])
    text_segs.append(full_ids[blocks[-1]["end"] + 1: span[0]])

    pad_block_tokens = [full_ids[b["start"]: b["end"] + 1] for b in blocks]
    answer_tokens = full_ids[span[0]: span[1]]
    suffix_tokens = full_ids[span[1]:]

    return {
        "prefix_tokens": full_ids[:asst_start],
        "text_segs": text_segs,
        "pad_blocks": pad_block_tokens,
        "answer_tokens": answer_tokens,
        "suffix_tokens": suffix_tokens,
    }


def rebuild(layout, modified_text_segs):
    """Re-interleave (possibly modified) text segments with the layout's
    pad blocks. Returns (ids, answer_span)."""
    out = list(layout["prefix_tokens"])
    for i, ts in enumerate(modified_text_segs):
        out.extend(ts)
        if i < len(layout["pad_blocks"]):
            out.extend(layout["pad_blocks"][i])
    new_span_start = len(out)
    out.extend(layout["answer_tokens"])
    new_span_end = len(out)
    out.extend(layout["suffix_tokens"])
    return out, (new_span_start, new_span_end)


# --------------------------------------------- framing B: anchor chunks

def parse_layout_b(payload, processor, anchor_start_id, anchor_end_id):
    """Split a captured trajectory around its whole anchor chunks. Returns
    None if there is no complete chunk before the answer."""
    full_ids = payload["input_ids"].tolist()
    span = tuple(payload["span"])
    asst_start = find_assistant_start(full_ids, processor)
    if asst_start < 0:
        return None
    chunks = []
    i = asst_start
    while i < span[0]:
        if full_ids[i] == anchor_start_id:
            j = i + 1
            while j < span[0] and full_ids[j] != anchor_end_id:
                j += 1
            if j >= span[0]:
                return None
            chunks.append({
                "start": i, "end": j,
                "positions": list(range(i, j + 1)),
            })
            i = j + 1
        else:
            i += 1
    if not chunks:
        return None
    text_segs = [full_ids[asst_start: chunks[0]["start"]]]
    for k in range(1, len(chunks)):
        text_segs.append(full_ids[chunks[k - 1]["end"] + 1: chunks[k]["start"]])
    text_segs.append(full_ids[chunks[-1]["end"] + 1: span[0]])
    return {
        "prefix_tokens": full_ids[:asst_start],
        "text_segs": text_segs,
        "vision_blocks": chunks,
        "answer_tokens": full_ids[span[0]: span[1]],
        "suffix_tokens": full_ids[span[1]:],
    }


def populate_vision_block_tokens(layout, full_ids):
    layout["vision_block_tokens"] = [
        full_ids[b["start"]: b["end"] + 1] for b in layout["vision_blocks"]
    ]


def rebuild_vision_drop(layout):
    """Trajectory with every anchor chunk removed. Returns (ids, span)."""
    out = list(layout["prefix_tokens"])
    for i, ts in enumerate(layout["text_segs"]):
        out.extend(ts)
    new_span_start = len(out)
    out.extend(layout["answer_tokens"])
    new_span_end = len(out)
    out.extend(layout["suffix_tokens"])
    return out, (new_span_start, new_span_end)


def rebuild_chunks(layout, modified_text_segs):
    """Re-interleave (possibly modified) text segments with the layout's
    original anchor chunks. Returns (ids, answer_span)."""
    return rebuild(dict(layout, pad_blocks=layout["vision_block_tokens"]),
                   modified_text_segs)
