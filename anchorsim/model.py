"""Model loading and special-token ids.

The checkpoint is loaded as a plain Qwen2.5-VL model. Its visual reasoning
tokens are ordinary vocabulary tokens emitted inside
<|anchor_start|> ... <|anchor_end|> chunks, so no extra modules are needed
at inference.
"""
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

DEFAULT_MODEL = "Wakals/CoVT-7B-seg_depth_dino"

PAD_TOKENS = ["<|sam_pad|>", "<|depth_pad|>", "<|dino_pad|>", "<|pidinet_pad|>"]
ANCHOR_START = "<|anchor_start|>"
ANCHOR_END = "<|anchor_end|>"


def single_token_id(tokenizer, s):
    ids = tokenizer(s, add_special_tokens=False)["input_ids"]
    assert len(ids) == 1, f"{s!r} -> {ids} (expected single token)"
    return ids[0]


def load_model(model_path=DEFAULT_MODEL, attn="eager", device="cuda"):
    """Return (model, processor, pad_ids) where pad_ids maps each pad-token
    string to its id."""
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation=attn,
        device_map={"": 0},
    )
    model.eval()
    processor = AutoProcessor.from_pretrained(model_path)
    tok = processor.tokenizer
    pad_ids = {name: single_token_id(tok, name) for name in PAD_TOKENS}
    return model, processor, pad_ids
