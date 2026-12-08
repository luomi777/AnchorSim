"""Hidden-state capture, hidden-state injection and answer scoring.

The visual reasoning tokens are regular vocabulary tokens, so their input
embeddings are identical across samples; the sample-specific information
lives in their hidden states. Content-swapping perturbations therefore
capture last-layer hidden states at the vision positions and inject them at
the input of a decoder layer (layer 0 by default, equivalent to overriding
inputs_embeds) through a forward pre-hook.
"""
import torch
import torch.nn.functional as F


def to_dev_tensors(ids_list, payload, device):
    """Model inputs for a rebuilt token list, reusing the payload's image."""
    full_ids = torch.tensor([ids_list], dtype=torch.long, device=device)
    attn = torch.ones_like(full_ids)
    pv = payload.get("pixel_values", None)
    if pv is not None:
        pv = pv.to(device)
    thw = payload.get("image_grid_thw", None)
    if thw is not None:
        thw = thw.to(device)
    return {
        "input_ids": full_ids,
        "attention_mask": attn,
        "pixel_values": pv,
        "image_grid_thw": thw,
    }


@torch.inference_mode()
def capture_block_hiddens(model, dev, blocks, layer_idx=-1):
    """Forward over the full sequence and return, for every block, the hidden
    states at its positions (layer_idx: -1 = last layer)."""
    out = model(
        input_ids=dev["input_ids"],
        attention_mask=dev["attention_mask"],
        pixel_values=dev.get("pixel_values"),
        image_grid_thw=dev.get("image_grid_thw"),
        output_hidden_states=True,
        return_dict=True,
    )
    hs = out.hidden_states[layer_idx]
    captured = []
    for b in blocks:
        idx = torch.tensor(b["positions"], device=hs.device, dtype=torch.long)
        captured.append(hs[0, idx, :].detach().to(model.dtype).cpu())
    return captured


def inject_pairs(blocks, feats, device):
    """(positions, override) pairs for `answer_logprob_with_inject`."""
    pairs = []
    for b, feat in zip(blocks, feats):
        positions = torch.tensor(b["positions"], dtype=torch.long, device=device)
        pairs.append((positions, feat))
    return pairs


def fit_length(feat, need):
    """Trim feat to `need` rows, or extend it by repeating its leading rows."""
    if feat.shape[0] >= need:
        return feat[:need]
    if feat.shape[0] > 0:
        pad = need - feat.shape[0]
        return torch.cat([feat, feat[:pad]], dim=0)
    return feat


@torch.inference_mode()
def answer_logprob_with_inject(model, dev, span, inject_blocks=None,
                               inject_at_layer=None):
    """Teacher-forced mean per-token log-prob over input_ids[span[0]:span[1]].

    inject_blocks: list of (positions: 1D tensor of token indices,
                            override: (n_positions, hidden) tensor).
                   When provided, registers a forward_pre_hook on
                   model.model.layers[inject_at_layer] that overrides the
                   given positions with the corresponding override vectors
                   in the layer's input hidden_states.
    Returns (mean_logprob, n_answer_tokens); (nan, 0) for an invalid span.
    """
    handles = []
    if inject_blocks:
        layer = model.model.layers[inject_at_layer if inject_at_layer is not None else 0]

        def pre_hook(module, args, kwargs):
            # Qwen2.5 decoder layer: forward(hidden_states, attention_mask=...,
            # position_ids=..., ...). hidden_states is positional in
            # transformers 4.49; later releases pass it as a kwarg.
            if args:
                hidden_states = args[0]
            elif "hidden_states" in kwargs:
                hidden_states = kwargs["hidden_states"]
            else:
                raise RuntimeError("inject hook: hidden_states not found")
            for positions, override in inject_blocks:
                if hidden_states.shape[1] <= positions.max().item():
                    continue
                hidden_states = hidden_states.clone()
                hidden_states[0, positions, :] = override.to(
                    hidden_states.dtype).to(hidden_states.device)
            if args:
                return (hidden_states,) + args[1:], kwargs
            kwargs = dict(kwargs, hidden_states=hidden_states)
            return args, kwargs

        h = layer.register_forward_pre_hook(pre_hook, with_kwargs=True)
        handles.append(h)

    try:
        out = model(
            input_ids=dev["input_ids"],
            attention_mask=dev["attention_mask"],
            pixel_values=dev.get("pixel_values"),
            image_grid_thw=dev.get("image_grid_thw"),
            return_dict=True,
        )
    finally:
        for h in handles:
            h.remove()

    logits = out.logits
    start, end = span
    if start is None or end is None:
        return float("nan"), 0
    if start <= 0 or end > logits.shape[1] or end <= start:
        return float("nan"), 0
    pred_pos = torch.arange(start - 1, end - 1, device=logits.device)
    tgt_pos = torch.arange(start, end, device=logits.device)
    logp = F.log_softmax(logits[0, pred_pos, :].float(), dim=-1)
    chosen = logp.gather(1, dev["input_ids"][0, tgt_pos].unsqueeze(1)).squeeze(1)
    return float(chosen.mean().item()), int(end - start)
