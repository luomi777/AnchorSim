"""Perturbation primitives shared by the probes.

Every probe keeps the answer span itself fixed and changes one channel of
the trajectory that precedes it:

  drop     remove the channel's tokens
  cross    take the channel from another sample (the "donor")
  shuffle  permute the channel's own pieces
  random   replace the channel with noise of matching size
"""
from .model import ANCHOR_START, ANCHOR_END, single_token_id

# Tokens kept in place when only text *content* is perturbed.
TEMPLATE_TOKENS = ["<think>", "</think>", "<answer>"]
TEMPLATE_AND_ANCHOR_TOKENS = TEMPLATE_TOKENS + [ANCHOR_START, ANCHOR_END]


def token_id_set(tokenizer, strings, strict=True):
    """Ids of single-token strings. With strict=False, strings that do not
    map to a single token are skipped with a warning."""
    out = set()
    for s in strings:
        if strict:
            out.add(single_token_id(tokenizer, s))
            continue
        ids = tokenizer(s, add_special_tokens=False)["input_ids"]
        if len(ids) == 1:
            out.add(ids[0])
        else:
            print(f"[warn] {s!r} tokenizes to {len(ids)} ids: {ids}", flush=True)
    return out


def donor_position(k, n):
    """Donor for the k-th of n samples: 7 positions later (11 if that wraps
    onto itself)."""
    donor_k = (k + 7) % n
    if donor_k == k and n > 1:
        donor_k = (k + 11) % n
    return donor_k


def candidate_perms(n, n_perms, rng):
    """Up to n_perms distinct non-identity permutations of range(n).
    Derangements are required for the first half of the attempts; after
    that any non-identity permutation is accepted."""
    base = list(range(n))
    seen = {tuple(base)}
    out = []
    tries = 0
    max_tries = max(50, n_perms * 20)
    while len(out) < n_perms and tries < max_tries:
        tries += 1
        perm = base[:]
        rng.shuffle(perm)
        if tuple(perm) in seen:
            continue
        is_derangement = all(p != i for i, p in enumerate(perm))
        if (not is_derangement) and tries < max_tries // 2:
            continue
        seen.add(tuple(perm))
        out.append(perm)
    return out


def perturb_segment(seg_ids, mode, struct_ids, donor_content=None,
                    rng=None, vocab_size=None):
    """Return new seg_ids with structural tokens at their original positions
    and content tokens replaced according to `mode`
    (drop | cross | shuffle | random)."""
    if mode == "drop":
        return [t for t in seg_ids if t in struct_ids]

    content_orig = [t for t in seg_ids if t not in struct_ids]
    n_content = len(content_orig)
    if n_content == 0:
        return list(seg_ids)

    if mode == "cross":
        if not donor_content:
            new_content = list(content_orig)
        else:
            reps = (n_content + len(donor_content) - 1) // len(donor_content)
            new_content = (donor_content * reps)[:n_content]
    elif mode == "shuffle":
        new_content = list(content_orig)
        rng.shuffle(new_content)
    elif mode == "random":
        new_content = [rng.randrange(vocab_size) for _ in range(n_content)]
    else:
        raise ValueError(mode)

    out = []
    ci = 0
    for t in seg_ids:
        if t in struct_ids:
            out.append(t)
        else:
            out.append(new_content[ci])
            ci += 1
    return out


def content_tokens(seg_ids, struct_ids):
    return [t for t in seg_ids if t not in struct_ids]
